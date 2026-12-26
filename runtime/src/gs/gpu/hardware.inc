// Draws batches with the GPU's own rasterizer. Included by gpu.cpp, inside its anonymous namespace; OpenGL only.
//
// The memory of the GS stays in the vram buffer. A frame or depth buffer that is being drawn to also lives in a texture:
// it is loaded from memory at the first draw, and stored back when anything else is about to touch that memory.
// What the fixed blending and depth hardware cannot do goes through the compute rasterizer as before.

namespace hw {

#define PS2_HW_FUNCTIONS(X) \
    X(void, GenTextures, (int, gl::Id *)) X(void, BindTexture, (gl::Enum, gl::Id)) X(void, ActiveTexture, (gl::Enum)) \
    X(void, TexStorage2D, (gl::Enum, int, gl::Enum, int, int)) X(void, TexParameteri, (gl::Enum, gl::Enum, int)) X(void, TexBuffer, (gl::Enum, gl::Enum, gl::Id)) \
    X(void, GenFramebuffers, (int, gl::Id *)) X(void, BindFramebuffer, (gl::Enum, gl::Id)) X(void, FramebufferTexture2D, (gl::Enum, gl::Enum, gl::Enum, gl::Id, int)) \
    X(gl::Enum, CheckFramebufferStatus, (gl::Enum)) X(void, Enable, (gl::Enum)) X(void, DepthFunc, (gl::Enum)) X(void, DepthMask, (unsigned char)) \
    X(void, ColorMask, (unsigned char, unsigned char, unsigned char, unsigned char)) X(void, Scissor, (int, int, int, int)) \
    X(void, BlendFuncSeparate, (gl::Enum, gl::Enum, gl::Enum, gl::Enum)) X(void, BlendEquationSeparate, (gl::Enum, gl::Enum)) \
    X(void, ClipControl, (gl::Enum, gl::Enum)) X(void, EnableVertexAttribArray, (gl::Id)) X(void, VertexAttribFormat, (gl::Id, int, gl::Enum, unsigned char, gl::Id)) \
    X(void, VertexAttribIFormat, (gl::Id, int, gl::Enum, gl::Id)) X(void, VertexAttribBinding, (gl::Id, gl::Id)) \
    X(void, BindVertexBuffer, (gl::Id, gl::Id, std::ptrdiff_t, int)) X(void, Uniform1i, (int, int))
#define X(result, name, args) result(*p##name) args = nullptr;
PS2_HW_FUNCTIONS(X)
#undef X

constexpr int kSide = 1024;          // of every target
constexpr int kColors = 8, kDepths = 2, kTargets = kColors + kDepths;
constexpr std::uint32_t kSetupStride = 32, kBlockSetups = 512, kMaxSetups = 8192, kUniformBytes = 65536;
constexpr std::uint32_t kTriangleWords = 8, kSpriteWords = 14;
constexpr float kDepthScale = 1.0f / 16777216.0f;

bool g_on = false, g_drawing = false;

struct Target {
    gl::Id texture = 0;
    std::uint32_t bp = 0, bw = 0, psm = 0;
    int rows = 0; // loaded rows; 0: not in use
    int x0 = 0, y0 = 0, x1 = -1, y1 = -1; // drawn, not stored yet
    std::uint64_t used = 0;
    Range range() const { return pages(bp, bw, psm, 0, 0, static_cast<int>(bw) * 64 - 1, rows - 1); }
};
Target g_targets[kTargets];
std::uint64_t g_clock = 0;
gl::Id g_frames[kColors + 1][kDepths + 1] = {}, g_vaos[2] = {}, g_empty = 0, g_decoded_view = 0, g_load_program = 0;

// Everything that needs a new draw call when it changes.
struct State {
    std::uint32_t flags = 0, modes = 0, tpsm = 0xFF, source = 0, kind = 0; // the program
    std::uint32_t depth_func = 0, depth_write = 0, blend = 0, equation = 0, factor = 0, mask = 0, afail = 0, twice = 0;
    std::uint32_t scissor_x = 0, scissor_y = 0;
    std::uint32_t feedback = 0; // the shader reads the frame and does what the blending unit cannot
    bool operator==(const State &o) const { return std::memcmp(this, &o, sizeof o) == 0; }
};
struct Draw {
    State state;
    int program;
    int fail; // 0: no alpha test, 1: what passes it, 2: what fails
    std::uint32_t offset, vertices, setups;
};
std::vector<Draw> g_draws;

struct Program {
    std::uint32_t key[5];
    gl::Id id = 0;
    std::uint64_t used = 0;
    bool listed = false, failed = false;
};
std::vector<Program> g_list;
gl::Id g_general[2][3] = {}; // by kind, then opaque, blended or reading the frame
void (*g_texture_barrier)() = nullptr;
constexpr std::size_t kMaxSplits = 256;
constexpr std::size_t kMaxPrograms = 32;
const std::uint32_t kKnown[][5] = {
#include "known_draws.inc"
};

std::uint64_t g_batches = 0, g_refused[12] = {}, g_left[13] = {}; // batches; tiles since the last report
int g_why = 12;
const char *const kReasons[12] = {"shape", "format", "size", "feedback", "date", "scanmask", "blend", "mask", "small", "setups", "colclamp", "other"};
void explain(const char *why);
bool refuse(int why) {
    ++g_refused[why];
    g_why = why;
    explain(kReasons[why]);
    return false;
}

int program_index(const State &s, std::uint64_t cost) {
    const std::uint32_t key[5] = {s.flags, s.modes, s.tpsm, s.source, s.kind + 2 * s.feedback};
    for (std::size_t i = 0; i < g_list.size(); ++i)
        if (std::memcmp(g_list[i].key, key, sizeof key) == 0) {
            g_list[i].used += cost;
            return static_cast<int>(i);
        }
    if (g_list.size() >= 512) return -1;
    Program p;
    std::memcpy(p.key, key, sizeof key);
    p.used = cost;
    g_list.push_back(p);
    return static_cast<int>(g_list.size() - 1);
}

// kind + 2: the shader reads the frame
gl::Id build(const std::uint32_t *key, std::uint32_t kind, bool blended) {
    const bool feedback = kind & 2u;
    kind &= 1u;
    std::string head = raster_grid() + (kind ? "#define HARDWARE\n#define K_SPRITE\n" : "#define HARDWARE\n");
    // The second colour only exists when the blending unit takes it: some drivers draw nonsense otherwise.
    if (feedback) head += "#define K_FEEDBACK\n";
    else if (blended) head += "#define K_BLENDED\n";
    if (key) {
        char text[400];
        // Flags 8192 and up to 32768 that do not matter for the draw are off in the key; wrap modes stay in the setup.
        std::snprintf(text, sizeof text, "#define K_FLAGS_MASK %uu\n#define K_FLAGS %uu\n#define K_MODES_MASK %uu\n#define K_MODES %uu\n#define K_SOURCE %u\n",
                      0xFFFFu & ~32768u, key[0], 0x3FF007u, key[1], key[3]);
        head += text;
        if (key[2] != 0xFF) head += "#define K_TPSM " + std::to_string(key[2]) + "u\n";
    }
    return gl::build({{gl::kVertex, "#define ENTRY_hw_vertex\n" + head + kGsShader}, {gl::kFragment, "#define ENTRY_hw_draw\n" + head + kGsShader}}, "draw");
}

bool open() {
    if (gl::g_es) return false;
#define X(result, name, args) \
    p##name = reinterpret_cast<result(*) args>(g_options.gl_proc("gl" #name)); \
    if (!p##name) { std::fprintf(stderr, "[hw] missing gl" #name "\n"); return false; }
    PS2_HW_FUNCTIONS(X)
#undef X
    int blocks = 0, texels = 0;
    gl::pGetIntegerv(0x90DA, &blocks);
    gl::pGetIntegerv(0x8C2B, &texels);
    if (blocks < 7 || texels < static_cast<int>(kDecodedWords)) {
        std::fprintf(stderr, "[hw] not enough for it: %d storage buffers in fragment shaders, %d texels in a buffer texture\n", blocks, texels);
        return false;
    }
    while (gl::pGetError()) {}
    g_load_program = gl::build({{gl::kVertex, std::string("#define ENTRY_hw_cover\n") + raster_grid() + kGsShader}, {gl::kFragment, std::string("#define ENTRY_hw_load\n") + raster_grid() + kGsShader}}, "load");
    if (!g_load_program) return false;
    for (std::uint32_t i = 0; i < 4; ++i)
        if (!(g_general[i / 2][i % 2] = build(nullptr, i / 2, i % 2))) return false;
    g_texture_barrier = reinterpret_cast<void (*)()>(g_options.gl_proc("glTextureBarrier"));
    if (!g_texture_barrier) g_texture_barrier = reinterpret_cast<void (*)()>(g_options.gl_proc("glTextureBarrierNV"));
    if (std::getenv("PS2_NO_FEEDBACK")) g_texture_barrier = nullptr;
    for (std::uint32_t kind = 0; kind < 2 && g_texture_barrier; ++kind)
        if (!(g_general[kind][2] = build(nullptr, kind + 2, false))) g_texture_barrier = nullptr;
    std::fprintf(stderr, "[hw] shaders %s the frame\n", g_texture_barrier ? "can read" : "cannot read");
    for (int i = 0; i < kTargets; ++i) {
        pGenTextures(1, &g_targets[i].texture);
        pBindTexture(0x0DE1, g_targets[i].texture);
        pTexStorage2D(0x0DE1, 1, i < kColors ? 0x8058 : 0x8CAC, kSide * static_cast<int>(g_sx), kSide * static_cast<int>(g_sy)); // RGBA8, DEPTH_COMPONENT32F
        pTexParameteri(0x0DE1, 0x2801, 0x2600);
        pTexParameteri(0x0DE1, 0x2800, 0x2600);
    }
    for (int c = 0; c <= kColors; ++c)
        for (int d = 0; d <= kDepths; ++d) {
            if (c == kColors && d == kDepths) continue;
            pGenFramebuffers(1, &g_frames[c][d]);
            pBindFramebuffer(0x8D40, g_frames[c][d]);
            if (c < kColors) pFramebufferTexture2D(0x8D40, 0x8CE0, 0x0DE1, g_targets[c].texture, 0);
            if (d < kDepths) pFramebufferTexture2D(0x8D40, 0x8D00, 0x0DE1, g_targets[kColors + d].texture, 0);
            if (c < kColors && pCheckFramebufferStatus(0x8D40) != 0x8CD5) {
                std::fprintf(stderr, "[hw] the frame buffer is not complete\n");
                pBindFramebuffer(0x8D40, 0);
                return false;
            }
        }
    pBindFramebuffer(0x8D40, 0);
    gl::pGenVertexArrays(1, &g_empty);
    for (int kind = 0; kind < 2; ++kind) {
        gl::pGenVertexArrays(1, &g_vaos[kind]);
        gl::pBindVertexArray(g_vaos[kind]);
        const auto attribute = [](gl::Id at, int size, gl::Enum type, gl::Id words) {
            pEnableVertexAttribArray(at);
            if (type == 0x1405) pVertexAttribIFormat(at, size, type, words * 4);
            else pVertexAttribFormat(at, size, type, type == 0x1401, words * 4);
            pVertexAttribBinding(at, 0);
        };
        attribute(0, 3, 0x1406, 0); // x, y, z
        attribute(1, 4, 0x1401, 3); // colour
        attribute(2, 3, 0x1406, 4); // s, t, q
        attribute(3, 1, 0x1405, 7); // fog and setup
        if (kind) {
            attribute(4, 4, 0x1406, 8);  // u, v at the other corner, x, y of this one
            attribute(5, 2, 0x1406, 12); // the span
        }
    }
    gl::pBindVertexArray(0);
    pGenTextures(1, &g_decoded_view);
    pBindTexture(0x8C2A, g_decoded_view);
    pTexBuffer(0x8C2A, 0x8236, g_decoded->id); // R32UI
    pBindTexture(0x8C2A, 0);
    if (const gl::Enum e = gl::pGetError()) {
        std::fprintf(stderr, "[hw] GL error 0x%X while opening\n", e);
        return false;
    }
    return true;
}

void store(int index) {
    Target &t = g_targets[index];
    if (t.x1 < t.x0) return;
    const std::uint32_t w = static_cast<std::uint32_t>(t.x1 - t.x0 + 1), h = static_cast<std::uint32_t>(t.y1 - t.y0 + 1);
    Command c{kHwStore, (w * g_sx + 7) / 8, (h * g_sy + 7) / 8, push_params({t.bp, t.bw, t.psm, static_cast<std::uint32_t>(t.x0), static_cast<std::uint32_t>(t.y0), w, h, index >= kColors ? 1u : 0u})};
    c.variant = index;
    g_commands.push_back(c);
    t.x0 = t.y0 = 0;
    t.x1 = t.y1 = -1;
}

// Something else is about to read or write this memory.
void sync(const Range &r, bool write, int except = -1, int count = kTargets) {
    if (!g_on) return;
    for (int i = 0; i < count; ++i) {
        Target &t = g_targets[i];
        if (i == except || !t.rows) continue;
        const Range own = t.range();
        // Addresses wrap at the end of the memory.
        if (!own.overlaps(r.lo, r.hi) && !own.overlaps(r.lo + kMemorySize, r.hi + kMemorySize) && !r.overlaps(own.lo + kMemorySize, own.hi + kMemorySize)) continue;
        store(i);
        if (write) t.rows = 0;
    }
}
void sync_all(bool write) { sync(Range{0, 2ull * kMemorySize}, write); }

int find(bool depth, std::uint32_t bp, std::uint32_t bw, std::uint32_t psm) {
    for (int i = depth ? kColors : 0; i < (depth ? kTargets : kColors); ++i)
        if (g_targets[i].rows && g_targets[i].bp == bp && g_targets[i].bw == bw && g_targets[i].psm == psm) return i;
    return -1;
}

int acquire(bool depth, std::uint32_t bp, std::uint32_t bw, std::uint32_t psm, int rows) {
    int index = find(depth, bp, bw, psm);
    if (index < 0) {
        index = depth ? kColors : 0;
        for (int i = index; i < (depth ? kTargets : kColors); ++i) {
            if (!g_targets[i].rows) {
                index = i;
                break;
            }
            if (g_targets[i].used < g_targets[index].used) index = i;
        }
        store(index);
        Target &t = g_targets[index];
        t.bp = bp;
        t.bw = bw;
        t.psm = psm;
        t.rows = 0;
    }
    Target &t = g_targets[index];
    t.used = ++g_clock;
    if (t.rows < rows) {
        const int from = t.rows;
        t.rows = rows;
        sync(t.range(), true, index);
        Command c{kHwLoad, bw * 64, static_cast<std::uint32_t>(rows), push_params({bp, bw, psm, static_cast<std::uint32_t>(from), depth ? 1u : 0u})};
        c.variant = index;
        c.work = static_cast<std::uint32_t>(from);
        g_commands.push_back(c);
    }
    return index;
}

// What the fixed hardware has to do for this setup, or false if it cannot.
bool state_of(const std::uint32_t *w, State &s, bool &skip) {
    const std::uint32_t flags = w[0], modes = w[7];
    const bool zte = flags & 512u, tme = flags & 2u;
    bool abe = flags & 8u, ate = flags & 64u;
    const std::uint32_t ztst = (modes >> 8) & 3u, afail = (modes >> 4) & 3u;
    skip = zte && ztst == 0;
    s = State{};
    const bool z_write = zte && !(flags & 32u);
    s.depth_func = zte ? (ztst == 1 ? 0x207u : ztst == 2 ? 0x206u : 0x204u) : 0u;
    s.depth_write = z_write;
    if (ate && (modes & 7u) == 1u) ate = false;
    if (ate && afail == 1u && !z_write) ate = false; // only the depth would stay
    int why = -1; // what the fixed hardware cannot do
    if (flags & 128u) why = 4;
    if ((modes >> 28) & 2u) why = 5;
    if (abe && !(flags & 2048u)) why = 10;
    if (abe && (flags & 1024u)) why = 6;
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t byte = (w[4] >> (8 * i)) & 0xFFu;
        if (i == 3 && w[3] == PSMCT24) continue;
        if (byte != 0u && byte != 0xFFu) why = 7;
        if (!byte) s.mask |= 1u << i;
    }
    if (ate) s.afail = afail;
    if (abe && why < 0) {
        const std::uint32_t a = (modes >> 12) & 3u, b = (modes >> 14) & 3u, c = (modes >> 16) & 3u, d = (modes >> 18) & 3u;
        if (a == b && d < 2u) { // the source or the frame as it is
            abe = false;
            if (d == 1u) s.mask &= 8u;
        } else {
            // Cs * Ad + Cd: the alpha in the frame counts up to 2 in steps of 1/128, the blending unit up to 1, so it is added twice.
            s.twice = c == 1u && w[3] != PSMCT24;
            const int from_source = (a == 0u) - (b == 0u), from_frame = (a == 1u) - (b == 1u);
            if (s.twice && (a != 0u || b < 2u || d != 1u || s.afail)) why = 6;
            if (from_frame > 0 && d == 1u) why = 6;
            if (from_frame > 0 && c >= 2u && w[9] > 0x80u) why = 6;
            s.blend = 1;
            s.equation = from_source < 0 && d != 0u ? 0x800Bu : from_frame < 0 && d != 1u ? 0x800Au : 0x8006u;
            s.factor = from_frame ? 0x88F9u : d == 1u ? 1u : 0u;
        }
    }
    if (why >= 0) {
        if (!g_texture_barrier || (ate && afail && z_write)) return refuse(why);
        s.feedback = 1;
        s.blend = s.equation = s.factor = s.twice = s.afail = 0;
        s.mask = 15;
    }
    s.flags = flags & ((tme ? 2u | 16u | 8192u | 16384u : 0u) | 4u | (abe ? 8u : 0u) | 4096u);
    if (s.feedback) s.flags |= flags & (128u | 256u | 1024u | 2048u);
    if (ate) s.flags |= 64u;
    s.modes = (ate ? modes & 7u : 0u) | (abe ? modes & 0xFF000u : 0u) | (tme ? modes & 0x300000u : 0u);
    s.source = !tme || w[24] == 0xFFFFFFFFu ? 0u : w[24] >= 0x80000000u ? 3u : 1u;
    if (tme && !s.source) s.tpsm = w[14];
    s.scissor_x = w[10];
    s.scissor_y = w[11];
    return true;
}

void explain(const char *why) {
    static const bool on = std::getenv("PS2_HW_TRACE") != nullptr;
    if (!on) return;
    const Batch &b = g_batch;
    const std::uint32_t *w = b.setups.data();
    std::fprintf(stderr, "[hw-batch] %s prims %zu kind %u box %d,%d-%d,%d fb %X/%u/%X z %X/%X zte %d zw %d flags %X modes %X mask %X tex %X/%u/%X %ux%u reads %zu setups %zu\n", why, b.prims.size() / kPrimWords, b.prims[1], b.minx, b.miny,
                 b.maxx, b.maxy, b.fbp, b.fbw, b.fpsm, b.zbp, b.zpsm, b.zte, b.zwrite, w[0], w[7], w[4], w[12], w[13], w[14], 1u << (w[15] & 0xFFu), 1u << (w[15] >> 8), g_batch_reads.size(), b.setups.size() / kSetupWords);
    if (std::strcmp(why, "drawn") == 0) return;
    const std::size_t prims = b.prims.size() / kPrimWords;
    for (std::size_t i = 0; i < b.setups.size() / kSetupWords; ++i) {
        const std::uint32_t *u = w + i * kSetupWords;
        std::size_t uses = 0, first = prims;
        for (std::size_t k = 0; k < prims; ++k)
            if (b.prims[k * kPrimWords] == i) ++uses, first = std::min(first, k);
        const std::uint32_t *r = b.prims.data() + (first < prims ? first : 0) * kPrimWords;
        std::fprintf(stderr, "[hw-setup] %zu uses %zu flags %X abcd %X ztst %u atst %u afail %u aref %X fix %X mask %X tex %X/%u/%X tfx %u cpsm %X | box %u,%u-%u,%u z %X rgba %X uv %.1f,%.1f %.1f,%.1f\n", i, uses, u[0], (u[7] >> 12) & 0xFFu, (u[7] >> 8) & 3u, u[7] & 7u, (u[7] >> 4) & 3u, u[8], u[9], u[4],
                     u[12], u[13], u[14], (u[7] >> 20) & 3u, u[16], r[2] & 0xFFFFu, r[2] >> 16, r[3] & 0xFFFFu, r[3] >> 16, r[24], r[13], u2f(r[15]) / 16, u2f(r[16]) / 16, u2f(r[18]) / 16, u2f(r[19]) / 16);
    }
}

// Sprites that copy one half of the words to the other, or a part of it: strips of eight columns, sixteen apart.
bool shuffle(std::uint32_t prims) {
    const Batch &b = g_batch;
    static const bool off = std::getenv("PS2_NO_STRIPS") != nullptr;
    if (off || g_shuffle.reads.size() != prims || g_shuffle.writes.size() != prims) return refuse(3);
    struct Run {
        Area to, from;
        std::uint32_t strips, mask;
    };
    static std::vector<Run> runs;
    runs.clear();
    bool high = true;
    for (std::uint32_t i = 0; i < prims; ++i) {
        const std::uint32_t *w = b.setups.data() + b.prims[i * kPrimWords] * kSetupWords, flags = w[0], modes = w[7];
        const Area &to = g_shuffle.writes[i], &from = g_shuffle.reads[i];
        // The texel has to arrive as it is: a decal, with bit 15 coming back out of the alpha it became.
        if ((flags & (4u | 8u | 64u | 128u | 4096u)) || !(flags & 8192u) || ((modes >> 20) & 3u) != 1u || ((modes >> 28) & 2u)) return refuse(3);
        if ((flags & 512u) && ((modes >> 8) & 3u) != 1u) return refuse(3);
        if ((w[20] & 0x80u) || !(w[20] & 0x8000u)) return refuse(3);
        if (to.x1 - to.x0 != 7 || (to.x0 & 7) || from.x1 - from.x0 != 7 || from.y1 - from.y0 != to.y1 - to.y0) return refuse(3);
        const std::uint32_t mask = ((w[4] >> 3) & 0x1Fu) | (((w[4] >> 11) & 0x1Fu) << 5) | (((w[4] >> 19) & 0x1Fu) << 10) | ((w[4] >> 16) & 0x8000u);
        high = high && (to.x0 & 8) && (mask & 0xFFu) == 0xFFu;
        if (!runs.empty()) {
            Run &r = runs.back();
            const int step = static_cast<int>(r.strips) * 16;
            const auto next = [&](const Area &first, const Area &a) { return a.bp == first.bp && a.bw == first.bw && a.psm == first.psm && a.y0 == first.y0 && a.y1 == first.y1 && a.x0 == first.x0 + step; };
            if (r.mask == mask && next(r.to, to) && next(r.from, from)) {
                ++r.strips;
                continue;
            }
        }
        if (runs.size() >= 32) return refuse(3);
        runs.push_back({to, from, 1, mask});
    }
    ++g_batches;
    explain("drawn");
    const Range written = pages(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy);
    for (const Range &t : g_batch_reads) sync(t, false);
    sync(written, false);
    // The highest byte of a word is not part of the depth: its texture stays good.
    sync(written, true, -1, high ? kColors : kTargets);
    for (const Run &r : runs) {
        const std::uint32_t h = static_cast<std::uint32_t>(r.to.y1 - r.to.y0 + 1);
        g_commands.push_back({kShuffle, r.strips, (h + 7) / 8, push_params({r.to.bp, r.to.bw, r.to.psm, static_cast<std::uint32_t>(r.to.x0), static_cast<std::uint32_t>(r.to.y0), r.mask, h, r.from.bp, r.from.bw, r.from.psm,
                                                                                static_cast<std::uint32_t>(r.from.x0 - r.to.x0), static_cast<std::uint32_t>(r.from.y0 - r.to.y0)})});
    }
    return true;
}

// Prims that read the frame may only share a draw while they do not touch each other.
bool split_draws(std::uint32_t prims, const std::vector<State> &states, const std::vector<unsigned char> &skipped, std::vector<unsigned char> &split) {
    split.assign(prims, 0);
    std::size_t count = 0;
    std::uint32_t boxes[32][2], held = 0;
    for (std::uint32_t i = 0; i < prims; ++i) {
        const std::uint32_t *rec = g_batch.prims.data() + i * kPrimWords;
        if (skipped[rec[0]]) continue;
        if (!states[rec[0]].feedback) {
            held = 0;
            continue;
        }
        bool touches = !held || held == 32;
        for (std::uint32_t k = 0; k < held && !touches; ++k)
            touches = (boxes[k][0] & 0xFFFFu) <= (rec[3] & 0xFFFFu) && (rec[2] & 0xFFFFu) <= (boxes[k][1] & 0xFFFFu) && (boxes[k][0] >> 16) <= (rec[3] >> 16) && (rec[2] >> 16) <= (boxes[k][1] >> 16);
        if (touches) {
            held = 0;
            split[i] = 1;
            if (++count > kMaxSplits) return false;
        }
        boxes[held][0] = rec[2];
        boxes[held++][1] = rec[3];
    }
    return true;
}

bool batch() {
    Batch &b = g_batch;
    if (!g_on) return false;
    const std::uint32_t prims = static_cast<std::uint32_t>(b.prims.size() / kPrimWords), setups = static_cast<std::uint32_t>(b.setups.size() / kSetupWords);
    if (g_shuffle.on) return shuffle(prims);
    if (b.fpsm != PSMCT32 && b.fpsm != PSMCT24) return refuse(1);
    bool depth_used = b.zwrite;
    for (std::uint32_t i = 0; i < setups; ++i) depth_used = depth_used || ((b.setups[i * kSetupWords] & 512u) && ((b.setups[i * kSetupWords + 7] >> 8) & 3u) > 1u);
    if (depth_used && b.zpsm != PSMZ24) return refuse(1);
    if (!b.fbw || b.maxx >= static_cast<int>(b.fbw) * 64 || b.fbw * 64 > kSide || b.maxy >= kSide) return refuse(2);
    if (setups > kMaxSetups) return refuse(9);
    bool sprites = true;
    std::size_t words = 0;
    for (std::uint32_t i = 0; i < prims; ++i) {
        const std::uint32_t kind = b.prims[i * kPrimWords + 1];
        sprites = sprites && kind == 1;
        words += kind == 1 ? kSpriteWords * 6 : kTriangleWords * (kind ? 6 : 3);
    }
    const Range frame = pages(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy), depth = pages(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy);
    if (depth_used && frame.overlaps(depth.lo, depth.hi)) return refuse(3);
    // Prims that read the frame or the depth they are drawn to (blurs) want it as it was before the batch. The textures being
    // drawn to are apart from the memory, so once they are stored (sync below) the memory is that copy.
    static const bool no_reread = std::getenv("PS2_NO_REREAD") != nullptr;
    for (const Range &t : g_batch_reads)
        if (no_reread && (t.overlaps(frame.lo, frame.hi) || (b.zwrite && t.overlaps(depth.lo, depth.hi)))) return refuse(3);
    // Loading and storing a frame for a few small rectangles costs more than it saves.
    const bool few = sprites && prims <= 64;
    if (few && (b.maxx - b.minx + 1) * (b.maxy - b.miny + 1) < 4096 && find(false, b.fbp, b.fbw, PSMCT32) < 0) return refuse(8);
    static std::vector<State> states;
    static std::vector<unsigned char> skipped, split;
    states.resize(setups);
    skipped.resize(setups);
    int bottom = b.maxy;
    for (std::uint32_t i = 0; i < setups; ++i) {
        bool skip = false;
        if (!state_of(b.setups.data() + i * kSetupWords, states[i], skip)) return false;
        skipped[i] = skip;
        const int last = static_cast<int>(b.setups[i * kSetupWords + 11] >> 16);
        if (last < 512 && !few) bottom = std::max(bottom, last);
    }
    if (!split_draws(prims, states, skipped, split)) return refuse(6);
    // Rows of whole pages, so that neighbouring buffers do not overlap.
    int rows = std::min((bottom / 32 + 1) * 32, kSide);
    const auto apart = [&] {
        const int across = static_cast<int>(b.fbw) * 64 - 1;
        const Range f = pages(b.fbp, b.fbw, PSMCT32, 0, 0, across, rows - 1), d = pages(b.zbp, b.fbw, b.zpsm, 0, 0, across, rows - 1);
        return !depth_used || !f.overlaps(d.lo, d.hi);
    };
    if (!apart()) {
        rows = (b.maxy / 32 + 1) * 32;
        if (!apart()) return refuse(3);
    }
    ++g_batches;
    explain("drawn");

    for (const Range &t : g_batch_reads) sync(t, false);
    plan_decodes(prims);
    const std::uint32_t setup_offset = g_decodes.empty() ? 0u : arena_append(b.setups.data(), b.setups.size() * 4);
    for (const Decode &d : g_decodes) dispatch_linear(kDecode, d.words, push_params({setup_offset + d.setup * kSetupWords, d.offset, d.words}));
    for (std::uint32_t i = 0; i < setups; ++i) { // the sources are known now
        bool skip = false;
        state_of(b.setups.data() + i * kSetupWords, states[i], skip);
    }

    int color = acquire(false, b.fbp, b.fbw, PSMCT32, rows);
    const int z = depth_used ? acquire(true, b.zbp, b.fbw, b.zpsm, rows) : -1;
    // A larger frame buffer from before may have reached into this depth buffer: it starts over with fewer rows.
    if (!g_targets[color].rows) color = acquire(false, b.fbp, b.fbw, PSMCT32, rows);
    const auto drawn = [&](Target &t) {
        if (t.x1 < t.x0) t.x0 = b.minx, t.y0 = b.miny, t.x1 = b.maxx, t.y1 = b.maxy;
        else t.x0 = std::min(t.x0, b.minx), t.y0 = std::min(t.y0, b.miny), t.x1 = std::max(t.x1, b.maxx), t.y1 = std::max(t.y1, b.maxy);
    };
    drawn(g_targets[color]);
    if (z >= 0 && b.zwrite) drawn(g_targets[z]);

    const std::uint32_t uniforms = static_cast<std::uint32_t>(g_param_records.size());
    for (std::uint32_t i = 0; i < setups; i += 2) {
        std::array<std::uint32_t, kParamStride / 4> record{};
        for (std::uint32_t k = 0; k < 2 && i + k < setups; ++k) std::memcpy(record.data() + k * kSetupStride, b.setups.data() + (i + k) * kSetupWords, kSetupWords * 4);
        g_param_records.push_back(record);
    }

    std::uint32_t *to = g_arena.grow(words);
    std::uint32_t at = static_cast<std::uint32_t>(to - g_arena.data());
    const std::uint32_t first_draw = static_cast<std::uint32_t>(g_draws.size());
    std::uint32_t last_setup = ~0u, last_kind = ~0u, last_block = 0;
    const auto finish = [&] {
        if (g_draws.size() == first_draw) return;
        Draw &d = g_draws.back();
        if (d.fail == 2 || d.program >= 0) return;
        d.program = program_index(d.state, d.vertices);
        if (d.state.twice) {
            const Draw second = d;
            d.state.depth_write = 0;
            d.state.mask &= 7u;
            g_draws.push_back(second);
            return;
        }
        if ((d.state.flags & 64u) && d.state.afail) {
            Draw second = d;
            second.fail = 2;
            if (d.state.afail == 2) second.state.mask = 0;
            else second.state.depth_write = 0;
            if (d.state.afail == 3) second.state.mask &= 7u;
            g_draws.push_back(second);
        }
    };
    for (std::uint32_t i = 0; i < prims; ++i) {
        const std::uint32_t *rec = b.prims.data() + i * kPrimWords;
        // A draw sees one block of setups.
        const std::uint32_t si = rec[0], block = si / kBlockSetups, slot = si % kBlockSetups, shape = rec[1], kind = shape == 1 ? 1u : 0u;
        if (skipped[si]) continue;
        if (si != last_setup || kind != last_kind || split[i]) {
            State s = states[si];
            s.kind = kind;
            if (last_setup == ~0u || split[i] || block != last_block || !(g_draws.back().program < 0 && g_draws.back().state == s)) {
                finish();
                g_draws.push_back({s, -1, (s.flags & 64u) && !s.feedback ? 1 : 0, at, 0, uniforms + block * (kBlockSetups / 2)});
            }
            last_setup = si;
            last_kind = kind;
            last_block = block;
        }
        Draw &d = g_draws.back();
        const std::uint32_t zmax = b.setups[si * kSetupWords + 23];
        if (shape > 1) {
            // A line has one pixel in every column, or row if it is steep: the quad one pixel wide around it covers just those.
            // It starts half a pixel early and ends as much before the last one. A point is a line that goes nowhere.
            const float x0 = u2f(rec[4]), y0 = u2f(rec[5]);
            const bool line = shape == 2 && rec[8] != 0;
            const float dx = line ? u2f(rec[6]) - x0 : 0.0f, dy = line ? u2f(rec[7]) - y0 : 0.0f;
            const bool flat = std::fabs(dx) >= std::fabs(dy);
            const float length = std::max(std::fabs(dx), std::fabs(dy));
            float from = line ? -0.5f / length : 0.0f, until = line ? 1.0f - 0.5f / length : 0.0f;
            const float px = shape == 3 ? static_cast<float>(static_cast<std::int32_t>(rec[4])) : std::nearbyint(x0), py = shape == 3 ? static_cast<float>(static_cast<std::int32_t>(rec[5])) : std::nearbyint(y0);
            static const int kOrder[6] = {0, 1, 2, 1, 3, 2};
            for (const int n : kOrder) {
                const bool end = n & 1, side = n & 2;
                const float t = end ? until : from, shift = side ? 0.5f : -0.5f;
                float x, y;
                if (line) {
                    x = x0 + dx * t + (flat ? 0.0f : shift);
                    y = y0 + dy * t + (flat ? shift : 0.0f);
                } else {
                    x = px + (end ? 0.5f : -0.5f);
                    y = py + shift;
                }
                const double depth_at = std::clamp(static_cast<double>(rec[24]) + (line ? static_cast<double>(u2f(rec[25])) * static_cast<double>(t) : 0.0), 0.0, static_cast<double>(zmax));
                // The quad covers whole pixels, so it stays where it is when the shader moves to the first sample.
                to[0] = f2u(x + 1.0f - 0.5f / static_cast<float>(g_sx));
                to[1] = f2u(y + 1.0f - 0.5f / static_cast<float>(g_sy));
                to[2] = f2u(static_cast<float>(depth_at) * kDepthScale);
                to[3] = line && end ? rec[13] : rec[12];
                for (int k = 0; k < 3; ++k) {
                    const float a = u2f(rec[15 + k]);
                    to[4 + k] = f2u(line ? a + (u2f(rec[18 + k]) - a) * t : a);
                }
                to[7] = (line && end ? (rec[11] >> 8) & 0xFFu : rec[11] & 0xFFu) | (slot << 8);
                to += kTriangleWords;
            }
            d.vertices += 6;
            at += kTriangleWords * 6;
        } else if (kind == 0) {
            std::uint32_t z0 = rec[24];
            const float dz[3] = {0.0f, u2f(rec[25]), u2f(rec[26])};
            for (std::uint32_t v = 0; v < 3; ++v, to += kTriangleWords) {
                const double depth_at = std::min(static_cast<double>(z0) + static_cast<double>(dz[v]), static_cast<double>(zmax));
                to[0] = f2u(u2f(rec[4 + v * 2]) + 0.5f);
                to[1] = f2u(u2f(rec[5 + v * 2]) + 0.5f);
                to[2] = f2u(static_cast<float>(depth_at) * kDepthScale);
                to[3] = rec[12 + v];
                std::memcpy(to + 4, rec + 15 + v * 3, 12);
                to[7] = ((rec[11] >> (8 * v)) & 0xFFu) | (slot << 8);
            }
            d.vertices += 3;
            at += kTriangleWords * 3;
        } else {
            const float x0 = static_cast<float>(rec[2] & 0xFFFFu), y0 = static_cast<float>(rec[2] >> 16), x1 = static_cast<float>((rec[3] & 0xFFFFu) + 1), y1 = static_cast<float>((rec[3] >> 16) + 1);
            const float corners[6][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y0}, {x1, y1}, {x0, y1}};
            for (std::uint32_t v = 0; v < 6; ++v, to += kSpriteWords) {
                to[0] = f2u(corners[v][0]);
                to[1] = f2u(corners[v][1]);
                to[2] = f2u(static_cast<float>(std::min(rec[24], zmax)) * kDepthScale);
                to[3] = rec[13];
                to[4] = rec[15];
                to[5] = rec[16];
                to[6] = rec[20]; // the second vertex holds q and the fog
                to[7] = ((rec[11] >> 8) & 0xFFu) | (slot << 8);
                to[8] = rec[18];
                to[9] = rec[19];
                std::memcpy(to + 10, rec + 4, 16);
            }
            d.vertices += 6;
            at += kSpriteWords * 6;
        }
    }
    finish();
    const std::uint32_t count = static_cast<std::uint32_t>(g_draws.size()) - first_draw;
    if (count) {
        Command c{kHwDraw, first_draw, count, uniforms};
        c.variant = color;
        c.work = static_cast<std::uint32_t>(z < 0 ? kDepths : z - kColors);
        g_commands.push_back(c);
    }
    return true;
}

void enter() {
    if (g_drawing) return;
    g_drawing = true;
    gl::pMemoryBarrier(0xFFFFFFFFu);
    pEnable(0x0C11);  // scissor
    pEnable(0x864F);  // depth clamp
    pClipControl(0x8CA1, 0x935F); // depth from 0 to 1
    gl::pViewport(0, 0, 2048 * static_cast<int>(g_sx), 2048 * static_cast<int>(g_sy));
    pActiveTexture(0x84C1);
    pBindTexture(0x8C2A, g_decoded_view);
    pActiveTexture(0x84C0);
}

void leave() {
    if (!g_drawing) return;
    g_drawing = false;
    pBindFramebuffer(0x8D40, 0);
    gl::pDisable(0x0C11);
    gl::pDisable(0x864F);
    gl::pDisable(0x0B71);
    gl::pDisable(0x0BE2);
    pColorMask(1, 1, 1, 1);
    pDepthMask(1);
    pClipControl(0x8CA1, 0x935E);
    gl::pBindVertexArray(0);
    gl::pMemoryBarrier(0xFFFFFFFFu);
}

void run(const Command &c) {
    if (c.pipeline == kHwStore) {
        leave();
        gl::pUseProgram(g_programs[kHwStore]);
        gl::pBindBufferRange(gl::kUniform, 2, g_params->id, static_cast<std::ptrdiff_t>(c.param) * kParamStride, kParamStride);
        pActiveTexture(0x84C0);
        pBindTexture(0x0DE1, g_targets[c.variant].texture);
        gl::pDispatchCompute(c.x, c.y, 1);
        gl::pMemoryBarrier(0xFFFFFFFFu);
        pBindTexture(0x0DE1, 0);
        return;
    }
    enter();
    if (c.pipeline == kHwLoad) {
        const bool depth = c.variant >= kColors;
        // Only the attachment that is being loaded: a depth buffer alone needs no colour.
        pBindFramebuffer(0x8D40, depth ? g_frames[kColors][c.variant - kColors] : g_frames[c.variant][kDepths]);
        gl::pUseProgram(g_load_program);
        gl::pBindBufferRange(gl::kUniform, 2, g_params->id, static_cast<std::ptrdiff_t>(c.param) * kParamStride, kParamStride);
        gl::pBindVertexArray(g_empty);
        gl::pDisable(0x0BE2);
        pColorMask(1, 1, 1, 1);
        if (depth) pEnable(0x0B71);
        else gl::pDisable(0x0B71);
        pDepthFunc(0x207);
        pDepthMask(1);
        pScissor(0, static_cast<int>(c.work * g_sy), static_cast<int>(c.x * g_sx), static_cast<int>((c.y - c.work) * g_sy));
        gl::pDrawArrays(4, 0, 3);
        return;
    }
    pBindFramebuffer(0x8D40, g_frames[c.variant][c.work]);
    static const bool build_now = std::getenv("PS2_BUILD_SHADERS") != nullptr;
    const State *before = nullptr;
    gl::Id bound = 0;
    for (std::uint32_t i = 0; i < c.y; ++i) {
        const Draw &d = g_draws[c.x + i];
        const State &s = d.state;
        gl::Id program = g_general[s.kind][s.feedback ? 2 : s.blend];
        if (d.program >= 0 && g_options.fast_shaders) {
            Program &p = g_list[static_cast<std::size_t>(d.program)];
            if (build_now && !p.id && !p.failed) p.failed = !(p.id = build(p.key, p.key[4], p.key[0] & 8u));
            if (p.id) program = p.id;
        }
        if (program != bound) gl::pUseProgram(program);
        bound = program;
        if (!before || g_draws[c.x + i - 1].setups != d.setups) gl::pBindBufferRange(gl::kUniform, 3, g_params->id, static_cast<std::ptrdiff_t>(d.setups) * kParamStride, kUniformBytes);
        if (s.feedback) {
            if (!before || !before->feedback) {
                pActiveTexture(0x84C2);
                pBindTexture(0x0DE1, g_targets[c.variant].texture);
                pActiveTexture(0x84C0);
            }
            g_texture_barrier();
        } else {
            pUniform1i(0, d.fail);
        }
        if (!before || before->kind != s.kind) gl::pBindVertexArray(g_vaos[s.kind]);
        pBindVertexBuffer(0, g_data->id, static_cast<std::ptrdiff_t>(d.offset) * 4, static_cast<int>((s.kind ? kSpriteWords : kTriangleWords) * 4));
        if (!before || before->depth_func != s.depth_func) {
            if (s.depth_func) {
                pEnable(0x0B71);
                pDepthFunc(s.depth_func);
            } else {
                gl::pDisable(0x0B71);
            }
        }
        if (!before || before->depth_write != s.depth_write) pDepthMask(s.depth_write ? 1 : 0);
        if (!before || before->mask != s.mask) pColorMask(s.mask & 1u, (s.mask >> 1) & 1u, (s.mask >> 2) & 1u, (s.mask >> 3) & 1u);
        if (!before || before->blend != s.blend || before->equation != s.equation || before->factor != s.factor || before->twice != s.twice) {
            if (s.blend) {
                pEnable(0x0BE2);
                pBlendEquationSeparate(s.equation, 0x8006);
                pBlendFuncSeparate(s.twice ? 0x304u : 1u, s.factor, 1, 0);
            } else {
                gl::pDisable(0x0BE2);
            }
        }
        if (!before || before->scissor_x != s.scissor_x || before->scissor_y != s.scissor_y) {
            const int x0 = static_cast<int>(s.scissor_x & 0xFFFFu), x1 = static_cast<int>(s.scissor_x >> 16), y0 = static_cast<int>(s.scissor_y & 0xFFFFu), y1 = static_cast<int>(s.scissor_y >> 16);
            const int across = static_cast<int>(g_sx), down = static_cast<int>(g_sy);
            pScissor(x0 * across, y0 * down, std::max(x1 - x0 + 1, 0) * across, std::max(y1 - y0 + 1, 0) * down);
        }
        gl::pDrawArrays(4, 0, static_cast<int>(d.vertices));
        before = &s;
    }
}

std::string list_path() { return g_options.shader_list.empty() ? std::string() : g_options.shader_list + ".draws"; }

void build_known() {
    const auto start = std::chrono::steady_clock::now();
    const auto add = [](const std::uint32_t *key) {
        State s;
        s.flags = key[0], s.modes = key[1], s.tpsm = key[2], s.source = key[3], s.kind = key[4] & 1u, s.feedback = key[4] >> 1;
        if (g_list.size() < kMaxPrograms) g_list[static_cast<std::size_t>(program_index(s, 0))].listed = true;
    };
    for (const auto &key : kKnown) add(key);
    if (std::FILE *f = list_path().empty() ? nullptr : std::fopen(list_path().c_str(), "r")) {
        std::uint32_t key[5];
        while (std::fscanf(f, "%x %x %x %x %x", key, key + 1, key + 2, key + 3, key + 4) == 5)
            if (key[4] < 4) add(key);
        std::fclose(f);
    }
    std::size_t built = 0;
    for (Program &p : g_list) {
        p.failed = !(p.id = build(p.key, p.key[4], p.key[0] & 8u));
        show_progress(++built, g_list.size());
    }
    std::fprintf(stderr, "[hw] %zu draw shaders built in %.1f s\n", g_list.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

void note() {
    if (!g_on || list_path().empty()) return;
    std::size_t listed = 0;
    for (const Program &p : g_list) listed += p.listed ? 1u : 0u;
    std::FILE *f = nullptr;
    for (Program &p : g_list) {
        if (p.listed || p.used < 20000 || listed >= kMaxPrograms) continue;
        if (!f && !(f = std::fopen(list_path().c_str(), "a"))) return;
        std::fprintf(f, "%X %X %X %X %X\n", p.key[0], p.key[1], p.key[2], p.key[3], p.key[4]);
        p.listed = true;
        ++listed;
    }
    if (f) std::fclose(f);
}

void report() {
    if (!g_on) return;
    std::fprintf(stderr, "[hw-left] tiles left to compute:");
    for (int i = 0; i < 13; ++i)
        if (g_left[i]) std::fprintf(stderr, " %s %llu", i < 12 ? kReasons[i] : "none", static_cast<unsigned long long>(g_left[i]));
    std::fprintf(stderr, "\n");
    std::fill(std::begin(g_left), std::end(g_left), 0ull);
}

void stats() {
    if (!g_on) return;
    std::fprintf(stderr, "[hw] %llu batches drawn by the hardware, left to compute:", static_cast<unsigned long long>(g_batches));
    for (int i = 0; i < 12; ++i)
        if (g_refused[i]) std::fprintf(stderr, " %s %llu", kReasons[i], static_cast<unsigned long long>(g_refused[i]));
    std::fprintf(stderr, "\n");
    if (std::getenv("PS2_LIST_SHADERS"))
        for (const Program &p : g_list) std::fprintf(stderr, "[draw] %llu {0x%X, 0x%X, 0x%X, %u, %u},\n", static_cast<unsigned long long>(p.used), p.key[0], p.key[1], p.key[2], p.key[3], p.key[4]);
}

}
