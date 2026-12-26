#include "gpu.hpp"
#include "ps2/system.hpp"
#include "ps2/video.hpp"

#ifdef PS2_GL
#include "wgpu_gl.hpp"
#else
#include <webgpu/webgpu.h>
#endif
#if !defined(__EMSCRIPTEN__) && !defined(PS2_GL)
#include <webgpu/wgpu.h>
#endif

#include <algorithm>
#include <bit>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>

extern const char kGsShader[];
extern const char kBlitShader[];

namespace ps2::gs {
void swizzle_tables(std::vector<std::uint32_t> &out);
}

namespace ps2::gs::gpu {

namespace {

#ifdef PS2_GL
enum Pipeline { kUpload, kCopyRead, kCopyWrite, kLoadClut, kDisplay, kRaster, kResolve, kSnapshot, kDecode, kUploadPages, kShuffle, kHwStore, kHwLoad, kHwDraw, kPipelines };
const char *const kEntryPoints[kPipelines] = {"upload", "copy_read", "copy_write", "load_clut", "display", "raster", "resolve", "snapshot", "decode", "upload_pages", "shuffle", "hw_store", "hw_load", "hw_draw"};
#else
enum Pipeline { kUpload, kCopyRead, kCopyWrite, kLoadClut, kDisplay, kRaster, kResolve, kSnapshot, kDecode, kPipelines };
const char *const kEntryPoints[kPipelines] = {"upload", "copy_read", "copy_write", "load_clut", "display", "raster", "resolve", "snapshot", "decode"};
#endif

constexpr std::uint32_t kParamStride = 256;
constexpr std::uint32_t kClutSlots = 2048;
constexpr std::uint32_t kClutEntries = 512;
constexpr std::uint32_t kPrimWords = 28;
constexpr std::uint32_t kSetupWords = 25;
constexpr std::uint32_t kDecodedWords = 4u << 20;
constexpr std::uint32_t kDecodePrims = 64;

Mode g_mode = Mode::off;
std::uint64_t g_dispatches[kPipelines] = {}, g_submits = 0;

#ifndef PS2_GL
WGPUInstance g_instance = nullptr;
WGPUAdapter g_adapter = nullptr;
WGPUSurface g_surface = nullptr;
WGPUTextureFormat g_surface_format = WGPUTextureFormat_Undefined;
WGPUPresentMode g_present_mode = WGPUPresentMode_Fifo;
#else
bool g_surface = false;
gl::Id g_programs[kPipelines] = {}, g_blit = 0, g_vao = 0;
double g_kind_ms[kPipelines] = {};
#endif
// Chosen once for each frame, for the shader and the viewport alike.
bool g_view_wide = false;
std::uint32_t g_surface_width = 0, g_surface_height = 0;
#ifndef PS2_GL
WGPURenderPipeline g_blit = nullptr;
WGPUBindGroup g_blit_group = nullptr;
#endif
WGPUBuffer g_blit_params = nullptr;
std::uint32_t g_field = 0, g_last_width = 0, g_last_height = 0;
bool g_have_previous = false;
// Samples kept for each pixel: g_sx across by g_sy down.
std::uint32_t g_sx = 1, g_sy = 1, g_samples = 1, g_copy_words = 1u << 20, g_field_words = 1u << 19;

std::uint32_t field_base(std::uint32_t field) { return g_copy_words + (field & 1u) * g_field_words; }

#ifndef PS2_GL
bool g_timestamps = false;
WGPUQuerySet g_queries = nullptr;
WGPUBuffer g_query_resolve = nullptr, g_query_read = nullptr;
bool g_query_pending = false, g_query_ready = false;
#endif
std::uint64_t g_measured_ns = 0, g_measured = 0, g_total_passes = 0;
#ifndef PS2_GL
WGPUDevice g_device = nullptr;
WGPUQueue g_queue = nullptr;
#endif
WGPUBuffer g_vram = nullptr, g_tables = nullptr, g_params = nullptr, g_data = nullptr, g_clut = nullptr, g_scratch = nullptr, g_readback = nullptr, g_decoded = nullptr;
std::uint32_t g_decoded_used = 0;
bool g_rendered[512] = {};
// Changes with every write to an 8 KB page, so that what was derived from it can be reused until then.
std::uint64_t g_page_version[512] = {}, g_page_clock = 0;
bool g_decode = true;
std::uint64_t g_params_size = 0, g_data_size = 0;
#ifndef PS2_GL
WGPUBindGroupLayout g_layout = nullptr;
WGPUPipelineLayout g_pipeline_layout = nullptr;
WGPUBindGroup g_group = nullptr;
WGPUComputePipeline g_pipelines[kPipelines] = {};

#endif
struct Command {
    Pipeline pipeline;
    std::uint32_t x, y;
    std::uint32_t param;
    int variant = -1;
    std::uint32_t work = 0; // tiles and primitives in them
};

struct CommandInfo {
    std::size_t index;
    std::uint32_t values[8];
};
std::vector<CommandInfo> g_command_info;
std::FILE *g_profile_out = nullptr;
std::uint64_t g_profile_from = 0, g_profile_to = 0;
#ifndef PS2_GL
WGPUQuerySet g_profile_queries = nullptr;
WGPUBuffer g_profile_resolve = nullptr, g_profile_read = nullptr;

#endif
std::vector<Command> g_commands;
std::vector<std::array<std::uint32_t, kParamStride / 4>> g_param_records;
struct Arena {
    std::unique_ptr<std::uint32_t[]> words;
    std::size_t used = 0, capacity = 0;

    std::uint32_t *grow(std::size_t count) {
        if (used + count > capacity) {
            std::size_t next = std::max<std::size_t>(capacity * 2, 1u << 20);
            while (next < used + count) next *= 2;
            auto bigger = std::make_unique_for_overwrite<std::uint32_t[]>(next);
            if (used) std::memcpy(bigger.get(), words.get(), used * 4);
            words = std::move(bigger);
            capacity = next;
        }
        std::uint32_t *at = words.get() + used;
        used += count;
        return at;
    }
    std::size_t size() const { return used; }
    bool empty() const { return !used; }
    void clear() { used = 0; }
    std::uint32_t *data() { return words.get(); }
    std::uint32_t &operator[](std::size_t i) { return words[i]; }
} g_arena;
std::uint32_t g_clut_slot = 0, g_clut_loads = 0, g_texflushes = 0;

struct Image {
    bool active = false;
    std::uint32_t dbp = 0, dbw = 0, dpsm = 0, dsax = 0, dsay = 0, rrw = 0, total = 0, done = 0, bpp = 32, lead_bits = 0, id = 0;
    std::vector<std::uint8_t> pending;
} g_image;
std::uint32_t g_image_ids = 0;

struct Range {
    std::uint64_t lo = ~0ull, hi = 0;
    bool overlaps(std::uint64_t a, std::uint64_t b) const { return lo < b && a < hi; }
    void add(std::uint64_t a, std::uint64_t b) {
        lo = std::min(lo, a);
        hi = std::max(hi, b);
    }
};

struct Batch {
    std::vector<std::uint32_t> prims;
    std::vector<std::uint32_t> setups;
    std::vector<std::uint32_t> boxes;
    std::uint64_t key = ~0ull;
    int minx = 1 << 30, miny = 1 << 30, maxx = -1, maxy = -1;
    std::uint32_t fbp = 0, fbw = 0, fpsm = 0, zbp = 0, zpsm = 0;
    bool zte = false, zwrite = false;
    std::uint32_t texflushes = 0;
    int rx0 = 0, ry0 = 0, rx1 = -2, ry1 = -2;
    Range fb_range, z_range;
} g_batch;

struct SetupCache {
    std::uint32_t generation = ~0u, clut = ~0u;
    std::uint64_t attr = ~0ull;
    std::uint32_t setup[kSetupWords] = {};
    std::uint32_t flags = 0;
    std::uint64_t key = 0;
    Range tex;
    std::size_t pushed = 0; // the number of setups in the batch when this one went in last, 0: it is not there
} g_setup_cache;

struct PreOp {
    bool clut = false;
    std::uint32_t rec[12] = {};
    Range range;
    std::uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0, image = 0;
    std::uint32_t pages = 0; // across, if the data is in the layout of the memory
};

bool uploads_overlap(const PreOp &a, const PreOp &b) {
    if (a.image && a.image == b.image) return false;
    if (!a.range.overlaps(b.range.lo, b.range.hi)) return false;
    if (a.rec[0] != b.rec[0] || a.rec[1] != b.rec[1] || a.rec[2] != b.rec[2]) return true;
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

// Uploads and CLUT loads run before the pending primitive batch unless they touch memory it reads or writes.
std::vector<PreOp> g_pre;
std::vector<Range> g_batch_reads;

int g_tiles_per_row = 128;
std::vector<std::uint32_t> g_tile_count(128 * 128), g_tile_fill(128 * 128);
std::vector<std::uint32_t> g_touched;

#ifndef PS2_GL
WGPUStringView view(const char *s) { return WGPUStringView{s, WGPU_STRLEN}; }

#endif
std::uint32_t bits_per_pixel(std::uint32_t psm) {
    switch (psm) {
    case PSMCT24: case PSMZ24: return 24;
    case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: return 16;
    case PSMT8: case PSMT8H: return 8;
    case PSMT4: case PSMT4HL: case PSMT4HH: return 4;
    default: return 32;
    }
}

void page_size(std::uint32_t psm, std::uint32_t &pw, std::uint32_t &ph) {
    switch (psm) {
    case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: pw = 64; ph = 64; break;
    case PSMT8: pw = 128; ph = 64; break;
    case PSMT4: pw = 128; ph = 128; break;
    default: pw = 64; ph = 32; break;
    }
}

Range region(std::uint32_t bp, std::uint32_t bw, std::uint32_t psm, int x0, int y0, int x1, int y1) {
    std::uint32_t pw, ph;
    page_size(psm, pw, ph);
    // Pages measure powers of two, and this runs for most primitives.
    const int sw = std::countr_zero(pw), sh = std::countr_zero(ph);
    const std::uint64_t per_row = std::max<std::uint32_t>(1, (bw * 64) >> sw);
    const auto page = [&](int x, int y) {
        return static_cast<std::uint64_t>(bp) * 256 + ((static_cast<std::uint64_t>(std::max(x, 0)) >> sw) + (static_cast<std::uint64_t>(std::max(y, 0)) >> sh) * per_row) * 8192;
    };
    Range r;
    r.add(std::min(page(x0, y0), static_cast<std::uint64_t>(bp) * 256), page(x1, y1) + 8192);
    return r;
}

std::uint32_t z_max(std::uint32_t psm) {
    switch (psm) {
    case PSMZ24: return 0xFFFFFFu;
    case PSMZ16: case PSMZ16S: return 0xFFFFu;
    default: return 0xFFFFFFFFu;
    }
}

std::uint32_t f2u(float f) {
    std::uint32_t v;
    std::memcpy(&v, &f, 4);
    return v;
}

std::uint32_t push_params(const std::initializer_list<std::uint32_t> values) {
    std::array<std::uint32_t, kParamStride / 4> record{};
    std::size_t i = 0;
    for (std::uint32_t v : values) record[i++] = v;
    g_param_records.push_back(record);
    return static_cast<std::uint32_t>(g_param_records.size() - 1);
}

void dispatch_linear(Pipeline p, std::uint32_t items, std::uint32_t param) {
    const std::uint32_t groups = (items + 63) / 64;
    if (!groups) return;
    g_commands.push_back({p, std::min(groups, 1024u), (groups + 1023) / 1024, param});
}

// Has to hold what several frames of a street upload, or it empties itself all the time.
constexpr std::uint32_t kCacheWords = 16u << 20;
constexpr std::size_t kCacheMinBytes = 256;

struct CacheEntry {
    std::uint64_t key;
    std::uint32_t offset, words;
    std::size_t bytes;
    std::uint64_t used;
    std::uint32_t pages; // across, if the GPU has it in the layout of the memory
};

WGPUBuffer g_cache = nullptr;
std::vector<std::uint32_t> g_cache_copy;
std::deque<CacheEntry> g_cache_ring;
#ifdef PS2_GL
std::vector<std::uint32_t> g_swizzle;
#endif
std::unordered_multimap<std::uint64_t, CacheEntry *> g_cache_index;
std::unordered_map<std::uint64_t, std::uint32_t> g_cache_seen;
std::uint32_t g_cache_head = 0;
std::uint64_t g_serial = 1;

std::uint64_t content_key(const std::uint8_t *p, std::size_t n) {
    std::uint64_t h = static_cast<std::uint64_t>(n) * 0x9E3779B97F4A7C15ull;
    const auto mix = [&h](std::uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
    };
    const std::size_t step = std::max<std::size_t>(8, (n / 64) & ~static_cast<std::size_t>(7));
    std::uint64_t v;
    for (std::size_t i = 0; i + 8 <= n; i += step) {
        std::memcpy(&v, p + i, 8);
        mix(v);
    }
    v = 0;
    std::memcpy(&v, p + n - std::min<std::size_t>(n, 8), std::min<std::size_t>(n, 8));
    mix(v);
    return h;
}

bool cache_find(std::uint64_t key, const std::uint8_t *bytes, std::size_t n, std::uint32_t &offset, std::uint32_t pages = 0) {
    const auto [first, last] = g_cache_index.equal_range(key);
    for (auto it = first; it != last; ++it) {
        CacheEntry &e = *it->second;
        if (e.bytes != n || e.pages != pages || std::memcmp(g_cache_copy.data() + e.offset, bytes, n) != 0) continue;
        e.used = g_serial;
        offset = e.offset;
        return true;
    }
    return false;
}

bool cache_insert(std::uint64_t key, const std::uint8_t *bytes, std::size_t n, std::uint32_t &offset, std::uint32_t pages = 0) {
    auto words = static_cast<std::uint32_t>((n + 3) / 4 + 1);
    // Images whose last pages are not full take whole ones all the same.
    const std::uint32_t whole = pages ? (static_cast<std::uint32_t>(n / 4) + pages * 2048 - 1) / (pages * 2048) * pages * 2048 : 0;
    words = std::max(words, whole);
    if (words > kCacheWords / 4) return false;
    const auto evict_front = [] {
        CacheEntry &front = g_cache_ring.front();
        if (front.used == g_serial) return false;
        const auto [first, last] = g_cache_index.equal_range(front.key);
        for (auto it = first; it != last; ++it)
            if (it->second == &front) {
                g_cache_index.erase(it);
                break;
            }
        g_cache_ring.pop_front();
        return true;
    };
    if (g_cache_head + words > kCacheWords) {
        while (!g_cache_ring.empty() && g_cache_ring.front().offset >= g_cache_head)
            if (!evict_front()) return false;
        g_cache_head = 0;
    }
    while (!g_cache_ring.empty() && g_cache_ring.front().offset < g_cache_head + words && g_cache_ring.front().offset + g_cache_ring.front().words > g_cache_head)
        if (!evict_front()) return false;
    offset = g_cache_head;
    std::uint32_t *to = g_cache_copy.data() + offset;
    to[words - 1] = 0;
    to[words - 2] = 0;
    std::memcpy(to, bytes, n);
    const std::uint32_t *image = to;
#ifdef PS2_GL
    static std::vector<std::uint32_t> laid;
    if (pages) {
        laid.assign(words, 0);
        const std::uint32_t across = pages * 64, rows = static_cast<std::uint32_t>(n / 4) / across;
        for (std::uint32_t y = 0; y < rows; ++y)
            for (std::uint32_t p = 0; p < pages; ++p) {
                const std::uint32_t *from = to + y * across + p * 64, *place = g_swizzle.data() + (y & 31u) * 64;
                std::uint32_t *page = laid.data() + ((y / 32) * pages + p) * 2048;
                for (std::uint32_t x = 0; x < 64; ++x) page[place[x] >> 2] = from[x];
            }
        image = laid.data();
    }
#endif
    wgpuQueueWriteBuffer(g_queue, g_cache, static_cast<std::uint64_t>(offset) * 4, image, static_cast<std::uint64_t>(words) * 4);
    g_cache_ring.push_back({key, offset, words, n, g_serial, pages});
    g_cache_index.emplace(key, &g_cache_ring.back());
    g_cache_head += words;
    return true;
}

std::uint32_t arena_append(const void *bytes, std::size_t size) {
    const std::uint32_t offset = static_cast<std::uint32_t>(g_arena.size());
    const std::size_t words = (size + 3) / 4 + 1;
    std::uint32_t *to = g_arena.grow(words);
    to[words - 2] = 0;
    to[words - 1] = 0;
    std::memcpy(to, bytes, size);
    return offset;
}

float u2f(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Span {
    std::int16_t ty, tx0, tx1;
    std::int16_t px0, px1; // the pixels it can touch in this row of tiles
};
std::vector<Span> g_spans;
std::vector<std::uint32_t> g_span_start;

void add_spans(const std::uint32_t *rec, std::uint32_t lo, std::uint32_t hi) {
    const int sx = static_cast<int>(g_sx), sy = static_cast<int>(g_sy);
    const int tx0 = static_cast<int>(lo & 0xFFFFu) * sx / 16, ty0 = static_cast<int>(lo >> 16) * sy / 16;
    const int tx1 = (static_cast<int>(hi & 0xFFFFu) * sx + sx - 1) / 16, ty1 = (static_cast<int>(hi >> 16) * sy + sy - 1) / 16;
    const auto whole = [&] {
        for (int ty = ty0; ty <= ty1; ++ty) g_spans.push_back({static_cast<std::int16_t>(ty), static_cast<std::int16_t>(tx0), static_cast<std::int16_t>(tx1), static_cast<std::int16_t>(lo & 0xFFFFu), static_cast<std::int16_t>(hi & 0xFFFFu)});
    };
    if (rec[1] != 0 || tx1 - tx0 < 2) {
        whole();
        return;
    }
    const double x[3] = {u2f(rec[4]), u2f(rec[6]), u2f(rec[8])}, y[3] = {u2f(rec[5]), u2f(rec[7]), u2f(rec[9])};
    const double inv = u2f(rec[10]);
    static const int kEdges[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    double m[3], q[3];
    int kind[3];
    for (int e = 0; e < 3; ++e) {
        const int a = kEdges[e][0], b = kEdges[e][1];
        const double ca = (y[a] - y[b]) * inv, cb = (x[b] - x[a]) * inv, cc = (x[a] * y[b] - x[b] * y[a]) * inv;
        if (!std::isfinite(ca) || !std::isfinite(cb) || !std::isfinite(cc)) {
            whole();
            return;
        }
        kind[e] = ca > 0.0 ? 1 : ca < 0.0 ? -1 : 0;
        m[e] = kind[e] ? -cb / ca : cb;
        q[e] = kind[e] ? -cc / ca : cc;
    }
    const double span = 16.0 / static_cast<double>(sy), across = 16.0 / static_cast<double>(sx);
    for (int ty = ty0; ty <= ty1; ++ty) {
        const double y0 = ty * span - 1.0, y1 = (ty + 1) * span + 1.0;
        double left = -1e30, right = 1e30;
        bool empty = false;
        for (int e = 0; e < 3; ++e) {
            const double a0 = m[e] * y0, a1 = m[e] * y1;
            if (kind[e] == 0) empty = empty || std::max(a0, a1) + q[e] < 0.0;
            else if (kind[e] > 0) left = std::max(left, std::min(a0, a1) + q[e]);
            else right = std::min(right, std::max(a0, a1) + q[e]);
        }
        left -= 1.0;
        right += 1.0;
        if (empty || left > right) continue;
        const int rx0 = std::max(tx0, static_cast<int>(std::floor(std::max(left, -1.0) / across)));
        const int rx1 = std::min(tx1, static_cast<int>(std::floor(std::min(right, 4096.0) / across)));
        const int px0 = std::max(static_cast<int>(lo & 0xFFFFu), static_cast<int>(std::floor(std::max(left, -1.0)))), px1 = std::min(static_cast<int>(hi & 0xFFFFu), static_cast<int>(std::floor(std::min(right, 4096.0))));
        if (rx0 <= rx1) g_spans.push_back({static_cast<std::int16_t>(ty), static_cast<std::int16_t>(rx0), static_cast<std::int16_t>(rx1), static_cast<std::int16_t>(px0), static_cast<std::int16_t>(px1)});
    }
}

bool reads_own_word(const std::uint32_t *rec, const std::uint32_t *setup) {
    const std::uint32_t fpsm = setup[3], tpsm = setup[14];
    if (rec[1] != 1 || (setup[0] & (16u | 16384u)) != 16u || setup[12] != setup[1] || setup[13] != setup[2]) return false;
    float f[6], uv[6];
    std::memcpy(f, rec + 4, sizeof f);
    std::memcpy(uv, rec + 15, sizeof uv);
    const float du = (uv[3] - uv[0]) / 16.0f, dv = (uv[4] - uv[1]) / 16.0f;
    if (f[2] == 0.0f || f[3] == 0.0f || std::fabs(du - f[2]) > 0.0005f * std::fabs(f[2]) || std::fabs(dv - f[3]) > 0.0005f * std::fabs(f[3])) return false;
    const int x0 = static_cast<int>(rec[2] & 0xFFFFu), y0 = static_cast<int>(rec[2] >> 16), x1 = static_cast<int>(rec[3] & 0xFFFFu), y1 = static_cast<int>(rec[3] >> 16);
    const auto texel = [](float a, float b, float origin, float span, int p) {
        return static_cast<int>(std::floor((a + (b - a) * ((static_cast<float>(p) - origin) / span)) / 16.0f));
    };
    for (const int y : {y0, y1})
        if (texel(uv[1], uv[4], f[1], f[3], y) != y) return false;
    const int ox = texel(uv[0], uv[3], f[0], f[2], x0) - x0;
    if (texel(uv[0], uv[3], f[0], f[2], x1) - x1 != ox) return false;
    const auto wide = [](std::uint32_t psm) { return psm == PSMCT32 || psm == PSMCT24 || psm == PSMT8H || psm == PSMT4HL || psm == PSMT4HH; };
    // A 16-bit sprite reading the other half of its word (x ^ 8, a channel shuffle) reads the copy like any other: nothing
    // makes the pixel holding that half read before this one writes, and PCSX2 too reads a draw's texture as it was before it.
    return ox == 0 && (tpsm == fpsm || (wide(fpsm) && wide(tpsm)));
}

bool read_rect(const std::uint32_t *rec, const std::uint32_t *setup, int &u0, int &v0, int &u1, int &v1) {
    const int tw = std::max(1 << (setup[15] & 0xFFu), static_cast<int>(setup[18] >> 16) + 1), th = std::max(1 << (setup[15] >> 8), static_cast<int>(setup[19] >> 16) + 1);
    u0 = v0 = 0;
    u1 = tw - 1;
    v1 = th - 1;
    if (rec[1] != 1 || !(setup[0] & 16u)) return false;
    float uv[6];
    std::memcpy(uv, rec + 15, sizeof uv);
    int a0 = static_cast<int>(std::floor(std::min(uv[0], uv[3]) / 16.0f)) - 1, a1 = static_cast<int>(std::ceil(std::max(uv[0], uv[3]) / 16.0f)) + 1;
    int b0 = static_cast<int>(std::floor(std::min(uv[1], uv[4]) / 16.0f)) - 1, b1 = static_cast<int>(std::ceil(std::max(uv[1], uv[4]) / 16.0f)) + 1;
    const auto clamped = [](std::uint32_t mode, int &lo, int &hi, int size) {
        if (lo >= 0 && hi < size) return true;
        if (mode != 1 || lo + 1 < 0 || hi - 1 >= size) return false;
        lo = std::max(lo, 0);
        hi = std::min(hi, size - 1);
        return true;
    };
    if (!clamped((setup[7] >> 24) & 3u, a0, a1, tw) || !clamped((setup[7] >> 26) & 3u, b0, b1, th)) return false;
    u0 = a0;
    v0 = b0;
    u1 = a1;
    v1 = b1;
    return true;
}

Range pages(std::uint32_t bp, std::uint32_t bw, std::uint32_t psm, int x0, int y0, int x1, int y1) {
    std::uint32_t pw, ph;
    page_size(psm, pw, ph);
    // Pages measure powers of two, and this runs for most primitives.
    const int sw = std::countr_zero(pw), sh = std::countr_zero(ph);
    const std::uint64_t per_row = std::max<std::uint32_t>(1, (bw * 64) >> sw);
    const auto page = [&](int x, int y) {
        return static_cast<std::uint64_t>(bp) * 256 + ((static_cast<std::uint64_t>(std::max(x, 0)) >> sw) + (static_cast<std::uint64_t>(std::max(y, 0)) >> sh) * per_row) * 8192;
    };
    Range r;
    r.add(page(x0, y0), page(x1, y1) + 8192);
    return r;
}

#ifdef PS2_GL
void touch(const Range &r) {
    const std::uint64_t version = ++g_page_clock;
    for (std::uint64_t at = r.lo & ~8191ull; at < r.hi; at += 8192) g_page_version[(at >> 13) & 511u] = version;
}

std::uint64_t version_of(const Range &r) {
    std::uint64_t version = 0;
    for (std::uint64_t at = r.lo & ~8191ull; at < r.hi; at += 8192) version = std::max(version, g_page_version[(at >> 13) & 511u]);
    return version;
}

// The palette buffer as it is after each load is kept in a slot. A load writes some 16-entry chunks
// and keeps the others, so for each chunk we remember the slot that first held it.
constexpr std::uint32_t kChunks = 32, kClutRecord = 12 + kChunks;
struct ClutState {
    std::uint64_t chunk[kChunks] = {}; // what each chunk holds: a content number
    std::uint32_t home[kChunks] = {};
} g_clut_state;
struct ClutOrigin {
    std::uint64_t params[2], version;
    std::uint64_t content;
};
std::uint64_t g_clut_content = 0, g_clut_group = 1, g_batch_serial = 1;
std::uint32_t g_clut_group_size = 0, g_clut_next = 1;
struct ClutSlot {
    ClutState state;
    std::uint64_t group = 0, serial = 0, batch = 0;
    std::uint32_t record = 0;
};
std::vector<ClutSlot> g_clut_slots(kClutSlots);
std::uint64_t g_clut_serial = 0;
std::unordered_multimap<std::uint64_t, std::uint32_t> g_clut_index;
std::vector<std::uint32_t> g_clut_records;

std::uint64_t clut_hash(const ClutState &s) {
    std::uint64_t h = 1469598103934665603ull;
    for (const std::uint64_t v : s.chunk) h = (h ^ v) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
    return h;
}

// Decoded textures stay valid until their memory or palette changes.
struct DecodeKey {
    std::uint32_t words[8];
    std::uint64_t version, clut;
    bool operator==(const DecodeKey &o) const { return std::memcmp(words, o.words, sizeof words) == 0 && version == o.version && clut == o.clut; }
};
struct DecodeHash {
    std::size_t operator()(const DecodeKey &k) const {
        std::uint64_t h = k.version * 0x9E3779B97F4A7C15ull ^ k.clut;
        for (const std::uint32_t w : k.words) h = (h ^ w) * 0xBF58476D1CE4E5B9ull, h ^= h >> 31;
        return static_cast<std::size_t>(h);
    }
};
std::unordered_map<DecodeKey, std::uint32_t, DecodeHash> g_decoded_index;
#else
void touch(const Range &) {}
#endif

void mark_rendered(const Range &r) {
    touch(r);
    for (std::uint64_t at = r.lo; at < r.hi; at += 8192) g_rendered[(at >> 13) & 511u] = true;
}

bool rendered(const Range &r) {
    for (std::uint64_t at = r.lo; at < r.hi; at += 8192)
        if (g_rendered[(at >> 13) & 511u]) return true;
    return false;
}

struct Decode {
    std::uint32_t setup, offset, words;
};
std::vector<Decode> g_decodes;

void plan_decodes(std::uint32_t prims) {
    Batch &b = g_batch;
    g_decodes.clear();
    if (!g_decode || prims <= kDecodePrims) return;
    const std::uint32_t setups = static_cast<std::uint32_t>(b.setups.size() / kSetupWords);
    static const int kKey[] = {12, 13, 14, 15, 16, 17, 20, 22};
#ifdef PS2_GL
    // Commands run in order, so starting over only replaces textures no later command reads.
    if (g_decoded_used > kDecodedWords / 4 * 3) {
        g_decoded_used = 0;
        g_decoded_index.clear();
    }
#endif
    for (std::uint32_t i = 0; i < setups; ++i) {
        std::uint32_t *w = b.setups.data() + i * kSetupWords;
        if (!(w[0] & 2u) || w[24] != 0xFFFFFFFFu) continue;
        bool shared = false;
        for (const Decode &d : g_decodes) {
            const std::uint32_t *o = b.setups.data() + d.setup * kSetupWords;
            bool same = (o[0] & 32768u) == (w[0] & 32768u);
            for (int k : kKey) same = same && o[k] == w[k];
            if (same) {
                w[24] = d.offset;
                shared = true;
                break;
            }
        }
        if (shared) continue;
        const std::uint32_t tw = w[15] & 0xFFu, th = w[15] >> 8;
        const std::uint32_t mu = (w[7] >> 24) & 3u, mv = (w[7] >> 26) & 3u;
        const auto inside = [](std::uint32_t mode, std::uint32_t region, std::uint32_t size) { return mode < 2 || ((region & 0x3FFu) < (1u << size) && (region >> 16) < (1u << size)); };
        if (!inside(mu, w[18], tw) || !inside(mv, w[19], th)) continue;
        const std::uint32_t words = 1u << (tw + th);
#ifdef PS2_GL
        const bool palette = w[14] == PSMT8 || w[14] == PSMT4 || w[14] == PSMT8H || w[14] == PSMT4HL || w[14] == PSMT4HH;
        const Range memory = pages(w[12], w[13], w[14], 0, 0, (1 << tw) - 1, (1 << th) - 1);
        const DecodeKey key{{w[12], w[13], w[14], w[15], palette ? w[16] : 0u, palette ? w[17] : 0u, w[20], w[0] & 32768u}, version_of(memory), palette ? g_clut_slots[w[22]].serial : 0u};
        if (const auto it = g_decoded_index.find(key); it != g_decoded_index.end()) {
            w[24] = it->second;
            continue;
        }
#endif
        if (g_decoded_used + words > kDecodedWords) continue;
        if (g_samples > 1 && rendered(pages(w[12], w[13], w[14], 0, 0, (1 << tw) - 1, (1 << th) - 1))) continue;
        w[24] = g_decoded_used;
        g_decodes.push_back({i, g_decoded_used, words});
#ifdef PS2_GL
        g_decoded_index.emplace(key, g_decoded_used);
#endif
        g_decoded_used += words;
    }
}

std::uint32_t snapshot_batch(std::uint32_t prims, std::uint32_t &lo, std::uint32_t &hi, std::uint32_t &stride, std::uint32_t &run) {
    Batch &b = g_batch;
    lo = hi = stride = run = 0;
    if (g_batch_reads.empty()) return 0;
    const Range fb = pages(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy);
    const Range z = pages(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy);
    const auto written = [&](const Range &t) { return t.overlaps(fb.lo, fb.hi) || (b.zwrite && t.overlaps(z.lo, z.hi)); };
    bool any = false;
    for (const Range &t : g_batch_reads) any = any || written(t);
    if (!any) return 0;
    std::uint32_t pw, ph;
    page_size(b.fpsm, pw, ph);
    const int per_row = static_cast<int>(std::max<std::uint32_t>(1, b.fbw * 64 / pw));
    const int fx0 = std::max(b.minx, 0) / static_cast<int>(pw), fy0 = std::max(b.miny, 0) / static_cast<int>(ph);
    const int fx1 = b.maxx / static_cast<int>(pw), fy1 = b.maxy / static_cast<int>(ph);
    int px0 = 1 << 30, py0 = 1 << 30, px1 = -1, py1 = -1;
    bool rect = fx1 < per_row;
    Range shared;
    for (std::uint32_t i = 0; i < prims; ++i) {
        const std::uint32_t *rec = b.prims.data() + i * kPrimWords;
        const std::uint32_t *setup = b.setups.data() + rec[0] * kSetupWords;
        if (!(setup[0] & 2u) || reads_own_word(rec, setup)) continue;
        int u0, v0, u1, v1;
        read_rect(rec, setup, u0, v0, u1, v1);
        const Range t = region(setup[12], setup[13], setup[14], u0, v0, u1, v1);
        if (b.zwrite && t.overlaps(z.lo, z.hi)) {
            shared.add(std::max(t.lo, z.lo), std::min(t.hi, z.hi));
            rect = false;
        }
        if (!t.overlaps(fb.lo, fb.hi)) continue;
        shared.add(std::max(t.lo, fb.lo), std::min(t.hi, fb.hi));
        std::uint32_t tpw, tph;
        page_size(setup[14], tpw, tph);
        if (setup[12] != b.fbp || setup[13] != b.fbw || tpw != pw || tph != ph || u1 / static_cast<int>(pw) >= per_row) {
            rect = false;
            continue;
        }
        const int x0 = std::max(u0 / static_cast<int>(pw), fx0), y0 = std::max(v0 / static_cast<int>(ph), fy0);
        const int x1 = std::min(u1 / static_cast<int>(pw), fx1), y1 = std::min(v1 / static_cast<int>(ph), fy1);
        if (x0 > x1 || y0 > y1) continue;
        px0 = std::min(px0, x0);
        py0 = std::min(py0, y0);
        px1 = std::max(px1, x1);
        py1 = std::max(py1, y1);
    }
    if (shared.lo >= shared.hi) return 0;
    if (rect && px1 >= 0) {
        const std::uint64_t base = static_cast<std::uint64_t>(b.fbp) * 256 + (static_cast<std::uint64_t>(px0) + static_cast<std::uint64_t>(py0) * per_row) * 8192;
        if (base + static_cast<std::uint64_t>(py1 - py0 + 1) * per_row * 8192 <= kMemorySize) {
            lo = static_cast<std::uint32_t>(base / 4);
            run = static_cast<std::uint32_t>(px1 - px0 + 1) * 2048u;
            stride = static_cast<std::uint32_t>(per_row) * 2048u;
            const std::uint32_t rows = static_cast<std::uint32_t>(py1 - py0 + 1);
            hi = lo + (rows - 1) * stride + run;
            const std::uint32_t words = rows * run * g_samples;
            dispatch_linear(kSnapshot, words, push_params({lo, words, stride, run}));
            return words;
        }
    }
    lo = static_cast<std::uint32_t>(std::min<std::uint64_t>(shared.lo, kMemorySize) / 4);
    hi = static_cast<std::uint32_t>(std::min<std::uint64_t>(shared.hi, kMemorySize) / 4);
    if (hi <= lo) return 0;
    stride = run = hi - lo;
    const std::uint32_t words = (hi - lo) * g_samples;
    dispatch_linear(kSnapshot, words, push_params({lo, words, stride, run}));
    return words;
}

void note_raster(std::uint32_t prims, std::uint32_t tiles, std::uint32_t entries, std::uint32_t snapshot) {
    if (!g_profile_out) return;
    const Batch &b = g_batch;
    const std::uint32_t *first = b.setups.data();
    std::uint32_t textured = 0;
    for (std::uint32_t i = 0; i < prims; ++i) textured += (b.setups[b.prims[i * kPrimWords] * kSetupWords] & 2u) ? 1u : 0u;
    g_command_info.push_back({g_commands.size(), {prims, tiles, entries, snapshot, b.prims[1], first[3] | (first[14] << 8) | (first[6] << 16), first[0], textured}});
}

#ifdef PS2_GL
// What all setups of a batch have in common. A raster program built for it leaves out the rest.
// Building one takes the console most of a second, so it happens before the game starts, for the
// known ones and for those that earlier runs wrote down as worth it.
struct Variant {
    std::uint32_t flags_mask = 0, flags = 0, modes_mask = 0, modes = 0, fpsm = 0, zpsm = 0, tpsm = 0xFF, source = 2, kind = 4;
    bool operator==(const Variant &o) const { return std::memcmp(this, &o, sizeof o) == 0; }
};
static_assert(sizeof(Variant) == 36);
struct VariantProgram {
    Variant key;
    gl::Id program = 0;
    std::uint64_t used = 0;
    bool listed = false, failed = false;
    // The same draw with the invocations in blocks (BLOCKS in gs.glsl). Which is faster depends on the GPU, so the most
    // used ones are built both ways and timed in turns while the game runs.
    gl::Id blocks = 0;
    double spent_ms[2] = {};
    std::uint64_t work[2] = {};
    std::uint32_t runs[2] = {};
    bool use_blocks = false;
};
constexpr std::size_t kTwoWays = 4;
std::vector<VariantProgram> g_variants;
constexpr std::size_t kMaxVariantPrograms = 40;
const std::uint32_t kKnownVariants[][9] = {
#include "known_shaders.inc"
};
const std::uint32_t kKnownLeft[][9] = {
#include "known_shaders_hardware.inc"
};

int variant_index(const Variant &key, std::uint32_t cost) {
    std::size_t i = 0;
    while (i < g_variants.size() && !(g_variants[i].key == key)) ++i;
    if (i == g_variants.size()) {
        if (i >= 1024) return -1;
        g_variants.push_back({key});
    }
    g_variants[i].used += cost;
    return static_cast<int>(i);
}

Variant variant_of(const Batch &b, std::uint32_t prims) {
    Variant v;
    const std::uint32_t *first = b.setups.data();
    std::uint32_t flags = 0, modes = 0;
    bool textured = false, one_format = true;
    for (std::size_t i = 0; i < b.setups.size(); i += kSetupWords) {
        const std::uint32_t *w = first + i;
        flags |= w[0] ^ first[0];
        modes |= w[7] ^ first[7];
        if (!(w[0] & 2u)) continue;
        const std::uint32_t source = w[24] == 0xFFFFFFFFu ? 0u : w[24] >= 0x80000000u ? 3u : 1u;
        if (!textured) v.tpsm = w[14], v.source = source;
        one_format = one_format && v.tpsm == w[14];
        if (v.source != source) v.source = 2;
        textured = true;
    }
    v.flags_mask = 0xFFFEu & ~flags;
    v.flags = first[0] & v.flags_mask;
    // Fields that no setup here uses would only split the variants.
    const auto off = [&](std::uint32_t flag) { return (v.flags_mask & flag) && !(v.flags & flag); };
    std::uint32_t unused = 0, idle = 0;
    if (off(64u)) unused |= 0x37u;
    if (off(512u)) unused |= 0x300u, idle |= 32u;
    if (off(8u)) unused |= 0xFF000u, idle |= 1024u;
    if (off(128u)) idle |= 256u;
    if (off(2u)) unused |= 0xF300000u, idle |= 16u | 8192u | 16384u | 32768u;
    for (const std::uint32_t field : {0x7u, 0x30u, 0x300u, 0x3000u, 0xC000u, 0x30000u, 0xC0000u, 0x300000u, 0x3000000u, 0xC000000u, 0x30000000u})
        if ((unused & field) || !(modes & field)) v.modes_mask |= field;
    v.modes = first[7] & v.modes_mask & ~unused;
    v.flags_mask |= idle;
    v.flags &= ~idle;
    v.fpsm = b.fpsm;
    v.zpsm = off(512u) ? 0x30u : b.zpsm;
    if (!textured) v.tpsm = 0, v.source = 0;
    else if (!one_format) v.tpsm = 0xFF;
    v.kind = b.prims[1];
    for (std::uint32_t i = 1; i < prims && v.kind < 4; ++i)
        if (b.prims[i * kPrimWords + 1] != v.kind) v.kind = 4;
    return v;
}

std::string raster_grid() { return "#define SX " + std::to_string(g_sx) + "\n#define SY " + std::to_string(g_sy) + "\n"; }

void build_variant(VariantProgram &v, bool direct = false) {
    const Variant &k = v.key;
    char text[600];
    std::snprintf(text, sizeof text,
                  "#define ENTRY_raster\n#define K_FLAGS_MASK %uu\n#define K_FLAGS %uu\n#define K_MODES_MASK %uu\n#define K_MODES %uu\n#define K_FPSM %uu\n#define K_ZPSM %uu\n#define K_SOURCE %u\n",
                  k.flags_mask, k.flags, k.modes_mask, k.modes, k.fpsm, k.zpsm, k.source);
    std::string head = text;
    if (k.tpsm != 0xFF) head += "#define K_TPSM " + std::to_string(k.tpsm) + "u\n";
    if (k.kind < 4) head += "#define K_KIND " + std::to_string(k.kind) + "u\n";
    if (direct) {
        v.blocks = gl::build({{gl::kCompute, "#define BLOCKS\n" + head + raster_grid() + kGsShader}}, "raster variant");
        return;
    }
    v.program = gl::build({{gl::kCompute, head + raster_grid() + kGsShader}}, "raster variant");
    v.failed = !v.program;
}

// Building shaders takes the console many seconds: a bar shows that it is alive.
void show_progress(std::size_t built, std::size_t total) {
    static const auto scissor = reinterpret_cast<void (*)(int, int, int, int)>(g_options.gl_proc("glScissor"));
    static const auto enable = reinterpret_cast<void (*)(gl::Enum)>(g_options.gl_proc("glEnable"));
    int view[4] = {};
    gl::pGetIntegerv(0x0BA2, view);
    if (!g_options.gl_swap || !scissor || !enable || view[2] <= 0) return;
    const int w = view[2], h = view[3], full = w / 2;
    const auto fill = [&](int x, int y, int cx, int cy, float grey) {
        scissor(x, y, cx, cy);
        gl::pClearColor(grey, grey, grey, 1.0f);
        gl::pClear(0x4000);
    };
    enable(0x0C11);
    fill(0, 0, w, h, 0.0f);
    fill(w / 4, h / 8, full, std::max(2, h / 120), 0.2f);
    fill(w / 4, h / 8, static_cast<int>(static_cast<std::size_t>(full) * built / total), std::max(2, h / 120), 0.8f);
    gl::pDisable(0x0C11);
    scissor(0, 0, w, h);
    g_options.gl_swap();
}

bool hardware_on();
// With the hardware rasterizer other draws are left to the compute shaders, so they have a list of their own.
std::string variants_path() { return g_options.shader_list.empty() || !hardware_on() ? g_options.shader_list : g_options.shader_list + ".left"; }

void build_known_variants() {
    if (const char *on = std::getenv("PS2_FAST_SHADERS")) g_options.fast_shaders = std::atoi(on) != 0;
    if (!g_options.fast_shaders) return;
    const auto start = std::chrono::steady_clock::now();
    const auto add = [](const Variant &k) {
        const int i = g_variants.size() < kMaxVariantPrograms ? variant_index(k, 0) : -1;
        if (i >= 0) g_variants[static_cast<std::size_t>(i)].listed = true;
    };
    Variant k;
    const auto add_all = [&](const auto &list) {
        for (const auto &known : list) {
            std::memcpy(&k, known, sizeof k);
            add(k);
        }
    };
    if (hardware_on()) add_all(kKnownLeft);
    else add_all(kKnownVariants);
    if (std::FILE *f = variants_path().empty() ? nullptr : std::fopen(variants_path().c_str(), "r")) {
        while (std::fscanf(f, "%x %x %x %x %x %x %x %x %x", &k.flags_mask, &k.flags, &k.modes_mask, &k.modes, &k.fpsm, &k.zpsm, &k.tpsm, &k.source, &k.kind) == 9) add(k);
        std::fclose(f);
    }
    std::size_t built = 0;
    for (VariantProgram &v : g_variants) {
        build_variant(v);
        if (built < kTwoWays && !hardware_on()) build_variant(v, true);
        show_progress(++built, g_variants.size());
    }
    std::fprintf(stderr, "[gpu] %zu raster shaders built in %.1f s\n", g_variants.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

// Now and then the draws that cost the most without a program of their own go to the list for the next start.
void note_variants() {
    if (!g_options.fast_shaders || g_options.shader_list.empty()) return;
    std::size_t listed = 0;
    for (const VariantProgram &v : g_variants) listed += v.listed ? 1u : 0u;
    std::FILE *f = nullptr;
    for (VariantProgram &v : g_variants) {
        if (v.listed || v.used < 60000 || listed >= kMaxVariantPrograms) continue;
        if (!f && !(f = std::fopen(variants_path().c_str(), "a"))) return;
        const Variant &k = v.key;
        std::fprintf(f, "%X %X %X %X %X %X %X %X %X\n", k.flags_mask, k.flags, k.modes_mask, k.modes, k.fpsm, k.zpsm, k.tpsm, k.source, k.kind);
        v.listed = true;
        ++listed;
    }
    if (f) std::fclose(f);
}

// Mesa takes the ticks of the GPU's timer for nanoseconds. On the console there are 384 of them in 625 ns.
#ifdef __SWITCH__
constexpr double kTick = 625.0 / 384.0;
#else
constexpr double kTick = 1.0;
#endif

// Times four screens out of every five seconds for the log.
struct GpuTimes {
    void (*gen)(int, gl::Id *) = nullptr;
    void (*begin)(gl::Enum, gl::Id) = nullptr;
    void (*end)(gl::Enum) = nullptr;
    void (*result)(gl::Id, gl::Enum, std::uint32_t *) = nullptr;
    std::vector<gl::Id> queries;
    std::vector<int> kinds;
    // Per query: the variant it times, how it was drawn and how much work it was; -1: several commands together.
    struct Trial {
        int variant;
        bool direct;
        std::uint32_t work;
    };
    std::vector<Trial> trials;
    void (*stamp)(gl::Id, gl::Enum) = nullptr;
    void (*result64)(gl::Id, gl::Enum, std::uint64_t *) = nullptr;
    std::vector<gl::Id> stamps;
    std::size_t stamped = 0;
    std::uint32_t commands[kPipelines] = {}, special = 0;
    std::uint64_t groups[kPipelines] = {};
    int screens = 0;
    std::uint32_t shown = 0, skipped = 0;
    double span_ms = 0;
    double submit_ms = 0, wait_ms = 0, data_ms = 0, commands_ms = 0, flush_ms = 0, swap_ms = 0, read_ms = 0;
    // Where the driver makes the CPU wait while commands are sent, and the longest single wait.
    double midway_ms = 0, blit_ms = 0, longest_ms = 0;
    std::uint32_t submits = 0;
    std::chrono::steady_clock::time_point first{};
    std::chrono::steady_clock::time_point next{};
} g_times;

void load_times() {
    g_times.gen = reinterpret_cast<decltype(g_times.gen)>(g_options.gl_proc("glGenQueries"));
    g_times.begin = reinterpret_cast<decltype(g_times.begin)>(g_options.gl_proc("glBeginQuery"));
    g_times.end = reinterpret_cast<decltype(g_times.end)>(g_options.gl_proc("glEndQuery"));
    g_times.result = reinterpret_cast<decltype(g_times.result)>(g_options.gl_proc("glGetQueryObjectuiv"));
    g_times.stamp = reinterpret_cast<decltype(g_times.stamp)>(g_options.gl_proc("glQueryCounter"));
    g_times.result64 = reinterpret_cast<decltype(g_times.result64)>(g_options.gl_proc("glGetQueryObjectui64v"));
    if (gl::g_es || !g_times.gen || !g_times.begin || !g_times.end || !g_times.result) g_times.gen = nullptr;
}

// When the GPU itself reaches this place: shows time the queries around the commands miss.
void stamp_gpu() {
    GpuTimes &t = g_times;
    if (!t.stamp || !t.result64) return;
    if (t.stamped == t.stamps.size()) {
        t.stamps.push_back(0);
        t.gen(1, &t.stamps.back());
    }
    t.stamp(t.stamps[t.stamped++], 0x8E28);
}

namespace hw {
void note();
}

void judge(VariantProgram &v, std::size_t index) {
    if (v.runs[0] < 24 || v.runs[1] < 24) return;
    const double held = v.spent_ms[0] / static_cast<double>(v.work[0]), direct = v.spent_ms[1] / static_cast<double>(v.work[1]);
    v.use_blocks = direct < held;
    std::fprintf(stderr, "[gpu-choice] shader %zu: %.1f ns a unit in rows, %.1f in blocks\n", index, held * 1e6, direct * 1e6);
    for (int i = 0; i < 2; ++i) v.spent_ms[i] = 0, v.work[i] = 0, v.runs[i] = 0;
}

void time_kind(int kind, GpuTimes::Trial trial = {-1, false, 0}) {
    GpuTimes &t = g_times;
    t.trials.push_back(trial);
    if (t.kinds.size() == t.queries.size()) {
        t.queries.push_back(0);
        t.gen(1, &t.queries.back());
    }
    t.begin(0x88BF, t.queries[t.kinds.size()]);
    t.kinds.push_back(kind);
}

namespace hw { void report(); }
void after_screen() {
    GpuTimes &t = g_times;
    if (!t.gen) return;
    if (t.screens && --t.screens == 0) {
        t.next = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        t.span_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t.first).count();
    }
    if (t.screens || std::chrono::steady_clock::now() < t.next) return;
    if (!t.kinds.empty()) {
        double ms[kPipelines] = {}, all = 0;
        for (std::size_t i = 0; i < t.kinds.size(); ++i) {
            std::uint32_t ns = 0;
            t.result(t.queries[i], 0x8866, &ns);
            ms[t.kinds[i]] += ns * kTick / 1e6;
            all += ns * kTick / 1e6;
            const GpuTimes::Trial &trial = t.trials[i];
            if (trial.variant < 0) continue;
            VariantProgram &v = g_variants[static_cast<std::size_t>(trial.variant)];
            v.spent_ms[trial.direct] += ns * kTick / 1e6;
            v.work[trial.direct] += trial.work;
            ++v.runs[trial.direct];
        }
        for (std::size_t i = 0; i < g_variants.size() && i < kTwoWays; ++i) judge(g_variants[i], i);
        double inside = 0, across = 0;
        std::uint64_t opened = 0, begin = 0, end = 0;
        for (std::size_t i = 0; i + 1 < t.stamped; i += 2) {
            t.result64(t.stamps[i], 0x8866, &begin);
            t.result64(t.stamps[i + 1], 0x8866, &end);
            if (!i) opened = begin;
            inside += static_cast<double>(end - begin) * kTick / 1e6;
            across = static_cast<double>(end - opened) * kTick / 1e6;
        }
        std::fprintf(stderr, "[gpu-span] %zu submits: the GPU spent %.1f ms inside them, %.1f ms from first to last\n", t.stamped / 2, inside, across);
        std::fprintf(stderr, "[gpu-time] 4 pictures in %.1f ms: %.1f ms on the GPU, %.1f ms sending (wait %.1f data %.1f commands %.1f flush %.1f), swap %.1f, reading back %.1f;",
                     t.span_ms, all, t.submit_ms, t.wait_ms, t.data_ms, t.commands_ms, t.flush_ms, t.swap_ms, t.read_ms);
        for (int i = 0; i < kPipelines; ++i)
            if (t.commands[i]) std::fprintf(stderr, " %s %.1f ms/%u/%llu", kEntryPoints[i], ms[i], t.commands[i], static_cast<unsigned long long>(t.groups[i]));
        std::fprintf(stderr, "; %u submits, flushes midway %.1f ms, blit %.1f ms, longest dispatch %.1f ms", t.submits, t.midway_ms, t.blit_ms, t.longest_ms);
        std::fprintf(stderr, "; %u special; since the last line %u pictures shown, %u repeats left out\n", t.special, t.shown, t.skipped);
        t.shown = t.skipped = 0;
        note_variants();
        hw::note();
    }
    t.kinds.clear();
    t.trials.clear();
    t.stamped = 0;
    std::fill(std::begin(t.commands), std::end(t.commands), 0u);
    hw::report();
    std::fill(std::begin(t.groups), std::end(t.groups), 0u);
    t.special = 0;
    t.submit_ms = t.wait_ms = t.data_ms = t.commands_ms = t.flush_ms = t.swap_ms = t.read_ms = t.midway_ms = t.blit_ms = t.longest_ms = 0;
    t.submits = 0;
    t.first = std::chrono::steady_clock::now();
    t.screens = 4;
}

// Some effects copy a channel in narrow strips: each sprite reads one half of the words of a
// column and writes the other half. Such sprites share a batch, without a copy of the memory
// they read, as long as none reads what another writes. That is checked pixel by pixel once
// and remembered, since the effect comes back every frame.
struct Area {
    std::uint32_t bp, bw, psm;
    int x0, y0, x1, y1;
};
struct Shuffle {
    bool on = false;
    std::uint64_t hash = 0;
    std::vector<Area> reads, writes;
    std::vector<std::uint64_t> read_bits, write_bits;
    std::size_t applied = 0;
} g_shuffle;

#include "hardware.inc"

bool hardware_on() { return hw::g_on; }

bool half_word(std::uint32_t psm) { return psm == PSMCT16 || psm == PSMCT16S || psm == PSMZ16 || psm == PSMZ16S; }

bool cover(const Area &a, std::vector<std::uint64_t> &bits, bool set) {
    const std::uint32_t *table = g_swizzle.data() + (a.psm == PSMCT16 ? 4096 : a.psm == PSMCT16S ? 8192 : a.psm == PSMZ16 ? 12288 : 16384);
    const std::uint32_t per_row = std::max<std::uint32_t>(1, a.bw);
    for (int y = a.y0; y <= a.y1; ++y)
        for (int x = a.x0; x <= a.x1; ++x) {
            const std::uint32_t ux = static_cast<std::uint32_t>(x), uy = static_cast<std::uint32_t>(y);
            const std::uint32_t at = ((a.bp * 256u + ((ux >> 6) + (uy >> 6) * per_row) * 8192u + table[((uy & 63u) << 6) + (ux & 63u)]) & 0x3FFFFFu) >> 1;
            if (set) bits[at >> 6] |= 1ull << (at & 63u);
            else if (bits[at >> 6] >> (at & 63u) & 1u) return true;
        }
    return false;
}

void shuffle_end() {
    Shuffle &s = g_shuffle;
    s.on = false;
    s.hash = 0;
    s.reads.clear();
    s.writes.clear();
    if (s.applied) {
        std::fill(s.read_bits.begin(), s.read_bits.end(), 0);
        std::fill(s.write_bits.begin(), s.write_bits.end(), 0);
        s.applied = 0;
    }
}

bool shuffle_join(const Area &write, const Area &read) {
    Shuffle &s = g_shuffle;
    std::uint64_t h = s.hash ^ 0xCBF29CE484222325ull;
    for (const Area *a : {&write, &read})
        for (const std::uint32_t v : {a->bp, a->bw, a->psm, static_cast<std::uint32_t>(a->x0), static_cast<std::uint32_t>(a->y0), static_cast<std::uint32_t>(a->x1), static_cast<std::uint32_t>(a->y1)}) {
            h = (h ^ v) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
    static std::unordered_map<std::uint64_t, bool> known;
    if (known.size() > 65536) known.clear();
    const auto it = known.find(h);
    bool ok;
    if (it != known.end()) {
        ok = it->second;
    } else {
        s.read_bits.resize(32768);
        s.write_bits.resize(32768);
        for (; s.applied < s.reads.size(); ++s.applied) {
            cover(s.reads[s.applied], s.read_bits, true);
            cover(s.writes[s.applied], s.write_bits, true);
        }
        ok = !cover(read, s.write_bits, false) && !cover(write, s.read_bits, false);
        if (ok) {
            cover(read, s.read_bits, true);
            cover(write, s.write_bits, true);
            s.applied = s.reads.size() + 1;
            if (cover(write, s.read_bits, false)) ok = false; // it reads what it writes itself; shuffle_end clears the marks
        }
        known.emplace(h, ok);
    }
    if (!ok) return false;
    s.hash = h;
    s.reads.push_back(read);
    s.writes.push_back(write);
    s.on = true;
    return true;
}

// The texels a sprite reads one to one, or false if it is not that simple.
bool shuffle_read(const std::uint32_t *rec, const std::uint32_t *setup, const Area &write, Area &read) {
    const std::uint32_t flags = setup[0], ztst = (setup[7] >> 8) & 3u;
    if (rec[1] != 1 || (flags & (2u | 16u | 16384u)) != (2u | 16u) || !half_word(setup[3]) || !half_word(setup[14])) return false;
    if ((flags & 512u) && (!(flags & 32u) || ztst > 1)) return false;
    float f[4], uv[6];
    std::memcpy(f, rec + 4, sizeof f);
    std::memcpy(uv, rec + 15, sizeof uv);
    int from[2], to[2];
    for (int i = 0; i < 2; ++i) {
        const float span = f[2 + i], d = (uv[3 + i] - uv[i]) / 16.0f;
        if (span <= 0.0f || std::fabs(d - span) > 0.0005f * span) return false;
        const int lo = i ? write.y0 : write.x0, hi = i ? write.y1 : write.x1;
        const auto at = [&](int p) { return (uv[i] + (uv[3 + i] - uv[i]) * ((static_cast<float>(p) - f[i]) / span)) / 16.0f; };
        const float a = at(lo), b = at(hi);
        // Rounding on the GPU may fall to the other side of a whole number.
        from[i] = static_cast<int>(std::floor(a - (std::fmod(span, 8.0f) == 0.0f && span <= 8.0f ? 0.0f : 0.01f)));
        to[i] = static_cast<int>(std::floor(b + (span <= 8.0f ? 0.0f : 0.01f)));
        const std::uint32_t mode = (setup[7] >> (24 + 2 * i)) & 3u, region = setup[18 + i];
        const int size = 1 << (i ? setup[15] >> 8 : setup[15] & 0xFFu);
        if (mode == 3) return false;
        if (mode == 2) {
            from[i] = std::max(from[i], static_cast<int>(region & 0xFFFFu));
            to[i] = std::min(to[i], static_cast<int>(region >> 16));
        } else if (mode == 1) {
            from[i] = std::max(from[i], 0);
            to[i] = std::min(to[i], size - 1);
        }
        if (from[i] < 0 || from[i] > to[i] || to[i] >= 2048 || (mode == 0 && to[i] >= size)) return false;
    }
    read = {setup[12], setup[13], setup[14], from[0], from[1], to[0], to[1]};
    return true;
}
#endif

void compute_batch(std::uint32_t prims) {
    Batch &b = g_batch;
#ifdef PS2_GL
    if (hw::g_on) {
        for (const Range &t : g_batch_reads) hw::sync(t, false);
        hw::sync(pages(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy), true);
        if (b.zte) hw::sync(pages(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy), b.zwrite);
    }
#endif
    g_touched.clear();
    g_spans.clear();
    g_span_start.resize(prims + 1);
    for (std::uint32_t i = 0; i < prims; ++i) {
        g_span_start[i] = static_cast<std::uint32_t>(g_spans.size());
        add_spans(b.prims.data() + i * kPrimWords, b.boxes[i * 2], b.boxes[i * 2 + 1]);
        for (std::size_t k = g_span_start[i]; k < g_spans.size(); ++k) {
            const Span &sp = g_spans[k];
            std::uint32_t t = static_cast<std::uint32_t>(sp.ty * g_tiles_per_row + sp.tx0);
            for (int tx = sp.tx0; tx <= sp.tx1; ++tx, ++t)
                if (!g_tile_count[t]++) g_touched.push_back(t);
        }
    }
    g_span_start[prims] = static_cast<std::uint32_t>(g_spans.size());
#ifdef PS2_GL
    g_decodes.clear();
    if (!g_shuffle.on)
#endif
    plan_decodes(prims);
    const std::uint32_t prim_offset = arena_append(b.prims.data(), b.prims.size() * 4);
    const std::uint32_t setup_offset = arena_append(b.setups.data(), b.setups.size() * 4);
    for (const Decode &d : g_decodes) dispatch_linear(kDecode, d.words, push_params({setup_offset + d.setup * kSetupWords, d.offset, d.words}));
    std::uint32_t total = 0;
    for (std::uint32_t t : g_touched) total += g_tile_count[t];
    const std::uint32_t tiles = static_cast<std::uint32_t>(g_touched.size());
    const std::uint32_t tile_offset = static_cast<std::uint32_t>(g_arena.size());
    const std::uint32_t list_offset = tile_offset + tiles * 2 + 2;
#ifdef PS2_GL
    const std::uint32_t list_words = total;
#else
    const std::uint32_t list_words = (total + 1) / 2;
#endif
    std::uint32_t *grown = g_arena.grow(tiles * 2 + 2 + list_words);
    if (list_words) grown[tiles * 2 + 2 + list_words - 1] = 0;
    std::uint32_t cursor = 0;
    for (std::uint32_t i = 0; i < tiles; ++i) {
        const std::uint32_t t = g_touched[i];
        grown[i * 2] = (t % static_cast<std::uint32_t>(g_tiles_per_row)) | ((t / static_cast<std::uint32_t>(g_tiles_per_row)) << 16);
        grown[i * 2 + 1] = cursor;
        g_tile_fill[t] = cursor;
        cursor += g_tile_count[t];
    }
    grown[tiles * 2] = 0;
    grown[tiles * 2 + 1] = cursor;
#ifdef PS2_GL
    std::uint32_t *const list = grown + tiles * 2 + 2;
    const int across = 16 / static_cast<int>(g_sx), down = 16 / static_cast<int>(g_sy);
    for (std::uint32_t i = 0; i < prims; ++i) {
        const int top = static_cast<int>(b.boxes[i * 2] >> 16), bottom = static_cast<int>(b.boxes[i * 2 + 1] >> 16);
        for (std::uint32_t k = g_span_start[i]; k < g_span_start[i + 1]; ++k) {
            const Span &sp = g_spans[k];
            std::uint32_t t = static_cast<std::uint32_t>(sp.ty * g_tiles_per_row + sp.tx0);
            const std::uint32_t rows = i | (static_cast<std::uint32_t>(std::clamp(top - sp.ty * down, 0, 15)) << 20) | (static_cast<std::uint32_t>(std::clamp(bottom - sp.ty * down, 0, 15)) << 28);
            for (int tx = sp.tx0; tx <= sp.tx1; ++tx, ++t)
                list[g_tile_fill[t]++] = rows | (static_cast<std::uint32_t>(std::clamp(sp.px0 - tx * across, 0, 15)) << 16) | (static_cast<std::uint32_t>(std::clamp(sp.px1 - tx * across, 0, 15)) << 24);
        }
    }
#else
    auto *halves = reinterpret_cast<unsigned char *>(grown + tiles * 2 + 2);
    for (std::uint32_t i = 0; i < prims; ++i) {
        const auto index = static_cast<std::uint16_t>(i);
        for (std::uint32_t k = g_span_start[i]; k < g_span_start[i + 1]; ++k) {
            const Span &sp = g_spans[k];
            std::uint32_t t = static_cast<std::uint32_t>(sp.ty * g_tiles_per_row + sp.tx0);
            for (int tx = sp.tx0; tx <= sp.tx1; ++tx, ++t) std::memcpy(halves + 2u * g_tile_fill[t]++, &index, 2);
        }
    }
#endif
    for (std::uint32_t t : g_touched) g_tile_count[t] = 0;
    std::uint32_t snapshot_lo = 0, snapshot_hi = 0, snapshot_stride = 0, snapshot_run = 0, snapshot = 0;
#ifdef PS2_GL
    if (!g_shuffle.on)
#endif
    snapshot = snapshot_batch(prims, snapshot_lo, snapshot_hi, snapshot_stride, snapshot_run);
    const std::uint32_t param = push_params({tile_offset, prim_offset, setup_offset, tiles, list_offset, snapshot_lo, snapshot_hi, snapshot_stride, snapshot_run});
    note_raster(prims, tiles, total, snapshot);
#ifdef PS2_GL
    if (hw::g_on) hw::g_left[hw::g_why] += tiles;
#endif
    g_commands.push_back({kRaster, std::min(tiles, 1024u), (tiles + 1023) / 1024, param});
#ifdef PS2_GL
    g_commands.back().work = tiles + total;
#endif
#ifdef PS2_GL
    if (g_options.fast_shaders) g_commands.back().variant = variant_index(variant_of(b, prims), tiles + total / 2);
#endif
}

void flush_batch() {
    Batch &b = g_batch;
    if (b.prims.empty()) {
        b.key = ~0ull;
        return;
    }
    const std::uint32_t prims = static_cast<std::uint32_t>(b.prims.size() / kPrimWords);
#ifdef PS2_GL
    if (!hw::batch())
#endif
        compute_batch(prims);
    mark_rendered(pages(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy));
    if (b.zwrite) mark_rendered(pages(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy));
    b.prims.clear();
    b.setups.clear();
    g_setup_cache.pushed = 0;
    b.boxes.clear();
    g_batch_reads.clear();
    b.key = ~0ull;
#ifdef PS2_GL
    ++g_batch_serial;
    shuffle_end();
#endif
    b.minx = b.miny = 1 << 30;
    b.maxx = b.maxy = -1;
}

void batch_ranges() {
    Batch &b = g_batch;
    if (b.rx0 == b.minx && b.ry0 == b.miny && b.rx1 == b.maxx && b.ry1 == b.maxy) return;
    b.rx0 = b.minx;
    b.ry0 = b.miny;
    b.rx1 = b.maxx;
    b.ry1 = b.maxy;
    b.fb_range = region(b.fbp, b.fbw, b.fpsm, b.minx, b.miny, b.maxx, b.maxy);
    b.z_range = region(b.zbp, b.fbw, b.zpsm, b.minx, b.miny, b.maxx, b.maxy);
}

bool batch_conflict(const Range &r, bool clut) {
    Batch &b = g_batch;
    if (b.prims.empty()) return false;
    batch_ranges();
    if (b.fb_range.overlaps(r.lo, r.hi)) return true;
    if (b.zte && b.z_range.overlaps(r.lo, r.hi)) return true;
    if (!clut)
        for (const Range &t : g_batch_reads)
            if (t.overlaps(r.lo, r.hi)) return true;
    return false;
}

void emit_pre() {
    std::size_t i = 0;
    while (i < g_pre.size()) {
        const bool clut = g_pre[i].clut;
        std::size_t j = i + 1;
        while (j < g_pre.size() && g_pre[j].clut == clut) {
            bool overlap = false;
            if (!clut)
                for (std::size_t k = i; k < j && !overlap; ++k) overlap = uploads_overlap(g_pre[k], g_pre[j]);
            if (overlap) break;
            ++j;
        }
        const std::uint32_t count = static_cast<std::uint32_t>(j - i);
#ifdef PS2_GL
        for (std::size_t k = i; k < j; ++k) hw::sync(g_pre[k].range, !clut);
        if (clut) {
            std::uint32_t *words = g_arena.grow(count * kClutRecord);
            const std::uint32_t at = static_cast<std::uint32_t>(words - g_arena.data());
            for (std::size_t k = i; k < j; ++k) std::memcpy(words + (k - i) * kClutRecord, g_clut_records.data() + g_pre[k].image * kClutRecord, kClutRecord * 4);
            g_commands.push_back({kLoadClut, 2, count, push_params({at})});
            i = j;
            continue;
        }
#endif
#ifdef PS2_GL
        std::uint32_t whole = 0, chunks = 0;
        const auto rows_of = [](const PreOp &op) { return op.rec[7] / op.rec[5]; };
        for (std::size_t k = i; k < j; ++k)
            if (g_pre[k].pages) ++whole, chunks += g_pre[k].rec[7] / 512u;
        if (whole) {
            std::uint32_t *to = g_arena.grow(chunks * 2u);
            const std::uint32_t at = static_cast<std::uint32_t>(to - g_arena.data());
            for (std::size_t k = i; k < j; ++k) {
                const PreOp &op = g_pre[k];
                for (std::uint32_t row = 0; op.pages && row < rows_of(op); row += 32)
                    for (std::uint32_t p = 0; p < op.pages; ++p)
                        for (std::uint32_t chunk = 0; chunk < 4; ++chunk) {
                            // The upper half of a page is its first and third quarter.
                            if ((chunk & 1u) && row + 16 >= rows_of(op)) continue;
                            const std::uint32_t place = ((row / 32) * op.pages + p) * 2048 + chunk * 512;
                            *to++ = op.rec[0] * 64 + place;
                            *to++ = op.rec[8] + place;
                        }
            }
            dispatch_linear(kUploadPages, chunks * 512, push_params({at, chunks * 512}));
        }
        const std::uint32_t rest = count - whole;
        if (!rest) {
            i = j;
            continue;
        }
#else
        const std::uint32_t rest = count;
#endif
        std::uint32_t *records = g_arena.grow(rest * 12u);
        const std::uint32_t offset = static_cast<std::uint32_t>(records - g_arena.data());
        std::uint32_t total = 0;
        std::uint32_t *record = records;
        for (std::size_t k = i; k < j; ++k) {
            if (g_pre[k].pages) continue;
            std::memcpy(record, g_pre[k].rec, sizeof g_pre[k].rec);
            if (!clut) {
                record[11] = total;
                total += g_pre[k].rec[7];
            }
            record += 12;
        }
        if (clut) g_commands.push_back({kLoadClut, 1, 1, push_params({offset, rest})});
        else dispatch_linear(kUpload, total, push_params({offset, rest, total}));
        i = j;
    }
    g_pre.clear();
#ifdef PS2_GL
    g_clut_records.clear();
    ++g_clut_group;
    g_clut_group_size = 0;
#endif
}

// Films are drawn block by block: a 16x16 image goes to one place in memory, a sprite draws it,
// and the next image goes to the same place. Instead of a dispatch for every step, an image that
// replaces a texture the batch reads is kept here, and the sprites after it read it from the data
// it came in. It is written to memory once the batch is out, unless another has replaced it.
struct Stream {
    bool active = false;
    PreOp op;
} g_stream;

void emit_all() {
    emit_pre();
    flush_batch();
    if (g_stream.active) {
        g_stream.active = false;
        g_pre.push_back(g_stream.op);
        emit_pre();
    }
}

#ifdef PS2_GL
bool stream_upload(const PreOp &op, bool whole) {
    static const bool off = std::getenv("PS2_NO_STREAM") != nullptr;
    Batch &b = g_batch;
    if (off || op.clut || op.pages || !whole || b.prims.empty() || op.rec[2] != PSMCT32 || op.rec[3] || op.rec[4] || op.rec[9]) return false;
    batch_ranges();
    if (b.fb_range.overlaps(op.range.lo, op.range.hi) || (b.zte && b.z_range.overlaps(op.range.lo, op.range.hi))) return false;
    if (g_stream.active) {
        const std::uint32_t *a = g_stream.op.rec, *c = op.rec;
        if (a[0] != c[0] || a[1] != c[1] || a[5] != c[5] || a[7] != c[7]) return false;
    } else {
        bool read = false;
        for (const Range &t : g_batch_reads) read = read || t.overlaps(op.range.lo, op.range.hi);
        // Nothing in the way: it runs before the batch like any other upload.
        if (!read) return false;
        for (const PreOp &p : g_pre)
            if (p.clut && p.range.overlaps(op.range.lo, op.range.hi)) return false;
    }
    touch(op.range);
    g_stream.op = op;
    g_stream.active = true;
    return true;
}
#endif

void queue_pre(const PreOp &op, [[maybe_unused]] bool whole = false) {
#ifdef PS2_GL
    if (stream_upload(op, whole)) return;
    if (g_stream.active && g_stream.op.range.overlaps(op.range.lo, op.range.hi)) emit_all();
#endif
    if (batch_conflict(op.range, op.clut)) emit_all();
#ifdef PS2_GL
    if (!op.clut) {
        touch(op.range);
        if (g_clut_group_size) {
            ++g_clut_group;
            g_clut_group_size = 0;
        }
    }
#endif
    g_pre.push_back(op);
}

#ifdef PS2_GL
void submit(bool present_view);
#else
void submit(WGPUTextureView present_view);
#endif

std::uint64_t queue_upload(const std::uint8_t *bytes, std::size_t size, std::uint32_t lead_bits) {
    Image &im = g_image;
    const std::uint64_t bits = static_cast<std::uint64_t>(size) * 8;
    if (bits <= lead_bits) return 0;
    const std::uint32_t pixels = static_cast<std::uint32_t>(std::min<std::uint64_t>((bits - lead_bits) / im.bpp, im.total - im.done));
    if (!pixels) return 0;
    const std::uint64_t used = lead_bits + static_cast<std::uint64_t>(pixels) * im.bpp;
    PreOp op;
    const auto n = static_cast<std::size_t>((used + 7) / 8);
    std::uint32_t offset = 0, source = 0;
    std::uint32_t across = 0;
#ifdef PS2_GL
    // Textures of 4 and 8 bits usually come as 32-bit images over whole pages: those only have to be copied.
    static const bool no_pages = std::getenv("PS2_NO_PAGES") != nullptr;
    if (!no_pages && im.dpsm == PSMCT32 && im.dbw && im.rrw == im.dbw * 64 && !(im.dbp & 31u) && !im.dsax && !im.dsay && !im.done && !lead_bits && pixels == im.total && pixels % (im.rrw * 16) == 0 &&
        n == static_cast<std::size_t>(pixels) * 4)
        across = im.dbw;
#endif
    if (n >= kCacheMinBytes) {
        const std::uint64_t key = content_key(bytes, n) ^ (across * 0x9E3779B97F4A7C15ull);
        bool cached = cache_find(key, bytes, n, offset, across);
        if (!cached && ++g_cache_seen[key] >= 2) {
            cached = cache_insert(key, bytes, n, offset, across);
            // The ring cannot evict its oldest entry while the pending submit reads it. A texture drawn every frame
            // is read again before the next insert, so without a submit here the cache would take nothing new
            // once it wraps, and every upload from then on goes through the per-submit buffer.
            if (!cached && !g_cache_ring.empty() && g_cache_ring.front().used == g_serial) {
                emit_all();
                submit({});
                cached = cache_insert(key, bytes, n, offset, across);
            }
        }
        if (cached) source = 0x80000000u, op.pages = across;
        if (g_cache_seen.size() > 65536) g_cache_seen.clear();
    }
    if (!source) offset = arena_append(bytes, n);
    const std::uint32_t rec[11] = {im.dbp, im.dbw, im.dpsm, im.dsax, im.dsay, im.rrw, im.done, pixels, offset, lead_bits, im.bpp | source};
    std::memcpy(op.rec, rec, sizeof rec);
    const std::uint32_t first = im.done / im.rrw, last = (im.done + pixels - 1) / im.rrw;
    op.range = region(im.dbp, im.dbw, im.dpsm, static_cast<int>(im.dsax), static_cast<int>(im.dsay + first), static_cast<int>(im.dsax + im.rrw - 1),
                      static_cast<int>(im.dsay + last));
    op.x0 = im.dsax;
    op.x1 = im.dsax + im.rrw - 1;
    op.y0 = im.dsay + first;
    op.y1 = im.dsay + last;
    op.image = im.id;
    queue_pre(op, !im.done && pixels == im.total);
    im.done += pixels;
    return used;
}

void finish_image_if_done() {
    Image &im = g_image;
    if (im.done < im.total) return;
    im.active = false;
    im.pending.clear();
    const std::uint32_t psm = im.dpsm;
    if (psm != PSMCT32 && psm != PSMCT16 && psm != PSMCT16S && psm != PSMT8 && psm != PSMT4 && psm != PSMZ32 && psm != PSMZ16 && psm != PSMZ16S) return;
    std::uint32_t pw, ph;
    page_size(psm, pw, ph);
    const std::uint32_t per_row = std::max<std::uint32_t>(1, im.dbw * 64 / pw), rows = im.rrw ? im.total / im.rrw : 0;
    for (std::uint32_t py = (im.dsay + ph - 1) / ph; py < (im.dsay + rows) / ph; ++py)
        for (std::uint32_t px = (im.dsax + pw - 1) / pw; px < (im.dsax + im.rrw) / pw; ++px)
            g_rendered[((im.dbp * 256 + (px + py * per_row) * 8192) >> 13) & 511u] = false;
}

void flush_image() {
    Image &im = g_image;
    if (!im.active || im.pending.empty()) return;
    const std::uint64_t used = queue_upload(im.pending.data(), im.pending.size(), im.lead_bits);
    if (!used) return;
    im.pending.erase(im.pending.begin(), im.pending.begin() + static_cast<std::ptrdiff_t>(used / 8));
    im.lead_bits = static_cast<std::uint32_t>(used % 8);
    finish_image_if_done();
}

void flush_all() {
    flush_image();
    emit_all();
}

#ifndef PS2_GL
void on_error(WGPUDevice const *, WGPUErrorType type, WGPUStringView message, void *, void *) {
    std::fprintf(stderr, "[gpu] error %d: %.*s\n", static_cast<int>(type), static_cast<int>(message.length == WGPU_STRLEN ? std::strlen(message.data) : message.length), message.data);
}

#endif
void pump() {
#ifdef __EMSCRIPTEN__
    browser_yield();
    wgpuInstanceProcessEvents(g_instance);
#elif defined(PS2_GL)
    wgpuDevicePoll(g_device, true, nullptr);
#else
    if (g_device) wgpuDevicePoll(g_device, true, nullptr);
    else wgpuInstanceProcessEvents(g_instance);
#endif
}

void wait_until(const bool &flag) {
    while (!flag) pump();
}

#ifndef PS2_GL
WGPUBuffer make_buffer(std::uint64_t size, WGPUBufferUsage usage) {
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size = size;
    d.usage = usage;
    return wgpuDeviceCreateBuffer(g_device, &d);
}

void rebuild_group() {
    if (g_group) wgpuBindGroupRelease(g_group);
    WGPUBindGroupEntry e[8] = {};
    WGPUBuffer buffers[8] = {g_vram, g_tables, g_params, g_data, g_clut, g_scratch, g_cache, g_decoded};
    for (int i = 0; i < 8; ++i) {
        e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[i].binding = static_cast<std::uint32_t>(i);
        e[i].buffer = buffers[i];
        e[i].size = i == 2 ? kParamStride : WGPU_WHOLE_SIZE;
    }
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    d.layout = g_layout;
    d.entryCount = 8;
    d.entries = e;
    g_group = wgpuDeviceCreateBindGroup(g_device, &d);
}

#endif
void ensure_capacity() {
    bool changed = false;
    const std::uint64_t data_bytes = std::max<std::uint64_t>(g_arena.size() * 4, 16);
    if (data_bytes > g_data_size) {
        if (g_data) wgpuBufferRelease(g_data);
        g_data_size = std::max<std::uint64_t>(g_data_size * 2, (data_bytes + (4u << 20) - 1) & ~((4ull << 20) - 1));
        g_data = make_buffer(g_data_size, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
        changed = true;
    }
    std::uint64_t param_bytes = std::max<std::uint64_t>(g_param_records.size(), 1) * kParamStride;
#ifdef PS2_GL
    param_bytes += hw::kUniformBytes; // the block of setups is always bound whole
#endif
    if (param_bytes > g_params_size) {
        if (g_params) wgpuBufferRelease(g_params);
        g_params_size = std::max<std::uint64_t>(g_params_size * 2, std::max<std::uint64_t>(param_bytes, 64 * 1024));
        g_params = make_buffer(g_params_size, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
        changed = true;
    }
#ifndef PS2_GL
    if (changed || !g_group) rebuild_group();
#endif
}

#ifndef PS2_GL
void profile_submit() {
    constexpr std::uint32_t kMax = 2048;
    if (!g_profile_queries) {
        WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT;
        qd.type = WGPUQueryType_Timestamp;
        qd.count = kMax * 2;
        g_profile_queries = wgpuDeviceCreateQuerySet(g_device, &qd);
        g_profile_resolve = make_buffer(kMax * 16, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
        g_profile_read = make_buffer(kMax * 16, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    }
    ensure_capacity();
    wgpuQueueWriteBuffer(g_queue, g_data, 0, g_arena.data(), g_arena.size() * 4);
    wgpuQueueWriteBuffer(g_queue, g_params, 0, g_param_records.data(), g_param_records.size() * kParamStride);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
    const std::uint32_t n = static_cast<std::uint32_t>(std::min<std::size_t>(g_commands.size(), kMax));
    for (std::uint32_t i = 0; i < g_commands.size(); ++i) {
        const Command &c = g_commands[i];
        WGPUPassTimestampWrites writes = WGPU_PASS_TIMESTAMP_WRITES_INIT;
        writes.querySet = g_profile_queries;
        writes.beginningOfPassWriteIndex = i * 2;
        writes.endOfPassWriteIndex = i * 2 + 1;
        WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        if (i < n) cd.timestampWrites = &writes;
        WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &cd);
        wgpuComputePassEncoderSetPipeline(pass, g_pipelines[c.pipeline]);
        const std::uint32_t offset = c.param * kParamStride;
        wgpuComputePassEncoderSetBindGroup(pass, 0, g_group, 1, &offset);
        wgpuComputePassEncoderDispatchWorkgroups(pass, c.x, c.y, 1);
        wgpuComputePassEncoderEnd(pass);
        wgpuComputePassEncoderRelease(pass);
    }
    if (n) {
        wgpuCommandEncoderResolveQuerySet(enc, g_profile_queries, 0, n * 2, g_profile_resolve, 0);
        wgpuCommandEncoderCopyBufferToBuffer(enc, g_profile_resolve, 0, g_profile_read, 0, n * 16);
    }
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    if (n) {
        bool done = false;
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPUMapAsyncStatus, WGPUStringView, void *flag, void *) { *static_cast<bool *>(flag) = true; };
        cb.userdata1 = &done;
        wgpuBufferMapAsync(g_profile_read, WGPUMapMode_Read, 0, n * 16, cb);
        wait_until(done);
        const auto *t = static_cast<const std::uint64_t *>(wgpuBufferGetConstMappedRange(g_profile_read, 0, n * 16));
        std::size_t info = 0;
        for (std::uint32_t i = 0; t && i < n; ++i) {
            while (info < g_command_info.size() && g_command_info[info].index < i) ++info;
            std::fprintf(g_profile_out, "%llu %u %s %llu %u %u", static_cast<unsigned long long>(frame_count()), i, kEntryPoints[g_commands[i].pipeline],
                         static_cast<unsigned long long>(t[i * 2 + 1] > t[i * 2] ? t[i * 2 + 1] - t[i * 2] : 0), g_commands[i].x, g_commands[i].y);
            if (info < g_command_info.size() && g_command_info[info].index == i)
                for (std::uint32_t v : g_command_info[info].values) std::fprintf(g_profile_out, " %u", v);
            std::fprintf(g_profile_out, "\n");
        }
        wgpuBufferUnmap(g_profile_read);
    }
    g_commands.clear();
    g_command_info.clear();
    ++g_serial;
    g_param_records.clear();
    g_arena.clear();
    g_decoded_used = 0;
    g_clut_loads = 0;
}

// Browsers copy writes above about 1 MiB through a slower path, so large uploads go in pieces.
void submit(WGPUTextureView present_view = nullptr) {
    if (g_commands.empty() && !present_view) return;
    if (g_profile_out && !present_view && g_timestamps && frame_count() >= g_profile_from && frame_count() < g_profile_to) {
        profile_submit();
        return;
    }
    ensure_capacity();
    wgpuQueueWriteBuffer(g_queue, g_data, 0, g_arena.data(), g_arena.size() * 4);
    wgpuQueueWriteBuffer(g_queue, g_params, 0, g_param_records.data(), g_param_records.size() * kParamStride);
    if (g_query_ready) {
        const void *mapped = wgpuBufferGetConstMappedRange(g_query_read, 0, 16);
        if (mapped) {
            std::uint64_t t[2];
            std::memcpy(t, mapped, sizeof t);
            if (t[1] > t[0]) {
                g_measured_ns += t[1] - t[0];
                ++g_measured;
            }
        }
        wgpuBufferUnmap(g_query_read);
        g_query_ready = g_query_pending = false;
    }
    const bool measure = g_timestamps && !g_query_pending;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
    WGPUPassTimestampWrites writes = WGPU_PASS_TIMESTAMP_WRITES_INIT;
    writes.querySet = g_queries;
    writes.beginningOfPassWriteIndex = 0;
    writes.endOfPassWriteIndex = 1;
    WGPUComputePassDescriptor cd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
    if (measure) cd.timestampWrites = &writes;
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &cd);
    Pipeline current = kPipelines;
    ++g_submits;
    ++g_total_passes;
    for (const Command &c : g_commands) {
        ++g_dispatches[c.pipeline];
        if (c.pipeline != current) {
            wgpuComputePassEncoderSetPipeline(pass, g_pipelines[c.pipeline]);
            current = c.pipeline;
        }
        const std::uint32_t offset = c.param * kParamStride;
        wgpuComputePassEncoderSetBindGroup(pass, 0, g_group, 1, &offset);
        wgpuComputePassEncoderDispatchWorkgroups(pass, c.x, c.y, 1);
    }
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    if (measure) {
        wgpuCommandEncoderResolveQuerySet(enc, g_queries, 0, 2, g_query_resolve, 0);
        wgpuCommandEncoderCopyBufferToBuffer(enc, g_query_resolve, 0, g_query_read, 0, 16);
    }
    if (present_view) {
        WGPURenderPassColorAttachment color = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        color.view = present_view;
        color.loadOp = WGPULoadOp_Clear;
        color.storeOp = WGPUStoreOp_Store;
        color.clearValue = WGPUColor{0.0, 0.0, 0.0, 1.0};
        WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rd.colorAttachmentCount = 1;
        rd.colorAttachments = &color;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rd);
        const float w = static_cast<float>(g_surface_width), h = static_cast<float>(g_surface_height);
        const float aspect = g_view_wide ? 16.0f / 9.0f : 4.0f / 3.0f;
        const float vw = std::min(w, h * aspect), vh = vw / aspect;
        wgpuRenderPassEncoderSetViewport(rp, (w - vw) * 0.5f, (h - vh) * 0.5f, vw, vh, 0.0f, 1.0f);
        wgpuRenderPassEncoderSetPipeline(rp, g_blit);
        wgpuRenderPassEncoderSetBindGroup(rp, 0, g_blit_group, 0, nullptr);
        wgpuRenderPassEncoderDraw(rp, 3, 1, 0, 0);
        wgpuRenderPassEncoderEnd(rp);
        wgpuRenderPassEncoderRelease(rp);
    }
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    if (measure) {
        g_query_pending = true;
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *, void *) {
            if (status == WGPUMapAsyncStatus_Success) g_query_ready = true;
            else g_query_pending = false;
        };
        wgpuBufferMapAsync(g_query_read, WGPUMapMode_Read, 0, 16, cb);
    }
#ifdef __EMSCRIPTEN__
    wgpuInstanceProcessEvents(g_instance);
#else
    wgpuDevicePoll(g_device, false, nullptr);
#endif
    g_commands.clear();
    g_command_info.clear();
    ++g_serial;
    g_param_records.clear();
    g_arena.clear();
    g_decoded_used = 0;
    g_clut_loads = 0;
}

#else

// The game letterboxes its 16:9 view into a 4:3 frame, so in widescreen the bars are cut off and
// the view covers the whole output. Menus, subtitles and the loading sign are drawn in the bars though:
// while there is something in them, it is put over the edge of the view. Pictures that fill the bars are shown whole,
// and for menus the view moves down to where their text is.
// With the game's own 16:9 setting its whole frame is the 16:9 picture, bars and all: nothing is cut off then.
gl::Id g_bars = 0;
WGPUBuffer g_lit[3] = {};
const volatile std::uint32_t *g_lit_seen[3] = {}; // the same buffers, mapped for good when the driver can
std::uint32_t g_bars_hold = 0, g_text_hold = 0, g_menu_hold = 0;

bool wide_view() { return g_options.game_wide || (g_options.widescreen && !g_bars_hold); }

void look_at_bars() {
    static gl::Sync counted[3] = {};
    static std::uint32_t asked = 0, answered = 0;
    if (!g_options.widescreen || g_options.game_wide || !g_bars) return;
    // Mapping a buffer makes the driver wait for all the work sent so far, even for a buffer finished long ago. So the counts
    // stay mapped, and only a finished one is read.
    while (answered != asked) {
        gl::Sync &fence = counted[answered % 3];
        if (gl::pClientWaitSync(fence, 0, 0) == 0x911B) break;
        gl::pDeleteSync(fence);
        fence = nullptr;
        const std::uint32_t slot = answered++ % 3;
        const WGPUBuffer ready = g_lit[slot];
        const void *p = g_lit_seen[slot] ? nullptr : wgpuBufferGetConstMappedRange(ready, 0, 4);
        if (p || g_lit_seen[slot]) {
            std::uint32_t lit = 0;
            if (p) std::memcpy(&lit, p, 4);
            else lit = *g_lit_seen[slot];
            wgpuBufferUnmap(ready);
            const std::uint32_t black = lit >> 19;
            lit &= (1u << 19) - 1u;
            const std::uint32_t area = g_last_width * g_sx * (g_last_height * g_sy * 23u / 200u) * 2u;
            if (lit > area / 4) g_bars_hold = 60;
            else if (g_bars_hold) --g_bars_hold;
            if (lit > 24) g_text_hold = 30;
            else if (g_text_hold) --g_text_hold;
            if (lit > 24 && black > g_last_width * g_sx * 3u) g_menu_hold = 30;
            else if (g_menu_hold) --g_menu_hold;
        }
    }
    if (asked - answered == 3) return;
    const WGPUBuffer next = g_lit[asked % 3];
    const std::uint32_t zero = 0;
    rewrite_buffer(next, &zero, 4);
    gl::pBindBufferBase(gl::kStorage, 4, next->id);
    gl::pUseProgram(g_bars);
    gl::pDispatchCompute((g_last_width * g_sx + 63) / 64, 1, 1);
    gl::pMemoryBarrier(0xFFFFFFFFu);
    gl::pBindBufferBase(gl::kStorage, 4, g_clut->id);
    counted[asked++ % 3] = gl::pFenceSync(0x9117, 0);
}
void blit_to_screen() {
    gl::pBindBufferRange(gl::kUniform, 2, g_blit_params->id, 0, 48);
    gl::pBindBufferBase(gl::kStorage, 5, g_scratch->id);
    look_at_bars();
    const float w = static_cast<float>(g_surface_width), h = static_cast<float>(g_surface_height);
    const float aspect = g_view_wide ? 16.0f / 9.0f : 4.0f / 3.0f;
    const float vw = std::min(w, h * aspect), vh = vw / aspect;
    gl::pDisable(0x0C11);
    gl::pViewport(0, 0, static_cast<int>(w), static_cast<int>(h));
    gl::pClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    gl::pClear(0x4000);
    gl::pViewport(static_cast<int>((w - vw) * 0.5f), static_cast<int>((h - vh) * 0.5f), static_cast<int>(vw), static_cast<int>(vh));
    gl::pUseProgram(g_blit);
    gl::pBindVertexArray(g_vao);
    gl::pDrawArrays(4, 0, 3);
}

// Each submit has its own buffers, and they are written again only when the GPU is done with them.
struct Slot {
    WGPUBuffer data = nullptr, params = nullptr;
    std::uint64_t data_size = 0, params_size = 0;
    gl::Sync fence = nullptr;
} g_slots[4];

void submit(bool present_view = false) {
    if (g_commands.empty() && !present_view) return;
    const auto submit_start = std::chrono::steady_clock::now();
    const double waited = g_staging.waited_ms;
    Slot &slot = g_slots[g_serial % std::size(g_slots)];
    if (slot.fence) {
        wait_sync(slot.fence);
        gl::pDeleteSync(slot.fence);
        slot.fence = nullptr;
    }
    g_data = slot.data;
    g_params = slot.params;
    g_data_size = slot.data_size;
    g_params_size = slot.params_size;
    ensure_capacity();
    slot = {g_data, g_params, g_data_size, g_params_size, nullptr};
    const auto data_start = std::chrono::steady_clock::now();
    rewrite_buffer(g_data, g_arena.data(), g_arena.size() * 4);
    rewrite_buffer(g_params, g_param_records.data(), g_param_records.size() * kParamStride);
    const auto commands_start = std::chrono::steady_clock::now();
    const WGPUBuffer buffers[8] = {g_vram, g_tables, nullptr, g_data, g_clut, g_scratch, g_cache, g_decoded};
    for (unsigned i = 0; i < 8; ++i)
        if (buffers[i]) gl::pBindBufferBase(gl::kStorage, i, buffers[i]->id);
    ++g_submits;
    Pipeline current = kPipelines;
    gl::Id bound = 0;
    std::uint32_t sent = 0;
    const bool sampled = g_times.screens > 0 && g_times.kinds.size() < 4000;
    if (sampled) stamp_gpu();
    // Tests build what they meet at once; the console waits for the next start.
    static const bool build_now = std::getenv("PS2_BUILD_SHADERS") != nullptr;
    for (const Command &c : g_commands) {
        ++g_dispatches[c.pipeline];
        gl::Id program = g_programs[c.pipeline];
        GpuTimes::Trial trial = {-1, false, 0};
        const bool hardware = c.pipeline >= kHwStore;
        if (!hardware && c.variant >= 0) {
            VariantProgram &v = g_variants[static_cast<std::size_t>(c.variant)];
            if (build_now && !v.program && !v.failed) build_variant(v);
            if (v.program) {
                program = v.program;
                static const char *const forced = std::getenv("PS2_BLOCKS");
                bool direct = v.blocks && (forced ? *forced == '1' : v.use_blocks);
                if (sampled && v.blocks) {
                    static std::uint32_t turn = 0;
                    if (!forced) direct = ++turn & 1u;
                    trial = {c.variant, direct, c.work};
                }
                if (direct) program = v.blocks;
                if (sampled) ++g_times.special;
            }
        }
        if (sampled) {
            static bool alone = false;
            if (c.pipeline != current || alone || trial.variant >= 0) {
                if (current != kPipelines) g_times.end(0x88BF);
                time_kind(c.pipeline, trial);
            }
            alone = trial.variant >= 0;
            ++g_times.commands[c.pipeline];
            g_times.groups[c.pipeline] += static_cast<std::uint64_t>(c.x) * c.y;
        }
        current = c.pipeline;
        if (hardware) bound = 0;
        else hw::leave();
        if (!hardware && program != bound) {
            gl::pUseProgram(program);
            bound = program;
        }
        // One long command list can trip the console's GPU timeout.
        if (++sent % 64 == 0) {
            const auto from = std::chrono::steady_clock::now();
            gl::pFlush();
            if (g_times.screens) g_times.midway_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        }
        if (!hardware) gl::pBindBufferRange(gl::kUniform, 2, g_params->id, static_cast<std::ptrdiff_t>(c.param) * kParamStride, kParamStride);
        // PS2_GPU_TIME waits for every command and adds up what each kind costs.
        static const bool timed = std::getenv("PS2_GPU_TIME") != nullptr;
        if (timed) gl::pFinish();
        const auto begin = std::chrono::steady_clock::now();
        if (hardware) {
            hw::run(c);
        } else {
            gl::pDispatchCompute(c.x, c.y, 1);
            gl::pMemoryBarrier(0x2000);
        }
        if (sampled) g_times.longest_ms = std::max(g_times.longest_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
        if (timed) {
            gl::pFinish();
            g_kind_ms[c.pipeline] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        }
    }
    if (sampled && current != kPipelines) g_times.end(0x88BF);
    hw::leave();
    const auto blit_start = std::chrono::steady_clock::now();
    if (present_view) blit_to_screen();
    if (sampled) stamp_gpu();
    if (g_times.screens) g_times.blit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - blit_start).count();
    if (g_times.screens) ++g_times.submits;
    staging_mark();
    slot.fence = gl::pFenceSync(0x9117, 0);
    const auto flush_start = std::chrono::steady_clock::now();
    gl::pFlush();
    if (g_times.screens) {
        const auto end = std::chrono::steady_clock::now();
        const auto ms = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
        g_times.submit_ms += ms(submit_start, end);
        g_times.wait_ms += g_staging.waited_ms - waited;
        g_times.data_ms += ms(data_start, commands_start);
        g_times.commands_ms += ms(commands_start, flush_start);
        g_times.flush_ms += ms(flush_start, end);
    }
    gl::check("submit");
    g_commands.clear();
    hw::g_draws.clear();
    g_command_info.clear();
    ++g_serial;
    g_param_records.clear();
    g_arena.clear();
    g_clut_loads = 0;
}
#endif
void read_back(WGPUBuffer source, std::uint64_t bytes, void *out, std::uint64_t offset = 0) {
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(enc, source, offset, g_readback, 0, bytes);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
#ifdef PS2_GL
    const auto read_start = std::chrono::steady_clock::now();
#endif
    bool done = false;
    WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *flag, void *) {
        if (status != WGPUMapAsyncStatus_Success) std::fprintf(stderr, "[gpu] map failed %d\n", static_cast<int>(status));
        *static_cast<bool *>(flag) = true;
    };
    cb.userdata1 = &done;
    wgpuBufferMapAsync(g_readback, WGPUMapMode_Read, 0, bytes, cb);
    wait_until(done);
    const void *mapped = wgpuBufferGetConstMappedRange(g_readback, 0, bytes);
    if (mapped) std::memcpy(out, mapped, bytes);
    wgpuBufferUnmap(g_readback);
#ifdef PS2_GL
    g_times.read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - read_start).count();
#endif
}

std::uint32_t make_setup(const State &st, std::uint64_t attr, std::uint32_t *w) {
    const Context &c = st.ctx[(attr >> 9) & 1u];
    std::uint32_t flags = 0;
    if (attr & 0x8u) flags |= 1u;
    if (attr & 0x10u) flags |= 2u;
    if (attr & 0x20u) flags |= 4u;
    if (attr & 0x40u) flags |= 8u;
    if (attr & 0x100u) flags |= 16u;
    if ((c.zbuf >> 32) & 1u) flags |= 32u;
    if (c.test & 1u) flags |= 64u;
    if ((c.test >> 14) & 1u) flags |= 128u;
    if ((c.test >> 15) & 1u) flags |= 256u;
    if ((c.test >> 16) & 1u) flags |= 512u;
    if (st.pabe & 1u) flags |= 1024u;
    if (st.colclamp & 1u) flags |= 2048u;
    if (c.fba & 1u) flags |= 4096u;
    if ((c.tex0 >> 34) & 1u) flags |= 8192u;
    if ((c.tex1 >> 5) & 1u) flags |= 16384u;
    if ((st.texa >> 15) & 1u) flags |= 32768u;
    const std::uint32_t zpsm = 0x30u | (static_cast<std::uint32_t>(c.zbuf >> 24) & 0xFu);
    w[0] = flags;
    w[1] = (static_cast<std::uint32_t>(c.frame) & 0x1FFu) * 32u;
    w[2] = static_cast<std::uint32_t>(c.frame >> 16) & 0x3Fu;
    w[3] = static_cast<std::uint32_t>(c.frame >> 24) & 0x3Fu;
    w[4] = static_cast<std::uint32_t>(c.frame >> 32);
    w[5] = (static_cast<std::uint32_t>(c.zbuf) & 0x1FFu) * 32u;
    w[6] = zpsm;
    w[7] = (static_cast<std::uint32_t>(c.test >> 1) & 7u) | ((static_cast<std::uint32_t>(c.test >> 12) & 3u) << 4) |
           ((static_cast<std::uint32_t>(c.test >> 17) & 3u) << 8) | ((static_cast<std::uint32_t>(c.alpha) & 0xFFu) << 12) |
           ((static_cast<std::uint32_t>(c.tex0 >> 35) & 3u) << 20) | ((static_cast<std::uint32_t>(c.clamp) & 0xFu) << 24) |
           ((static_cast<std::uint32_t>(st.scanmsk) & 3u) << 28);
    w[8] = static_cast<std::uint32_t>(c.test >> 4) & 0xFFu;
    w[9] = static_cast<std::uint32_t>(c.alpha >> 32) & 0xFFu;
    w[10] = (static_cast<std::uint32_t>(c.scissor) & 0x7FFu) | ((static_cast<std::uint32_t>(c.scissor >> 16) & 0x7FFu) << 16);
    w[11] = (static_cast<std::uint32_t>(c.scissor >> 32) & 0x7FFu) | ((static_cast<std::uint32_t>(c.scissor >> 48) & 0x7FFu) << 16);
    w[12] = static_cast<std::uint32_t>(c.tex0) & 0x3FFFu;
    w[13] = static_cast<std::uint32_t>(c.tex0 >> 14) & 0x3Fu;
    w[14] = static_cast<std::uint32_t>(c.tex0 >> 20) & 0x3Fu;
    w[15] = std::min<std::uint32_t>(static_cast<std::uint32_t>(c.tex0 >> 26) & 0xFu, 10u) | (std::min<std::uint32_t>(static_cast<std::uint32_t>(c.tex0 >> 30) & 0xFu, 10u) << 8);
    w[16] = static_cast<std::uint32_t>(c.tex0 >> 51) & 0xFu;
    w[17] = static_cast<std::uint32_t>(c.tex0 >> 56) & 0x1Fu;
    w[18] = (static_cast<std::uint32_t>(c.clamp >> 4) & 0x3FFu) | ((static_cast<std::uint32_t>(c.clamp >> 14) & 0x3FFu) << 16);
    w[19] = (static_cast<std::uint32_t>(c.clamp >> 24) & 0x3FFu) | ((static_cast<std::uint32_t>(c.clamp >> 34) & 0x3FFu) << 16);
    w[20] = (static_cast<std::uint32_t>(st.texa) & 0xFFu) | ((static_cast<std::uint32_t>(st.texa >> 32) & 0xFFu) << 8);
    w[21] = static_cast<std::uint32_t>(st.fogcol) & 0xFFFFFFu;
    w[22] = g_clut_slot;
    w[23] = z_max(zpsm);
    w[24] = 0xFFFFFFFFu;
    return flags;
}

bool texel_rect(const std::uint32_t *setup, const Vertex *v, int count, std::uint32_t prim, bool fst, int rect[4]) {
    const int tw = 1 << (setup[15] & 0xFFu), th = 1 << (setup[15] >> 8);
    float u0 = 1e30f, v0 = 1e30f, u1 = -1e30f, v1 = -1e30f;
    for (int i = 0; i < count; ++i) {
        float u, t;
        if (fst) {
            u = static_cast<float>(v[i].u) / 16.0f;
            t = static_cast<float>(v[i].v) / 16.0f;
        } else {
            const float q = prim == 6 ? v[count - 1].q : v[i].q;
            if (!(q > 0.0f) || !(v[0].q > 0.0f) || !(v[count - 1].q > 0.0f)) return false;
            u = v[i].s / q * static_cast<float>(tw);
            t = v[i].t / q * static_cast<float>(th);
        }
        if (!std::isfinite(u) || !std::isfinite(t)) return false;
        u0 = std::min(u0, u);
        u1 = std::max(u1, u);
        v0 = std::min(v0, t);
        v1 = std::max(v1, t);
    }
    const auto axis = [](std::uint32_t mode, float lo, float hi, int size, std::uint32_t clamp, int &a, int &b) {
        a = static_cast<int>(std::floor(lo)) - 1;
        b = static_cast<int>(std::ceil(hi)) + 1;
        switch (mode) {
        case 0:
            if (a < 0 || b >= size) {
                a = 0;
                b = size - 1;
            }
            return true;
        case 1:
            a = std::clamp(a, 0, size - 1);
            b = std::clamp(b, 0, size - 1);
            return true;
        case 2: {
            const int minv = static_cast<int>(clamp & 0x3FFu), maxv = static_cast<int>(clamp >> 16);
            a = std::clamp(a, minv, std::max(minv, maxv));
            b = std::clamp(b, minv, std::max(minv, maxv));
            return true;
        }
        default: return false;
        }
    };
    int ua, ub, va, vb;
    if (!axis((setup[7] >> 24) & 3u, u0, u1, tw, setup[18], ua, ub) || !axis((setup[7] >> 26) & 3u, v0, v1, th, setup[19], va, vb)) return false;
    rect[0] = std::max(ua, 0);
    rect[1] = std::max(va, 0);
    rect[2] = std::max(ub, 0);
    rect[3] = std::max(vb, 0);
    return true;
}

bool shares_frame(const std::uint32_t *setup, const Batch &b) {
    const auto wide = [](std::uint32_t psm) { return psm == PSMCT32 || psm == PSMCT24 || psm == PSMT8H || psm == PSMT4HL || psm == PSMT4HH; };
    return setup[12] == b.fbp && setup[13] == b.fbw && (setup[14] == b.fpsm || (wide(setup[14]) && wide(b.fpsm)));
}

bool drawn_under(const Batch &b, const int rect[4]) {
    const auto hits = [&](int x0, int y0, int x1, int y1) { return rect[0] <= x1 && x0 <= rect[2] && rect[1] <= y1 && y0 <= rect[3]; };
    const std::size_t prims = b.boxes.size() / 2;
    if (prims > 64) return hits(b.minx, b.miny, b.maxx, b.maxy);
    for (std::size_t i = 0; i < prims; ++i) {
        const std::uint32_t lo = b.boxes[i * 2], hi = b.boxes[i * 2 + 1];
        if (hits(static_cast<int>(lo & 0xFFFFu), static_cast<int>(lo >> 16), static_cast<int>(hi & 0xFFFFu), static_cast<int>(hi >> 16))) return true;
    }
    return false;
}

void attrs(std::uint32_t *rec, int n, const Vertex &v, bool fst, const Vertex *color) {
    const Vertex &c = color ? *color : v;
    rec[12 + n] = c.r | (static_cast<std::uint32_t>(c.g) << 8) | (static_cast<std::uint32_t>(c.b) << 16) | (static_cast<std::uint32_t>(c.a) << 24);
    rec[15 + n * 3] = f2u(fst ? static_cast<float>(v.u) : v.s);
    rec[16 + n * 3] = f2u(fst ? static_cast<float>(v.v) : v.t);
    rec[17 + n * 3] = f2u(fst ? 1.0f : v.q);
    rec[11] |= static_cast<std::uint32_t>(v.f) << (8 * n);
}

}

Mode mode() { return g_mode; }

bool init(Mode m) {
    if (m == Mode::off) return false;
#ifndef PS2_GL
#ifdef __EMSCRIPTEN__
    g_instance = wgpuCreateInstance(nullptr);
#else
    WGPUInstanceExtras extras = {};
    extras.chain.sType = static_cast<WGPUSType>(WGPUSType_InstanceExtras);
    extras.backends = WGPUInstanceBackend_Primary;
    WGPUInstanceDescriptor id = WGPU_INSTANCE_DESCRIPTOR_INIT;
    id.nextInChain = &extras.chain;
    g_instance = wgpuCreateInstance(&id);
#endif
    if (!g_instance) return false;
    WGPUAdapter adapter = nullptr;
    bool adapter_done = false;
    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.powerPreference = std::getenv("PS2_GPU_LOW_POWER") ? WGPUPowerPreference_LowPower : WGPUPowerPreference_HighPerformance;
    options.forceFallbackAdapter = std::getenv("PS2_GPU_FALLBACK") != nullptr;
    WGPURequestAdapterCallbackInfo acb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    acb.mode = WGPUCallbackMode_AllowSpontaneous;
    acb.callback = [](WGPURequestAdapterStatus status, WGPUAdapter a, WGPUStringView, void *out, void *done) {
        if (status == WGPURequestAdapterStatus_Success) *static_cast<WGPUAdapter *>(out) = a;
        *static_cast<bool *>(done) = true;
    };
    acb.userdata1 = &adapter;
    acb.userdata2 = &adapter_done;
    wgpuInstanceRequestAdapter(g_instance, &options, acb);
    while (!adapter_done) pump();
    if (!adapter) {
        std::fprintf(stderr, "[gpu] no adapter\n");
        return false;
    }
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (wgpuAdapterGetInfo(adapter, &info) == WGPUStatus_Success) {
        std::fprintf(stderr, "[gpu] %.*s (%.*s)\n", static_cast<int>(info.device.length), info.device.data, static_cast<int>(info.description.length), info.description.data);
        wgpuAdapterInfoFreeMembers(info);
    }
    WGPULimits supported = WGPU_LIMITS_INIT;
    wgpuAdapterGetLimits(adapter, &supported);
    WGPULimits limits = WGPU_LIMITS_INIT;
    limits.maxStorageBufferBindingSize = supported.maxStorageBufferBindingSize;
    limits.maxBufferSize = supported.maxBufferSize;
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
    dd.requiredLimits = &limits;
    const WGPUFeatureName timestamp_feature = WGPUFeatureName_TimestampQuery;
    g_timestamps = wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery);
    if (g_timestamps) {
        dd.requiredFeatureCount = 1;
        dd.requiredFeatures = &timestamp_feature;
    }
    dd.uncapturedErrorCallbackInfo.callback = on_error;
    bool device_done = false;
    WGPURequestDeviceCallbackInfo dcb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dcb.mode = WGPUCallbackMode_AllowSpontaneous;
    dcb.callback = [](WGPURequestDeviceStatus status, WGPUDevice d, WGPUStringView message, void *out, void *done) {
        if (status == WGPURequestDeviceStatus_Success) *static_cast<WGPUDevice *>(out) = d;
        else std::fprintf(stderr, "[gpu] device: %.*s\n", static_cast<int>(message.length), message.data);
        *static_cast<bool *>(done) = true;
    };
    dcb.userdata1 = &g_device;
    dcb.userdata2 = &device_done;
    wgpuAdapterRequestDevice(adapter, &dd, dcb);
    while (!device_done) pump();
    g_adapter = adapter;
    if (!g_device) return false;
    g_queue = wgpuDeviceGetQueue(g_device);

#else
    if (!gl::load()) return false;
    const char *version = reinterpret_cast<const char *>(gl::pGetString(0x1F02));
    gl::g_es = version && std::strstr(version, "OpenGL ES");
    std::fprintf(stderr, "[gpu] %s, %s\n", reinterpret_cast<const char *>(gl::pGetString(0x1F01)), version ? version : "?");
    int storage = 0;
    gl::pGetIntegerv(0x90DB, &storage);
    if (storage < 8) {
        std::fprintf(stderr, "[gpu] only %d storage buffers in compute shaders\n", storage);
        return false;
    }
#endif
    if (const char *spec = std::getenv("PS2_GPU_PROFILE")) {
        char path[512] = {};
        unsigned long long a = 0, z = 0;
        if (std::sscanf(spec, "%llu,%llu,%511s", &a, &z, path) == 3) {
            g_profile_out = std::fopen(path, "w");
            g_profile_from = a;
            g_profile_to = z;
        }
    }
    g_sx = std::clamp<std::uint32_t>(g_options.samples_x, 1u, 3u);
    g_sy = std::clamp<std::uint32_t>(g_options.samples_y, 1u, 3u);
    if (const char *scale = std::getenv("PS2_SCALE")) {
        g_sx = std::clamp<std::uint32_t>(static_cast<std::uint32_t>(std::atoi(scale)), 1u, 3u);
        g_sy = std::strcmp(scale, "1.5") == 0 ? 1u : g_sx;
        if (std::strcmp(scale, "1.5") == 0) g_sx = 2u;
    }
#ifndef PS2_GL
    g_sy = g_sx;
#endif
    g_samples = g_sx * g_sy;
    g_copy_words = (1u << 20) * g_samples;
    g_tiles_per_row = (2048 * static_cast<int>(std::max(g_sx, g_sy)) + 15) / 16;
    g_tile_count.assign(static_cast<std::size_t>(g_tiles_per_row) * g_tiles_per_row, 0);
    g_tile_fill.assign(static_cast<std::size_t>(g_tiles_per_row) * g_tiles_per_row, 0);
    g_field_words = (1u << 19) * g_samples;
    g_vram = make_buffer(static_cast<std::uint64_t>(kMemorySize) * g_samples, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
    std::vector<std::uint32_t> tables;
    swizzle_tables(tables);
#ifdef PS2_GL
    g_swizzle = tables;
#endif
    g_tables = make_buffer(tables.size() * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    wgpuQueueWriteBuffer(g_queue, g_tables, 0, tables.data(), tables.size() * 4);
    g_clut = make_buffer(static_cast<std::uint64_t>(kClutSlots) * kClutEntries * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst);
    g_scratch = make_buffer((static_cast<std::uint64_t>(g_copy_words) + 2ull * g_field_words) * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
    g_cache = make_buffer(static_cast<std::uint64_t>(kCacheWords) * 4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g_decoded = make_buffer(static_cast<std::uint64_t>(kDecodedWords) * 4, WGPUBufferUsage_Storage);
    if (const char *decode = std::getenv("PS2_DECODE")) g_decode = std::atoi(decode) != 0;
    g_cache_copy.assign(kCacheWords, 0);
    g_readback = make_buffer(static_cast<std::uint64_t>(g_copy_words) * 4, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
#ifndef PS2_GL
    if (g_timestamps) {
        WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT;
        qd.type = WGPUQueryType_Timestamp;
        qd.count = 2;
        g_queries = wgpuDeviceCreateQuerySet(g_device, &qd);
        g_query_resolve = make_buffer(16, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
        g_query_read = make_buffer(16, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    }

    WGPUBindGroupLayoutEntry le[8] = {};
    const WGPUBufferBindingType types[8] = {WGPUBufferBindingType_Storage, WGPUBufferBindingType_ReadOnlyStorage, WGPUBufferBindingType_Uniform,
                                            WGPUBufferBindingType_ReadOnlyStorage, WGPUBufferBindingType_Storage, WGPUBufferBindingType_Storage,
                                            WGPUBufferBindingType_ReadOnlyStorage, WGPUBufferBindingType_Storage};
    for (int i = 0; i < 8; ++i) {
        le[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        le[i].binding = static_cast<std::uint32_t>(i);
        le[i].visibility = WGPUShaderStage_Compute;
        le[i].buffer.type = types[i];
        le[i].buffer.hasDynamicOffset = i == 2;
        le[i].buffer.minBindingSize = i == 2 ? kParamStride : 0;
    }
    WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    ld.entryCount = 8;
    ld.entries = le;
    g_layout = wgpuDeviceCreateBindGroupLayout(g_device, &ld);
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &g_layout;
    g_pipeline_layout = wgpuDeviceCreatePipelineLayout(g_device, &pld);

    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = view(kGsShader);
    WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    md.nextInChain = &source.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(g_device, &md);
    for (int i = 0; i < kPipelines; ++i) {
        WGPUComputePipelineDescriptor cd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        cd.layout = g_pipeline_layout;
        cd.compute.module = module;
        cd.compute.entryPoint = view(kEntryPoints[i]);
        WGPUConstantEntry constant = WGPU_CONSTANT_ENTRY_INIT;
        constant.key = view("SCALE");
        constant.value = static_cast<double>(g_sx);
        cd.compute.constantCount = 1;
        cd.compute.constants = &constant;
        g_pipelines[i] = wgpuDeviceCreateComputePipeline(g_device, &cd);
        if (!g_pipelines[i]) return false;
    }
    wgpuShaderModuleRelease(module);
#else
    const std::string grid = "#define SX " + std::to_string(g_sx) + "\n#define SY " + std::to_string(g_sy) + "\n";
    for (int i = 0; i < kPipelines; ++i) {
        if (i == kHwLoad || i == kHwDraw) continue;
        g_programs[i] = gl::build({{gl::kCompute, "#define ENTRY_" + std::string(kEntryPoints[i]) + "\n" + grid + kGsShader}}, kEntryPoints[i]);
        if (!g_programs[i]) return false;
    }
    load_times();
    open_staging();
    if (const char *on = std::getenv("PS2_HARDWARE")) g_options.hardware = std::atoi(on) != 0;
    hw::g_on = g_options.hardware && hw::open();
    std::fprintf(stderr, "[gpu] triangles are drawn by %s\n", hw::g_on ? "the hardware rasterizer" : "compute shaders");
    build_known_variants();
    if (hw::g_on && g_options.fast_shaders) hw::build_known();
#endif
#ifndef PS2_GL
    ensure_capacity();
#endif
    g_mode = m;
    return true;
}

namespace {

#if defined(__GNUC__)
#define PS2_APART __attribute__((noinline))
#else
#define PS2_APART __declspec(noinline)
#endif

PS2_APART void update_setup(const State &st, std::uint64_t attr) {
    SetupCache &cache = g_setup_cache;
    cache.generation = g_setup_generation;
    cache.attr = attr;
    cache.clut = g_clut_slot;
    cache.pushed = 0;
    const std::uint32_t *w = cache.setup;
    cache.flags = make_setup(st, attr, cache.setup);
    cache.key = static_cast<std::uint64_t>(w[1]) | (static_cast<std::uint64_t>(w[2]) << 14) | (static_cast<std::uint64_t>(w[3]) << 20) |
                (static_cast<std::uint64_t>(w[5]) << 26) | (static_cast<std::uint64_t>(w[6]) << 40);
    if (cache.flags & 2u) {
        const std::uint32_t tw = w[15] & 0xFFu, th = w[15] >> 8;
        const int tex_w = std::max(1 << tw, static_cast<int>(w[18] >> 16) + 1), tex_h = std::max(1 << th, static_cast<int>(w[19] >> 16) + 1);
        cache.tex = region(w[12], w[13], w[14], 0, 0, tex_w - 1, tex_h - 1);
    }
}

// Whether a triangle covers no pixel: it has no area, or lies outside the scissor. In sixteenths of a pixel, exactly
// what draw_prim finds out later with much more work.
bool covers_nothing(const Context &c, const std::uint32_t *setup, const Vertex *v) {
    const int ofx = static_cast<int>(c.xyoffset & 0xFFFFu), ofy = static_cast<int>((c.xyoffset >> 32) & 0xFFFFu);
    const int x0 = static_cast<int>(v[0].x), y0 = static_cast<int>(v[0].y), x1 = static_cast<int>(v[1].x), y1 = static_cast<int>(v[1].y), x2 = static_cast<int>(v[2].x), y2 = static_cast<int>(v[2].y);
    if (static_cast<std::int64_t>(x1 - x0) * (y2 - y0) == static_cast<std::int64_t>(x2 - x0) * (y1 - y0)) return true;
    const auto low = [](int at, std::uint32_t samples) {
        const int n = (at * static_cast<int>(samples) + 15) >> 4;
        return samples == 1 ? n : samples == 2 ? n >> 1 : (n >= 0 ? n / 3 : -((2 - n) / 3));
    };
    const int minx = std::max({static_cast<int>(setup[10] & 0xFFFFu), low(std::min({x0, x1, x2}) - ofx, g_sx), 0});
    const int maxx = std::min({static_cast<int>(setup[10] >> 16), (std::max({x0, x1, x2}) - ofx - 1) >> 4, 2047});
    if (minx > maxx) return true;
    const int miny = std::max({static_cast<int>(setup[11] & 0xFFFFu), low(std::min({y0, y1, y2}) - ofy, g_sy), 0});
    const int maxy = std::min({static_cast<int>(setup[11] >> 16), (std::max({y0, y1, y2}) - ofy - 1) >> 4, 2047});
    return miny > maxy;
}

const bool g_no_shuffle = std::getenv("PS2_NO_SHUFFLE") != nullptr;

PS2_APART void draw_prim(const State &st, const Vertex *v, int count, std::uint64_t attr);

}

void draw(const State &st, const Vertex *v, int count) {
    if (g_image.active && !g_image.pending.empty()) flush_image();
    std::uint64_t attr = st.prim;
    if (!(st.prmodecont & 1u)) attr = (st.prim & 7u) | (st.prmode & ~7ull);
    const std::uint32_t prim = static_cast<std::uint32_t>(st.prim) & 7u;
    if (g_setup_cache.generation != g_setup_generation || g_setup_cache.attr != attr || g_setup_cache.clut != g_clut_slot) update_setup(st, attr);
    if (prim >= 3 && prim <= 5 && (count < 3 || covers_nothing(st.ctx[(attr >> 9) & 1u], g_setup_cache.setup, v))) return;
    draw_prim(st, v, count, attr);
}

namespace {

void draw_prim(const State &st, const Vertex *v, int count, std::uint64_t attr) {
    const std::uint32_t prim = static_cast<std::uint32_t>(st.prim) & 7u;
    const Context &c = st.ctx[(attr >> 9) & 1u];
    SetupCache &cache = g_setup_cache;
    const std::uint32_t *setup = cache.setup;
    const std::uint32_t flags = cache.flags;
    const bool fst = flags & 16u, iip = flags & 1u;
    const int ofx = static_cast<int>(c.xyoffset & 0xFFFFu), ofy = static_cast<int>((c.xyoffset >> 32) & 0xFFFFu);
    const int scax0 = static_cast<int>(setup[10] & 0xFFFFu), scax1 = static_cast<int>(setup[10] >> 16);
    const int scay0 = static_cast<int>(setup[11] & 0xFFFFu), scay1 = static_cast<int>(setup[11] >> 16);
    const auto sx = [&](const Vertex &p) { return (static_cast<float>(p.x) - static_cast<float>(ofx)) / 16.0f; };
    const auto sy = [&](const Vertex &p) { return (static_cast<float>(p.y) - static_cast<float>(ofy)) / 16.0f; };
    const auto first = [](float lo, std::uint32_t samples) { return static_cast<int>(std::floor(std::ceil(lo * static_cast<float>(samples)) / static_cast<float>(samples))); };

    std::uint32_t rec[kPrimWords] = {};
    int minx, miny, maxx, maxy;
    switch (prim) {
    case 3: case 4: case 5: {
        if (count < 3) return;
        const float x0 = sx(v[0]), y0 = sy(v[0]), x1 = sx(v[1]), y1 = sy(v[1]), x2 = sx(v[2]), y2 = sy(v[2]);
        const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (area == 0.0f) return;
        minx = std::max(scax0, first(std::min({x0, x1, x2}), g_sx));
        maxx = std::min(scax1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))) - 1);
        miny = std::max(scay0, first(std::min({y0, y1, y2}), g_sy));
        maxy = std::min(scay1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))) - 1);
        rec[1] = 0;
        const float xy[6] = {x0, y0, x1, y1, x2, y2};
        for (int i = 0; i < 6; ++i) rec[4 + i] = f2u(xy[i]);
        rec[10] = f2u(1.0f / area);
        const float sg = area > 0.0f ? 1.0f : -1.0f;
        const auto inclusive = [&](float ax, float ay, float bx, float by) {
            const float gx = (ay - by) * sg, gy = (bx - ax) * sg;
            return gx > 0.0f || (gx == 0.0f && gy > 0.0f);
        };
        rec[27] = (inclusive(x1, y1, x2, y2) ? 1u : 0u) | (inclusive(x2, y2, x0, y0) ? 2u : 0u) | (inclusive(x0, y0, x1, y1) ? 4u : 0u);
        for (int i = 0; i < 3; ++i) attrs(rec, i, v[i], fst, iip ? nullptr : &v[2]);
        rec[24] = v[0].z;
        rec[25] = f2u(static_cast<float>(static_cast<std::int64_t>(v[1].z) - static_cast<std::int64_t>(v[0].z)));
        rec[26] = f2u(static_cast<float>(static_cast<std::int64_t>(v[2].z) - static_cast<std::int64_t>(v[0].z)));
        break;
    }
    case 6: {
        const float x0 = sx(v[0]), y0 = sy(v[0]), x1 = sx(v[1]), y1 = sy(v[1]);
        minx = std::max(scax0, static_cast<int>(std::ceil(std::min(x0, x1))));
        maxx = std::min(scax1, static_cast<int>(std::ceil(std::max(x0, x1))) - 1);
        miny = std::max(scay0, static_cast<int>(std::ceil(std::min(y0, y1))));
        maxy = std::min(scay1, static_cast<int>(std::ceil(std::max(y0, y1))) - 1);
        rec[1] = 1;
        rec[4] = f2u(x0);
        rec[5] = f2u(y0);
        rec[6] = f2u(x1 - x0);
        rec[7] = f2u(y1 - y0);
        attrs(rec, 0, v[0], fst, nullptr);
        attrs(rec, 1, v[1], fst, nullptr);
        rec[24] = v[1].z;
        break;
    }
    case 1: case 2: {
        const float x0 = sx(v[0]), y0 = sy(v[0]), x1 = sx(v[1]), y1 = sy(v[1]);
        const int steps = static_cast<int>(std::max(std::fabs(x1 - x0), std::fabs(y1 - y0)));
        minx = std::max(scax0, static_cast<int>(std::floor(std::min(x0, x1))) - 1);
        maxx = std::min(scax1, static_cast<int>(std::ceil(std::max(x0, x1))) + 1);
        miny = std::max(scay0, static_cast<int>(std::floor(std::min(y0, y1))) - 1);
        maxy = std::min(scay1, static_cast<int>(std::ceil(std::max(y0, y1))) + 1);
        rec[1] = 2;
        rec[4] = f2u(x0);
        rec[5] = f2u(y0);
        rec[6] = f2u(x1);
        rec[7] = f2u(y1);
        rec[8] = static_cast<std::uint32_t>(steps);
        attrs(rec, 0, v[0], fst, iip ? nullptr : &v[1]);
        attrs(rec, 1, v[1], fst, nullptr);
        rec[24] = v[0].z;
        rec[25] = f2u(static_cast<float>(static_cast<std::int64_t>(v[1].z) - static_cast<std::int64_t>(v[0].z)));
        break;
    }
    case 0: {
        const int x = static_cast<int>(sx(v[0])), y = static_cast<int>(sy(v[0]));
        minx = maxx = x;
        miny = maxy = y;
        if (x < scax0 || x > scax1 || y < scay0 || y > scay1) return;
        rec[1] = 3;
        rec[4] = static_cast<std::uint32_t>(x);
        rec[5] = static_cast<std::uint32_t>(y);
        attrs(rec, 0, v[0], fst, nullptr);
        rec[24] = v[0].z;
        break;
    }
    default:
        return;
    }
    minx = std::max(minx, 0);
    miny = std::max(miny, 0);
    maxx = std::min(maxx, 2047);
    maxy = std::min(maxy, 2047);
    if (minx > maxx || miny > maxy) return;

    Batch &b = g_batch;
    const bool zte = flags & 512u;
    const std::uint64_t key = cache.key;
    if (b.key != ~0ull && b.key != key) emit_all();
    const Range &tex = cache.tex;
    bool streamed = false;
#ifdef PS2_GL
    std::uint32_t stream_setup[kSetupWords];
    if (g_stream.active) {
        const PreOp &op = g_stream.op;
        int rect[4];
        if ((flags & 2u) && tex.overlaps(op.range.lo, op.range.hi)) {
            const std::uint32_t tw = setup[15] & 0xFFu, rows = op.rec[7] / op.rec[5];
            streamed = setup[12] == op.rec[0] && (setup[13] == op.rec[1] || (op.rec[5] <= 64 && rows <= 32)) && setup[14] == PSMCT32 && op.rec[5] == (1u << tw) && texel_rect(setup, v, count, prim, fst, rect) &&
                       rect[0] >= 0 && rect[1] >= 0 && rect[2] < static_cast<int>(op.rec[5]) && rect[3] < static_cast<int>(rows);
            if (!streamed) emit_all();
        }
        if (g_stream.active && region(setup[1], setup[2], setup[3], minx, miny, maxx, maxy).overlaps(op.range.lo, op.range.hi)) {
            emit_all();
            streamed = false;
        }
        if (streamed) {
            std::memcpy(stream_setup, setup, sizeof stream_setup);
            stream_setup[24] = 0x80000000u | ((op.rec[10] & 0x80000000u) >> 1) | op.rec[8];
            setup = stream_setup;
        }
    }
#endif
    bool shuffled = false;
#ifdef PS2_GL
    Area strip_write = {setup[1], setup[2], setup[3], minx, miny, maxx, maxy}, strip_read = {};
    const bool strip = !g_no_shuffle && prim == 6 && !streamed && shuffle_read(rec, setup, strip_write, strip_read);
    if (g_shuffle.on) {
        shuffled = strip && shuffle_join(strip_write, strip_read);
        if (!shuffled) emit_all();
    }
#endif
    if ((flags & 2u) && !streamed && !shuffled) {
        if (!b.prims.empty()) {
            batch_ranges();
            const auto written = [&](const Range &t) { return t.overlaps(b.fb_range.lo, b.fb_range.hi) || (b.zwrite && t.overlaps(b.z_range.lo, b.z_range.hi)); };
            int rect[4];
            if (written(tex)) {
                if (!texel_rect(setup, v, count, prim, fst, rect)) {
                    emit_all();
                } else {
                    const Range used = region(setup[12], setup[13], setup[14], rect[0], rect[1], rect[2], rect[3]);
                    const bool small = rect[2] - rect[0] < 64 && rect[3] - rect[1] < 64;
                    const bool cached = b.texflushes == g_texflushes && small && shares_frame(setup, b);
                    const bool frame = !cached && (shares_frame(setup, b) ? drawn_under(b, rect) : used.overlaps(b.fb_range.lo, b.fb_range.hi));
                    if (frame || (b.zwrite && used.overlaps(b.z_range.lo, b.z_range.hi))) emit_all();
                }
            }
        }
    }
#ifdef PS2_GL
    if (strip && b.prims.empty() && !shuffle_join(strip_write, strip_read)) shuffle_end();
#endif
    if (b.prims.empty()) {
        b.texflushes = g_texflushes;
        b.key = key;
        b.fbp = setup[1];
        b.fbw = setup[2];
        b.fpsm = setup[3];
        b.zbp = setup[5];
        b.zpsm = setup[6];
        b.zte = false;
        b.zwrite = false;
        b.rx1 = -2;
    }
    b.zte = b.zte || zte;
    b.zwrite = b.zwrite || (zte && !(flags & 32u));
    const std::size_t setups = b.setups.size() / kSetupWords;
    std::uint32_t setup_index;
    if (setups && ((!streamed && cache.pushed == setups) || std::memcmp(b.setups.data() + (setups - 1) * kSetupWords, setup, kSetupWords * 4) == 0)) {
        setup_index = static_cast<std::uint32_t>(setups - 1);
    } else {
        setup_index = static_cast<std::uint32_t>(setups);
        b.setups.insert(b.setups.end(), setup, setup + kSetupWords);
    }
    cache.pushed = streamed ? 0 : setup_index + 1;
    if ((flags & 2u) && !streamed) {
        if (g_batch_reads.empty() || g_batch_reads.back().lo != tex.lo || g_batch_reads.back().hi != tex.hi) {
            bool known = false;
            for (const Range &t : g_batch_reads) known = known || (t.lo <= tex.lo && tex.hi <= t.hi);
            if (!known) g_batch_reads.push_back(tex);
        }
    }
#ifdef PS2_GL
    g_clut_slots[g_clut_slot].batch = g_batch_serial;
#endif
    rec[0] = setup_index;
    rec[2] = static_cast<std::uint32_t>(minx) | (static_cast<std::uint32_t>(miny) << 16);
    rec[3] = static_cast<std::uint32_t>(maxx) | (static_cast<std::uint32_t>(maxy) << 16);
    b.prims.insert(b.prims.end(), rec, rec + kPrimWords);
    b.boxes.push_back(rec[2]);
    b.boxes.push_back(rec[3]);
    b.minx = std::min(b.minx, minx);
    b.miny = std::min(b.miny, miny);
    b.maxx = std::max(b.maxx, maxx);
    b.maxy = std::max(b.maxy, maxy);
    if (b.prims.size() >= kPrimWords * 65536) emit_all();
}

}

void image_begin(const State &s) {
    flush_image();
    Image &im = g_image;
    const std::uint64_t buf = s.bitbltbuf, pos = s.trxpos, reg = s.trxreg;
    im = Image{};
    im.dbp = static_cast<std::uint32_t>(buf >> 32) & 0x3FFFu;
    im.dbw = static_cast<std::uint32_t>(buf >> 48) & 0x3Fu;
    im.dpsm = static_cast<std::uint32_t>(buf >> 56) & 0x3Fu;
    im.dsax = static_cast<std::uint32_t>(pos >> 32) & 0x7FFu;
    im.dsay = static_cast<std::uint32_t>(pos >> 48) & 0x7FFu;
    im.rrw = static_cast<std::uint32_t>(reg) & 0xFFFu;
    im.total = im.rrw * (static_cast<std::uint32_t>(reg >> 32) & 0xFFFu);
    im.bpp = bits_per_pixel(im.dpsm);
    im.id = ++g_image_ids ? g_image_ids : ++g_image_ids;
    im.active = im.total != 0;
}

void image_data(const std::uint8_t *data, std::size_t bytes) {
    Image &im = g_image;
    if (!im.active) return;
    if (im.pending.empty() && !im.lead_bits) {
        const std::uint64_t used = queue_upload(data, bytes, 0);
        const std::size_t whole = static_cast<std::size_t>(used / 8);
        if (im.done < im.total && whole < bytes) im.pending.assign(data + whole, data + bytes);
        im.lead_bits = static_cast<std::uint32_t>(used % 8);
        finish_image_if_done();
        return;
    }
    im.pending.insert(im.pending.end(), data, data + bytes);
}

void local_copy(const State &s) {
    flush_all();
    const std::uint64_t buf = s.bitbltbuf, pos = s.trxpos, reg = s.trxreg;
    const std::uint32_t w = static_cast<std::uint32_t>(reg) & 0xFFFu, h = static_cast<std::uint32_t>(reg >> 32) & 0xFFFu;
    if (!w || !h) return;
    mark_rendered(pages(static_cast<std::uint32_t>(buf >> 32) & 0x3FFFu, static_cast<std::uint32_t>(buf >> 48) & 0x3Fu, static_cast<std::uint32_t>(buf >> 56) & 0x3Fu,
                        static_cast<int>(pos >> 32) & 0x7FF, static_cast<int>(pos >> 48) & 0x7FF, (static_cast<int>(pos >> 32) & 0x7FF) + static_cast<int>(w) - 1,
                        (static_cast<int>(pos >> 48) & 0x7FF) + static_cast<int>(h) - 1));
    const std::uint32_t read = push_params({static_cast<std::uint32_t>(buf) & 0x3FFFu, static_cast<std::uint32_t>(buf >> 16) & 0x3Fu, static_cast<std::uint32_t>(buf >> 24) & 0x3Fu,
                                            static_cast<std::uint32_t>(pos) & 0x7FFu, static_cast<std::uint32_t>(pos >> 16) & 0x7FFu, w, h});
    const std::uint32_t write = push_params({static_cast<std::uint32_t>(buf >> 32) & 0x3FFFu, static_cast<std::uint32_t>(buf >> 48) & 0x3Fu, static_cast<std::uint32_t>(buf >> 56) & 0x3Fu,
                                             static_cast<std::uint32_t>(pos >> 32) & 0x7FFu, static_cast<std::uint32_t>(pos >> 48) & 0x7FFu, w, h,
                                             static_cast<std::uint32_t>(pos >> 59) & 3u});
#ifdef PS2_GL
    const auto area = [&](int shift, std::uint64_t at) {
        const int x = static_cast<int>(at & 0x7FFu), y = static_cast<int>((at >> 16) & 0x7FFu);
        return pages(static_cast<std::uint32_t>(buf >> shift) & 0x3FFFu, static_cast<std::uint32_t>(buf >> (shift + 16)) & 0x3Fu, static_cast<std::uint32_t>(buf >> (shift + 24)) & 0x3Fu, x, y,
                     x + static_cast<int>(w) - 1, y + static_cast<int>(h) - 1);
    };
    hw::sync(area(0, pos), false);
    hw::sync(area(32, pos >> 32), true);
#endif
    dispatch_linear(kCopyRead, w * h * g_samples, read);
    dispatch_linear(kCopyWrite, w * h * g_samples, write);
}

void load_clut(std::uint64_t tex0, std::uint64_t texclut) {
    flush_image();
#ifndef PS2_GL
    if (g_clut_loads + 2 >= kClutSlots) {
        emit_all();
        submit();
    }
#endif
    const std::uint32_t psm = static_cast<std::uint32_t>(tex0 >> 20) & 0x3Fu;
    const std::uint32_t cpsm = (static_cast<std::uint32_t>(tex0 >> 51) & 0xFu) == 0 ? PSMCT32 : static_cast<std::uint32_t>(tex0 >> 51) & 0xFu;
#ifdef PS2_GL
    std::uint32_t next = 0;
#else
    const std::uint32_t next = (g_clut_slot + 1) % kClutSlots;
#endif
    const std::uint32_t tc = static_cast<std::uint32_t>(texclut);
    const std::uint32_t cbp = static_cast<std::uint32_t>(tex0 >> 37) & 0x3FFFu, csm = static_cast<std::uint32_t>(tex0 >> 55) & 1u;
    const std::uint32_t cbw = tc & 0x3Fu, cou = (tc >> 6) & 0x3Fu, cov = (tc >> 12) & 0x3FFu;
    PreOp op;
    op.clut = true;
    const std::uint32_t rec[10] = {g_clut_slot, next, cbp, cpsm, csm, static_cast<std::uint32_t>(tex0 >> 56) & 0x1Fu, (psm == PSMT8 || psm == PSMT8H) ? 1u : 0u, cbw, cou, cov};
    std::memcpy(op.rec, rec, sizeof rec);
    op.range = csm ? region(cbp, cbw, cpsm, static_cast<int>(cou * 16), static_cast<int>(cov), static_cast<int>(cou * 16 + 255), static_cast<int>(cov))
                   : region(cbp, 1, cpsm, 0, 0, 15, 15);
#ifdef PS2_GL
    if (batch_conflict(op.range, true) || (g_stream.active && g_stream.op.range.overlaps(op.range.lo, op.range.hi))) emit_all();
    const bool eight = rec[6] != 0u;
    const std::uint32_t csa = rec[5], entries = eight ? 256u : 16u;
    // What this load reads: a number for its parameters and the state of the memory behind them.
    const std::uint64_t params[2] = {static_cast<std::uint64_t>(cbp) | (static_cast<std::uint64_t>(cpsm) << 14) | (static_cast<std::uint64_t>(csm) << 20) | (static_cast<std::uint64_t>(eight) << 21) |
                                         (static_cast<std::uint64_t>(csm && eight ? csa : 0u) << 22),
                                     csm ? static_cast<std::uint64_t>(cbw) | (static_cast<std::uint64_t>(cou) << 8) | (static_cast<std::uint64_t>(cov) << 16) : 0ull};
    const std::uint64_t version = version_of(op.range);
    static std::unordered_map<std::uint64_t, std::vector<ClutOrigin>> known;
    if (known.size() > 8192) known.clear();
    std::vector<ClutOrigin> &same = known[params[0] ^ (params[1] * 0x9E3779B97F4A7C15ull)];
    ClutOrigin *origin = nullptr;
    for (ClutOrigin &o : same)
        if (o.params[0] == params[0] && o.params[1] == params[1]) origin = &o;
    if (!origin) {
        same.push_back({{params[0], params[1]}, version, 0});
        origin = &same.back();
    }
    if (!origin->content || origin->version != version) {
        origin->version = version;
        origin->content = (g_clut_content += 64);
    }
    ClutState state = g_clut_state;
    const std::uint32_t first_chunk = csm ? csa : eight ? 0u : csa & 15u;
    for (std::uint32_t c = 0; c < entries / 16; ++c) state.chunk[(first_chunk + c) % kChunks] = origin->content + c;
    if (std::memcmp(state.chunk, g_clut_state.chunk, sizeof state.chunk) == 0) return;
    const std::uint64_t hash = clut_hash(state);
    const auto [from, to] = g_clut_index.equal_range(hash);
    for (auto it = from; it != to; ++it)
        if (std::memcmp(g_clut_slots[it->second].state.chunk, state.chunk, sizeof state.chunk) == 0) {
            g_clut_slot = it->second;
            g_clut_state = g_clut_slots[g_clut_slot].state;
            return;
        }
    next = g_clut_next;
    if (next == g_clut_slot) next = (next + 1) % kClutSlots;
    g_clut_next = (next + 1) % kClutSlots;
    bool held = false;
    for (const std::uint32_t h : g_clut_state.home) held = held || h == next;
    if (held || g_clut_slots[next].batch == g_batch_serial || g_clut_slots[next].group == g_clut_group) emit_all();
    if (held) std::fill(std::begin(g_clut_state.home), std::end(g_clut_state.home), g_clut_slot);
    state = g_clut_state;
    for (std::uint32_t c = 0; c < entries / 16; ++c) {
        state.chunk[(first_chunk + c) % kChunks] = origin->content + c;
        state.home[(first_chunk + c) % kChunks] = next;
    }
    ClutSlot &slot = g_clut_slots[next];
    if (slot.serial) {
        const auto [a, b] = g_clut_index.equal_range(clut_hash(slot.state));
        for (auto it = a; it != b; ++it)
            if (it->second == next) {
                g_clut_index.erase(it);
                break;
            }
    }
    slot = ClutSlot{state, g_clut_group, ++g_clut_serial, 0, g_clut_group_size++};
    g_clut_index.emplace(hash, next);
    std::uint32_t words[kClutRecord] = {};
    std::memcpy(words, rec, sizeof rec);
    words[1] = next;
    // A chunk loaded by the same dispatch is read from memory again, the others are copied.
    for (std::uint32_t c = 0; c < kChunks; ++c) {
        const ClutSlot &home = g_clut_slots[state.home[c]];
        words[12 + c] = home.serial && home.group == g_clut_group ? 0x80000000u | home.record : state.home[c];
    }
    op.image = static_cast<std::uint32_t>(g_clut_records.size() / kClutRecord);
    g_clut_records.insert(g_clut_records.end(), words, words + kClutRecord);
    g_pre.push_back(op);
    g_clut_state = state;
    g_clut_slot = next;
#else
    queue_pre(op);
    g_clut_slot = next;
#endif
    ++g_clut_loads;
}

void texflush() { ++g_texflushes; }

void flush() {
    if (g_mode == Mode::off) return;
    flush_all();
    submit();
}

void wait_idle() {
    flush_all();
    submit();
#ifndef PS2_GL
    bool done = false;
    WGPUQueueWorkDoneCallbackInfo cb = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void *flag, void *) { *static_cast<bool *>(flag) = true; };
    cb.userdata1 = &done;
    wgpuQueueOnSubmittedWorkDone(g_queue, cb);
    wait_until(done);
#else
    gl::pFinish();
    pump();
#endif
}

struct PendingDownload {
    WGPUBuffer buffer = nullptr;
    std::uint64_t capacity = 0;
    std::uint8_t *memory = nullptr;
    std::uint32_t offset = 0, bytes = 0, serial = 0;
    bool busy = false, ready = false;
} g_pending;

void collect_download() {
    if (!g_pending.busy || !g_pending.ready) return;
    const void *mapped = wgpuBufferGetConstMappedRange(g_pending.buffer, 0, g_pending.bytes);
    if (mapped) std::memcpy(g_pending.memory + g_pending.offset, mapped, g_pending.bytes);
    wgpuBufferUnmap(g_pending.buffer);
    g_pending.busy = g_pending.ready = false;
}

bool download_async(std::uint8_t *memory, std::uint32_t offset, std::uint32_t bytes, std::uint32_t serial) {
    collect_download();
    if (g_pending.busy) return false;
    if (g_pending.capacity < bytes) {
        if (g_pending.buffer) wgpuBufferRelease(g_pending.buffer);
        g_pending.capacity = bytes;
        g_pending.buffer = make_buffer(bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    }
    flush_all();
#ifdef PS2_GL
    hw::sync_all(false);
#endif
    if (g_samples != 1) dispatch_linear(kResolve, bytes / 4, push_params({offset / 4}));
    submit();
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(enc, g_samples == 1 ? g_vram : g_scratch, offset, g_pending.buffer, 0, bytes);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuQueueSubmit(g_queue, 1, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    g_pending.memory = memory;
    g_pending.offset = offset;
    g_pending.bytes = bytes;
    g_pending.serial = serial;
    g_pending.busy = true;
    WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *, void *) {
        if (status == WGPUMapAsyncStatus_Success) g_pending.ready = true;
        else g_pending.busy = false;
    };
    wgpuBufferMapAsync(g_pending.buffer, WGPUMapMode_Read, 0, bytes, cb);
    return true;
}

bool finish_download(std::uint32_t serial) {
    if (!g_pending.busy || g_pending.serial != serial) return false;
    while (g_pending.busy && !g_pending.ready) pump();
    const bool done = g_pending.ready;
    collect_download();
    return done;
}

void download(std::uint8_t *memory, std::uint32_t offset, std::uint32_t bytes) {
    flush_all();
#ifdef PS2_GL
    hw::sync_all(false);
#endif
    if (g_samples == 1) {
        submit();
        read_back(g_vram, bytes, memory + offset, offset);
        return;
    }
    dispatch_linear(kResolve, bytes / 4, push_params({offset / 4}));
    submit();
    read_back(g_scratch, bytes, memory + offset, offset);
}

void read_state(std::vector<std::uint32_t> &vram, std::uint32_t &scale, std::vector<std::uint32_t> &clut) {
    flush_all();
#ifdef PS2_GL
    hw::sync_all(false);
#endif
    submit();
    scale = g_sx == g_sy ? g_sx : g_sx | (g_sy << 8);
    vram.resize(static_cast<std::size_t>(kMemorySize / 4) * g_samples);
    read_back(g_vram, vram.size() * 4, vram.data());
    clut.resize(kClutEntries);
    read_back(g_clut, kClutEntries * 4, clut.data(), static_cast<std::uint64_t>(g_clut_slot) * kClutEntries * 4);
}

void write_state(const std::vector<std::uint32_t> &vram, std::uint32_t scale, const std::vector<std::uint32_t> &clut) {
#ifdef PS2_GL
    flush_all();
    hw::sync_all(true);
#endif
    wait_idle();
    const std::size_t words = kMemorySize / 4;
    const std::uint32_t from = scale < 256 ? scale * scale : (scale & 0xFFu) * (scale >> 8), to = g_samples;
    std::fill(std::begin(g_rendered), std::end(g_rendered), from == to && to > 1);
    if (from == to && vram.size() == words * to) {
        wgpuQueueWriteBuffer(g_queue, g_vram, 0, vram.data(), vram.size() * 4);
    } else {
        std::vector<std::uint32_t> layers(words * to);
        for (std::size_t w = 0; w < words; ++w)
            for (std::uint32_t k = 0; k < to; ++k) layers[w * to + k] = vram[w * from];
        wgpuQueueWriteBuffer(g_queue, g_vram, 0, layers.data(), layers.size() * 4);
    }
    #ifdef PS2_GL
    touch(Range{0, kMemorySize});
    // The slot now holds something no recorded load produced.
    g_clut_index.clear();
    for (ClutSlot &s : g_clut_slots) s = ClutSlot{};
    for (std::uint32_t c = 0; c < kChunks; ++c) {
        g_clut_state.chunk[c] = (g_clut_content += 64);
        g_clut_state.home[c] = g_clut_slot;
    }
    g_clut_slots[g_clut_slot].state = g_clut_state;
    g_clut_slots[g_clut_slot].serial = ++g_clut_serial;
    g_clut_index.emplace(clut_hash(g_clut_state), g_clut_slot);
#endif
    if (clut.size() >= kClutEntries) wgpuQueueWriteBuffer(g_queue, g_clut, static_cast<std::uint64_t>(g_clut_slot) * kClutEntries * 4, clut.data(), kClutEntries * 4);
    wait_idle();
}

void stats() {
    if (g_mode == Mode::off) return;
    std::fprintf(stderr, "[gpu] %llu submits, dispatches:", static_cast<unsigned long long>(g_submits));
    for (int i = 0; i < kPipelines; ++i) std::fprintf(stderr, " %s %llu", kEntryPoints[i], static_cast<unsigned long long>(g_dispatches[i]));
    std::fprintf(stderr, "\n");
#ifdef PS2_GL
    hw::stats();
    if (std::getenv("PS2_LIST_SHADERS"))
        for (const VariantProgram &v : g_variants) {
            const Variant &k = v.key;
            std::fprintf(stderr, "[variant] %llu {0x%X, 0x%X, 0x%X, 0x%X, 0x%X, 0x%X, 0x%X, %u, %u},\n", static_cast<unsigned long long>(v.used), k.flags_mask, k.flags, k.modes_mask, k.modes, k.fpsm, k.zpsm, k.tpsm, k.source, k.kind);
        }
    if (std::getenv("PS2_GPU_TIME")) {
        std::fprintf(stderr, "[gpu] time, ms:");
        for (int i = 0; i < kPipelines; ++i) std::fprintf(stderr, " %s %.0f", kEntryPoints[i], g_kind_ms[i]);
        std::fprintf(stderr, "\n");
    }
#endif
}

#ifndef PS2_GL
void configure_surface() {
    WGPUSurfaceConfiguration config = WGPU_SURFACE_CONFIGURATION_INIT;
    config.device = g_device;
    config.format = g_surface_format;
    config.usage = WGPUTextureUsage_RenderAttachment;
    config.width = std::max(g_surface_width, 1u);
    config.height = std::max(g_surface_height, 1u);
    config.presentMode = g_present_mode;
    config.alphaMode = WGPUCompositeAlphaMode_Auto;
    wgpuSurfaceConfigure(g_surface, &config);
}

bool attach_surface(const SurfaceTarget &target) {
    if (g_mode != Mode::primary || !g_device) return false;
    WGPUSurfaceDescriptor sd = WGPU_SURFACE_DESCRIPTOR_INIT;
#ifdef __EMSCRIPTEN__
    WGPUEmscriptenSurfaceSourceCanvasHTMLSelector canvas = WGPU_EMSCRIPTEN_SURFACE_SOURCE_CANVAS_HTML_SELECTOR_INIT;
    canvas.selector = view(target.selector ? target.selector : "#canvas");
    sd.nextInChain = &canvas.chain;
#else
    WGPUSurfaceSourceXlibWindow xlib = WGPU_SURFACE_SOURCE_XLIB_WINDOW_INIT;
    WGPUSurfaceSourceWaylandSurface wayland = WGPU_SURFACE_SOURCE_WAYLAND_SURFACE_INIT;
    WGPUSurfaceSourceMetalLayer metal = WGPU_SURFACE_SOURCE_METAL_LAYER_INIT;
    if (target.kind == SurfaceTarget::Metal) {
        metal.layer = target.surface;
        sd.nextInChain = &metal.chain;
    } else if (target.kind == SurfaceTarget::X11) {
        xlib.display = target.display;
        xlib.window = target.window;
        sd.nextInChain = &xlib.chain;
    } else if (target.kind == SurfaceTarget::Wayland) {
        wayland.display = target.display;
        wayland.surface = target.surface;
        sd.nextInChain = &wayland.chain;
    } else {
        return false;
    }
#endif
    g_surface = wgpuInstanceCreateSurface(g_instance, &sd);
    if (!g_surface) return false;
    WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
    if (wgpuSurfaceGetCapabilities(g_surface, g_adapter, &caps) != WGPUStatus_Success || !caps.formatCount) {
        wgpuSurfaceRelease(g_surface);
        g_surface = nullptr;
        return false;
    }
    g_surface_format = caps.formats[0];
    for (std::size_t i = 0; i < caps.formatCount; ++i)
        if (caps.formats[i] == WGPUTextureFormat_BGRA8Unorm || caps.formats[i] == WGPUTextureFormat_RGBA8Unorm) {
            g_surface_format = caps.formats[i];
            break;
        }
    g_present_mode = WGPUPresentMode_Fifo;
    for (const WGPUPresentMode wanted : {WGPUPresentMode_Immediate, WGPUPresentMode_Mailbox})
        for (std::size_t i = 0; i < caps.presentModeCount; ++i)
            if (caps.presentModes[i] == wanted) g_present_mode = wanted;
    wgpuSurfaceCapabilitiesFreeMembers(caps);
    g_surface_width = target.width;
    g_surface_height = target.height;
    configure_surface();

    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = view(kBlitShader);
    WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    md.nextInChain = &source.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(g_device, &md);
    WGPUBindGroupLayoutEntry le[2] = {WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT};
    le[0].binding = 0;
    le[0].visibility = WGPUShaderStage_Fragment;
    le[0].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    le[1].binding = 1;
    le[1].visibility = WGPUShaderStage_Fragment;
    le[1].buffer.type = WGPUBufferBindingType_Uniform;
    WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    ld.entryCount = 2;
    ld.entries = le;
    WGPUBindGroupLayout layout = wgpuDeviceCreateBindGroupLayout(g_device, &ld);
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &layout;
    WGPUPipelineLayout pipeline_layout = wgpuDeviceCreatePipelineLayout(g_device, &pld);
    WGPUColorTargetState color = WGPU_COLOR_TARGET_STATE_INIT;
    color.format = g_surface_format;
    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = module;
    fragment.entryPoint = view("fs");
    fragment.targetCount = 1;
    fragment.targets = &color;
    WGPURenderPipelineDescriptor rd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    rd.layout = pipeline_layout;
    rd.vertex.module = module;
    rd.vertex.entryPoint = view("vs");
    rd.fragment = &fragment;
    g_blit = wgpuDeviceCreateRenderPipeline(g_device, &rd);
    wgpuShaderModuleRelease(module);
    wgpuPipelineLayoutRelease(pipeline_layout);
    g_blit_params = make_buffer(32, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    WGPUBindGroupEntry be[2] = {WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT};
    be[0].binding = 0;
    be[0].buffer = g_scratch;
    be[0].size = WGPU_WHOLE_SIZE;
    be[1].binding = 1;
    be[1].buffer = g_blit_params;
    be[1].size = 32;
    WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bd.layout = layout;
    bd.entryCount = 2;
    bd.entries = be;
    g_blit_group = wgpuDeviceCreateBindGroup(g_device, &bd);
    wgpuBindGroupLayoutRelease(layout);
    return g_blit != nullptr;
}

void resize_surface(std::uint32_t width, std::uint32_t height) {
    if (!g_surface || (width == g_surface_width && height == g_surface_height)) return;
    g_surface_width = width;
    g_surface_height = height;
    configure_surface();
}

#else
bool attach_surface(const SurfaceTarget &target) {
    if (g_mode != Mode::primary || target.kind != SurfaceTarget::GL || !g_options.gl_swap) return false;
    g_blit = gl::build({{gl::kVertex, std::string("#define VERTEX\n") + kBlitShader}, {gl::kFragment, kBlitShader}}, "blit");
    if (!g_blit) return false;
    g_bars = gl::build({{gl::kCompute, std::string("#define BARS\n") + kBlitShader}}, "bars");
    for (int i = 0; i < 3; ++i) {
        g_lit[i] = make_buffer(4, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
        if (const void *seen = g_staging.map ? map_for_good(g_lit[i]) : nullptr) g_lit_seen[i] = static_cast<const volatile std::uint32_t *>(seen);
    }
    gl::pGenVertexArrays(1, &g_vao);
    g_blit_params = make_buffer(48, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    g_surface_width = target.width;
    g_surface_height = target.height;
    g_surface = true;
    return true;
}

void resize_surface(std::uint32_t width, std::uint32_t height) {
    g_surface_width = width;
    g_surface_height = height;
}

#endif
bool has_surface() { return static_cast<bool>(g_surface); }

bool present(const DisplaySource &src, bool behind) {
    if (!g_surface) return false;
#ifdef PS2_GL
    // Each picture on the screen waits its turn there. The game keeps one up for several screens; when the drawing
    // is late, showing it again would only hold up the next one. In play and cutscenes the game swaps two frames, so the
    // same one is the same picture, and waiting for the screen with it takes time from drawing the next.
    static DisplaySource last_source{};
    static std::chrono::steady_clock::time_point shown_at{};
    static const bool every = std::getenv("PS2_SHOW_ALL") != nullptr;
    const auto now = std::chrono::steady_clock::now();
    const bool repeat = behind || (g_options.frame_limited && g_options.frame_interval > 1 && !src.halved);
    if (repeat && !every && std::memcmp(&last_source, &src, sizeof src) == 0 && now - shown_at < std::chrono::milliseconds(150)) {
        ++g_times.skipped;
        return true;
    }
    last_source = src;
    shown_at = now;
    ++g_times.shown;
#endif
    flush_all();
    const std::uint32_t current = field_base(g_field), previous = field_base(g_field + 1);
    static const bool weave_off = std::getenv("PS2_NO_DEINTERLACE") != nullptr;
    const bool blend = src.halved && g_have_previous && g_last_width == src.width && g_last_height == src.height && !weave_off;
#ifdef PS2_GL
    hw::sync(pages(src.fbp, src.fbw, src.psm, static_cast<int>(src.dbx), static_cast<int>(src.dby), static_cast<int>(src.dbx + src.width) - 1, static_cast<int>(src.dby + src.height) - 1), false);
#endif
    const std::uint32_t param = push_params({src.fbp, src.fbw, src.psm, src.dbx, src.dby, src.width, src.height, src.halved ? 1u : 0u, current});
    g_commands.push_back({kDisplay, (src.width * g_sx + 7) / 8, (src.height * g_sy + 7) / 8, param});
#ifdef PS2_GL
    g_view_wide = wide_view();
#else
    g_view_wide = g_options.widescreen;
#endif
    const float sw = static_cast<float>(g_surface_width), sh = static_cast<float>(g_surface_height);
    const float aspect = g_view_wide ? 16.0f / 9.0f : 4.0f / 3.0f;
    const float vw = std::min(sw, sh * aspect), vh = vw / aspect;
    const std::uint32_t blit[8] = {src.width * g_sx, src.height * g_sy, current, previous, blend ? 1u : 0u, static_cast<std::uint32_t>(vw), static_cast<std::uint32_t>(vh), ps2::video_options()};
#ifdef PS2_GL
    std::uint32_t gl_blit[12] = {};
    std::memcpy(gl_blit, blit, sizeof blit);
    const bool cut = g_view_wide && !g_options.game_wide;
    const float crop = cut ? 0.75f : 1.0f, top = cut && g_menu_hold ? 0.25f : (1.0f - crop) * 0.5f;
    std::memcpy(gl_blit + 8, &top, 4);
    std::memcpy(gl_blit + 9, &crop, 4);
    gl_blit[10] = cut && g_text_hold && !g_menu_hold ? 1u : 0u;
    wgpuQueueWriteBuffer(g_queue, g_blit_params, 0, gl_blit, sizeof gl_blit);
#else
    wgpuQueueWriteBuffer(g_queue, g_blit_params, 0, blit, sizeof blit);
#endif
    ++g_field;
    g_have_previous = true;
    g_last_width = src.width;
    g_last_height = src.height;
#ifndef PS2_GL
    WGPUSurfaceTexture st = WGPU_SURFACE_TEXTURE_INIT;
    wgpuSurfaceGetCurrentTexture(g_surface, &st);
    if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal && st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        if (st.texture) wgpuTextureRelease(st.texture);
        submit();
        configure_surface();
        return true;
    }
    WGPUTextureView target = wgpuTextureCreateView(st.texture, nullptr);
    submit(target);
#ifndef __EMSCRIPTEN__
    wgpuSurfacePresent(g_surface);
#endif
    wgpuTextureViewRelease(target);
    wgpuTextureRelease(st.texture);
#else
    submit(true);
    // PS2_SHOT=<file>,<n>: the screen as it is shown the nth time, as a PPM
    static const char *const shot = std::getenv("PS2_SHOT");
    static std::uint64_t shown = 0;
    if (shot && std::strchr(shot, ',') && ++shown == std::strtoull(std::strchr(shot, ',') + 1, nullptr, 10)) {
        std::vector<std::uint8_t> px(static_cast<std::size_t>(g_surface_width) * g_surface_height * 4);
        gl::pReadPixels(0, 0, static_cast<int>(g_surface_width), static_cast<int>(g_surface_height), 0x1908, 0x1401, px.data());
        if (std::FILE *out = std::fopen(std::string(shot, static_cast<std::size_t>(std::strchr(shot, ',') - shot)).c_str(), "wb")) {
            std::fprintf(out, "P6\n%u %u\n255\n", g_surface_width, g_surface_height);
            for (std::uint32_t y = g_surface_height; y-- > 0;)
                for (std::uint32_t x = 0; x < g_surface_width; ++x) std::fwrite(&px[(static_cast<std::size_t>(y) * g_surface_width + x) * 4], 1, 3, out);
            std::fclose(out);
        }
    }
    const auto swap_start = std::chrono::steady_clock::now();
    g_options.gl_swap();
    if (g_times.screens) g_times.swap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - swap_start).count();
    after_screen();
#endif
    return true;
}

double busy_ms() {
    if (!g_measured) return 0.0;
    return static_cast<double>(g_measured_ns) / static_cast<double>(g_measured) * static_cast<double>(g_total_passes) / 1e6;
}

struct Copy {
    WGPUBuffer buffer = nullptr;
    std::uint64_t size = 0, order = 0;
    std::uint32_t width = 0, height = 0;
    bool busy = false, ready = false;
};
Copy g_copies[3];
std::uint64_t g_copy_order = 0;

bool display_async(const DisplaySource &src, std::vector<std::uint32_t> &rgba, std::uint32_t &width, std::uint32_t &height) {
#ifdef __EMSCRIPTEN__
    wgpuInstanceProcessEvents(g_instance);
#else
    wgpuDevicePoll(g_device, false, nullptr);
#endif
    Copy *newest = nullptr;
    for (Copy &c : g_copies)
        if (c.ready && (!newest || c.order > newest->order)) newest = &c;
    if (newest) {
        const std::uint64_t bytes = static_cast<std::uint64_t>(newest->width) * newest->height * 4;
        const void *mapped = wgpuBufferGetConstMappedRange(newest->buffer, 0, bytes);
        if (mapped) {
            rgba.resize(static_cast<std::size_t>(newest->width) * newest->height);
            std::memcpy(rgba.data(), mapped, bytes);
            width = newest->width;
            height = newest->height;
        }
        for (Copy &c : g_copies)
            if (c.ready && c.order <= newest->order) {
                wgpuBufferUnmap(c.buffer);
                c.ready = c.busy = false;
            }
        if (!mapped) newest = nullptr;
    }
    Copy *slot = nullptr;
    for (Copy &c : g_copies)
        if (!c.busy) slot = &c;
    if (slot) {
        const std::uint64_t bytes = static_cast<std::uint64_t>(src.width) * src.height * g_samples * 4;
        if (slot->size < bytes) {
            if (slot->buffer) wgpuBufferRelease(slot->buffer);
            slot->size = bytes;
            slot->buffer = make_buffer(bytes, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
        }
        flush_all();
#ifdef PS2_GL
    hw::sync(pages(src.fbp, src.fbw, src.psm, static_cast<int>(src.dbx), static_cast<int>(src.dby), static_cast<int>(src.dbx + src.width) - 1, static_cast<int>(src.dby + src.height) - 1), false);
#endif
        const std::uint32_t param = push_params({src.fbp, src.fbw, src.psm, src.dbx, src.dby, src.width, src.height, src.halved ? 1u : 0u});
        g_commands.push_back({kDisplay, (src.width * g_sx + 7) / 8, (src.height * g_sy + 7) / 8, param});
        submit();
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g_device, nullptr);
        wgpuCommandEncoderCopyBufferToBuffer(enc, g_scratch, 0, slot->buffer, 0, bytes);
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuQueueSubmit(g_queue, 1, &cmd);
        wgpuCommandBufferRelease(cmd);
        wgpuCommandEncoderRelease(enc);
        slot->busy = true;
        slot->order = ++g_copy_order;
        slot->width = src.width * g_sx;
        slot->height = src.height * g_sy;
        WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        cb.mode = WGPUCallbackMode_AllowProcessEvents;
        cb.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void *copy, void *) {
            Copy &c = *static_cast<Copy *>(copy);
            if (status == WGPUMapAsyncStatus_Success) c.ready = true;
            else c.busy = false;
        };
        cb.userdata1 = slot;
        wgpuBufferMapAsync(slot->buffer, WGPUMapMode_Read, 0, bytes, cb);
    }
    return newest != nullptr;
}

bool display(const DisplaySource &src, std::vector<std::uint32_t> &rgba, std::uint32_t &width, std::uint32_t &height) {
    flush_all();
#ifdef PS2_GL
    hw::sync(pages(src.fbp, src.fbw, src.psm, static_cast<int>(src.dbx), static_cast<int>(src.dby), static_cast<int>(src.dbx + src.width) - 1, static_cast<int>(src.dby + src.height) - 1), false);
#endif
    const std::uint32_t param = push_params({src.fbp, src.fbw, src.psm, src.dbx, src.dby, src.width, src.height, src.halved ? 1u : 0u});
    g_commands.push_back({kDisplay, (src.width * g_sx + 7) / 8, (src.height * g_sy + 7) / 8, param});
    submit();
    width = src.width * g_sx;
    height = src.height * g_sy;
    rgba.resize(static_cast<std::size_t>(width) * height);
    read_back(g_scratch, rgba.size() * 4, rgba.data());
    return true;
}

}
