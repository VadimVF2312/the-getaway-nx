// OpenGL compute version of gs.wgsl. The host prepends the #version line, one ENTRY_<name>
// define and the sample grid of a pixel: SX by SY samples.
#define SN (SX * SY)

// A raster program can be built for what all setups of a batch have in common; these are then constants.
#ifndef K_FLAGS_MASK
#define K_FLAGS_MASK 0u
#define K_FLAGS 0u
#define K_MODES_MASK 0u
#define K_MODES 0u
#endif
#ifdef K_FPSM
#define FPSM K_FPSM
#define ZPSM(v) K_ZPSM
#else
#define FPSM s_fpsm
#define ZPSM(v) v
#endif
#ifdef K_TPSM
#define TPSM K_TPSM
#else
#define TPSM s_tpsm
#endif
#ifdef K_KIND
#define KIND(v) K_KIND
#else
#define KIND(v) v
#endif
// 0: textures come from memory, 1: decoded, 2: any, 3: from the data of an upload
#ifndef K_SOURCE
#define K_SOURCE 2
#endif

layout(std430, binding = 0) buffer Vram { uint vram[]; };
layout(std430, binding = 1) readonly buffer Tables { uint tables[]; };
layout(std140, binding = 2) uniform Params { uvec4 params[16]; };
layout(std430, binding = 3) readonly buffer Data { uint data[]; };
layout(std430, binding = 4) buffer Clut { uint clut[]; };
layout(std430, binding = 5) buffer Scratch { uint scratch[]; };
layout(std430, binding = 6) readonly buffer Cache { uint cache[]; };
layout(std430, binding = 7) buffer Decoded { uint decoded[]; };

const uint T_OFF32 = 0u, T_OFFZ32 = 2048u, T_OFF16 = 4096u, T_OFF16S = 8192u;
const uint T_OFFZ16 = 12288u, T_OFFZ16S = 16384u, T_OFF8 = 20480u, T_OFF4 = 28672u;
const uint CLUT_ENTRIES = 512u;

uint prm(uint i) { return params[i >> 2u][i & 3u]; }

struct Loc { uint word, shift, mask; };
struct Fmt { uint base, per_row, table, bits, mask; };

Fmt fmt_of(uint psm, uint bp, uint bw) {
    uint pws = 6u, phs = 5u, table = T_OFF32, amask = 0u, nbit = 0u, fixed_shift = 0u, mask = 0xFFFFFFFFu;
    switch (psm) {
    case 0x30u: table = T_OFFZ32; break;
    case 0x31u: table = T_OFFZ32; mask = 0xFFFFFFu; break;
    case 0x01u: mask = 0xFFFFFFu; break;
    case 0x02u: phs = 6u; table = T_OFF16; amask = 2u; mask = 0xFFFFu; break;
    case 0x0Au: phs = 6u; table = T_OFF16S; amask = 2u; mask = 0xFFFFu; break;
    case 0x32u: phs = 6u; table = T_OFFZ16; amask = 2u; mask = 0xFFFFu; break;
    case 0x3Au: phs = 6u; table = T_OFFZ16S; amask = 2u; mask = 0xFFFFu; break;
    case 0x13u: pws = 7u; phs = 6u; table = T_OFF8; amask = 3u; mask = 0xFFu; break;
    case 0x14u: pws = 7u; phs = 7u; table = T_OFF4; amask = 3u; nbit = 1u; mask = 0xFu; break;
    case 0x1Bu: fixed_shift = 24u; mask = 0xFFu; break;
    case 0x24u: fixed_shift = 24u; mask = 0xFu; break;
    case 0x2Cu: fixed_shift = 28u; mask = 0xFu; break;
    default: break;
    }
    return Fmt(bp * 256u, max(1u, (bw * 64u) >> pws), table, pws | (phs << 4u) | (amask << 8u) | (nbit << 10u) | (fixed_shift << 11u), mask);
}

Loc addr(Fmt f, uint x, uint y) {
    uint pws = f.bits & 15u, phs = (f.bits >> 4u) & 15u, amask = (f.bits >> 8u) & 3u, nbit = (f.bits >> 10u) & 1u;
    uint n = tables[f.table + ((y & ((1u << phs) - 1u)) << pws) + (x & ((1u << pws) - 1u))];
    uint a = f.base + ((x >> pws) + (y >> phs) * f.per_row) * 8192u + (n >> nbit);
    return Loc((a & 0x3FFFFFu) >> 2u, (f.bits >> 11u) + (a & amask) * 8u + (n & nbit) * 4u, f.mask);
}

Loc locate(uint psm, uint bp, uint bw, uint x, uint y) { return addr(fmt_of(psm, bp, bw), x, y); }

uint load_at(Loc l, uint k) { return (vram[l.word * uint(SN) + k] >> l.shift) & l.mask; }

void store(Loc l, uint k, uint value) {
    uint w = l.word * uint(SN) + k;
    if (l.mask == 0xFFFFFFFFu) {
        vram[w] = value;
        return;
    }
    // Every pixel of these formats has its own word.
    if (l.mask == 0xFFFFFFu) {
        vram[w] = (vram[w] & 0xFF000000u) | (value & 0xFFFFFFu);
        return;
    }
    atomicAnd(vram[w], ~(l.mask << l.shift));
    atomicOr(vram[w], (value & l.mask) << l.shift);
}

#if !defined(HARDWARE) && !defined(ENTRY_hw_cover) && !defined(ENTRY_hw_load)
uint linear_id() { return gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 65536u; }
#endif

#ifdef ENTRY_upload
layout(local_size_x = 64) in;

uint bits_at(uint offset, uint bit, uint count, bool cached) {
    uint w = offset + bit / 32u, s = bit % 32u;
    uint v = (cached ? cache[w] : data[w]) >> s;
    if (s + count > 32u) v |= (cached ? cache[w + 1u] : data[w + 1u]) << (32u - s);
    return count == 32u ? v : v & ((1u << count) - 1u);
}

void main() {
    uint i = linear_id();
    if (i >= prm(2u)) return;
    uint records = prm(0u), lo = 0u, hi = prm(1u);
    while (hi - lo > 1u) {
        uint mid = (lo + hi) / 2u;
        if (data[records + mid * 12u + 11u] <= i) lo = mid;
        else hi = mid;
    }
    uint r = records + lo * 12u;
    uint k = i - data[r + 11u], rrw = data[r + 5u], p = data[r + 6u] + k;
    uint x = (data[r + 3u] + p % rrw) & 0x7FFu, y = (data[r + 4u] + p / rrw) & 0x7FFu;
    uint bpp = data[r + 10u] & 0xFFu;
    uint v = bits_at(data[r + 8u], data[r + 9u] + k * bpp, bpp, (data[r + 10u] & 0x80000000u) != 0u);
    Loc l = locate(data[r + 2u], data[r], data[r + 1u], x, y);
    for (uint n = 0u; n < uint(SN); ++n) store(l, n, v);
}
#endif

#ifdef ENTRY_upload_pages
// Images kept in the layout of the memory: chunks of 512 words, each with where it goes and where it comes from.
layout(local_size_x = 64) in;
void main() {
    uint i = linear_id();
    if (i >= prm(1u)) return;
    uint at = prm(0u) + (i >> 9u) * 2u, k = i & 511u;
    uint word = ((data[at] + k) & 0xFFFFFu) * uint(SN), value = cache[data[at + 1u] + k];
    for (uint n = 0u; n < uint(SN); ++n) vram[word + n] = value;
}
#endif

#ifdef ENTRY_shuffle
// Strips of eight 16-bit columns, sixteen apart, copied from other columns of the same or another format.
layout(local_size_x = 8, local_size_y = 8) in;
void main() {
    uint x = prm(3u) + gl_WorkGroupID.x * 16u + gl_LocalInvocationID.x, row = gl_GlobalInvocationID.y;
    if (row >= prm(6u)) return;
    uint y = prm(4u) + row;
    Loc to = locate(prm(2u), prm(0u), prm(1u), x, y);
    Loc from = locate(prm(9u), prm(7u), prm(8u), uint(int(x) + int(prm(10u))), uint(int(y) + int(prm(11u))));
    uint change = (~prm(5u) & 0xFFFFu) << to.shift; // the other half of the word is nobody's to write
    for (uint n = 0u; n < uint(SN); ++n) {
        uint word = to.word * uint(SN) + n;
        vram[word] = (vram[word] & ~change) | ((load_at(from, n) << to.shift) & change);
    }
}
#endif

#ifdef ENTRY_copy_read
layout(local_size_x = 64) in;
void main() {
    uint i = linear_id(), w = prm(5u), n = uint(SN);
    if (i >= w * prm(6u) * n) return;
    uint pixel = i / n;
    scratch[i] = load_at(locate(prm(2u), prm(0u), prm(1u), (prm(3u) + pixel % w) & 0x7FFu, (prm(4u) + pixel / w) & 0x7FFu), i % n);
}
#endif

#ifdef ENTRY_copy_write
layout(local_size_x = 64) in;
void main() {
    uint i = linear_id(), w = prm(5u), h = prm(6u), n = uint(SN);
    if (i >= w * h * n) return;
    uint dir = prm(7u), k = i % n, x = (i / n) % w, y = (i / n) / w;
    uint sx = (dir & 1u) != 0u ? w - 1u - x : x, sy = (dir & 2u) != 0u ? h - 1u - y : y;
    store(locate(prm(2u), prm(0u), prm(1u), (prm(3u) + x) & 0x7FFu, (prm(4u) + y) & 0x7FFu), k, scratch[(sy * w + sx) * n + k]);
}
#endif

#ifdef ENTRY_load_clut
// Two groups of 256 entries for each load. Every 16-entry chunk of the new slot comes from memory,
// through the record of the load that wrote it, or from an older slot.
layout(local_size_x = 256) in;
void main() {
    uint e = gl_WorkGroupID.x * 256u + gl_LocalInvocationIndex;
    uint at = prm(0u) + gl_WorkGroupID.y * 44u;
    uint dst = data[at + 1u] * CLUT_ENTRIES + e, source = data[at + 12u + (e >> 4u)];
    if ((source & 0x80000000u) == 0u) {
        clut[dst] = clut[source * CLUT_ENTRIES + e];
        return;
    }
    uint r = prm(0u) + (source & 0x7FFFFFFFu) * 44u;
    uint cbp = data[r + 2u], cpsm = data[r + 3u];
    if (data[r + 4u] != 0u) {
        uint k = (e - data[r + 5u] * 16u) & 511u;
        clut[dst] = load_at(locate(cpsm, cbp, data[r + 7u], data[r + 8u] * 16u + k, data[r + 9u]), 0u);
    } else if (data[r + 6u] != 0u) {
        uint j = (e & ~0x18u) | ((e & 0x08u) << 1u) | ((e & 0x10u) >> 1u);
        clut[dst] = load_at(locate(cpsm, cbp, 1u, j & 15u, j >> 4u), 0u);
    } else {
        clut[dst] = load_at(locate(cpsm, cbp, 1u, e & 7u, (e & 15u) >> 3u), 0u);
    }
}
#endif

#ifdef ENTRY_display
layout(local_size_x = 8, local_size_y = 8) in;
void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    uint w = prm(5u) * uint(SX), h = prm(6u) * uint(SY), psm = prm(2u);
    if (gid.x >= w || gid.y >= h) return;
    uint sy = prm(7u) != 0u ? gid.y / 2u : gid.y;
    uint c = load_at(locate(psm, prm(0u), prm(1u), prm(3u) + gid.x / uint(SX), prm(4u) + sy / uint(SY)), (sy % uint(SY)) * uint(SX) + gid.x % uint(SX));
    if (psm == 0x02u || psm == 0x0Au) c = ((c & 0x1Fu) << 3u) | ((c & 0x3E0u) << 6u) | ((c & 0x7C00u) << 9u);
    scratch[prm(8u) + gid.y * w + gid.x] = c | 0xFF000000u;
}
#endif

#ifdef ENTRY_snapshot
layout(local_size_x = 64) in;
void main() {
    uint i = linear_id();
    if (i >= prm(1u)) return;
    uint run = prm(3u) * uint(SN);
    uint at = (i / run) * prm(2u) * uint(SN) + i % run;
    scratch[at] = vram[prm(0u) * uint(SN) + at];
}
#endif

#ifdef ENTRY_resolve
layout(local_size_x = 64) in;
void main() {
    uint i = prm(0u) + linear_id();
    if (i >= 1048576u) return;
    scratch[i] = vram[i * uint(SN)];
}
#endif

#if defined(ENTRY_raster) || defined(ENTRY_decode) || defined(ENTRY_hw_draw)

const uint F_IIP = 1u, F_TME = 2u, F_FGE = 4u, F_ABE = 8u, F_FST = 16u, F_ZMSK = 32u, F_ATE = 64u, F_DATE = 128u;
const uint F_DATM = 256u, F_ZTE = 512u, F_PABE = 1024u, F_COLCLAMP = 2048u, F_FBA = 4096u, F_TCC = 8192u, F_BILINEAR = 16384u, F_AEM = 32768u;

// The setup of the primitive being drawn.
uint s_flags, s_fpsm, s_fbmsk, s_modes, s_aref, s_fix, s_tpsm, s_tw, s_th, s_cpsm, s_csa;
int s_scax0, s_scax1, s_scay0, s_scay1;
uint s_minu, s_maxu, s_minv, s_maxv, s_ta0, s_ta1, s_fogcol, s_clut, s_zmax, s_dec;
Fmt s_tf, s_ff, s_zf;

#ifdef HARDWARE
layout(std140, binding = 3) uniform Setups { uvec4 setups[4096]; };
#define SETUP(i) setups[at + ((i) >> 2u)][(i) & 3u]
void load_setup(uint at) {
    s_flags = SETUP(0u);
    s_fpsm = SETUP(3u);
    s_fbmsk = SETUP(4u);
    s_modes = SETUP(7u);
    s_aref = SETUP(8u);
    s_fix = SETUP(9u);
    s_tpsm = SETUP(14u);
    uint size = SETUP(15u), ta = SETUP(20u), cu = SETUP(18u), cv = SETUP(19u);
    s_tw = size & 0xFFu;
    s_th = size >> 8u;
    s_cpsm = SETUP(16u);
    s_csa = SETUP(17u);
    s_minu = cu & 0xFFFFu;
    s_maxu = cu >> 16u;
    s_minv = cv & 0xFFFFu;
    s_maxv = cv >> 16u;
    s_ta0 = ta & 0xFFu;
    s_ta1 = (ta >> 8u) & 0xFFu;
    s_fogcol = SETUP(21u);
    s_clut = SETUP(22u);
    s_dec = SETUP(24u);
#if K_SOURCE != 1
    s_tf = fmt_of(TPSM, SETUP(12u), SETUP(13u));
#endif
}
#else
void load_setup(uint at) {
    s_flags = data[at];
    uint fbp = data[at + 1u], fbw = data[at + 2u];
    s_fpsm = data[at + 3u];
    s_fbmsk = data[at + 4u];
    uint zbp = data[at + 5u], zpsm = data[at + 6u];
    s_modes = data[at + 7u];
    s_aref = data[at + 8u];
    s_fix = data[at + 9u];
    s_scax0 = int(data[at + 10u] & 0xFFFFu);
    s_scax1 = int(data[at + 10u] >> 16u);
    s_scay0 = int(data[at + 11u] & 0xFFFFu);
    s_scay1 = int(data[at + 11u] >> 16u);
    uint tbp = data[at + 12u], tbw = data[at + 13u];
    s_tpsm = data[at + 14u];
    s_tw = data[at + 15u] & 0xFFu;
    s_th = data[at + 15u] >> 8u;
    s_cpsm = data[at + 16u];
    s_csa = data[at + 17u];
    s_minu = data[at + 18u] & 0xFFFFu;
    s_maxu = data[at + 18u] >> 16u;
    s_minv = data[at + 19u] & 0xFFFFu;
    s_maxv = data[at + 19u] >> 16u;
    s_ta0 = data[at + 20u] & 0xFFu;
    s_ta1 = (data[at + 20u] >> 8u) & 0xFFu;
    s_fogcol = data[at + 21u];
    s_clut = data[at + 22u];
    s_zmax = data[at + 23u];
    s_dec = data[at + 24u];
    s_tf = fmt_of(TPSM, tbp, tbw);
    s_ff = fmt_of(FPSM, fbp, fbw);
    s_zf = fmt_of(ZPSM(zpsm), zbp, fbw);
}
#endif

bool has(uint f) { return (K_FLAGS_MASK & f) != 0u ? (K_FLAGS & f) != 0u : (s_flags & f) != 0u; }
uint mode(uint shift, uint bits) {
    uint m = (1u << bits) - 1u;
    return (((K_MODES_MASK >> shift) & m) == m ? K_MODES >> shift : s_modes >> shift) & m;
}

uint expand16(uint c) {
    uint a = s_ta0;
    if ((c & 0x8000u) != 0u) a = s_ta1;
    else if (has(F_AEM) && (c & 0x7FFFu) == 0u) a = 0u;
    return ((c & 0x1Fu) << 3u) | ((c & 0x3E0u) << 6u) | ((c & 0x7C00u) << 9u) | (a << 24u);
}

uint convert(uint raw) {
    switch (TPSM) {
    case 0x01u: case 0x31u: return (raw & 0xFFFFFFu) | ((has(F_AEM) && (raw & 0xFFFFFFu) == 0u ? 0u : s_ta0) << 24u);
    case 0x02u: case 0x0Au: case 0x32u: case 0x3Au: return expand16(raw);
    case 0x13u: case 0x1Bu: {
        uint e = clut[s_clut * CLUT_ENTRIES + (raw & 255u)];
        return s_cpsm <= 1u ? e : expand16(e);
    }
    case 0x14u: case 0x24u: case 0x2Cu: {
        uint e = clut[s_clut * CLUT_ENTRIES + (((s_csa & 15u) * 16u + (raw & 15u)) & 511u)];
        return s_cpsm <= 1u ? e : expand16(e);
    }
    default: return raw;
    }
}
#endif

#ifdef ENTRY_decode
layout(local_size_x = 64) in;
void main() {
    uint i = linear_id();
    if (i >= prm(2u)) return;
    load_setup(prm(0u));
    decoded[prm(1u) + i] = convert(load_at(addr(s_tf, i & ((1u << s_tw) - 1u), i >> s_tw), 0u));
}
#endif

#ifdef ENTRY_raster
// The GPU runs 32 neighbouring invocations in step. In rows they cover 16 by 2 samples, in blocks 8 by 4,
// so a small triangle keeps fewer of them busy.
#ifdef BLOCKS
layout(local_size_x = 32, local_size_y = 8) in;
uvec2 in_tile() {
    uvec2 id = gl_LocalInvocationID.xy;
    return uvec2((id.x & 7u) + (id.y & 1u) * 8u, (id.x >> 3u) + (id.y >> 1u) * 4u);
}
#else
layout(local_size_x = 16, local_size_y = 16) in;
uvec2 in_tile() { return gl_LocalInvocationID.xy; }
#endif

const uint PRIM_WORDS = 28u, SETUP_WORDS = 25u;
uint snapshot_lo, snapshot_hi, snapshot_stride, snapshot_run;
#define DECODED(i) decoded[i]
#endif

#ifdef ENTRY_hw_draw
layout(binding = 1) uniform usamplerBuffer decoded_words;
#define DECODED(i) texelFetch(decoded_words, int(i)).r
#endif

#if defined(ENTRY_raster) || defined(ENTRY_hw_draw)
int wrap_coord(int v, int size, uint m, uint mn, uint mx) {
    switch (m) {
    case 0u: return v & (size - 1);
    case 1u: return clamp(v, 0, size - 1);
    case 2u: return clamp(v, int(mn), int(mx));
    default: return int((uint(v) & mn) | mx);
    }
}

uint fetch(int xi, int yi, uint k) {
    uint x = uint(wrap_coord(xi, 1 << s_tw, mode(24u, 2u), s_minu, s_maxu));
    uint y = uint(wrap_coord(yi, 1 << s_th, mode(26u, 2u), s_minv, s_maxv));
#if K_SOURCE == 1
    return DECODED(s_dec + (y << s_tw) + x);
#else
#if K_SOURCE >= 2
    if (s_dec != 0xFFFFFFFFu && s_dec >= 0x80000000u) {
        // an image that has not been to memory yet
        uint at = (s_dec & 0x3FFFFFFFu) + (y << s_tw) + x;
        return (s_dec & 0x40000000u) != 0u ? cache[at] : data[at];
    }
#endif
#if K_SOURCE == 2
    if (s_dec != 0xFFFFFFFFu) return DECODED(s_dec + (y << s_tw) + x);
#endif
    Loc l = addr(s_tf, x, y);
#ifndef HARDWARE
    if (l.word >= snapshot_lo && l.word < snapshot_hi && (l.word - snapshot_lo) % snapshot_stride < snapshot_run)
        return convert((scratch[(l.word - snapshot_lo) * uint(SN) + k] >> l.shift) & l.mask);
#endif
    return convert(load_at(l, k));
#endif
}

vec4 unpack(uint c) { return vec4(float(c & 0xFFu), float((c >> 8u) & 0xFFu), float((c >> 16u) & 0xFFu), float(c >> 24u)); }

ivec4 sample_texture(float u, float v, uint k) {
    if (!has(F_BILINEAR)) return ivec4(unpack(fetch(int(floor(u)), int(floor(v)), k)));
    u -= 0.5;
    v -= 0.5;
    float fx0 = floor(u), fy0 = floor(v);
    int x0 = int(fx0), y0 = int(fy0);
    vec4 top = mix(unpack(fetch(x0, y0, k)), unpack(fetch(x0 + 1, y0, k)), u - fx0);
    vec4 bottom = mix(unpack(fetch(x0, y0 + 1, k)), unpack(fetch(x0 + 1, y0 + 1, k)), u - fx0);
    return ivec4(clamp(mix(top, bottom, v - fy0) + 0.5, 0.0, 255.0));
}

#endif

#ifdef ENTRY_raster
uint read_frame(Loc l, uint k) {
    uint raw = load_at(l, k);
    if (FPSM == 0x01u) return raw | 0x80000000u;
    if (FPSM == 0x02u || FPSM == 0x0Au) return ((raw & 0x1Fu) << 3u) | ((raw & 0x3E0u) << 6u) | ((raw & 0x7C00u) << 9u) | ((raw & 0x8000u) << 16u);
    return raw;
}

uint pack16(uint v) { return ((v >> 3u) & 0x1Fu) | (((v >> 11u) & 0x1Fu) << 5u) | (((v >> 19u) & 0x1Fu) << 10u) | ((v >> 16u) & 0x8000u); }

void write_frame(Loc l, uint k, uint c, uint mask) {
    if (FPSM == 0x02u || FPSM == 0x0Au) {
        uint m16 = pack16(mask);
        store(l, k, m16 == 0u ? pack16(c) : (pack16(c) & ~m16) | (load_at(l, k) & m16));
        return;
    }
    if (FPSM == 0x01u) mask |= 0xFF000000u;
    if (mask != 0u) c = (c & ~mask) | (vram[l.word * uint(SN) + k] & mask);
    vram[l.word * uint(SN) + k] = c;
}

void plot(int x, int y, uint k, vec4 color, vec4 tex, uint z) {
    if (x < s_scax0 || x > s_scax1 || y < s_scay0 || y > s_scay1) return;
    uint scanmsk = mode(28u, 2u);
    if ((scanmsk == 2u && (y & 1) == 0) || (scanmsk == 3u && (y & 1) != 0)) return;
    z = min(z, s_zmax);
    bool zte = has(F_ZTE);
    Loc zl;
    if (zte) {
        uint ztst = mode(8u, 2u);
        if (ztst == 0u) return;
        zl = addr(s_zf, uint(x), uint(y));
        if (ztst != 1u) {
            uint old = load_at(zl, k);
            if (ztst == 2u ? z < old : z <= old) return;
        }
    }
    Loc fl = addr(s_ff, uint(x), uint(y));
    uint dst = 0u;
    bool have_dst = false;
    if (has(F_DATE)) {
        dst = read_frame(fl, k);
        have_dst = true;
        if (((dst & 0x80000000u) != 0u) != has(F_DATM)) return;
    }

    ivec4 c = ivec4(color);
    if (has(F_TME)) {
        vec2 uv;
        if (has(F_FST)) uv = tex.xy / 16.0;
        else uv = tex.xy / (tex.z == 0.0 ? 1.0 : tex.z) * vec2(float(1u << s_tw), float(1u << s_th));
        ivec4 t = sample_texture(uv.x, uv.y, k);
        bool tcc = has(F_TCC);
        uint tfx = mode(20u, 2u);
        int a = c.a;
        if (tfx == 1u) c.rgb = t.rgb;
        else c.rgb = clamp(((t.rgb * c.rgb) >> 7) + (tfx == 0u ? 0 : a), 0, 255);
        if (tcc) c.a = tfx == 0u ? clamp((t.a * a) >> 7, 0, 255) : tfx == 2u ? clamp(t.a + a, 0, 255) : t.a;
    }
    if (has(F_FGE)) {
        int f = int(tex.w);
        c.rgb = (f * c.rgb + (255 - f) * ivec3(int(s_fogcol & 0xFFu), int((s_fogcol >> 8u) & 0xFFu), int((s_fogcol >> 16u) & 0xFFu))) >> 8;
    }

    bool write_fb = true, write_z = zte && !has(F_ZMSK);
    uint mask = s_fbmsk;
    if (has(F_ATE)) {
        uint av = uint(c.a), atst = mode(0u, 3u);
        bool ok = atst == 1u || (atst == 2u && av < s_aref) || (atst == 3u && av <= s_aref) || (atst == 4u && av == s_aref) ||
                  (atst == 5u && av >= s_aref) || (atst == 6u && av > s_aref) || (atst == 7u && av != s_aref);
        if (!ok) {
            uint afail = mode(4u, 2u);
            if (afail == 0u) return;
            if (afail == 2u) write_fb = false;
            else write_z = false;
            if (afail == 3u) mask |= 0xFF000000u;
        }
    }

    if (write_fb) {
        bool colclamp = has(F_COLCLAMP);
        if (has(F_ABE) && (!has(F_PABE) || (c.a & 0x80) != 0)) {
            if (!have_dst) dst = read_frame(fl, k);
            ivec3 cd = ivec3(int(dst & 0xFFu), int((dst >> 8u) & 0xFFu), int((dst >> 16u) & 0xFFu)), cs = c.rgb;
            uint ba = mode(12u, 2u), bb = mode(14u, 2u), bc = mode(16u, 2u), bd = mode(18u, 2u);
            int cc = bc == 0u ? c.a : bc == 1u ? int(dst >> 24u) : int(s_fix);
            ivec3 av = ba == 0u ? cs : ba == 1u ? cd : ivec3(0);
            ivec3 bv = bb == 0u ? cs : bb == 1u ? cd : ivec3(0);
            ivec3 dv = bd == 0u ? cs : bd == 1u ? cd : ivec3(0);
            ivec3 o = (((av - bv) * cc) >> 7) + dv;
            c.rgb = colclamp ? clamp(o, 0, 255) : o & 0xFF;
        } else if (!colclamp) {
            c.rgb &= 0xFF;
        }
        uint out_a = uint(c.a & 0xFF) | (has(F_FBA) ? 0x80u : 0u);
        write_frame(fl, k, uint(c.r) | (uint(c.g) << 8u) | (uint(c.b) << 16u) | (out_a << 24u), mask);
    }
    if (write_z) store(zl, k, z);
}

float fat(uint i) { return uintBitsToFloat(data[i]); }
vec4 vertex_attr(uint p, uint n) { return unpack(data[p + 12u + n]); }
vec4 vertex_tex(uint p, uint n) { return vec4(fat(p + 15u + n * 3u), fat(p + 16u + n * 3u), fat(p + 17u + n * 3u), float((data[p + 11u] >> (n * 8u)) & 0xFFu)); }

uint z_at(uint p, float d) {
    uint z0 = data[p + 24u];
    float steps = floor(d);
    if (steps >= 0.0) {
        uint room = 0xFFFFFFFFu - z0;
        return steps >= float(room) ? 0xFFFFFFFFu : z0 + uint(steps);
    }
    return -steps >= float(z0) ? 0u : z0 - uint(-steps);
}

bool edge_out(float w, uint inclusive) { return !(w > 0.0 || (w == 0.0 && inclusive != 0u)); }
int round_int(float v) { return int(roundEven(v)); }

void shade_at(uint p, int x, int y, uint k, float px, float py) {
    uint kind = KIND(data[p + 1u]);
    if (kind == 0u) {
        float x0 = fat(p + 4u), y0 = fat(p + 5u), x1 = fat(p + 6u), y1 = fat(p + 7u), x2 = fat(p + 8u), y2 = fat(p + 9u), inv = fat(p + 10u);
        uint inclusive = data[p + 27u];
        float w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv;
        if (edge_out(w0, inclusive & 1u)) return;
        float w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv;
        if (edge_out(w1, inclusive & 2u)) return;
        float c2 = ((x0 - px) * (y1 - py) - (x1 - px) * (y0 - py)) * inv;
        if (edge_out(c2, inclusive & 4u)) return;
        float w2 = 1.0 - w0 - w1;
        plot(x, y, k, vertex_attr(p, 0u) * w0 + vertex_attr(p, 1u) * w1 + vertex_attr(p, 2u) * w2,
             vertex_tex(p, 0u) * w0 + vertex_tex(p, 1u) * w1 + vertex_tex(p, 2u) * w2, z_at(p, fat(p + 25u) * w1 + fat(p + 26u) * w2));
    } else if (kind == 1u) {
        float x0 = fat(p + 4u), y0 = fat(p + 5u), dx = fat(p + 6u), dy = fat(p + 7u);
        vec4 a = vertex_tex(p, 0u), b = vertex_tex(p, 1u);
        vec2 d = b.xy - a.xy;
        if (has(F_FST)) d /= 16.0;
        else d = d / (b.z == 0.0 ? 1.0 : b.z) * vec2(float(1u << s_tw), float(1u << s_th));
        bool direct = TPSM <= 0x02u || TPSM == 0x0Au || TPSM >= 0x30u;
        bool point = has(F_TME) && (!has(F_BILINEAR) || direct);
        float cx = float(x), cy = float(y);
        float ux = point && abs(d.x) >= abs(dx) * 0.999 ? cx : px, uy = point && abs(d.y) >= abs(dy) * 0.999 ? cy : py;
#if SX * SY > 1
        if (cx < min(x0, x0 + dx) || cx >= max(x0, x0 + dx) || cy < min(y0, y0 + dy) || cy >= max(y0, y0 + dy)) return;
#endif
        float tx = dx != 0.0 ? (ux - x0) / dx : 0.0, ty = dy != 0.0 ? (uy - y0) / dy : 0.0;
        plot(x, y, k, vertex_attr(p, 1u), vec4(a.x + (b.x - a.x) * tx, a.y + (b.y - a.y) * ty, b.z, b.w), data[p + 24u]);
    } else if (kind == 2u) {
        float x0 = fat(p + 4u), y0 = fat(p + 5u), x1 = fat(p + 6u), y1 = fat(p + 7u);
        int steps = int(data[p + 8u]), count = max(steps, 1), guess = 0;
        if (abs(x1 - x0) >= abs(y1 - y0)) {
            if (x1 != x0) guess = round_int((px - x0) / (x1 - x0) * float(steps));
        } else {
            guess = round_int((py - y0) / (y1 - y0) * float(steps));
        }
        int hit = -1;
        for (int i = max(guess - 1, 0); i <= guess + 1 && i < count && hit < 0; ++i) {
            float t = steps != 0 ? float(i) / float(steps) : 0.0;
            if (round_int(x0 + (x1 - x0) * t) == x && round_int(y0 + (y1 - y0) * t) == y) hit = i;
        }
        if (hit < 0) return;
        float t = steps != 0 ? float(hit) / float(steps) : 0.0;
        plot(x, y, k, vertex_attr(p, 0u) * (1.0 - t) + vertex_attr(p, 1u) * t, vertex_tex(p, 0u) * (1.0 - t) + vertex_tex(p, 1u) * t, z_at(p, fat(p + 25u) * t));
    } else {
        if (x != int(data[p + 4u]) || y != int(data[p + 5u])) return;
        plot(x, y, k, vertex_attr(p, 0u), vertex_tex(p, 0u), data[p + 24u]);
    }
}

void main() {
    uint index = gl_WorkGroupID.x + gl_WorkGroupID.y * 1024u;
    if (index >= prm(3u)) return;
    uint tile = prm(0u) + index * 2u, origin = data[tile];
    uvec2 at = in_tile();
    uint sx = (origin & 0xFFFFu) * 16u + at.x, sy = (origin >> 16u) * 16u + at.y;
    int x = int(sx / uint(SX)), y = int(sy / uint(SY));
    uint k = (sy % uint(SY)) * uint(SX) + sx % uint(SX);
    float px = float(x) + float(sx % uint(SX)) / float(SX), py = float(y) + float(sy % uint(SY)) / float(SY);
    uint first = data[tile + 1u], last = data[tile + 3u], lists = prm(4u), prims = prm(1u), setups = prm(2u);
    snapshot_lo = prm(5u);
    snapshot_hi = prm(6u);
    snapshot_stride = max(prm(7u), 1u);
    snapshot_run = prm(8u);
    uint last_setup = 0xFFFFFFFFu;
    uint ix = at.x / uint(SX), iy = at.y / uint(SY);
    for (uint h = first; h < last; ++h) {
        // An entry holds the primitive and the pixels of the tile it can touch, so most are dismissed with one read.
        uint entry = data[lists + h];
        if (ix < ((entry >> 16u) & 15u) || iy < ((entry >> 20u) & 15u) || ix > ((entry >> 24u) & 15u) || iy > (entry >> 28u)) continue;
        uint p = prims + (entry & 0xFFFFu) * PRIM_WORDS;
        uint si = data[p];
        if (si != last_setup) {
            load_setup(setups + si * SETUP_WORDS);
            last_setup = si;
        }
        shade_at(p, x, y, k, px, py);
    }
}
#endif

// The GPU's own rasterizer (hardware.inc). Colour and depth live in textures while they are drawn to.
#ifdef ENTRY_hw_vertex
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec4 a_color;
layout(location = 2) in vec3 a_tex;
layout(location = 3) in uint a_word;
flat out uint v_setup;
#ifndef K_SPRITE
out vec4 v_color;
out vec4 v_tex;
#else
layout(location = 4) in vec4 a_end;
layout(location = 5) in vec2 a_span;
flat out vec4 v_color;
flat out vec4 v_tex;
flat out vec4 v_end;
flat out vec2 v_span;
#endif
void main() {
    v_setup = a_word >> 8u;
    v_color = a_color;
    v_tex = vec4(a_tex, float(a_word & 0xFFu));
#ifdef K_SPRITE
    v_end = a_end;
    v_span = a_span;
#endif
    vec2 at = a_position.xy;
#ifndef K_SPRITE
    at += 0.5 / vec2(float(SX), float(SY)) - 0.5; // the first sample of a pixel is where the GS looks
#endif
    gl_Position = vec4(at / 1024.0 - 1.0, a_position.z, 1.0);
}
#endif

#ifdef ENTRY_hw_draw
layout(location = 0) uniform int u_test; // 0: no alpha test, 1: keep what passes, 2: keep what fails
flat in uint v_setup;
#ifndef K_SPRITE
in vec4 v_color;
in vec4 v_tex;
#else
flat in vec4 v_color;
flat in vec4 v_tex;
flat in vec4 v_end;
flat in vec2 v_span;
#endif
layout(location = 0, index = 0) out vec4 o_color;
#ifdef K_FEEDBACK
layout(binding = 2) uniform sampler2D frame_now; // the frame being drawn to; no pixel is drawn twice between barriers
#endif
#ifdef K_BLENDED
layout(location = 0, index = 1) out vec4 o_factor;
#endif

void main() {
    load_setup(v_setup * 8u);
    vec4 tex = v_tex;
    ivec2 spot = ivec2(gl_FragCoord.xy), pixel = spot / ivec2(SX, SY);
    uint k = uint((spot.y % SY) * SX + spot.x % SX);
#ifdef K_FEEDBACK
    uvec4 dst = uvec4(texelFetch(frame_now, spot, 0) * 255.0 + 0.5);
    uint dst_alpha = s_fpsm == 0x01u ? 0x80u : dst.a;
    if (has(F_DATE) && (dst_alpha >= 0x80u) != has(F_DATM)) discard;
    uint scanmsk = mode(28u, 2u), line = uint(pixel.y) & 1u;
    if ((scanmsk == 2u && line == 0u) || (scanmsk == 3u && line != 0u)) discard;
#endif
#ifdef K_SPRITE
    if (has(F_TME)) {
        vec2 d = v_end.xy - v_tex.xy, p = vec2(pixel);
        // Same sample positions as the compute rasterizer.
#if SX * SY > 1
        bool direct = TPSM <= 0x02u || TPSM == 0x0Au || TPSM >= 0x30u;
        bool point = !has(F_BILINEAR) || direct;
        vec2 texels = abs(has(F_FST) ? d / 16.0 : d / (v_tex.z == 0.0 ? 1.0 : v_tex.z) * vec2(float(1u << s_tw), float(1u << s_th)));
        vec2 inside = vec2(spot % ivec2(SX, SY)) / vec2(float(SX), float(SY));
        if (!(point && texels.x >= abs(v_span.x) * 0.999)) p.x += inside.x;
        if (!(point && texels.y >= abs(v_span.y) * 0.999)) p.y += inside.y;
#endif
        vec2 t = vec2(v_span.x != 0.0 ? (p.x - v_end.z) / v_span.x : 0.0, v_span.y != 0.0 ? (p.y - v_end.w) / v_span.y : 0.0);
        tex.xy += d * t;
    }
#endif
    ivec4 c = ivec4(v_color * 255.0 + 0.01);
    if (has(F_TME)) {
        vec2 uv;
        if (has(F_FST)) uv = tex.xy / 16.0;
        else uv = tex.xy / (tex.z == 0.0 ? 1.0 : tex.z) * vec2(float(1u << s_tw), float(1u << s_th));
        ivec4 t = sample_texture(uv.x, uv.y, k);
        uint tfx = mode(20u, 2u);
        int a = c.a;
        if (tfx == 1u) c.rgb = t.rgb;
        else c.rgb = clamp(((t.rgb * c.rgb) >> 7) + (tfx == 0u ? 0 : a), 0, 255);
        if (has(F_TCC)) c.a = tfx == 0u ? clamp((t.a * a) >> 7, 0, 255) : tfx == 2u ? clamp(t.a + a, 0, 255) : t.a;
    }
#ifdef K_FEEDBACK
    if (has(F_ATE)) {
#else
    if (u_test != 0 && has(F_ATE)) {
#endif
        uint av = uint(c.a), atst = mode(0u, 3u);
        bool ok = atst == 1u || (atst == 2u && av < s_aref) || (atst == 3u && av <= s_aref) || (atst == 4u && av == s_aref) ||
                  (atst == 5u && av >= s_aref) || (atst == 6u && av > s_aref) || (atst == 7u && av != s_aref);
#ifdef K_FEEDBACK
        // The depth is not written here, unless what fails the test is dropped altogether.
        if (!ok) {
            uint afail = mode(4u, 2u);
            if (afail == 0u || afail == 2u) discard;
            if (afail == 3u) s_fbmsk |= 0xFF000000u;
        }
#else
        if (ok != (u_test == 1)) discard;
#endif
    }
    if (has(F_FGE)) {
        int f = int(tex.w + 0.01);
        c.rgb = (f * c.rgb + (255 - f) * ivec3(int(s_fogcol & 0xFFu), int((s_fogcol >> 8u) & 0xFFu), int((s_fogcol >> 16u) & 0xFFu))) >> 8;
    }
#ifdef K_FEEDBACK
    {
        bool colclamp = has(F_COLCLAMP);
        if (has(F_ABE) && (!has(F_PABE) || (c.a & 0x80) != 0)) {
            ivec3 cd = ivec3(dst.rgb), cs = c.rgb;
            uint ba = mode(12u, 2u), bb = mode(14u, 2u), bc = mode(16u, 2u), bd = mode(18u, 2u);
            int cc = bc == 0u ? c.a : bc == 1u ? int(dst_alpha) : int(s_fix);
            ivec3 av = ba == 0u ? cs : ba == 1u ? cd : ivec3(0);
            ivec3 bv = bb == 0u ? cs : bb == 1u ? cd : ivec3(0);
            ivec3 dv = bd == 0u ? cs : bd == 1u ? cd : ivec3(0);
            ivec3 o = (((av - bv) * cc) >> 7) + dv;
            c.rgb = colclamp ? clamp(o, 0, 255) : o & 0xFF;
        } else if (!colclamp) {
            c.rgb &= 0xFF;
        }
        uvec4 result = uvec4(uvec3(c.rgb), uint(c.a & 0xFF) | (has(F_FBA) ? 0x80u : 0u));
        uint mask = s_fpsm == 0x01u ? s_fbmsk | 0xFF000000u : s_fbmsk;
        uvec4 keep = uvec4(mask & 0xFFu, (mask >> 8u) & 0xFFu, (mask >> 16u) & 0xFFu, mask >> 24u);
        o_color = vec4((result & ~keep) | (dst & keep)) / 255.0;
        return;
    }
#endif
    vec3 rgb = vec3(c.rgb);
#ifdef K_BLENDED
    {
        uint ba = mode(12u, 2u), bb = mode(14u, 2u), bc = mode(16u, 2u), bd = mode(18u, 2u);
        float by = (bc == 0u ? float(c.a) : bc == 1u ? 128.0 : float(s_fix)) / 128.0;
        float from_source = (ba == 0u ? by : 0.0) - (bb == 0u ? by : 0.0), from_frame = (ba == 1u ? by : 0.0) - (bb == 1u ? by : 0.0);
        // The GS rounds down and the blending unit to the nearest, so the source moves by a little less than half a step.
        if (bb == 0u && ba != 0u && bd != 0u) rgb = rgb * -from_source + 0.4375;
        else rgb = rgb * (from_source + (bd == 0u ? 1.0 : 0.0)) - (bc == 1u ? 0.0 : 0.4375);
        o_factor = vec4(clamp(bd == 1u ? 1.0 + from_frame : abs(from_frame), 0.0, 1.0));
    }
#endif
    o_color = vec4(rgb / 255.0, float((c.a & 0xFF) | (has(F_FBA) ? 0x80 : 0)) / 255.0);
}
#endif

#ifdef ENTRY_hw_cover
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }
#endif

#ifdef ENTRY_hw_load
layout(location = 0) out vec4 o_color;
void main() {
    uvec2 at = uvec2(gl_FragCoord.xy), grid = uvec2(SX, SY), in_pixel = at % grid;
    uint raw = load_at(locate(prm(2u), prm(0u), prm(1u), at.x / grid.x, at.y / grid.y), in_pixel.y * grid.x + in_pixel.x);
    o_color = vec4(float(raw & 0xFFu), float((raw >> 8u) & 0xFFu), float((raw >> 16u) & 0xFFu), float(raw >> 24u)) / 255.0;
    gl_FragDepth = prm(4u) != 0u ? float(raw & 0xFFFFFFu) / 16777216.0 : 0.0;
}
#endif

#ifdef ENTRY_hw_store
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D target;
void main() {
    uvec2 id = gl_GlobalInvocationID.xy;
    uvec2 grid = uvec2(SX, SY), at = id / grid, in_pixel = id % grid;
    if (at.x >= prm(5u) || at.y >= prm(6u)) return;
    uint x = prm(3u) + at.x, y = prm(4u) + at.y, value;
    vec4 v = texelFetch(target, ivec2(uvec2(x, y) * grid + in_pixel), 0);
    if (prm(7u) != 0u) {
        value = min(uint(v.r * 16777216.0), 0xFFFFFFu);
    } else {
        uvec4 c = uvec4(v * 255.0 + 0.5);
        value = c.r | (c.g << 8u) | (c.b << 16u) | (c.a << 24u);
    }
    store(locate(prm(2u), prm(0u), prm(1u), x, y), in_pixel.y * grid.x + in_pixel.x, value);
}
#endif
