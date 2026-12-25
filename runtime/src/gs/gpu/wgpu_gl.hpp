// The small part of WebGPU that gpu.cpp uses, on top of OpenGL 4.3 / OpenGL ES 3.1 compute.
// Commands run as they are recorded; every call comes from the thread that owns the context.
#pragma once

#include "ps2/system.hpp"

#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

namespace ps2::gs::gpu {
namespace gl {

using Enum = unsigned int;
using Id = unsigned int;
using Sync = void *;

#define PS2_GL_FUNCTIONS(X) \
    X(void, GenBuffers, (int, Id *)) X(void, DeleteBuffers, (int, const Id *)) X(void, BindBuffer, (Enum, Id)) \
    X(void, BufferData, (Enum, std::ptrdiff_t, const void *, Enum)) X(void, BufferSubData, (Enum, std::ptrdiff_t, std::ptrdiff_t, const void *)) \
    X(void, BindBufferBase, (Enum, Id, Id)) X(void, BindBufferRange, (Enum, Id, Id, std::ptrdiff_t, std::ptrdiff_t)) \
    X(void, CopyBufferSubData, (Enum, Enum, std::ptrdiff_t, std::ptrdiff_t, std::ptrdiff_t)) \
    X(void *, MapBufferRange, (Enum, std::ptrdiff_t, std::ptrdiff_t, unsigned)) X(unsigned char, UnmapBuffer, (Enum)) \
    X(Id, CreateShader, (Enum)) X(void, ShaderSource, (Id, int, const char *const *, const int *)) X(void, CompileShader, (Id)) \
    X(void, GetShaderiv, (Id, Enum, int *)) X(void, GetShaderInfoLog, (Id, int, int *, char *)) X(void, DeleteShader, (Id)) \
    X(Id, CreateProgram, ()) X(void, AttachShader, (Id, Id)) X(void, LinkProgram, (Id)) X(void, GetProgramiv, (Id, Enum, int *)) \
    X(void, GetProgramInfoLog, (Id, int, int *, char *)) X(void, UseProgram, (Id)) X(void, DispatchCompute, (Id, Id, Id)) \
    X(void, MemoryBarrier, (unsigned)) X(Sync, FenceSync, (Enum, unsigned)) X(Enum, ClientWaitSync, (Sync, unsigned, std::uint64_t)) \
    X(void, DeleteSync, (Sync)) X(void, Flush, ()) X(void, Finish, ()) X(const unsigned char *, GetString, (Enum)) X(void, GetIntegerv, (Enum, int *)) \
    X(Enum, GetError, ()) X(void, GenVertexArrays, (int, Id *)) X(void, BindVertexArray, (Id)) X(void, DrawArrays, (Enum, int, int)) \
    X(void, Viewport, (int, int, int, int)) X(void, ClearColor, (float, float, float, float)) X(void, Clear, (unsigned)) X(void, ReadPixels, (int, int, int, int, Enum, Enum, void *)) X(void, Disable, (Enum))

// Named without the gl prefix's capital so that windows.h macros cannot touch them.
#define X(result, name, args) inline result(*p##name) args = nullptr;
PS2_GL_FUNCTIONS(X)
#undef X

constexpr Enum kStorage = 0x90D2, kUniform = 0x8A11, kCopyRead = 0x8F36, kCopyWrite = 0x8F37, kDynamicDraw = 0x88E8, kStreamRead = 0x88E1, kDynamicCopy = 0x88EA;
constexpr Enum kCompute = 0x91B9, kVertex = 0x8B31, kFragment = 0x8B30;

inline bool g_es = false;

inline bool load() {
    if (!g_options.gl_proc) return false;
    bool ok = true;
#define X(result, name, args) \
    p##name = reinterpret_cast<result(*) args>(g_options.gl_proc("gl" #name)); \
    if (!p##name) { std::fprintf(stderr, "[gpu] missing gl" #name "\n"); ok = false; }
    PS2_GL_FUNCTIONS(X)
#undef X
    return ok;
}

inline void check(const char *where) {
    static int reported = 0;
    for (Enum e = pGetError(); e; e = pGetError())
        if (++reported <= 20) std::fprintf(stderr, "[gpu] GL error 0x%X in %s\n", e, where);
}

inline Id build(const std::vector<std::pair<Enum, std::string>> &stages, const char *name) {
    const Id program = pCreateProgram();
    for (const auto &[type, body] : stages) {
        const std::string text = std::string(g_es ? "#version 310 es\nprecision highp float;\nprecision highp int;\n" : "#version 430 core\n") + body;
        const char *source = text.c_str();
        const Id shader = pCreateShader(type);
        pShaderSource(shader, 1, &source, nullptr);
        pCompileShader(shader);
        int ok = 0;
        pGetShaderiv(shader, 0x8B81, &ok);
        if (!ok) {
            static char log[4096];
            pGetShaderInfoLog(shader, sizeof log, nullptr, log);
            std::fprintf(stderr, "[gpu] shader %s: %s\n", name, log);
            return 0;
        }
        pAttachShader(program, shader);
        pDeleteShader(shader);
    }
    pLinkProgram(program);
    int ok = 0;
    pGetProgramiv(program, 0x8B82, &ok);
    if (!ok) {
        static char log[4096];
        pGetProgramInfoLog(program, sizeof log, nullptr, log);
        std::fprintf(stderr, "[gpu] program %s: %s\n", name, log);
        return 0;
    }
    return program;
}

}

struct GlBuffer {
    gl::Id id;
    std::uint64_t size;
    gl::Enum hint;
    bool mapped;
};
using WGPUBuffer = GlBuffer *;
using WGPUBufferUsage = std::uint32_t;
constexpr WGPUBufferUsage WGPUBufferUsage_MapRead = 1, WGPUBufferUsage_CopySrc = 4, WGPUBufferUsage_CopyDst = 8, WGPUBufferUsage_Uniform = 64, WGPUBufferUsage_Storage = 128;

struct WGPUStringView {
    const char *data;
    std::size_t length;
};
enum WGPUMapAsyncStatus { WGPUMapAsyncStatus_Success = 1 };
enum { WGPUCallbackMode_AllowProcessEvents, WGPUMapMode_Read };
struct WGPUBufferMapCallbackInfo {
    int mode = 0;
    void (*callback)(WGPUMapAsyncStatus, WGPUStringView, void *, void *) = nullptr;
    void *userdata1 = nullptr, *userdata2 = nullptr;
};
#define WGPU_BUFFER_MAP_CALLBACK_INFO_INIT WGPUBufferMapCallbackInfo{}

using WGPUCommandEncoder = int;
using WGPUCommandBuffer = int;
inline int g_device = 0, g_queue = 0;

inline WGPUBuffer make_buffer(std::uint64_t size, WGPUBufferUsage usage) {
    auto *b = new GlBuffer{0, size, usage & WGPUBufferUsage_MapRead ? gl::kStreamRead : usage & WGPUBufferUsage_CopySrc ? gl::kDynamicCopy : gl::kDynamicDraw, false};
    gl::pGenBuffers(1, &b->id);
    gl::pBindBuffer(gl::kCopyWrite, b->id);
    gl::pBufferData(gl::kCopyWrite, static_cast<std::ptrdiff_t>(size), nullptr, b->hint);
    // WebGPU buffers start zeroed.
    if (!(usage & WGPUBufferUsage_MapRead)) {
        const std::vector<std::uint8_t> zero(1u << 20);
        for (std::uint64_t at = 0; at < size; at += zero.size())
            gl::pBufferSubData(gl::kCopyWrite, static_cast<std::ptrdiff_t>(at), static_cast<std::ptrdiff_t>(size - at < zero.size() ? size - at : zero.size()), zero.data());
    }
    gl::check("make_buffer");
    return b;
}

inline void wgpuBufferRelease(WGPUBuffer b) {
    gl::pDeleteBuffers(1, &b->id);
    delete b;
}

// Data for the GPU goes through memory that stays mapped, and the GPU copies it from there. The console's
// driver waits for all earlier work inside glBufferSubData, so the CPU and the GPU would take turns.
struct Staging {
    static constexpr std::uint64_t kSize = 32ull << 20;
    gl::Id id = 0;
    std::uint8_t *map = nullptr;
    std::uint64_t head = 0, tail = 0; // bytes since the start; the difference is in use
    struct Mark {
        gl::Sync fence;
        std::uint64_t head;
    };
    std::deque<Mark> marks;
    double waited_ms = 0;
};
inline Staging g_staging;

inline void wait_sync(gl::Sync s) {
    const auto start = std::chrono::steady_clock::now();
    int tries = 0;
    // 0x911B: still running. A lost GPU must not hang the console for good.
    while (gl::pClientWaitSync(s, 1, 1000000000ull) == 0x911B)
        if (++tries == 5) {
            std::fprintf(stderr, "[gpu] work still running after 5 s\n");
            break;
        }
    g_staging.waited_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

inline void staging_mark() {
    if (g_staging.map && (g_staging.marks.empty() ? g_staging.tail : g_staging.marks.back().head) != g_staging.head)
        g_staging.marks.push_back({gl::pFenceSync(0x9117, 0), g_staging.head});
}

inline bool staging_write(WGPUBuffer b, std::uint64_t offset, const void *data, std::size_t bytes) {
    Staging &s = g_staging;
    if (!s.map || bytes > Staging::kSize / 2) return false;
    std::uint64_t at = (s.head + 255) & ~255ull;
    if (at % Staging::kSize + bytes > Staging::kSize) at = (at / Staging::kSize + 1) * Staging::kSize;
    while (at + bytes - s.tail > Staging::kSize) {
        if (s.marks.empty()) staging_mark();
        if (s.marks.empty()) {
            s.tail = s.head;
            break;
        }
        wait_sync(s.marks.front().fence);
        gl::pDeleteSync(s.marks.front().fence);
        s.tail = s.marks.front().head;
        s.marks.pop_front();
    }
    std::memcpy(s.map + at % Staging::kSize, data, bytes);
    s.head = at + bytes;
    gl::pBindBuffer(gl::kCopyRead, s.id);
    gl::pBindBuffer(gl::kCopyWrite, b->id);
    gl::pCopyBufferSubData(gl::kCopyRead, gl::kCopyWrite, static_cast<std::ptrdiff_t>(at % Staging::kSize), static_cast<std::ptrdiff_t>(offset), static_cast<std::ptrdiff_t>(bytes));
    return true;
}

// Checks that what the CPU writes really arrives, twice over the same place, before trusting the driver with it.
inline void open_staging() {
    const auto storage = reinterpret_cast<void (*)(gl::Enum, std::ptrdiff_t, const void *, unsigned)>(g_options.gl_proc("glBufferStorage"));
    if (!storage || gl::g_es || std::getenv("PS2_NO_STAGING")) return;
    constexpr unsigned kFlags = 0x2 | 0x40 | 0x80; // write, persistent, coherent
    while (gl::pGetError()) {}
    gl::pGenBuffers(1, &g_staging.id);
    gl::pBindBuffer(gl::kCopyWrite, g_staging.id);
    storage(gl::kCopyWrite, static_cast<std::ptrdiff_t>(Staging::kSize), nullptr, kFlags);
    if (!gl::pGetError()) g_staging.map = static_cast<std::uint8_t *>(gl::pMapBufferRange(gl::kCopyWrite, 0, static_cast<std::ptrdiff_t>(Staging::kSize), kFlags));
    bool good = g_staging.map != nullptr;
    constexpr std::size_t kWords = 65536;
    std::vector<std::uint32_t> pattern(kWords);
    WGPUBuffer target = good ? make_buffer(kWords * 4, WGPUBufferUsage_MapRead) : nullptr;
    for (std::uint32_t round = 1; good && round <= 3; ++round) {
        for (std::size_t i = 0; i < kWords; ++i) pattern[i] = static_cast<std::uint32_t>(i) * 2654435761u + round;
        g_staging.head = g_staging.tail = 0;
        staging_write(target, 0, pattern.data(), kWords * 4);
        gl::pFinish();
        gl::pBindBuffer(gl::kCopyRead, target->id);
        const void *seen = gl::pMapBufferRange(gl::kCopyRead, 0, kWords * 4, 1);
        good = seen && std::memcmp(seen, pattern.data(), kWords * 4) == 0;
        if (seen) gl::pUnmapBuffer(gl::kCopyRead);
    }
    if (target) wgpuBufferRelease(target);
    g_staging.head = g_staging.tail = 0;
    if (!good) g_staging.map = nullptr;
    gl::check("staging");
    std::fprintf(stderr, "[gpu] data goes %s\n", good ? "through mapped memory" : "through the driver");
}

// Gives the buffer new memory that the CPU can read at any time without asking the driver. Null leaves it as it was.
inline const void *map_for_good(WGPUBuffer b) {
    const auto storage = reinterpret_cast<void (*)(gl::Enum, std::ptrdiff_t, const void *, unsigned)>(g_options.gl_proc("glBufferStorage"));
    if (!storage || gl::g_es) return nullptr;
    constexpr unsigned kFlags = 0x1 | 0x40 | 0x80; // read, persistent, coherent
    while (gl::pGetError()) {}
    gl::Id id = 0;
    gl::pGenBuffers(1, &id);
    gl::pBindBuffer(gl::kCopyWrite, id);
    const std::vector<std::uint8_t> zero(b->size);
    storage(gl::kCopyWrite, static_cast<std::ptrdiff_t>(b->size), zero.data(), kFlags);
    const void *p = gl::pGetError() ? nullptr : gl::pMapBufferRange(gl::kCopyWrite, 0, static_cast<std::ptrdiff_t>(b->size), kFlags);
    if (!p) {
        while (gl::pGetError()) {}
        gl::pDeleteBuffers(1, &id);
        return nullptr;
    }
    gl::pDeleteBuffers(1, &b->id);
    b->id = id;
    return p;
}

inline void wgpuQueueWriteBuffer(int, WGPUBuffer b, std::uint64_t offset, const void *data, std::size_t bytes) {
    if (!bytes || staging_write(b, offset, data, bytes)) return;
    gl::pBindBuffer(gl::kCopyWrite, b->id);
    gl::pBufferSubData(gl::kCopyWrite, static_cast<std::ptrdiff_t>(offset), static_cast<std::ptrdiff_t>(bytes), data);
}

// Replaces the whole content, so the driver need not wait for work that still reads the old one.
inline void rewrite_buffer(WGPUBuffer b, const void *data, std::size_t bytes) {
    if (!bytes || staging_write(b, 0, data, bytes)) return;
    gl::pBindBuffer(gl::kCopyWrite, b->id);
    gl::pBufferData(gl::kCopyWrite, static_cast<std::ptrdiff_t>(b->size), nullptr, b->hint);
    if (bytes) gl::pBufferSubData(gl::kCopyWrite, 0, static_cast<std::ptrdiff_t>(bytes), data);
}

inline WGPUCommandEncoder wgpuDeviceCreateCommandEncoder(int, const void *) { return 0; }
inline void wgpuCommandEncoderCopyBufferToBuffer(WGPUCommandEncoder, WGPUBuffer from, std::uint64_t at, WGPUBuffer to, std::uint64_t to_at, std::uint64_t bytes) {
    gl::pMemoryBarrier(0xFFFFFFFFu);
    gl::pBindBuffer(gl::kCopyRead, from->id);
    gl::pBindBuffer(gl::kCopyWrite, to->id);
    gl::pCopyBufferSubData(gl::kCopyRead, gl::kCopyWrite, static_cast<std::ptrdiff_t>(at), static_cast<std::ptrdiff_t>(to_at), static_cast<std::ptrdiff_t>(bytes));
}
inline WGPUCommandBuffer wgpuCommandEncoderFinish(WGPUCommandEncoder, const void *) { return 0; }
inline void wgpuQueueSubmit(int, int, const WGPUCommandBuffer *) { gl::pFlush(); }
inline void wgpuCommandBufferRelease(WGPUCommandBuffer) {}
inline void wgpuCommandEncoderRelease(WGPUCommandEncoder) {}

struct PendingMap {
    gl::Sync fence;
    WGPUBufferMapCallbackInfo info;
};
inline std::vector<PendingMap> g_maps;

inline void wgpuBufferMapAsync(WGPUBuffer, int, std::size_t, std::size_t, const WGPUBufferMapCallbackInfo &info) {
    g_maps.push_back({gl::pFenceSync(0x9117, 0), info});
    gl::pFlush();
}

inline void wgpuDevicePoll(int, bool wait, const void *) {
    while (!g_maps.empty()) {
        const PendingMap m = g_maps.front();
        const gl::Enum r = gl::pClientWaitSync(m.fence, 1, wait ? 1000000000ull : 0ull);
        if (r == 0x911B) return; // still running
        gl::pDeleteSync(m.fence);
        g_maps.erase(g_maps.begin());
        m.info.callback(WGPUMapAsyncStatus_Success, WGPUStringView{"", 0}, m.info.userdata1, m.info.userdata2);
    }
}

inline const void *wgpuBufferGetConstMappedRange(WGPUBuffer b, std::size_t offset, std::size_t bytes) {
    gl::pBindBuffer(gl::kCopyRead, b->id);
    const void *p = gl::pMapBufferRange(gl::kCopyRead, static_cast<std::ptrdiff_t>(offset), static_cast<std::ptrdiff_t>(bytes), 1);
    b->mapped = p != nullptr;
    gl::check("map");
    return p;
}

inline void wgpuBufferUnmap(WGPUBuffer b) {
    if (!b->mapped) return;
    gl::pBindBuffer(gl::kCopyRead, b->id);
    gl::pUnmapBuffer(gl::kCopyRead);
    b->mapped = false;
}

}
