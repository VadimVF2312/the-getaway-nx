// Sampling profiler for the console: a few hundred times a second one of the game's threads is stopped for an instant and
// its place in the program, with the calls that led there, is counted. scripts/switch_samples.py puts names to the numbers.
#include "sample_switch.hpp"

#include "ps2/system.hpp"

#include <switch.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

bool g_profile_on = true;

extern "C" char _start[]; // where the program begins

namespace {
constexpr int kThreads = 3, kDepth = 5;
constexpr std::uint32_t kSlots = 1u << 14;
constexpr std::uint64_t kWindow = 60, kWindows = 30; // seconds of play in one part of the file, parts at most

struct Target {
    const char *name;
    Handle handle;
    std::uint64_t stack_from, stack_to;
};
struct Slot {
    std::uint32_t count, thread;
    std::uint32_t at[kDepth]; // from the start of the program; 0 is none
};

Target g_targets[kThreads];
std::atomic<int> g_ready{0};
std::atomic<bool> g_stop{false};
bool g_running = false;
Thread g_thread;
int g_wanted = 0;
char g_path[128];
Slot g_slots[kSlots];

// Nothing in here may allocate or take a lock: the stopped thread can be holding it.
bool take(const Target &t, Slot &s) {
    ThreadContext c;
    if (R_FAILED(svcSetThreadActivity(t.handle, ThreadActivity_Paused))) return false;
    Result rc = 1;
    for (int tries = 0; tries < 50 && R_FAILED(rc); ++tries) {
        rc = svcGetThreadContext3(&c, t.handle);
        if (R_FAILED(rc)) svcSleepThread(2000);
    }
    if (R_SUCCEEDED(rc)) {
        const auto base = reinterpret_cast<std::uint64_t>(_start);
        const auto offset = [&](std::uint64_t a) { return a > base && a - base < 0x10000000u ? static_cast<std::uint32_t>(a - base) : 0u; };
        s.at[0] = offset(c.pc.x) & ~15u;
        s.at[1] = offset(c.lr);
        std::uint64_t fp = c.fp, low = c.sp;
        for (int i = 2; i < kDepth; ++i) {
            s.at[i] = 0;
            if (fp < low || fp < t.stack_from || fp + 16 > t.stack_to || (fp & 7)) {
                fp = ~0ull;
                continue;
            }
            std::uint64_t frame[2];
            std::memcpy(frame, reinterpret_cast<const void *>(fp), sizeof frame);
            s.at[i] = offset(frame[1]);
            low = fp + 16;
            fp = frame[0];
        }
    }
    svcSetThreadActivity(t.handle, ThreadActivity_Runnable);
    return R_SUCCEEDED(rc);
}

bool add(const Slot &s) {
    std::uint32_t h = 2166136261u ^ s.thread;
    for (const std::uint32_t a : s.at) h = (h ^ a) * 16777619u, h ^= h >> 15;
    for (std::uint32_t i = 0; i < 64; ++i) {
        Slot &to = g_slots[(h + i) & (kSlots - 1)];
        if (!to.count) {
            to = s;
            to.count = 1;
            return true;
        }
        if (to.thread == s.thread && !std::memcmp(to.at, s.at, sizeof s.at)) {
            ++to.count;
            return true;
        }
    }
    return false;
}

void write_window(std::uint64_t from, std::uint32_t lost) {
    std::FILE *f = std::fopen(g_path, "ab");
    if (!f) return;
    std::fprintf(f, "window %llu %llu lost %u\n", static_cast<unsigned long long>(from), static_cast<unsigned long long>(ps2::frame_count()), lost);
    for (const Slot &s : g_slots)
        if (s.count) std::fprintf(f, "%s %u %x %x %x %x %x\n", g_targets[s.thread].name, s.count, s.at[0], s.at[1], s.at[2], s.at[3], s.at[4]);
    std::fclose(f);
}

void sample(void *) {
    while (g_ready.load() < g_wanted && !g_stop.load()) svcSleepThread(10000000);
    const std::uint64_t second = armGetSystemTickFreq();
    for (std::uint64_t w = 0; w < kWindows && !g_stop.load(); ++w) {
        std::memset(g_slots, 0, sizeof g_slots);
        const std::uint64_t started = armGetSystemTick(), from = ps2::frame_count();
        std::uint32_t lost = 0;
        for (std::uint32_t n = 0; !g_stop.load() && armGetSystemTick() - started < second * kWindow; ++n) {
            svcSleepThread(3000000);
            Slot s{};
            s.thread = n % static_cast<std::uint32_t>(g_wanted);
            if (!take(g_targets[s.thread], s) || !add(s)) ++lost;
        }
        write_window(from, lost);
    }
}
}

void sample_this_thread(const char *name) {
    if (!g_profile_on) return;
    static std::atomic<int> reserved{0};
    const int slot = reserved.fetch_add(1);
    if (slot >= kThreads) return;
    MemoryInfo info{};
    u32 page = 0;
    const auto here = reinterpret_cast<std::uint64_t>(__builtin_frame_address(0));
    svcQueryMemory(&info, &page, here);
    g_targets[slot] = {name, threadGetSelf()->handle, info.addr, info.addr + info.size};
    g_ready.fetch_add(1);
}

void start_switch_sampler(const char *path, int threads) {
    if (!g_profile_on) return;
    std::snprintf(g_path, sizeof g_path, "%s", path);
    g_wanted = threads < kThreads ? threads : kThreads;
    if (std::FILE *f = std::fopen(g_path, "wb")) {
        std::fprintf(f, "getaway samples\n");
        std::fclose(f);
    }
    // Above the game's own threads, or it would only see them where they wait.
    Result rc = threadCreate(&g_thread, sample, nullptr, nullptr, 64u << 10, 0x2B, 1);
    if (R_SUCCEEDED(rc)) rc = threadStart(&g_thread);
    g_running = R_SUCCEEDED(rc);
    std::fprintf(stderr, "[profile] %s: 0x%X\n", g_path, rc);
}

void stop_switch_sampler() {
    if (!g_running) return;
    g_stop.store(true);
    threadWaitForExit(&g_thread);
    threadClose(&g_thread);
    g_running = false;
}