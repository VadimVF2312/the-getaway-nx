// Sampling profiler for the Windows test runner: PS2_SAMPLE=<file> records where the calling thread spends its time.
#define NOMINMAX
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <unordered_map>

#include "sample_win.hpp"

namespace {
std::atomic<bool> g_stop{false};
std::thread g_thread;
std::string g_path;
std::unordered_map<std::uint64_t, std::uint32_t> g_hits;
}

void start_sampler(const char *path) {
    g_path = path;
    HANDLE target = nullptr;
    DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &target, 0, FALSE, DUPLICATE_SAME_ACCESS);
    g_hits.reserve(1u << 18);
    g_thread = std::thread([target] {
        while (!g_stop.load()) {
            Sleep(1);
            if (SuspendThread(target) == static_cast<DWORD>(-1)) break;
            CONTEXT context{};
            context.ContextFlags = CONTEXT_CONTROL;
            const BOOL ok = GetThreadContext(target, &context);
            ResumeThread(target);
            if (ok) ++g_hits[context.Rip];
        }
        CloseHandle(target);
    });
}

void stop_sampler() {
    if (!g_thread.joinable()) return;
    g_stop.store(true);
    g_thread.join();
    const auto base = reinterpret_cast<std::uint64_t>(GetModuleHandleW(nullptr));
    if (std::FILE *f = std::fopen(g_path.c_str(), "w")) {
        for (const auto &[rip, count] : g_hits) std::fprintf(f, "%llx %u\n", static_cast<unsigned long long>(rip - base), count);
        std::fclose(f);
    }
}
