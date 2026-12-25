#include "rows.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

#if defined(__SWITCH__)
#include <pthread.h>
#include <switch.h>
#elif !defined(__EMSCRIPTEN__)
#include <thread>
#endif

namespace ps2::gs::raster {

#ifdef __EMSCRIPTEN__

void share_rows(int first, int last, void (*work)(const void *, int, int), const void *context) { work(context, first, last); }

#else

namespace {

constexpr int kBand = 8;

struct Job {
    void (*work)(const void *, int, int) = nullptr;
    const void *context = nullptr;
    int last = 0;
    std::atomic<int> next{0};
} g_job;

// A helper counts itself in before looking at g_open, and the owner closes the job before
// waiting for the count to drop, so a late helper never touches a job that is over.
std::atomic<bool> g_open{false};
std::atomic<int> g_busy{0};
std::atomic<std::uint32_t> g_generation{0};

void take_bands() {
    for (;;) {
        const int first = g_job.next.fetch_add(kBand);
        if (first > g_job.last) return;
        g_job.work(g_job.context, first, std::min(first + kBand - 1, g_job.last));
    }
}

void help() {
    std::uint32_t seen = 0;
    for (;;) {
        g_generation.wait(seen);
        seen = g_generation.load();
        g_busy.fetch_add(1);
        if (g_open.load()) take_bands();
        g_busy.fetch_sub(1);
    }
}

int start_helpers() {
    const char *spec = std::getenv("PS2_RASTER_THREADS");
    int wanted = spec ? std::atoi(spec) - 1 : 2;
    wanted = std::clamp(wanted, 0, 7);
#ifdef __SWITCH__
    // The renderer owns core 1; the helpers use what the EE (0) and VU (2) threads leave idle.
    static const int cores[2] = {0, 2};
    int started = 0;
    for (; started < std::min(wanted, 2); ++started) {
        pthread_t thread;
        if (pthread_create(&thread, nullptr, [](void *core) -> void * {
                const int id = *static_cast<const int *>(core);
                svcSetThreadCoreMask(CUR_THREAD_HANDLE, id, 1u << id);
                svcSetThreadPriority(CUR_THREAD_HANDLE, 0x3B);
                help();
                return nullptr;
            }, const_cast<int *>(&cores[started])) != 0) break;
        pthread_detach(thread);
    }
    return started;
#else
    for (int i = 0; i < wanted; ++i) std::thread(help).detach();
    return wanted;
#endif
}

}

void share_rows(int first, int last, void (*work)(const void *, int, int), const void *context) {
    static const int helpers = start_helpers();
    if (!helpers) return work(context, first, last);
    g_job.work = work;
    g_job.context = context;
    g_job.last = last;
    g_job.next.store(first);
    g_open.store(true);
    g_generation.fetch_add(1);
    g_generation.notify_all();
    take_bands();
    g_open.store(false);
    while (g_busy.load()) {
#ifdef __SWITCH__
        svcSleepThread(0);
#else
        std::this_thread::yield();
#endif
    }
}

#endif

}
