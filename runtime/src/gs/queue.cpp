#include "queue.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/threading.h>
#elif defined(__linux__) && !defined(__SWITCH__)
#include <ctime>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#else
#include <chrono>
#include <thread>
#endif

// Messages without a full barrier, see Ring::post. Can be asked for elsewhere to test it.
#if defined(__SWITCH__) && !defined(PS2_LIGHT_POST)
#define PS2_LIGHT_POST
#endif

namespace ps2::gs::queue {

namespace {

constexpr std::uint64_t align16(std::uint64_t n) { return (n + 15) & ~15ull; }

Ring g_render, g_vu;
thread_local Role g_role = Role::Emulation;
std::atomic<std::uint64_t> g_waited_us[3] = {};

struct WaitTimer {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~WaitTimer() {
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
        g_waited_us[static_cast<int>(g_role)].fetch_add(static_cast<std::uint64_t>(us), std::memory_order_relaxed);
    }
};

#if defined(__linux__) && !defined(__EMSCRIPTEN__) && !defined(__SWITCH__)
void futex_wait(std::atomic<std::uint32_t> &word, std::uint32_t seen, int timeout_ms) {
    timespec limit{timeout_ms / 1000, static_cast<long>(timeout_ms % 1000) * 1000000L};
    syscall(SYS_futex, reinterpret_cast<std::uint32_t *>(&word), FUTEX_WAIT_PRIVATE, seen, timeout_ms < 0 ? nullptr : &limit, nullptr, 0);
}

void futex_wake(std::atomic<std::uint32_t> &word) { syscall(SYS_futex, reinterpret_cast<std::uint32_t *>(&word), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0); }
#endif

}

#ifdef __EMSCRIPTEN__
EM_ASYNC_JS(void, ps2_wait_async, (std::atomic<std::uint32_t> *word, std::uint32_t seen, int timeout_ms), {
    const result = Atomics.waitAsync(HEAP32, word >> 2, seen, timeout_ms);
    if (result.async) await result.value;
});
#endif

std::atomic<std::uint64_t> g_parts[static_cast<int>(Part::Count)];

// One thread adds to each part.
void add_ticks(Part part, std::uint64_t spent) {
    auto &p = g_parts[static_cast<int>(part)];
    p.store(p.load(std::memory_order_relaxed) + spent, std::memory_order_relaxed);
}

double part_ms(Part part) {
#ifdef __SWITCH__
    constexpr double kPerMs = 19200.0;
#else
    constexpr double kPerMs = 1e6;
#endif
    return static_cast<double>(g_parts[static_cast<int>(part)].load(std::memory_order_relaxed)) / kPerMs;
}

double waited_ms(Role role) { return static_cast<double>(g_waited_us[static_cast<int>(role)].load(std::memory_order_relaxed)) / 1000.0; }

void wait(std::atomic<std::uint32_t> &value, std::uint32_t seen) {
    const WaitTimer timer;
#ifdef __EMSCRIPTEN__
    emscripten_futex_wait(&value, seen, INFINITY);
#elif defined(__linux__) && !defined(__SWITCH__)
    futex_wait(value, seen, -1);
#else
    value.wait(seen);
#endif
}

void notify(std::atomic<std::uint32_t> &value) {
#ifdef __EMSCRIPTEN__
    emscripten_futex_wake(&value, INT_MAX);
#elif defined(__linux__) && !defined(__SWITCH__)
    futex_wake(value);
#else
    value.notify_all();
#endif
}

Ring &render() { return g_render; }
Ring &vu() { return g_vu; }
Role &role() { return g_role; }

Ring &outbox() {
    if (g_role == Role::Emulation && g_vu.active()) return g_vu;
    return g_render;
}

bool active() { return g_render.active(); }
bool vu_active() { return g_vu.active(); }

void post(Type type, std::uint32_t arg0, std::uint32_t arg1, const void *data, std::uint32_t bytes) { outbox().post(type, arg0, arg1, data, bytes); }

void Ring::start(std::size_t capacity) {
    buffer_ = std::make_unique<std::uint8_t[]>(capacity);
    capacity_ = capacity; // a power of two
}

void Ring::post(Type type, std::uint32_t arg0, std::uint32_t arg1, const void *data, std::uint32_t bytes) {
    const std::uint64_t need = sizeof(Header) + align16(bytes);
    std::uint64_t head = head_.load(std::memory_order_relaxed);
    for (;;) {
        const std::uint64_t pos = head & (capacity_ - 1);
        const std::uint64_t pad = pos + need > capacity_ ? capacity_ - pos : 0;
        std::uint32_t seen = 0;
        if (head + pad + need - tail_seen_ > capacity_) {
            seen = freed_.load(std::memory_order_acquire);
            tail_seen_ = tail_.load(std::memory_order_acquire);
        }
        if (head + pad + need - tail_seen_ <= capacity_) {
            if (pad) {
                const Header wrap{kWrap, 0, 0, 0};
                std::memcpy(buffer_.get() + pos, &wrap, sizeof wrap);
                head += pad;
            }
            break;
        }
        producer_waiting_.store(1);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (head + pad + need - tail_.load() > capacity_) wait(freed_, seen);
    }
    std::uint8_t *at = buffer_.get() + (head & (capacity_ - 1));
    const Header h{type, bytes, arg0, arg1};
    std::memcpy(at, &h, sizeof h);
    if (bytes) std::memcpy(at + sizeof h, data, bytes);
    head_.store(head + need, std::memory_order_release);
    // Either this sees the other thread about to sleep, or that thread sees the message.
#ifndef PS2_LIGHT_POST
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    // On Switch a full barrier here waits until all of the message has left the core, most of what a message costs.
    // There the sleeper looks again a little later instead, and never sleeps long (wait_for_work).
    if (consumer_waiting_.load(std::memory_order_relaxed)) wake();
}

void Ring::wake() {
    // The flag goes first: the sleeper reads the counter before it raises the flag, so whoever's flag this takes down is
    // sure to find the counter changed. The other way round the flag of its next sleep could be lost.
    const bool sleeping = consumer_waiting_.exchange(0) != 0;
    posted_.fetch_add(1);
    if (!sleeping) return;
#if !defined(__EMSCRIPTEN__) && !(defined(__linux__) && !defined(__SWITCH__))
    { std::lock_guard<std::mutex> lock(wake_mutex_); }
    wake_cv_.notify_all();
#else
    notify(posted_);
#endif
}
bool Ring::peek(Header &header, const std::uint8_t *&payload) {
    std::uint64_t tail = tail_.load(std::memory_order_relaxed);
    for (;;) {
        if (tail == head_seen_) {
            head_seen_ = head_.load(std::memory_order_acquire);
            if (tail == head_seen_) return false;
        }
        const std::uint64_t pos = tail & (capacity_ - 1);
        std::memcpy(&header, buffer_.get() + pos, sizeof header);
        if (header.type != kWrap) {
            payload = buffer_.get() + pos + sizeof header;
            return true;
        }
        tail += capacity_ - pos;
        tail_.store(tail, std::memory_order_release);
    }
}

void Ring::pop(const Header &header) {
    tail_.store(tail_.load(std::memory_order_relaxed) + sizeof(Header) + align16(header.bytes), std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (producer_waiting_.load(std::memory_order_relaxed)) {
        producer_waiting_.store(0);
        freed_.fetch_add(1);
        notify(freed_);
    }
}

void Ring::wait_for_work(int timeout_ms) {
#ifdef __SWITCH__
    // Messages come a few microseconds apart, falling asleep and being woken costs both threads more than that. Each
    // thread has its core to itself, so nobody is kept waiting by this.
    {
        const WaitTimer watching;
        const std::uint64_t until = ticks() + 19200 / 25; // 40 microseconds
        const std::uint64_t taken = tail_.load(std::memory_order_relaxed);
        const std::uint32_t before = posted_.load(std::memory_order_relaxed);
        do {
            if (head_.load(std::memory_order_acquire) != taken || posted_.load(std::memory_order_relaxed) != before) return;
            for (int i = 0; i < 16; ++i) __asm__ volatile("yield");
        } while (ticks() < until);
    }
#endif
    const std::uint32_t seen = posted_.load();
    consumer_waiting_.store(1);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (head_.load() != tail_.load()) {
        consumer_waiting_.store(0);
        return;
    }
    const WaitTimer timer;
#ifdef PS2_LIGHT_POST
    // A message may have been on its way out of the other core while its sender still saw the flag down.
    for (const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(5); std::chrono::steady_clock::now() < until;) {
        if (head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_relaxed)) continue;
        consumer_waiting_.store(0);
        return;
    }
    timeout_ms = timeout_ms < 0 ? 2 : std::min(timeout_ms, 2);
#endif
#ifdef __EMSCRIPTEN__
    if (emscripten_is_main_browser_thread()) ps2_wait_async(&posted_, seen, timeout_ms);
    else emscripten_futex_wait(&posted_, seen, timeout_ms);
#elif defined(__linux__) && !defined(__SWITCH__)
    futex_wait(posted_, seen, timeout_ms);
#else
    std::unique_lock<std::mutex> lock(wake_mutex_);
    const auto woken = [&] { return posted_.load() != seen || head_.load() != tail_.load(); };
    if (timeout_ms < 0) wake_cv_.wait(lock, woken);
    else wake_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), woken);
    consumer_waiting_.store(0);
#endif
}

}
