#pragma once

#include <atomic>
#include <chrono>
#if !defined(__EMSCRIPTEN__) && !(defined(__linux__) && !defined(__SWITCH__))
#include <condition_variable>
#include <mutex>
#endif
#include <cstddef>
#include <cstdint>
#include <memory>

namespace ps2::gs::queue {

enum Type : std::uint32_t { kWrap, kGif, kGifReset, kReset, kSoftReset, kVblank, kPresent, kDownload, kVif1, kVif1Tag, kVif1Write, kVuReset, kState, kVuFence, kDownloadAsync, kPath3Idle };

enum class Role { Emulation, Vu, Render };

struct Header {
    std::uint32_t type, bytes, arg0, arg1;
};

// One thread posts, one takes. Each keeps what it last saw of the other's place, so that a message costs neither of them a
// look into the other's cache unless it has to; and the sleeper is only looked after when there is one.
class Ring {
public:
    void start(std::size_t capacity);
    bool active() const { return capacity_ != 0; }
    void post(Type type, std::uint32_t arg0, std::uint32_t arg1, const void *data, std::uint32_t bytes);
    bool peek(Header &header, const std::uint8_t *&payload);
    void pop(const Header &header);
    void wait_for_work(int timeout_ms);
    void wake();

private:
    std::unique_ptr<std::uint8_t[]> buffer_;
    std::uint64_t capacity_ = 0;
    alignas(64) std::atomic<std::uint64_t> head_{0};
    std::uint64_t tail_seen_ = 0; // by the one that posts
    alignas(64) std::atomic<std::uint64_t> tail_{0};
    std::uint64_t head_seen_ = 0; // by the one that takes
    alignas(64) std::atomic<std::uint32_t> consumer_waiting_{0};
    std::atomic<std::uint32_t> producer_waiting_{0};
    alignas(64) std::atomic<std::uint32_t> posted_{0};
    std::atomic<std::uint32_t> freed_{0};
#if !defined(__EMSCRIPTEN__) && !(defined(__linux__) && !defined(__SWITCH__))
    std::mutex wake_mutex_;
    std::condition_variable wake_cv_;
#endif
};

Ring &render();
Ring &vu();
Role &role();
Ring &outbox();

bool active();
bool vu_active();
void post(Type type, std::uint32_t arg0, std::uint32_t arg1, const void *data, std::uint32_t bytes);

void wait(std::atomic<std::uint32_t> &value, std::uint32_t seen);
double waited_ms(Role role);

// Where the time of the threads goes, for the log.
enum class Part { Programs, Packets, Count };
inline std::uint64_t ticks() {
#ifdef __SWITCH__
    std::uint64_t t;
    __asm__ volatile("mrs %0, cntpct_el0" : "=r"(t));
    return t;
#else
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
}
void add_ticks(Part part, std::uint64_t spent);
double part_ms(Part part);
void notify(std::atomic<std::uint32_t> &value);

}
