#include "window.hpp"

#include "ps2/disc.hpp"
#include "ps2/system.hpp"

#include <SDL.h>
#if !defined(__SWITCH__)
#include <SDL_syswm.h>
#endif
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <SDL_metal.h>
#include <mach/mach.h>
#endif
#ifdef __SWITCH__
#include "sample_switch.hpp"
#include <switch.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifdef __SWITCH__
#include <pthread.h>
#endif

namespace {

enum Button : std::uint16_t {
    kSelect = 1u << 0, kL3 = 1u << 1, kR3 = 1u << 2, kStart = 1u << 3,
    kUp = 1u << 4, kRight = 1u << 5, kDown = 1u << 6, kLeft = 1u << 7,
    kL2 = 1u << 8, kR2 = 1u << 9, kL1 = 1u << 10, kR1 = 1u << 11,
    kTriangle = 1u << 12, kCircle = 1u << 13, kCross = 1u << 14, kSquare = 1u << 15,
};

struct KeyBinding {
    SDL_Scancode key;
    std::uint16_t button;
};

constexpr KeyBinding kKeys[] = {
    {SDL_SCANCODE_UP, kUp},         {SDL_SCANCODE_DOWN, kDown},     {SDL_SCANCODE_LEFT, kLeft},
    {SDL_SCANCODE_RIGHT, kRight},   {SDL_SCANCODE_Z, kCross},       {SDL_SCANCODE_X, kCircle},
    {SDL_SCANCODE_A, kSquare},      {SDL_SCANCODE_S, kTriangle},    {SDL_SCANCODE_Q, kL1},
    {SDL_SCANCODE_W, kR1},          {SDL_SCANCODE_1, kL2},          {SDL_SCANCODE_2, kR2},
    {SDL_SCANCODE_RETURN, kStart},  {SDL_SCANCODE_BACKSPACE, kSelect},
};

struct PadBinding {
    SDL_GameControllerButton button;
    std::uint16_t mask;
};

constexpr PadBinding kPadButtons[] = {
    {SDL_CONTROLLER_BUTTON_A, kCross},          {SDL_CONTROLLER_BUTTON_B, kCircle},
    {SDL_CONTROLLER_BUTTON_X, kSquare},         {SDL_CONTROLLER_BUTTON_Y, kTriangle},
    {SDL_CONTROLLER_BUTTON_LEFTSHOULDER, kL1},  {SDL_CONTROLLER_BUTTON_RIGHTSHOULDER, kR1},
    {SDL_CONTROLLER_BUTTON_LEFTSTICK, kL3},     {SDL_CONTROLLER_BUTTON_RIGHTSTICK, kR3},
    {SDL_CONTROLLER_BUTTON_BACK, kSelect},      {SDL_CONTROLLER_BUTTON_START, kStart},
    {SDL_CONTROLLER_BUTTON_DPAD_UP, kUp},       {SDL_CONTROLLER_BUTTON_DPAD_DOWN, kDown},
    {SDL_CONTROLLER_BUTTON_DPAD_LEFT, kLeft},   {SDL_CONTROLLER_BUTTON_DPAD_RIGHT, kRight},
};

SDL_Window *g_window = nullptr;
SDL_Renderer *g_renderer = nullptr;
SDL_Texture *g_texture = nullptr;
SDL_AudioDeviceID g_audio = 0;
// the keyboard drives the first controller port along with the first game controller, a second one is player 2
SDL_GameController *g_pads[2] = {};
std::uint32_t g_tex_w = 0, g_tex_h = 0;
std::uint64_t g_last = 0;
std::vector<std::uint32_t> g_pixels;
bool g_gpu_present = false;

#ifdef __SWITCH__
// libnx starts every thread on the process default core, so each one is pinned to its own.
void use_core(int core) {
    const Result rc = svcSetThreadCoreMask(CUR_THREAD_HANDLE, core, 1u << core);
    if (R_FAILED(rc)) std::fprintf(stderr, "[switch] cannot move thread to core %d: 0x%X\n", core, rc);
}
#endif

#ifdef PS2_GL
SDL_GLContext g_context = nullptr;

// Desktop OpenGL 4.3 or OpenGL ES 3.1, whichever the driver has: both come with compute shaders.
bool open_gl_window(const char *title, int width, int height, Uint32 flags) {
    struct Version { int profile, major, minor; };
    for (const Version v : {Version{SDL_GL_CONTEXT_PROFILE_CORE, 4, 3}, Version{SDL_GL_CONTEXT_PROFILE_ES, 3, 1}}) {
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, v.profile);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, v.major);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, v.minor);
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 0);
        g_window = SDL_CreateWindow(title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, width, height, flags | SDL_WINDOW_OPENGL);
        if (g_window) g_context = SDL_GL_CreateContext(g_window);
        if (g_context) {
            SDL_GL_MakeCurrent(g_window, g_context);
#ifdef __SWITCH__
            SDL_GL_SetSwapInterval(1);
#else
            SDL_GL_SetSwapInterval(0);
#endif
            ps2::g_options.gl_proc = [](const char *name) -> void * { return SDL_GL_GetProcAddress(name); };
            ps2::g_options.gl_swap = [] { SDL_GL_SwapWindow(g_window); };
            return true;
        }
        std::fprintf(stderr, "[window] no OpenGL%s %d.%d: %s\n", v.profile == SDL_GL_CONTEXT_PROFILE_ES ? " ES" : "", v.major, v.minor, SDL_GetError());
        if (g_window) SDL_DestroyWindow(g_window);
        g_window = nullptr;
    }
    return false;
}

void close_gl() {
    ps2::g_options.gl_proc = nullptr;
    ps2::g_options.gl_swap = nullptr;
    if (g_context) SDL_GL_DeleteContext(g_context);
    g_context = nullptr;
}
#endif

bool create_renderer() {
#ifdef PS2_GL
    close_gl();
#endif
    g_renderer = SDL_CreateRenderer(g_window, -1, SDL_RENDERER_ACCELERATED);
    if (!g_renderer) g_renderer = SDL_CreateRenderer(g_window, -1, SDL_RENDERER_SOFTWARE);
    if (!g_renderer) {
        std::fprintf(stderr, "SDL: %s\n", SDL_GetError());
        return false;
    }
    return true;
}

bool attach_gpu() {
#ifdef PS2_GL
    if (g_context) {
        ps2::WindowTarget target;
        int w = 0, h = 0;
        SDL_GL_GetDrawableSize(g_window, &w, &h);
        std::fprintf(stderr, "[window] output %dx%d\n", w, h);
        target.kind = ps2::WindowTarget::GL;
        target.width = static_cast<std::uint32_t>(w);
        target.height = static_cast<std::uint32_t>(h);
        return ps2::attach_window(target);
    }
    return false;
#endif
#ifdef __SWITCH__
    (void)g_window;
    return false;
#else
    if (std::getenv("PS2_SDL_RENDERER")) return false;
    SDL_SysWMinfo info;
    SDL_VERSION(&info.version);
    if (!SDL_GetWindowWMInfo(g_window, &info)) return false;
    ps2::WindowTarget target;
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(g_window, &w, &h);
    target.width = static_cast<std::uint32_t>(w);
    target.height = static_cast<std::uint32_t>(h);
#ifdef __APPLE__
    if (info.subsystem == SDL_SYSWM_COCOA) {
        SDL_MetalView view = SDL_Metal_CreateView(g_window);
        if (!view) return false;
        target.kind = ps2::WindowTarget::Metal;
        target.surface = SDL_Metal_GetLayer(view);
        SDL_Metal_GetDrawableSize(g_window, &w, &h);
        target.width = static_cast<std::uint32_t>(w);
        target.height = static_cast<std::uint32_t>(h);
        return target.surface && ps2::attach_window(target);
    }
#endif
    switch (info.subsystem) {
#if defined(SDL_VIDEO_DRIVER_X11)
    case SDL_SYSWM_X11:
        target.kind = ps2::WindowTarget::X11;
        target.display = info.info.x11.display;
        target.window = static_cast<std::uint64_t>(info.info.x11.window);
        break;
#endif
#if defined(SDL_VIDEO_DRIVER_WAYLAND)
    case SDL_SYSWM_WAYLAND:
        target.kind = ps2::WindowTarget::Wayland;
        target.display = info.info.wl.display;
        target.surface = info.info.wl.surface;
        break;
#endif
    default: return false;
    }
    return ps2::attach_window(target);
#endif
}

std::uint8_t axis(SDL_GameController *pad, SDL_GameControllerAxis a) {
    const int v = SDL_GameControllerGetAxis(pad, a);
    return static_cast<std::uint8_t>(std::clamp((v + 32768) >> 8, 0, 255));
}

void rumble(int port) {
    static double last_strong[2] = {};
    static bool last_weak[2] = {};
    static Uint32 sent[2] = {};
    SDL_GameController *pad = g_pads[port];
    if (!pad) return;
    const std::uint16_t motors = ps2::pad_rumble(port);
    const double strong = (motors >> 8) < 16 ? 0.0 : std::sqrt((motors >> 8) / 255.0);
    const bool weak = motors & 1u;
    const Uint32 now = SDL_GetTicks();
    if (std::fabs(strong - last_strong[port]) <= 0.08 && weak == last_weak[port] && (!(strong > 0.0 || weak) || now - sent[port] < 100)) return;
    last_strong[port] = strong;
    last_weak[port] = weak;
    sent[port] = now;
    SDL_GameControllerRumble(pad, static_cast<Uint16>(strong * 65535.0), weak ? 0xFFFF : 0, strong > 0.0 || weak ? 200 : 0);
}

// a new controller takes the first free port, the second one plugs in player 2
void open_pad(int device) {
    const SDL_JoystickID id = SDL_JoystickGetDeviceInstanceID(device);
    for (SDL_GameController *pad : g_pads)
        if (pad && SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(pad)) == id) return;
    for (int port = 0; port < 2; ++port)
        if (!g_pads[port]) {
            g_pads[port] = SDL_GameControllerOpen(device);
            return;
        }
}

void poll_port(int port) {
    static bool plugged[2] = {};
    SDL_GameController *pad = g_pads[port];
    if (port > 0 && plugged[port] != (pad != nullptr)) {
        plugged[port] = pad != nullptr;
        ps2::set_pad_connected(port, plugged[port]);
    }
    std::uint16_t pressed = 0;
    std::uint8_t l2 = 0xFF, r2 = 0xFF;
    std::uint8_t lx = 0x80, ly = 0x80, rx = 0x80, ry = 0x80;
    if (port == 0) {
        const Uint8 *keys = SDL_GetKeyboardState(nullptr);
        for (const KeyBinding &b : kKeys)
            if (keys[b.key]) pressed |= b.button;
        if (keys[SDL_SCANCODE_LEFT]) lx = 0x00;
        if (keys[SDL_SCANCODE_RIGHT]) lx = 0xFF;
        if (keys[SDL_SCANCODE_UP]) ly = 0x00;
        if (keys[SDL_SCANCODE_DOWN]) ly = 0xFF;
    }
    if (pad) {
        for (const PadBinding &b : kPadButtons)
            if (SDL_GameControllerGetButton(pad, b.button)) pressed |= b.mask;
        const auto trigger = [&](SDL_GameControllerAxis a, std::uint16_t bit, std::uint8_t &pressure) {
            const int v = SDL_GameControllerGetAxis(pad, a);
            if (v <= 2000 || (pressed & bit)) return;
            pressed |= bit;
            pressure = static_cast<std::uint8_t>(std::max(1, v * 255 / 32767));
        };
        trigger(SDL_CONTROLLER_AXIS_TRIGGERLEFT, kL2, l2);
        trigger(SDL_CONTROLLER_AXIS_TRIGGERRIGHT, kR2, r2);
        if (lx == 0x80) lx = axis(pad, SDL_CONTROLLER_AXIS_LEFTX);
        if (ly == 0x80) ly = axis(pad, SDL_CONTROLLER_AXIS_LEFTY);
        rx = axis(pad, SDL_CONTROLLER_AXIS_RIGHTX);
        ry = axis(pad, SDL_CONTROLLER_AXIS_RIGHTY);
    }
    rumble(port);
    static std::uint64_t last[2] = {~0ull, ~0ull};
    const std::uint64_t state = pressed | (static_cast<std::uint64_t>(rx) << 16) | (static_cast<std::uint64_t>(ry) << 24) | (static_cast<std::uint64_t>(lx) << 32) |
                                (static_cast<std::uint64_t>(ly) << 40) | (static_cast<std::uint64_t>(l2) << 48) | (static_cast<std::uint64_t>(r2) << 56);
    if (state == last[port]) return;
    last[port] = state;
    ps2::set_pad_pressure(8, l2, port);
    ps2::set_pad_pressure(9, r2, port);
    ps2::set_pad_buttons(pressed, port);
    ps2::set_pad_axis(0, rx, port);
    ps2::set_pad_axis(1, ry, port);
    ps2::set_pad_axis(2, lx, port);
    ps2::set_pad_axis(3, ly, port);
}

void poll() {
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        if (e.type == SDL_QUIT) ps2::halt("window closed");
        if (e.type == SDL_KEYDOWN && e.key.keysym.scancode == SDL_SCANCODE_F11 && !e.key.repeat) {
            const bool full = SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN;
            SDL_SetWindowFullscreen(g_window, full ? 0 : SDL_WINDOW_FULLSCREEN_DESKTOP);
            SDL_ShowCursor(full ? SDL_ENABLE : SDL_DISABLE);
        }
        if (e.type == SDL_WINDOWEVENT && e.window.event == SDL_WINDOWEVENT_SIZE_CHANGED && g_gpu_present) {
            int w = 0, h = 0;
#ifdef __APPLE__
            SDL_Metal_GetDrawableSize(g_window, &w, &h);
#else
            SDL_GetWindowSizeInPixels(g_window, &w, &h);
#endif
            ps2::resize_window(static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h));
        }
        if (e.type == SDL_CONTROLLERDEVICEADDED) open_pad(e.cdevice.which);
        if (e.type == SDL_CONTROLLERDEVICEREMOVED)
            for (SDL_GameController *&pad : g_pads)
                if (pad && e.cdevice.which == SDL_JoystickInstanceID(SDL_GameControllerGetJoystick(pad))) {
                    SDL_GameControllerClose(pad);
                    pad = nullptr;
                }
    }
    poll_port(0);
    poll_port(1);
}

void show_pixels(const std::uint32_t *rgba, std::uint32_t w, std::uint32_t h) {
    static bool first = true;
    if (first) {
        std::fprintf(stderr, "[window] first frame %ux%u\n", w, h);
        first = false;
    }
    if (w != g_tex_w || h != g_tex_h) {
        if (g_texture) SDL_DestroyTexture(g_texture);
        g_texture = SDL_CreateTexture(g_renderer, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STREAMING, static_cast<int>(w), static_cast<int>(h));
        SDL_RenderSetLogicalSize(g_renderer, static_cast<int>(w), static_cast<int>(w) * (ps2::g_options.widescreen ? 9 : 3) / (ps2::g_options.widescreen ? 16 : 4));
        g_tex_w = w;
        g_tex_h = h;
        std::fprintf(stderr, "[window] texture resize %ux%u\n", w, h);
    }
    SDL_UpdateTexture(g_texture, nullptr, rgba, static_cast<int>(w * 4));
    SDL_RenderClear(g_renderer);
    SDL_RenderCopy(g_renderer, g_texture, nullptr, nullptr);
    SDL_RenderPresent(g_renderer);
}

void present() {
    if (g_gpu_present) {
        ps2::present_frame();
        return;
    }
    std::uint32_t w = 0, h = 0;
    if (ps2::display_frame(g_pixels, w, h)) {
        show_pixels(g_pixels.data(), w, h);
    } else {
        static std::uint32_t n = 0;
        if ((++n % 300) == 1) std::fprintf(stderr, "[window] no display frame yet (%u)\n", n);
    }
}

constexpr Uint32 kAudioBytesPerMs = 48 * 4;

std::atomic<double> g_paced_ms{0.0};

struct PaceTimer {
    std::uint64_t start = SDL_GetPerformanceCounter();
    ~PaceTimer() {
        const double ms = static_cast<double>(SDL_GetPerformanceCounter() - start) * 1000.0 / static_cast<double>(SDL_GetPerformanceFrequency());
        g_paced_ms.store(g_paced_ms.load() + ms);
    }
};

// Finds how often the game may draw and still run at full speed. Called once a screen on the emulation thread.
void adjust_frame_rate() {
    ps2::Options &o = ps2::g_options;
    static std::uint64_t start = 0;
    static double paced = 0, vu_idle = 0, gs_idle = 0;
    static int screens = 0, calm = 0, late = 0, since_lowered = 1000, patience = 4;
    // A picture that lasts several screens is drawn all at once at its start. Room for the emulation to run on
    // meanwhile keeps the sound and the pace even.
    ps2::set_present_backlog(o.frame_limited ? std::max<std::uint32_t>(2, o.frame_interval) : 2);
    if (!o.frame_auto || !o.frame_limited) {
        screens = calm = late = 0;
        return;
    }
    const std::uint64_t now = SDL_GetPerformanceCounter();
    if (screens++ == 0) {
        start = now;
        paced = g_paced_ms.load();
        vu_idle = ps2::vu_thread_idle_ms();
        gs_idle = ps2::thread_waited_ms(2);
        return;
    }
    constexpr int kScreens = 30;
    if (screens <= kScreens) return;
    const double full = kScreens * 1000.0 / (o.pal ? 50.0 : 60.0);
    const double took = static_cast<double>(now - start) * 1000.0 / static_cast<double>(SDL_GetPerformanceFrequency());
    double slept = g_paced_ms.load() - paced;
    if (slept < 0) slept = 0; // the speed display starts it over
    const double vu_slept = ps2::vu_thread_idle_ms() - vu_idle, gs_slept = ps2::thread_waited_ms(2) - gs_idle;
    screens = 0;
    if (since_lowered < 1000) ++since_lowered;
    const std::uint32_t before = o.frame_interval;
    // Would the thread still keep up with one screen less to a picture? The fixed part of its work goes on every
    // screen whatever is drawn: for the emulation that is the sound, the second processor and the game itself.
    const auto fits = [&](double busy, double fixed) {
        const double more = static_cast<double>(o.frame_interval) / (o.frame_interval - 1);
        return busy * (fixed + (1.0 - fixed) * more) < full * 0.94;
    };
    if (took > full * 1.08 && slept < took * 0.1) {
        calm = 0;
        // One slow half second is a file being read or a new shader, not too many pictures; unless there have just
        // been made more of them.
        if (++late >= 2 || since_lowered < 10) {
            if (since_lowered < 10) patience = std::min(patience * 2, 64); // that was tried too early
            o.frame_interval = std::min<std::uint32_t>(6, o.frame_interval + (took > full * 1.6 ? 2 : 1));
            late = 0;
        }
    } else {
        late = 0;
        if (since_lowered == 40) patience = std::max(4, patience / 2);
        // A thread that has never waited is not there.
        const bool room = o.frame_interval > 1 && fits(took - slept, 0.35) && (ps2::vu_thread_idle_ms() <= 0 || fits(took - vu_slept, 0.0)) && (ps2::thread_waited_ms(2) <= 0 || fits(took - gs_slept, 0.0));
        if (!room) calm = 0;
        else if (++calm >= patience) --o.frame_interval, calm = since_lowered = 0;
    }
    if (o.frame_interval != before) std::fprintf(stderr, "[speed] now %u pictures a second at most\n", 60 / o.frame_interval);
}
void pace() {
    adjust_frame_rate();
    const PaceTimer timer;
    if (g_audio) {
        // The audio device clock paces emulation: wait while more than ~80 ms of sound is queued.
        while (SDL_GetQueuedAudioSize(g_audio) > 80 * kAudioBytesPerMs) SDL_Delay(1);
        return;
    }
    const std::uint64_t frequency = SDL_GetPerformanceFrequency();
    const std::uint64_t period = frequency / (ps2::g_options.pal ? 50 : 60);
    const std::uint64_t now = SDL_GetPerformanceCounter();
    if (g_last && now - g_last < period) {
        SDL_Delay(static_cast<Uint32>((period - (now - g_last)) * 1000 / frequency));
        g_last += period;
    } else {
        g_last = now;
    }
}

double process_cpu_seconds() {
#if defined(__APPLE__) || defined(__linux__)
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) + static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
#else
    return 0.0;
#endif
}

double resident_mb() {
#ifdef __APPLE__
    mach_task_basic_info_data_t task{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&task), &count) != KERN_SUCCESS) return 0.0;
    return static_cast<double>(task.resident_size) / (1024.0 * 1024.0);
#elif defined(__linux__)
    long pages = 0, resident = 0;
    if (std::FILE *f = std::fopen("/proc/self/statm", "r")) {
        if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2) resident = 0;
        std::fclose(f);
    }
    return static_cast<double>(resident) * static_cast<double>(sysconf(_SC_PAGESIZE)) / (1024.0 * 1024.0);
#else
    return 0.0;
#endif
}

#ifdef __SWITCH__
// The clocks as they really are, written down when they change: the system moves them on its own, and
// timings from different clocks cannot be compared.
void log_clocks() {
    static const PcvModuleId kIds[3] = {PcvModuleId_CpuBus, PcvModuleId_GPU, PcvModuleId_EMC};
    static const PcvModule kModules[3] = {PcvModule_CpuBus, PcvModule_GPU, PcvModule_EMC};
    static const bool sessions = hosversionAtLeast(8, 0, 0);
    static const Result opened = sessions ? clkrstInitialize() : pcvInitialize();
    static const bool power = R_SUCCEEDED(psmInitialize());
    static u32 last[3] = {};
    static int last_charger = -1;
    static bool failed = false;
    if (failed) return;
    u32 now[3] = {};
    Result rc = opened;
    for (int i = 0; i < 3 && R_SUCCEEDED(rc); ++i) {
        if (sessions) {
            ClkrstSession session;
            if (R_FAILED(rc = clkrstOpenSession(&session, kIds[i], 3))) break;
            rc = clkrstGetClockRate(&session, &now[i]);
            clkrstCloseSession(&session);
        } else {
            rc = pcvGetClockRate(kModules[i], &now[i]);
        }
    }
    if (R_FAILED(rc)) {
        failed = true;
        std::fprintf(stderr, "[clocks] cannot be read: 0x%X\n", rc);
        return;
    }
    // The system can go back to its own handheld clocks (GPU 307 MHz) and still name the configuration asked for at the
    // start. Ask again then, through the default one, since asking for what is set already may do nothing.
    static int asked = 0;
    if (ps2::g_options.fast_clocks && now[1] < 450000000 && asked < 10 && R_SUCCEEDED(apmInitialize())) {
        ApmPerformanceMode mode = ApmPerformanceMode_Invalid;
        u32 config = 0;
        if (R_SUCCEEDED(apmGetPerformanceMode(&mode)) && mode == ApmPerformanceMode_Normal) {
            ++asked;
            apmGetPerformanceConfiguration(mode, &config);
            apmSetPerformanceConfiguration(mode, 0x00020003);
            const Result set = apmSetPerformanceConfiguration(mode, 0x92220007);
            std::fprintf(stderr, "[clocks] GPU at %u MHz with %08X set: asked for the fast clocks again (0x%X)\n", now[1] / 1000000, config, set);
        }
        apmExit();
    }
    PsmChargerType charger = PsmChargerType_Unconnected;
    u32 battery = 0;
    if (power) {
        psmGetChargerType(&charger);
        psmGetBatteryChargePercentage(&battery);
    }
    bool changed = static_cast<int>(charger) != last_charger;
    for (int i = 0; i < 3; ++i) changed |= now[i] / 1000000 != last[i] / 1000000;
    if (!changed) return;
    std::copy(std::begin(now), std::end(now), std::begin(last));
    last_charger = static_cast<int>(charger);
    std::fprintf(stderr, "[clocks] now CPU %u MHz, GPU %u MHz, memory %u MHz, %s, battery %u%%, vblank %llu\n", now[0] / 1000000, now[1] / 1000000, now[2] / 1000000,
                 charger == PsmChargerType_Unconnected ? "no charger" : "on the charger", battery, static_cast<unsigned long long>(ps2::frame_count()));
}
#endif

void show_speed() {    static std::uint64_t start = 0, frames = 0;
    static double cpu_start = 0.0, gpu_start = 0.0, emu_start = 0.0, vu_start = 0.0, gs_start = 0.0;
    static std::uint64_t interpreted_start = 0;
    const auto emu_idle = [] { return ps2::thread_waited_ms(0) + g_paced_ms.load(); };
    const std::uint64_t now = SDL_GetPerformanceCounter();
    if (!start) {
        start = now;
        cpu_start = process_cpu_seconds();
        gpu_start = ps2::gpu_busy_ms();
        emu_start = emu_idle();
        vu_start = ps2::vu_thread_idle_ms();
        gs_start = ps2::thread_waited_ms(2);
        interpreted_start = ps2::vu1_interpreted_calls();
    }
    ++frames;
    const double seconds = static_cast<double>(now - start) / static_cast<double>(SDL_GetPerformanceFrequency());
    if (seconds < 1.0) return;
    const double cpu = process_cpu_seconds(), gpu = ps2::gpu_busy_ms(), emu = emu_idle(), vu = ps2::vu_thread_idle_ms(), gs = ps2::thread_waited_ms(2);
    const std::uint64_t interpreted = ps2::vu1_interpreted_calls();
    char title[256];
    const double queued = g_audio ? SDL_GetQueuedAudioSize(g_audio) / static_cast<double>(kAudioBytesPerMs) : 0.0;
    std::snprintf(title, sizeof title, "The Getaway  %.1f fps  CPU %.0f%%  GPU %.0f%%  idle emu %.0f%% vu %.0f%% gs %.0f%%  RAM %.0f MB  audio %.0f ms",
                  static_cast<double>(frames) / seconds, (cpu - cpu_start) / seconds * 100.0, (gpu - gpu_start) / (seconds * 10.0),
                  (emu - emu_start) / (seconds * 10.0), (vu - vu_start) / (seconds * 10.0), (gs - gs_start) / (seconds * 10.0), resident_mb(), queued);
    if (interpreted > interpreted_start) {
        const std::size_t used = std::strlen(title);
        std::snprintf(title + used, sizeof title - used, "  vu1 interpreted %.0f/s", static_cast<double>(interpreted - interpreted_start) / seconds);
    }
    SDL_SetWindowTitle(g_window, title);
    static int seconds_shown = 0;
    if (++seconds_shown % 5 == 0) {
#ifdef __SWITCH__
        log_clocks();
#endif
        static double last_time = 0.0, last[3] = {};
        const double time = static_cast<double>(now) / static_cast<double>(SDL_GetPerformanceFrequency()), span = (time - last_time) * 10.0;
        const double parts[3] = {ps2::thread_part_ms(0), ps2::thread_part_ms(1), ps2::thread_waited_ms(1) - ps2::vu_thread_idle_ms()};
        std::fprintf(stderr, "[speed]%s, every %u screens, vblank %llu, vu1 programs %.0f%% (waiting for room %.0f%%), gs packets %.0f%%\n", title + 11, ps2::g_options.frame_interval,
                     static_cast<unsigned long long>(ps2::frame_count()), (parts[0] - last[0]) / span, (parts[2] - last[2]) / span, (parts[1] - last[1]) / span);
        last_time = time;
        std::copy(std::begin(parts), std::end(parts), std::begin(last));
    }
    start = now;
    frames = 0;
    emu_start = emu;
    vu_start = vu;
    gs_start = gs;
    interpreted_start = interpreted;
    cpu_start = cpu;
    gpu_start = gpu;
}

void on_vblank() {
    show_speed();
    poll();
    present();
    pace();
}

void queue_audio(const std::int16_t *samples, std::size_t frames) {
    if (SDL_GetQueuedAudioSize(g_audio) > 500 * kAudioBytesPerMs) return;
    SDL_QueueAudio(g_audio, samples, static_cast<Uint32>(frames * 4));
}

}

bool open_window(bool fullscreen) {
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO | SDL_INIT_GAMECONTROLLER) != 0) {
        std::fprintf(stderr, "SDL: %s\n", SDL_GetError());
        return false;
    }
#ifdef __APPLE__
    const Uint32 metal = std::getenv("PS2_SDL_RENDERER") ? 0u : SDL_WINDOW_METAL;
#else
    const Uint32 metal = 0u;
#endif
#ifdef __SWITCH__
    (void)fullscreen;
    // A plain window stays at 1280x720; a full screen one turns to 1920x1080 in the dock.
    const Uint32 flags = metal;
#ifdef PS2_GL
    if (!ps2::g_options.software) open_gl_window("The Getaway", 1280, 720, flags);
#endif
    if (!g_window) g_window = SDL_CreateWindow("The Getaway", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 1280, 720, flags);
#else
    const Uint32 flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI | metal | (fullscreen ? SDL_WINDOW_FULLSCREEN_DESKTOP : 0u);
#ifdef PS2_GL
    if (!ps2::g_options.software) open_gl_window("The Getaway", ps2::g_options.widescreen ? 1280 : 960, 720, flags);
#endif
    if (!g_window) g_window = SDL_CreateWindow("The Getaway", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, ps2::g_options.widescreen ? 1280 : 960, 720, flags);
#endif
    if (!g_window) {
        std::fprintf(stderr, "SDL: %s\n", SDL_GetError());
        return false;
    }
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "linear");
    SDL_AudioSpec want{}, have{};
    want.freq = 48000;
    want.format = AUDIO_S16SYS;
    want.channels = 2;
    want.samples = 1024;
    g_audio = SDL_OpenAudioDevice(nullptr, 0, &want, &have, 0);
    if (g_audio) {
        SDL_PauseAudioDevice(g_audio, 0);
        ps2::set_audio_sink(queue_audio);
    }
    for (int i = 0; i < SDL_NumJoysticks(); ++i)
        if (SDL_IsGameController(i)) open_pad(i);
    if (fullscreen) SDL_ShowCursor(SDL_DISABLE);
    return true;
}

// A context without a visible window, for runs that write frames to files.
bool open_hidden_gl() {
#ifdef PS2_GL
    if (SDL_Init(SDL_INIT_VIDEO) == 0 && open_gl_window("The Getaway", 64, 64, SDL_WINDOW_HIDDEN)) return true;
#endif
    return false;
}

#ifdef __SWITCH__
// Standard configurations of the system (switchbrew.org/wiki/PTM_services): the CPU stays at 1020 MHz, only the GPU and the
// memory go faster. The handheld default is GPU 307 MHz, memory 1331 MHz.
u32 g_clocks_before[2] = {};
bool g_clocks_open = false;

void fast_clocks() {
    if (const Result rc = apmInitialize(); R_FAILED(rc)) {
        std::fprintf(stderr, "[clocks] apm: 0x%X\n", rc);
        return;
    }
    g_clocks_open = true;
    static const struct { ApmPerformanceMode mode; const char *name; u32 tries[3]; } kModes[2] = {
        {ApmPerformanceMode_Normal, "handheld", {0x92220007, 0x92220008, 0x00020004}},
        {ApmPerformanceMode_Boost, "docked", {0x00010001, 0, 0}},
    };
    for (int i = 0; i < 2; ++i) {
        const auto &m = kModes[i];
        if (R_FAILED(apmGetPerformanceConfiguration(m.mode, &g_clocks_before[i]))) g_clocks_before[i] = 0;
        Result rc = 0;
        if (ps2::g_options.fast_clocks)
            for (const u32 config : m.tries)
                if (config && R_SUCCEEDED(rc = apmSetPerformanceConfiguration(m.mode, config))) break;
        u32 now = 0;
        apmGetPerformanceConfiguration(m.mode, &now);
        std::fprintf(stderr, "[clocks] %s: %08X, was %08X (0x%X)\n", m.name, now, g_clocks_before[i], rc);
    }
    ApmPerformanceMode mode = ApmPerformanceMode_Invalid;
    apmGetPerformanceMode(&mode);
    std::fprintf(stderr, "[clocks] the console is %s\n", mode == ApmPerformanceMode_Boost ? "docked" : "handheld");
}

void restore_clocks() {
    if (!g_clocks_open) return;
    if (g_clocks_before[0]) apmSetPerformanceConfiguration(ApmPerformanceMode_Normal, g_clocks_before[0]);
    if (g_clocks_before[1]) apmSetPerformanceConfiguration(ApmPerformanceMode_Boost, g_clocks_before[1]);
    apmExit();
    g_clocks_open = false;
}
#endif

int run_window(const std::function<int()> &emulate) {
#ifdef __SWITCH__
    // Building the shaders is work for the CPU alone.
    if (!ps2::g_options.software) appletSetCpuBoostMode(ApmCpuBoostMode_FastLoad);
#endif
    ps2::init_graphics();
    g_gpu_present = attach_gpu();
    std::fprintf(stderr, "[window] %s\n", g_gpu_present ? "presenting through the GPU renderer" : "presenting through SDL");
    std::fprintf(stderr, "[window] threaded path starting\n");
    if (!g_gpu_present && !create_renderer()) return 1;
#ifdef __SWITCH__
    // On Switch, always run emulation on a dedicated pthread with a large stack.
    // The main thread stack is small (hbmenu applet) and PS2 recompiled code can recurse deeply.
    const bool split_host = std::getenv("PS2_TIME") == nullptr && ps2::g_options.frames_dir.empty();
    const bool threaded = split_host;
    const bool use_vu_thread = threaded && std::getenv("PS2_NO_VU_THREAD") == nullptr && std::getenv("PS2_ONE_THREAD") == nullptr;
#else
    const bool threaded = !std::getenv("PS2_ONE_THREAD") && !std::getenv("PS2_TIME") && ps2::g_options.frames_dir.empty();
    const bool use_vu_thread = threaded && std::getenv("PS2_NO_VU_THREAD") == nullptr;
#endif
    if (!threaded) {
        ps2::g_options.on_vblank = on_vblank;
        return emulate();
    }
    ps2::g_options.on_vblank = [] {
        static std::atomic<std::uint64_t> n{0};
        const std::uint64_t f = ++n;
        if (f == 1 || (f % 300) == 0) {
            std::fprintf(stderr, "[switch] vblank %llu pc=%08X\n", static_cast<unsigned long long>(f), ps2::ee_pc());
        }
        ps2::post_present();
        pace();
    };
#ifdef __SWITCH__
    use_core(1);
    // The fast CPU mode slows the GPU to a crawl: only worth it when the CPU does the drawing.
    if (g_gpu_present) {
        if (const Result rc = appletSetCpuBoostMode(ApmCpuBoostMode_Normal); R_FAILED(rc)) std::fprintf(stderr, "[switch] cpu boost off: 0x%X\n", rc);
        fast_clocks();
    } else if (const Result rc = appletSetCpuBoostMode(ApmCpuBoostMode_FastLoad); R_FAILED(rc)) std::fprintf(stderr, "[switch] cpu boost: 0x%X\n", rc);
#endif
    ps2::start_render_thread();
    if (use_vu_thread) {
        ps2::start_vu_thread();
#ifdef __SWITCH__
        pthread_t vu_thread;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 4u << 20);
        pthread_create(&vu_thread, &attr, [](void *) -> void * { use_core(2); sample_this_thread("vu"); ps2::run_vu_thread(); return nullptr; }, nullptr);
        pthread_attr_destroy(&attr);
        pthread_detach(vu_thread);
#else
        std::thread(ps2::run_vu_thread).detach();
#endif
    }
    ps2::g_options.disc_thread = true;
    std::atomic<bool> done{false};
    std::atomic<std::uint64_t> frame_ticks{0};
    int result = 0;
#ifdef __SWITCH__
    struct EmuCtx { const std::function<int()> *fn; std::atomic<bool> *done; std::atomic<std::uint64_t> *frame_ticks; int *result; } ctx{&emulate, &done, &frame_ticks, &result};
    // Hook vblank counter for watchdog.
    ps2::g_options.on_vblank = [&frame_ticks] {
        static std::uint64_t n = 0;
        const std::uint64_t f = ++n;
        frame_ticks.store(f, std::memory_order_relaxed);
        if (f == 1 || (f % 300) == 0) {
            std::fprintf(stderr, "[switch] vblank %llu pc=%08X\n", static_cast<unsigned long long>(f), ps2::ee_pc());
        }
        ps2::post_present();
        pace();
    };
    pthread_t emu_thread;
    pthread_attr_t emu_attr;
    pthread_attr_init(&emu_attr);
    pthread_attr_setstacksize(&emu_attr, 16u << 20);
    pthread_create(&emu_thread, &emu_attr, [](void *p) -> void * {
        use_core(0);
        sample_this_thread("emu");
        auto *c = static_cast<EmuCtx *>(p);
        *c->result = (*c->fn)();
        c->done->store(true);
        ps2::wake_render_thread();
        return nullptr;
    }, &ctx);
    pthread_attr_destroy(&emu_attr);
    sample_this_thread("gs");
    start_switch_sampler("sdmc:/switch/getaway/samples.txt", use_vu_thread ? 3 : 2);
#else
    ps2::g_options.on_vblank = [&frame_ticks] {
        static std::uint64_t n = 0;
        const std::uint64_t f = ++n;
        frame_ticks.store(f, std::memory_order_relaxed);
        if (f == 1 || (f % 300) == 0) {
            std::fprintf(stderr, "[emu] vblank %llu pc=%08X\n", static_cast<unsigned long long>(f), ps2::ee_pc());
        }
        ps2::post_present();
        pace();
    };
    std::thread emulation([&] {
        result = emulate();
        done.store(true);
        ps2::wake_render_thread();
    });
#endif
    const std::function<void(const std::uint32_t *, std::uint32_t, std::uint32_t)> copy = show_pixels, none;
    std::uint64_t loops = 0, checks = 0;
    std::uint64_t last_frames = 0;
    using Clock = std::chrono::steady_clock;
    Clock::time_point polled{}, checked = Clock::now();
    std::uint32_t stuck = 0;
    while (!done.load()) {
        // The loop turns with every few messages from the game, the pads are not worth asking that often.
        const Clock::time_point now = Clock::now();
        if (now - polled >= std::chrono::milliseconds(4)) {
            polled = now;
            poll();
        }
        const auto r = ps2::render_pending(g_gpu_present, g_gpu_present ? none : copy, show_speed, 8.0);
        if (r == ps2::Rendered::idle) ps2::wait_render_work(4);
        ++loops;
        if (now - checked >= std::chrono::seconds(2)) {
            checked = now;
            const std::uint64_t vf = frame_ticks.load(std::memory_order_relaxed);
            const std::uint32_t pc = ps2::ee_pc();
            if (++checks % 5 == 0) std::fprintf(stderr, "[window] loop %llu presented=%d idle=%d busy=%d vblank=%llu pc=%08X\n",
                static_cast<unsigned long long>(loops),
                (r == ps2::Rendered::presented) ? 1 : 0,
                (r == ps2::Rendered::idle) ? 1 : 0,
                (r == ps2::Rendered::busy) ? 1 : 0,
                static_cast<unsigned long long>(vf),
                pc);
            if (vf == last_frames) {
                if (++stuck == 3) {
                    std::fprintf(stderr, "[watchdog] no vblank progress, dumping EE/IOP state\n");
                    ps2::dump_runtime_state();
                    stuck = 0;
                }
            } else {
                stuck = 0;
                last_frames = vf;
            }
        }
    }
#ifdef __SWITCH__
    stop_switch_sampler();
    pthread_join(emu_thread, nullptr);
    ps2::disc::stop_read_thread();
    appletSetCpuBoostMode(ApmCpuBoostMode_Normal);
    restore_clocks();
#else
    emulation.join();
    ps2::disc::stop_read_thread();
#endif
    SDL_Quit();
    std::fflush(nullptr);
#ifdef __SWITCH__
    return result;
#else
    std::_Exit(result);
#endif
}
