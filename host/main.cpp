#include "settings.hpp"
#include "ps2/system.hpp"

#ifdef PS2_WINDOW
#include "window.hpp"
#endif
#ifdef PS2_PROFILE
#include "profile.hpp"
#endif

#ifdef _WIN32
#include "sample_win.hpp"
#endif

#ifdef __SWITCH__
#include <switch.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

void register_generated_code();
void register_generated_vu();

namespace {

int usage() {
    std::fprintf(stderr,
                 "usage: ps2run <elf> [--arg text]... [--frames n] [--run n] [--ntsc] [--misses file]\n"
                 "              [--disc image.iso] [--memcard card.ps2] [--pal | --ntsc] [--trace-syscalls] [--trace-io] [--trace-threads]\n"
                 "              [--trace-iop] [--trace-iop-hle] [--frames-dir dir] [--frame-every n]\n"
                 "              [--press frame:button[+button][:frames]]... [--window] [--fullscreen]\n"
                 "              [--save-state frame:file] [--load-state file] [--widescreen] [--patches file]\n");
    return 2;
}

#ifdef __SWITCH__
bool file_exists(const std::string &path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string &path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string first_existing(const std::vector<std::string> &paths) {
    for (const std::string &path : paths)
        if (file_exists(path)) return path;
    return {};
}

std::string first_existing_dir(const std::vector<std::string> &paths) {
    for (const std::string &path : paths)
        if (dir_exists(path)) return path;
    return {};
}

bool looks_like_disc_root(const std::string &path) {
    // The executable name tells this disc apart from Black Monday's, which has the same archive names.
    return dir_exists(path) && file_exists(path + "/SCUS_971.33") && file_exists(path + "/PACK_EE.PAK");
}

std::string dirname_of(const std::string &path) {
    const std::size_t slash = path.find_last_of("/\\");
    if (slash == std::string::npos) return {};
    return path.substr(0, slash);
}

void ensure_dir(const char *path) { ::mkdir(path, 0777); }

static void add_unique(std::vector<std::string> &out, const std::string &p) {
    if (p.empty()) return;
    if (std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p);
}

static std::vector<std::string> list_dirs(const std::string &path, int max_items = 64) {
    std::vector<std::string> out;
    DIR *dir = ::opendir(path.c_str());
    if (!dir) return out;
    while (dirent *ent = ::readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        std::string child = path;
        if (!child.empty() && child.back() != '/') child += '/';
        child += ent->d_name;
        struct stat st{};
        if (::stat(child.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) out.push_back(child);
        if (static_cast<int>(out.size()) >= max_items) break;
    }
    ::closedir(dir);
    std::sort(out.begin(), out.end());
    return out;
}

static std::vector<std::string> list_files(const std::string &path, int max_items = 128) {
    std::vector<std::string> out;
    DIR *dir = ::opendir(path.c_str());
    if (!dir) return out;
    while (dirent *ent = ::readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        std::string child = path;
        if (!child.empty() && child.back() != '/') child += '/';
        child += ent->d_name;
        struct stat st{};
        if (::stat(child.c_str(), &st) == 0 && S_ISREG(st.st_mode)) out.push_back(child);
        if (static_cast<int>(out.size()) >= max_items) break;
    }
    ::closedir(dir);
    std::sort(out.begin(), out.end());
    return out;
}

static std::string upper_name(const std::string &path) {
    std::string name = path.substr(path.find_last_of("/\\") + 1);
    for (char &ch : name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    return name;
}

std::vector<std::string> switch_roots(const char *argv0) {
    std::vector<std::string> roots;
    auto add = [&](const std::string &p) { add_unique(roots, p); };
    // Prefer the folder containing the NRO (common case: everything in one folder).
    if (argv0 && *argv0) add(dirname_of(argv0));
    add("sdmc:/switch/getaway");
    add("sdmc:/switch/getaway-recomp");
    add("romfs:");

    // Scan /switch and the NRO folder one level deep for likely game folders.
    std::vector<std::string> scan_bases;
    if (argv0 && *argv0) add_unique(scan_bases, dirname_of(argv0));
    add_unique(scan_bases, "sdmc:/switch");
    add_unique(scan_bases, "sdmc:/switch/getaway");
    for (const std::string &base : scan_bases) {
        if (!dir_exists(base)) continue;
        for (const std::string &child : list_dirs(base)) {
            const std::string name = upper_name(child);
            if (name == "DISC" || name == "EXTRACTED" || name == "GAME" || name == "GETAWAY" ||
                name.find("GETAWAY") != std::string::npos || looks_like_disc_root(child)) {
                add(child);
            }
        }
    }
    return roots;
}

void switch_defaults(const char *argv0, std::string &elf, std::string &disc, std::string &memcard, std::string &patches, std::FILE *logf = nullptr) {
    ensure_dir("sdmc:/switch");
    ensure_dir("sdmc:/switch/getaway");
    ensure_dir("sdmc:/switch/getaway/saves");
    const std::vector<std::string> roots = switch_roots(argv0);

    // Prefer SCUS_971.33 (the game executable we recompiled) over a renamed core.elf.
    std::vector<std::string> elf_candidates;
    for (const char *name : {"SCUS_971.33", "core.elf"}) {
        for (const std::string &root : roots) elf_candidates.push_back(root + "/" + name);
        for (const std::string &root : roots) {
            for (const char *sub : {"disc", "extracted", "game"}) elf_candidates.push_back(root + "/" + sub + "/" + name);
        }
    }
    elf = first_existing(elf_candidates);

    // Prefer unpacked game files (directory) over ISO.
    std::vector<std::string> disc_dir_candidates;
    for (const std::string &root : roots) {
        for (const char *sub : {"disc", "extracted", "game"}) disc_dir_candidates.push_back(root + "/" + sub);
        add_unique(disc_dir_candidates, root); // root itself may already be an unpacked disc folder
    }
    disc = first_existing_dir(disc_dir_candidates);
    if (!disc.empty() && !looks_like_disc_root(disc)) {
        // A directory named "disc/extracted/game" that isn't actually a disc root is not useful.
        disc.clear();
    }
    if (disc.empty()) {
        for (const std::string &root : roots) {
            if (looks_like_disc_root(root)) { disc = root; break; }
        }
    }
    if (disc.empty()) {
        for (const std::string &root : roots) {
            for (const std::string &child : list_dirs(root)) {
                if (looks_like_disc_root(child)) { disc = child; break; }
            }
            if (!disc.empty()) break;
        }
    }
    if (disc.empty()) {
        std::vector<std::string> iso_candidates;
        for (const std::string &root : roots) {
            for (const char *name : {"disc.iso", "game.iso", "getaway.iso"}) iso_candidates.push_back(root + "/" + name);
        }
        disc = first_existing(iso_candidates);
    }

    // Keep saves stable in one place regardless of where NRO is launched from.
    memcard = "sdmc:/switch/getaway/saves/memcard.ps2";

    std::vector<std::string> patch_candidates;
    for (const std::string &root : roots) patch_candidates.push_back(root + "/patches.txt");
    patches = first_existing(patch_candidates);

    // Fallback scan: if ELF still not found, look for SCUS_971.33/core.elf/SCUS_971.33 in scanned roots.
    if (elf.empty()) {
        for (const std::string &root : roots) {
            for (const std::string &f : list_files(root)) {
                const std::string name = upper_name(f);
                if (name == "SCUS_971.33" || name == "CORE.ELF") { elf = f; break; }
            }
            if (!elf.empty()) break;
        }
    }
    // Fallback scan for disc root (directory with SYSTEM.CNF/PACK_EE.PAK).
    if (disc.empty()) {
        for (const std::string &root : roots) {
            if (looks_like_disc_root(root)) { disc = root; break; }
            for (const std::string &child : list_dirs(root)) {
                if (looks_like_disc_root(child)) { disc = child; break; }
            }
            if (!disc.empty()) break;
        }
    }

    if (logf) {
        std::fprintf(logf, "[switch] roots (%zu):\n", roots.size());
        for (const std::string &r : roots) std::fprintf(logf, "  root: %s\n", r.c_str());
        std::fprintf(logf, "[switch] selected elf: %s\n", elf.c_str());
        std::fprintf(logf, "[switch] selected disc: %s\n", disc.c_str());
        std::fprintf(logf, "[switch] selected memcard: %s\n", memcard.c_str());
        std::fprintf(logf, "[switch] selected patches: %s\n", patches.c_str());
        std::fflush(logf);
    }
}
#endif

}

int main(int argc, char **argv) {
#ifdef __SWITCH__
    romfsInit();
#ifdef PS2_SWITCH_NXLINK
    socketInitializeDefault();
    nxlinkStdio();
#endif
    ensure_dir("sdmc:/switch");
    ensure_dir("sdmc:/switch/getaway");
    ensure_dir("sdmc:/switch/getaway/saves");
    // Log to SD card so issues can be diagnosed without nxlink.
    // Write an early marker with a plain file handle first (survives even if freopen fails).
    const char *build_id = "getaway-switch 2026-12-26 gpu-18";
    {
        std::FILE *bootlog = std::fopen("sdmc:/switch/getaway/getaway.log", "wb");
        if (bootlog) {
            std::fprintf(bootlog, "[switch] ===== boot =====\n");
            std::fprintf(bootlog, "[switch] build=%s\n", build_id);
            std::fflush(bootlog);
            std::fclose(bootlog);
        }
    }
    // Redirect stderr so all runtime fprintf(stderr,...) diagnostics go to the same log.
    std::freopen("sdmc:/switch/getaway/getaway.log", "ab", stderr);
    setvbuf(stderr, nullptr, _IOLBF, 0);
    std::FILE *logf = stderr;
    std::fprintf(stderr, "[switch] stderr redirected\n");
    std::fflush(stderr);
    std::string elf_path;
    std::string disc_path;
    std::string memcard_path;
    std::string patches_path;
    switch_defaults(argc > 0 ? argv[0] : nullptr, elf_path, disc_path, memcard_path, patches_path, logf);
    std::fprintf(stderr, "[switch] argv0=%s\n", argc > 0 ? argv[0] : "(null)");
    std::fprintf(stderr, "[switch] elf=%s\n", elf_path.c_str());
    std::fprintf(stderr, "[switch] disc=%s\n", disc_path.c_str());
    std::fprintf(stderr, "[switch] memcard=%s\n", memcard_path.c_str());
    std::fprintf(stderr, "[switch] patches=%s\n", patches_path.c_str());
    std::fflush(stderr);
    std::string load_path;
    std::uint64_t run_frames = 0;
    std::vector<std::string> args;
    std::string fatal_message;
    auto guest_arg0 = [](const std::string &host_path) {
        std::string name = host_path.substr(host_path.find_last_of("/\\") + 1);
        for (char &ch : name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        return "cdrom0:\\" + name + ";1";
    };
    const auto show_fatal = [&](const std::string &msg) {
        // IMPORTANT: do not call while SDL owns the display. Call after SDL_Quit()/run_window returns.
        consoleInit(NULL);
        std::printf("%s\n\n", msg.c_str());
        std::printf("argv0: %s\n", argc > 0 ? argv[0] : "(null)");
        std::printf("selected elf:  %s\n", elf_path.empty() ? "(NOT FOUND)" : elf_path.c_str());
        std::printf("selected disc: %s\n", disc_path.empty() ? "(NOT FOUND)" : disc_path.c_str());
        std::printf("log: sdmc:/switch/getaway/getaway.log\n\n");
        std::printf("Put files in same folder as NRO, or sdmc:/switch/getaway/:\n");
        std::printf("  SCUS_971.33 (or core.elf)\n");
        std::printf("  disc/ (unpacked: PACK_EE.PAK, SYSTEM.CNF, *.irx) [recommended]\n");
        std::printf("  or disc.iso\n");
        std::printf("Save: sdmc:/switch/getaway/saves/memcard.ps2\n");
        std::printf("\nSearched roots:\n");
        for (const std::string &r : switch_roots(argc > 0 ? argv[0] : nullptr)) std::printf("  %s\n", r.c_str());
        std::printf("\nPress + to exit.\n");
        consoleUpdate(NULL);
        PadState pad;
        padConfigureInput(1, HidNpadStyleSet_NpadStandard);
        padInitializeDefault(&pad);
        while (appletMainLoop()) {
            padUpdate(&pad);
            if (padGetButtonsDown(&pad) & HidNpadButton_Plus) break;
            consoleUpdate(NULL);
        }
        consoleExit(NULL);
#ifdef PS2_SWITCH_NXLINK
        socketExit();
#endif
        romfsExit();
    };

    if (argc > 1) {
        elf_path = argv[1];
        args.push_back(guest_arg0(elf_path));
    } else {
        if (elf_path.empty()) {
            show_fatal("getaway: no game executable found (SCUS_971.33 / core.elf).");
            return 1;
        }
        args.push_back(guest_arg0(elf_path));
    }
    ps2::g_options.memcard_path = memcard_path;
    ps2::g_options.disc_path = disc_path; // can be an ISO or a directory with unpacked game files
    ps2::g_options.pal = false; // GETAWAY (SCUS_971.33) is NTSC
    load_settings("sdmc:/switch/getaway/settings.ini");
    ps2::g_options.shader_list = "sdmc:/switch/getaway/shaders.txt";
    // VU1 programs this build does not know run slowly: keep them, so that the next build can have them.
    ps2::g_options.on_vu_program = [](const std::string &name, const std::uint8_t *code, std::size_t size) {
        ::mkdir("sdmc:/switch/getaway/vu1", 0777);
        const std::string path = "sdmc:/switch/getaway/vu1/" + name;
        if (file_exists(path)) return;
        std::fprintf(stderr, "[vu1] new program %s\n", name.c_str());
        if (std::FILE *f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(code, 1, size, f);
            std::fclose(f);
        }
    };
    if (!patches_path.empty()) ps2::load_patches(patches_path);
    [[maybe_unused]] bool window = true, fullscreen = true;
    for (int i = 2; i < argc; ++i) {
#else
    std::vector<std::string> args;
    [[maybe_unused]] bool window = false, fullscreen = false;
    std::string load_path;
    std::uint64_t run_frames = 0;

    if (argc < 2) {
        auto exists_file = [](const std::string &p) {
            if (std::FILE *f = std::fopen(p.c_str(), "rb")) { std::fclose(f); return true; }
            return false;
        };
        auto exists_dir = [](const std::string &p) {
            struct _stat st {};
            return ::_stat(p.c_str(), &st) == 0 && (st.st_mode & _S_IFDIR) != 0;
        };
        const std::string exe = (argc > 0 && argv[0]) ? std::string(argv[0]) : std::string();
        const std::size_t slash = exe.find_last_of("/\\");
        const std::string exe_dir = (slash == std::string::npos) ? std::string(".") : exe.substr(0, slash);
        const std::string cwd = ".";

        std::vector<std::string> roots{cwd, exe_dir};
        for (const char *rel : {"\\..\\assets", "\\..\\..\\assets", "\\assets"}) {
            const std::string candidate = exe_dir + rel;
            if (exists_dir(candidate)) roots.push_back(candidate);
        }

        auto pick_first = [&](const std::vector<std::string> &names) -> std::string {
            for (const std::string &root : roots) {
                for (const std::string &name : names) {
                    const std::string pth = root + "\\" + name;
                    if (exists_file(pth)) return pth;
                }
            }
            return {};
        };
        auto looks_like_disc = [&](const std::string &dir) {
            return exists_file(dir + "\\SYSTEM.CNF") || exists_file(dir + "\\system.cnf") ||
                   exists_file(dir + "\\PACK_EE.PAK") || exists_file(dir + "\\pack_ee.pak") ||
                   exists_file(dir + "\\SCUS_971.33");
        };

        const std::string elf = pick_first({"SCUS_971.33", "core.elf"});
        if (elf.empty()) return usage();

        std::string disc;
        for (const std::string &root : roots) {
            if (looks_like_disc(root)) { disc = root; break; }
            for (const char *sub : {"disc", "extracted", "game"}) {
                const std::string d = root + "\\" + sub;
                if (looks_like_disc(d)) { disc = d; break; }
            }
            if (!disc.empty()) break;
        }
        if (disc.empty()) {
            const std::size_t elf_slash = elf.find_last_of("/\\");
            disc = (elf_slash == std::string::npos) ? std::string(".") : elf.substr(0, elf_slash);
        }

        args.push_back(elf);
        ps2::g_options.disc_path = disc;
        ps2::g_options.memcard_path = exe_dir + "\\memcard.ps2";
        load_settings(exe_dir + "\\settings.ini");
#ifdef PS2_WINDOW
        window = true;
        fullscreen = false;
#endif
        std::fprintf(stderr, "[pc] auto-detect elf=%s\n", elf.c_str());
        std::fprintf(stderr, "[pc] auto-detect disc=%s\n", disc.c_str());
        std::fprintf(stderr, "[pc] auto-detect memcard=%s\n", ps2::g_options.memcard_path.c_str());
    } else {
        args.push_back(argv[1]);
    }

    for (int i = 2; i < argc; ++i) {
#endif
        const std::string a = argv[i];
        if (a == "--arg" && i + 1 < argc) args.push_back(argv[++i]);
        else if (a == "--frames" && i + 1 < argc) ps2::g_options.max_frames = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--run" && i + 1 < argc) run_frames = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--ntsc" || a == "--pal") {
            ps2::g_options.pal = a == "--pal";
            ps2::g_options.rate_forced = true;
        }
        else if (a == "--misses" && i + 1 < argc) ps2::g_options.misses_path = argv[++i];
        else if (a == "--trace-syscalls") ps2::g_options.trace_syscalls = true;
        else if (a == "--widescreen") ps2::g_options.widescreen = true;
        else if (a == "--settings" && i + 1 < argc) load_settings(argv[++i]);
        else if (a == "--patches" && i + 1 < argc) {
            if (!ps2::load_patches(argv[++i])) return usage();
        }
        else if (a == "--trace-io") ps2::g_options.trace_io = true;
        else if (a == "--trace-threads") ps2::g_options.trace_threads = true;
        else if (a == "--disc" && i + 1 < argc) ps2::g_options.disc_path = argv[++i];
        else if (a == "--memcard" && i + 1 < argc) ps2::g_options.memcard_path = argv[++i];
        else if (a == "--trace-iop") ps2::g_options.trace_iop_modules = true;
        else if (a == "--trace-iop-hle") ps2::g_options.trace_iop_hle = true;
        else if (a == "--frames-dir" && i + 1 < argc) ps2::g_options.frames_dir = argv[++i];
        else if (a == "--press" && i + 1 < argc) {
            ps2::Press press;
            if (!ps2::parse_press(argv[++i], press)) return usage();
            ps2::g_options.presses.push_back(press);
        }
        else if (a == "--axis" && i + 1 < argc) {
            ps2::AxisPress press;
            if (!ps2::parse_axis(argv[++i], press)) return usage();
            ps2::g_options.axis_presses.push_back(press);
        }
#ifdef PS2_WINDOW
        else if (a == "--window") window = true;
        else if (a == "--fullscreen") window = fullscreen = true;
#endif
        else if (a == "--frame-every" && i + 1 < argc) ps2::g_options.frame_every = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--save-state" && i + 1 < argc) {
            const std::string spec = argv[++i];
            const auto colon = spec.find(':');
            if (colon == std::string::npos) return usage();
            ps2::g_options.save_state_frame = std::strtoull(spec.substr(0, colon).c_str(), nullptr, 10);
            ps2::g_options.save_state_path = spec.substr(colon + 1);
        }
        else if (a == "--load-state" && i + 1 < argc) load_path = argv[++i];
        else return usage();
    }

#ifndef __SWITCH__
    // Convenience for unpacked-PC runs: if --disc wasn't provided, use the ELF directory
    // when it looks like an unpacked PS2 disc root.
    if (ps2::g_options.disc_path.empty()) {
        const std::string elf = argv[1];
        const std::size_t slash = elf.find_last_of("/\\");
        const std::string dir = (slash == std::string::npos) ? std::string(".") : elf.substr(0, slash);
        auto exists_file = [](const std::string &p) {
            if (std::FILE *f = std::fopen(p.c_str(), "rb")) { std::fclose(f); return true; }
            return false;
        };
        if (exists_file(dir + "/SYSTEM.CNF") || exists_file(dir + "/system.cnf") ||
            exists_file(dir + "/PACK_EE.PAK") || exists_file(dir + "/pack_ee.pak")) {
            ps2::g_options.disc_path = dir;
        }
    }
#endif

#ifdef PS2_WINDOW
#ifdef __SWITCH__
    std::fprintf(stderr, "[switch] opening window...\n"); std::fflush(stderr);
#endif
    if (window && !open_window(fullscreen)) {
#ifdef __SWITCH__
        fatal_message = "getaway: failed to open SDL window/audio.";
        std::fprintf(stderr, "[switch] window open failed\n"); std::fflush(stderr);
        show_fatal(fatal_message);
#endif
        return 1;
    }
#ifdef __SWITCH__
    std::fprintf(stderr, "[switch] window ok\n"); std::fflush(stderr);
#endif
#endif
    register_generated_code();
    register_generated_vu();
#if defined(PS2_WINDOW) && !defined(__SWITCH__)
    if (const char *backend = std::getenv("PS2_GS"); !window && !ps2::g_options.software && (!backend || std::strcmp(backend, "off") != 0)) open_hidden_gl();
#endif
    const auto emulate = [&]() -> int {
        std::uint32_t entry = 0;
#ifdef __SWITCH__
        const char *elf = elf_path.c_str();
#else
        const char *elf = args.front().c_str();
#endif
        if (!ps2::load_elf(elf, entry)) {
            std::fprintf(stderr, "cannot load %s\n", elf);
#ifdef __SWITCH__
            std::fprintf(stderr, "[switch] cannot load elf: %s\n", elf); std::fflush(stderr);
            fatal_message = std::string("getaway: cannot load ELF: ") + elf;
#endif
            return 1;
        }
        ps2::boot(entry, args);
        if (!load_path.empty() && !ps2::load_state(load_path)) {
#ifdef __SWITCH__
            std::fprintf(stderr, "[switch] failed to load state: %s\n", load_path.c_str()); std::fflush(stderr);
            fatal_message = std::string("getaway: failed to load state: ") + load_path;
#endif
            return 1;
        }
        if (run_frames) ps2::g_options.max_frames = ps2::frame_count() + run_frames;
#ifdef __SWITCH__
        std::fprintf(stderr, "[switch] booting elf entry=0x%08X\n", entry);
        std::fprintf(stderr, "[switch] disc open=%s\n", ps2::g_options.disc_path.c_str());
        std::fflush(stderr);
#endif
#ifdef PS2_PROFILE
        const char *profile = std::getenv("PS2_PROFILE");
        const char *profile_from = std::getenv("PS2_PROFILE_FROM");
        if (profile) start_profile(profile_from ? std::strtoull(profile_from, nullptr, 10) : 0);
        const int result = ps2::run();
        if (profile) write_profile(profile);
        return result;
#elif defined(_WIN32)
        if (const char *sample = std::getenv("PS2_SAMPLE")) start_sampler(sample);
        const int result = ps2::run();
        stop_sampler();
        return result;
#else
        return ps2::run();
#endif
    };
#ifdef PS2_WINDOW
    if (window) {
        const int result = run_window(emulate);
#ifdef __SWITCH__
        if (logf) {
            std::fprintf(logf, "[switch] exited result=%d halted=%d reason=%s\n", result, ps2::halted() ? 1 : 0, ps2::halt_reason().c_str());
            std::fflush(logf);
        }
        if (result != 0 || ps2::halted()) {
            std::string msg = fatal_message.empty() ? (std::string("getaway: stopped (result=") + std::to_string(result) + ")") : fatal_message;
            if (ps2::halted() && !ps2::halt_reason().empty()) msg += "\nreason: " + ps2::halt_reason();
            show_fatal(msg);
            return result;
        }
#ifdef PS2_SWITCH_NXLINK
        socketExit();
#endif
        romfsExit();
#endif
        return result;
    }
#endif
    const int result = emulate();
#ifdef __SWITCH__
    std::fprintf(stderr, "[switch] exited result=%d halted=%d reason=%s\n", result, ps2::halted() ? 1 : 0, ps2::halt_reason().c_str());
    std::fflush(stderr);
    if (result != 0 || ps2::halted()) {
        std::string msg = fatal_message.empty() ? (std::string("getaway: stopped (result=") + std::to_string(result) + ")") : fatal_message;
        if (ps2::halted() && !ps2::halt_reason().empty()) msg += "\nreason: " + ps2::halt_reason();
        show_fatal(msg);
        return result;
    }
#ifdef PS2_SWITCH_NXLINK
    socketExit();
#endif
    romfsExit();
#endif
    return result;
}
