#include "settings.hpp"
#ifdef __SWITCH__
#include "sample_switch.hpp"
#endif

#include "ps2/system.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr const char *kDefaults =
    "# The Getaway - settings. Restart the game after a change.\n"
    "\n"
    "# Resolution the 3D picture is drawn at: x1, x1.5 or x2.\n"
    "#   x1    the PlayStation 2 resolution (640x448), the least work for the GPU\n"
    "#   x1.5  twice the detail across\n"
    "#   x2    twice the detail both ways, sharp at 1280x720\n"
    "render_scale = x2\n"
    "\n"
    "# on:  the 16:9 picture fills the 1280x720 screen\n"
    "# off: the original 4:3 frame with its black bars\n"
    "widescreen = on\n"
    "\n"
    "# gpu:      the fastest; small differences from the PlayStation 2 picture are possible\n"
    "# exact:    every pixel as the PlayStation 2 draws it, much slower\n"
    "# software: very slow, for comparison only; always x1\n"
    "renderer = gpu\n"
    "\n"
    "# on: faster drawing. Turn it off if the picture has defects that go away with it.\n"
    "fast_shaders = on\n"
    "\n"
    "# auto: when the console cannot keep up, the game draws fewer pictures a second but does not slow down\n"
    "# 30, 20, 15, 12 or 10: always that many\n"
    "frame_rate = auto\n"
    "\n"
    "# fast:   the highest clocks the console offers to games (handheld: GPU 460 MHz in place of 307); uses more battery\n"
    "# normal: the clocks the console picks itself\n"
    "clocks = fast\n";

std::string clean(const std::string &text) {
    std::string out;
    for (const char c : text)
        if (!std::isspace(static_cast<unsigned char>(c))) out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

void set_option(const std::string &key, std::string value) {
    ps2::Options &o = ps2::g_options;
    if (key == "render_scale") {
        std::replace(value.begin(), value.end(), ',', '.');
        if (!value.empty() && value.front() == 'x') value.erase(0, 1);
        if (value == "1" || value == "1.0") o.samples_x = o.samples_y = 1;
        else if (value == "1.5") o.samples_x = 2, o.samples_y = 1;
        else if (value == "2" || value == "2.0") o.samples_x = o.samples_y = 2;
        else std::fprintf(stderr, "[settings] render_scale must be x1, x1.5 or x2, not \"%s\"\n", value.c_str());
    } else if (key == "widescreen") {
        o.widescreen = value == "on" || value == "1" || value == "yes" || value == "true";
    } else if (key == "fast_shaders") {
        o.fast_shaders = value == "on" || value == "1" || value == "yes" || value == "true";
    } else if (key == "frame_rate") {
        const int rate = std::atoi(value.c_str());
        o.frame_auto = value == "auto";
        if (rate >= 10 && rate <= 30) o.frame_interval = static_cast<std::uint32_t>(60 / rate);
        else if (!o.frame_auto) std::fprintf(stderr, "[settings] frame_rate must be auto or 10 to 30, not \"%s\"\n", value.c_str());
    } else if (key == "clocks") {
        o.fast_clocks = value != "normal";
        if (value != "normal" && value != "fast") std::fprintf(stderr, "[settings] clocks must be fast or normal, not \"%s\"\n", value.c_str());
    } else if (key == "profile") {
#ifdef __SWITCH__
        g_profile_on = value != "off"; // samples.txt, for finding what to speed up
#endif
    } else if (key == "renderer") {
        o.software = value == "software";
        o.hardware = value != "exact";
        if (value != "gpu" && value != "exact" && value != "software") std::fprintf(stderr, "[settings] renderer must be gpu, exact or software, not \"%s\"\n", value.c_str());
    } else {
        std::fprintf(stderr, "[settings] unknown setting \"%s\"\n", key.c_str());
    }
}

}

// Files from the time when the fast renderer only knew x1 move on to x2, once: the note about it goes too.
void renew(const std::string &path) {
    std::string text;
    if (std::FILE *f = std::fopen(path.c_str(), "rb")) {
        char part[1024];
        for (std::size_t n; (n = std::fread(part, 1, sizeof part, f)) > 0;) text.append(part, n);
        std::fclose(f);
    }
    const std::string note = " Needs render_scale x1,", rest = "#           at other scales the picture is drawn as with exact", scale = "render_scale = x1";
    const std::size_t at = text.find(note);
    if (at == std::string::npos) return;
    text.erase(at, note.size());
    if (const std::size_t line = text.find(rest); line != std::string::npos) text.erase(line, std::min(text.find('\n', line), text.size() - 1) + 1 - line);
    if (const std::size_t value = text.find(scale); value != std::string::npos && !std::isdigit(static_cast<unsigned char>(text[value + scale.size()])) && text[value + scale.size()] != '.')
        text.replace(value, scale.size(), "render_scale = x2");
    if (std::FILE *f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(text.data(), 1, text.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "[settings] the file is from an older version: render_scale x1 became x2\n");
    }
}

void load_settings(const std::string &path) {
    ps2::g_options.widescreen = true;
    renew(path);
    if (std::FILE *f = std::fopen(path.c_str(), "rb")) {
        char line[512];
        while (std::fgets(line, sizeof line, f)) {
            std::string text = line;
            if (text.rfind("\xEF\xBB\xBF", 0) == 0) text.erase(0, 3); // Windows Notepad
            text = clean(text.substr(0, text.find_first_of("#;")));
            const std::size_t eq = text.find('=');
            if (eq != std::string::npos) set_option(text.substr(0, eq), text.substr(eq + 1));
        }
        std::fclose(f);
    } else if (std::FILE *out = std::fopen(path.c_str(), "wb")) {
        std::fputs(kDefaults, out);
        std::fclose(out);
    }
    const ps2::Options &o = ps2::g_options;
    std::fprintf(stderr, "[settings] %s: samples %ux%u, widescreen %s, renderer %s, fast shaders %s\n", path.c_str(), o.samples_x, o.samples_y, o.widescreen ? "on" : "off",
                 o.software ? "software" : o.hardware ? "gpu" : "exact", o.fast_shaders ? "on" : "off");
}
