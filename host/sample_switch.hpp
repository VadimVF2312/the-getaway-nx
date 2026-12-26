#pragma once

// Set by "profile" in settings.ini.
extern bool g_profile_on;
// Each thread to be watched names itself, the last one starts the sampler.
void sample_this_thread(const char *name);
void start_switch_sampler(const char *path, int threads);
void stop_switch_sampler();
