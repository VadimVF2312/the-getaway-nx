#pragma once

#include <string>

// Reads settings.ini into ps2::g_options, writing a commented one with the defaults if there is none.
void load_settings(const std::string &path);
