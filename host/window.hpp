#pragma once

#include <functional>

bool open_window(bool fullscreen);
bool open_hidden_gl();
int run_window(const std::function<int()> &emulate);
