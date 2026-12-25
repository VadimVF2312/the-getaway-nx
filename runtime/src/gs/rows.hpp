#pragma once

namespace ps2::gs::raster {

// Runs work(context, first, last) over bands covering [first, last] on the calling thread and the helpers.
void share_rows(int first, int last, void (*work)(const void *, int, int), const void *context);

}
