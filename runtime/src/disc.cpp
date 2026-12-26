#include "ps2/disc.hpp"

#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#ifdef __SWITCH__
#include <pthread.h>
#include <switch.h>
#endif

namespace ps2::disc {

namespace {

struct HostFile {
    std::string path;
    std::string disc_path;
    std::uint32_t sector = 0;
    std::uint32_t size = 0;
};

std::FILE *g_file = nullptr;
Reader g_reader;
Probe g_probe;
std::uint64_t g_size = 0;
std::uint32_t g_layer1 = 0;
std::map<std::string, Entry> g_index;
std::vector<HostFile> g_files;
std::string g_root;
std::vector<std::vector<std::uint8_t>> g_meta_sectors; // synthesized ISO9660 sectors (index = LBA)

void close_host_files();

// Reads asked for with ready() go to a thread of their own: the card takes milliseconds, and the
// emulation would stand still for them.
struct Ahead {
    std::uint64_t offset = 0, order = 0;
    std::size_t size = 0;
    enum { Free, Queued, Reading, Done } stage = Free;
    std::vector<std::uint8_t> data;
};
struct ReadThread {
    std::mutex mutex;
    std::condition_variable changed;
    Ahead slots[8];
    std::uint64_t order = 0;
    bool stop = false;
#ifdef __SWITCH__
    pthread_t thread{};
#else
    std::thread thread;
#endif
};
ReadThread *g_ahead = nullptr;
std::mutex g_reader_mutex; // the reader moves the position of a file

std::size_t read_now(std::uint64_t offset, void *out, std::size_t size) {
    const std::lock_guard<std::mutex> lock(g_reader_mutex);
    return g_reader(offset, out, size);
}

void read_ahead(ReadThread &t) {
    std::unique_lock<std::mutex> lock(t.mutex);
    for (;;) {
        Ahead *next = nullptr;
        for (Ahead &a : t.slots)
            if (a.stage == Ahead::Queued && (!next || a.order < next->order)) next = &a;
        if (t.stop) return;
        if (!next) {
            t.changed.wait(lock);
            continue;
        }
        next->stage = Ahead::Reading;
        lock.unlock();
        next->data.resize(next->size);
        const std::size_t got = read_now(next->offset, next->data.data(), next->size);
        lock.lock();
        next->data.resize(std::min(got, next->size));
        next->stage = Ahead::Done;
        t.changed.notify_all();
    }
}

Ahead *find_ahead(ReadThread &t, std::uint64_t offset, std::size_t size) {
    for (Ahead &a : t.slots)
        if (a.stage != Ahead::Free && a.offset == offset && a.size == size) return &a;
    return nullptr;
}

bool ready_ahead(ReadThread &t, std::uint64_t offset, std::size_t size) {
    const std::lock_guard<std::mutex> lock(t.mutex);
    if (const Ahead *a = find_ahead(t, offset, size)) return a->stage == Ahead::Done;
    Ahead *place = nullptr;
    for (Ahead &a : t.slots) {
        if (a.stage == Ahead::Queued || a.stage == Ahead::Reading) continue;
        // A free one, or else the oldest that nobody came for.
        if (!place || (place->stage != Ahead::Free && (a.stage == Ahead::Free || a.order < place->order))) place = &a;
    }
    if (!place) return false; // asked again later
    place->offset = offset;
    place->size = size;
    place->order = ++t.order;
    place->stage = Ahead::Queued;
    t.changed.notify_all();
    return false;
}

std::size_t read_any(std::uint64_t offset, void *out, std::size_t size) {
    if (g_ahead) {
        ReadThread &t = *g_ahead;
        std::unique_lock<std::mutex> lock(t.mutex);
        if (Ahead *a = find_ahead(t, offset, size)) {
            t.changed.wait(lock, [&] { return a->stage == Ahead::Done; });
            const std::size_t got = a->data.size();
            std::memcpy(out, a->data.data(), got);
            a->stage = Ahead::Free;
            return got;
        }
    }
    return read_now(offset, out, size);
}

std::uint32_t u32(const std::uint8_t *p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

std::string upper(std::string s) {
    for (char &c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string normalize_path(std::string path) {
    const auto colon = path.find(':');
    if (colon != std::string::npos) path = path.substr(colon + 1);
    std::replace(path.begin(), path.end(), '\\', '/');
    const auto semi = path.find(';');
    if (semi != std::string::npos) path = path.substr(0, semi);
    while (!path.empty() && path.front() == '/') path.erase(path.begin());
    while (!path.empty() && path.back() == '/') path.pop_back();
    return upper(path);
}

void walk_iso(std::uint32_t base, std::uint32_t lba, std::uint32_t size, const std::string &prefix, int depth) {
    if (depth > 16) return;
    std::vector<std::uint8_t> data((size + kSector - 1) / kSector * kSector);
    if (!read(base + lba, static_cast<std::uint32_t>(data.size() / kSector), data.data())) return;
    std::size_t off = 0;
    while (off < size) {
        const std::uint8_t length = data[off];
        if (!length) {
            off = (off / kSector + 1) * kSector;
            continue;
        }
        const std::uint8_t *rec = &data[off];
        off += length;
        const std::uint8_t name_len = rec[32];
        std::string name(reinterpret_cast<const char *>(rec + 33), name_len);
        if (name_len == 1 && (name[0] == 0 || name[0] == 1)) continue;
        const auto s = name.find(';');
        if (s != std::string::npos) name = name.substr(0, s);
        const std::string p = prefix + upper(name);
        const bool dir = rec[25] & 2;
        const Entry entry{base + u32(rec + 2), u32(rec + 10), dir};
        g_index[p] = entry;
        if (dir) walk_iso(base, u32(rec + 2), u32(rec + 10), p + "/", depth + 1);
    }
}

void index_layer(std::uint32_t pvd_sector, std::uint32_t base) {
    std::uint8_t pvd[kSector];
    if (!read(pvd_sector, 1, pvd) || std::memcmp(pvd, "\x01" "CD001", 6) != 0) return;
    walk_iso(base, u32(pvd + 158), u32(pvd + 166), "", 0);
}

void clear() {
    stop_read_thread();
    close_host_files();
    if (g_file) {
        std::fclose(g_file);
        g_file = nullptr;
    }
    g_reader = {};
    g_probe = {};
    g_size = 0;
    g_layer1 = 0;
    g_index.clear();
    g_files.clear();
    g_root.clear();
    g_meta_sectors.clear();
}

std::uint32_t next_sector() {
    if (g_files.empty()) return 256;
    const HostFile &f = g_files.back();
    return f.sector + std::max<std::uint32_t>(1, (f.size + kSector - 1) / kSector);
}

void add_host_dir(const std::filesystem::path &host_dir, const std::string &disc_dir) {
    if (!disc_dir.empty()) g_index[disc_dir] = Entry{0, 0, true};

    std::vector<std::filesystem::directory_entry> entries;
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator(host_dir, ec)) entries.push_back(entry);
    if (ec) return;
    std::sort(entries.begin(), entries.end(), [](const auto &a, const auto &b) {
        return upper(a.path().filename().string()) < upper(b.path().filename().string());
    });

    for (const auto &entry : entries) {
        const std::string name = upper(entry.path().filename().string());
        const std::string path = disc_dir.empty() ? name : (disc_dir + "/" + name);
        std::error_code is_dir_ec, is_file_ec;
        if (entry.is_directory(is_dir_ec) && !is_dir_ec) {
            add_host_dir(entry.path(), path);
            continue;
        }
        if (!entry.is_regular_file(is_file_ec) || is_file_ec) continue;
        const std::uint64_t size64 = entry.file_size(is_file_ec);
        if (is_file_ec) continue;
        HostFile file;
        file.path = entry.path().string();
        file.disc_path = path;
        file.sector = next_sector();
        file.size = static_cast<std::uint32_t>(std::min<std::uint64_t>(size64, 0xFFFFFFFFu));
        g_files.push_back(file);
        g_index[path] = Entry{file.sector, file.size, false};
    }
}

void put32le(std::uint8_t *p, std::uint32_t v) { p[0]=v&0xFF; p[1]=(v>>8)&0xFF; p[2]=(v>>16)&0xFF; p[3]=(v>>24)&0xFF; }
void put32be(std::uint8_t *p, std::uint32_t v) { p[0]=(v>>24)&0xFF; p[1]=(v>>16)&0xFF; p[2]=(v>>8)&0xFF; p[3]=v&0xFF; }
void put16le(std::uint8_t *p, std::uint16_t v) { p[0]=v&0xFF; p[1]=(v>>8)&0xFF; }
void put16be(std::uint8_t *p, std::uint16_t v) { p[0]=(v>>8)&0xFF; p[1]=v&0xFF; }
void put32both(std::uint8_t *p, std::uint32_t v) { put32le(p, v); put32be(p+4, v); }
void put16both(std::uint8_t *p, std::uint16_t v) { put16le(p, v); put16be(p+2, v); }

std::uint8_t *meta_sector(std::uint32_t lba) {
    if (g_meta_sectors.size() <= lba) g_meta_sectors.resize(lba + 1);
    if (g_meta_sectors[lba].empty()) g_meta_sectors[lba].assign(kSector, 0);
    return g_meta_sectors[lba].data();
}

void build_iso_metadata() {
    g_meta_sectors.clear();
    // Collect dirs
    std::map<std::string, std::vector<std::string>> children; // dir path -> child disc paths
    children[""] = {};
    for (const auto &[name, entry] : g_index) {
        if (name.empty()) continue;
        const auto slash = name.find_last_of('/');
        const std::string parent = (slash == std::string::npos) ? std::string() : name.substr(0, slash);
        const std::string base = (slash == std::string::npos) ? name : name.substr(slash + 1);
        children[parent].push_back(name);
        if (entry.directory) children[name];
    }
    // sort children
    for (auto &[k,v] : children) {
        std::sort(v.begin(), v.end());
        // unique
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }

    // Assign directory extents starting at sector 20 (after PVD+terminator at 16/17)
    std::map<std::string, std::uint32_t> dir_lba;
    std::map<std::string, std::uint32_t> dir_size;
    std::uint32_t next = 20;

    // compute sizes first in deterministic order (root, then BFS/alpha)
    std::vector<std::string> dirs;
    dirs.push_back("");
    for (const auto &[name, entry] : g_index) if (entry.directory && !name.empty()) dirs.push_back(name);
    std::sort(dirs.begin()+1, dirs.end());

    auto rec_len = [](const std::string &name, bool is_dir) -> std::uint32_t {
        std::string nm = name;
        std::uint32_t name_len = is_dir ? 1 : static_cast<std::uint32_t>(nm.size() + 2); // add ;1 for files
        if (!is_dir) { /* keep */ } else { name_len = 1; }
        std::uint32_t len = 33 + name_len;
        if (len % 2) len++;
        return len;
    };

    auto dir_record_len = [&](const std::string &name, bool is_dir) -> std::uint32_t {
        std::uint32_t name_len;
        if (is_dir && (name == "\0" || name == "\1")) name_len = 1;
        else name_len = static_cast<std::uint32_t>(name.size());
        if (!is_dir) name_len = static_cast<std::uint32_t>(name.size() + 2); // + ";1"
        std::uint32_t len = 33 + name_len;
        if (len % 2) len++;
        return len;
    };

    for (const auto &d : dirs) {
        std::uint32_t size = 0;
        // . and ..
        std::uint32_t l0 = 34; // 33+1 padded to even
        size += l0; // .
        size += l0; // ..
        for (const auto &cpath : children[d]) {
            const auto &ent = g_index[cpath];
            const auto slash = cpath.find_last_of('/');
            const std::string base = (slash == std::string::npos) ? cpath : cpath.substr(slash + 1);
            std::uint32_t name_len = ent.directory ? static_cast<std::uint32_t>(base.size()) : static_cast<std::uint32_t>(base.size() + 2);
            std::uint32_t len = 33 + name_len;
            if (len % 2) len++;
            // sector boundary padding: if doesn't fit, pad rest of sector
            if ((size % kSector) + len > kSector) {
                size += kSector - (size % kSector);
            }
            size += len;
        }
        // round up to sector
        if (size == 0) size = kSector;
        std::uint32_t sectors = (size + kSector - 1) / kSector;
        dir_lba[d] = next;
        dir_size[d] = sectors * kSector;
        next += sectors;
    }

    // Build directory sectors
    auto write_dir_record = [&](std::uint8_t *rec, std::uint32_t extent, std::uint32_t data_len, bool is_dir, const std::string &name, bool dot, bool dotdot) {
        std::string nm;
        std::uint32_t name_len;
        if (dot) { nm = std::string("\0", 1); name_len = 1; }
        else if (dotdot) { nm = std::string("\1", 1); name_len = 1; }
        else { nm = name; name_len = static_cast<std::uint32_t>(nm.size()); if (!is_dir) { nm += ";1"; name_len = static_cast<std::uint32_t>(nm.size()); } }
        std::uint32_t len = 33 + name_len;
        if (len % 2) len++;
        std::memset(rec, 0, len);
        rec[0] = static_cast<std::uint8_t>(len);
        rec[1] = 0;
        put32both(rec + 2, extent);
        put32both(rec + 10, data_len);
        // date/time (zeros ok)
        rec[25] = is_dir ? 2 : 0;
        rec[26] = 0;
        rec[27] = 0;
        put16both(rec + 28, 1);
        rec[32] = static_cast<std::uint8_t>(name_len);
        std::memcpy(rec + 33, nm.data(), name_len);
        return len;
    };

    for (const auto &d : dirs) {
        const std::uint32_t lba = dir_lba[d];
        const std::uint32_t total = dir_size[d];
        std::uint32_t offset = 0;
        // . 
        {
            std::uint8_t *sec = meta_sector(lba + offset / kSector);
            offset += write_dir_record(sec + (offset % kSector), dir_lba[d], dir_size[d], true, "", true, false);
        }
        // ..
        {
            const std::string parent = (d.empty() ? std::string("") : (d.find_last_of('/') == std::string::npos ? std::string("") : d.substr(0, d.find_last_of('/'))));
            const std::uint32_t plba = dir_lba.count(parent) ? dir_lba[parent] : dir_lba[d];
            const std::uint32_t psize = dir_size.count(parent) ? dir_size[parent] : dir_size[d];
            std::uint8_t *sec = meta_sector(lba + offset / kSector);
            offset += write_dir_record(sec + (offset % kSector), plba, psize, true, "", false, true);
        }
        for (const auto &cpath : children[d]) {
            const auto it_ent = g_index.find(cpath);
            if (it_ent == g_index.end()) {
                std::fprintf(stderr, "[disc] meta: missing index entry for '%s'\n", cpath.c_str());
                continue;
            }
            const auto &ent = it_ent->second;
            const auto slash = cpath.find_last_of('/');
            const std::string base = (slash == std::string::npos) ? cpath : cpath.substr(slash + 1);
            std::string nm = base;
            std::uint32_t name_len = ent.directory ? static_cast<std::uint32_t>(nm.size()) : static_cast<std::uint32_t>(nm.size() + 2);
            std::uint32_t len = 33 + name_len;
            if (len % 2) len++;
            if ((offset % kSector) + len > kSector) {
                // pad remainder of sector (already zero)
                offset += kSector - (offset % kSector);
            }
            if (offset >= total) break;
            std::uint8_t *sec = meta_sector(lba + offset / kSector);
            const std::uint32_t extent = ent.directory ? dir_lba[cpath] : ent.sector;
            const std::uint32_t dlen = ent.directory ? dir_size[cpath] : ent.size;
            if (d.empty()) {
                std::fprintf(stderr, "[disc] meta root: '%s' %s extent=%u size=%u\n", base.c_str(), ent.directory?"dir":"file", extent, dlen);
            }
            offset += write_dir_record(sec + (offset % kSector), extent, dlen, ent.directory, base, false, false);
        }
        // remaining bytes in last sector already zero
    }

    // PVD at 16
    {
        std::uint8_t *pvd = meta_sector(16);
        std::memset(pvd, 0, kSector);
        pvd[0] = 1;
        std::memcpy(pvd + 1, "CD001", 5);
        pvd[6] = 1;
        std::memcpy(pvd + 8, "PLAYSTATION", 11);
        // volume identifier
        std::memcpy(pvd + 40, "GETAWAY", 7);
        // volume space size
        const std::uint32_t vol_sectors = next_sector();
        put32both(pvd + 80, vol_sectors);
        // volume set size / seq / logical block size
        put16both(pvd + 120, 1);
        put16both(pvd + 124, 1);
        put16both(pvd + 128, 2048);
        // path table size/location (minimal)
        put32both(pvd + 132, 10);
        put32le(pvd + 140, 18);
        put32be(pvd + 148, 0);
        // root directory record at 156 (34 bytes)
        std::uint8_t root_rec[34];
        write_dir_record(root_rec, dir_lba[""], dir_size[""], true, "", true, false);
        std::memcpy(pvd + 156, root_rec, 34);
        // volume set/ publisher etc left blank
        pvd[881] = 1;
    }
    // PVD terminator at 17
    {
        std::uint8_t *t = meta_sector(17);
        std::memset(t, 0, kSector);
        t[0] = 255;
        std::memcpy(t + 1, "CD001", 5);
        t[6] = 1;
    }
    // minimal path table at 18 (L)
    {
        std::uint8_t *pt = meta_sector(18);
        std::memset(pt, 0, kSector);
        pt[0] = 1; pt[1] = 0;
        put32le(pt + 2, dir_lba[""]);
        put16le(pt + 6, 1);
        pt[8] = 0; pt[9] = 0;
    }
}

const HostFile *find_host_file(std::uint32_t sector) {
    auto it = std::upper_bound(g_files.begin(), g_files.end(), sector, [](std::uint32_t s, const HostFile &f) { return s < f.sector; });
    if (it == g_files.begin()) return nullptr;
    --it;
    const std::uint32_t end = it->sector + std::max<std::uint32_t>(1, (it->size + kSector - 1) / kSector);
    if (sector < it->sector || sector >= end) return nullptr;
    return &*it;
}

// The archives are read in long runs of sectors, so the last few files stay open
// and each run goes to the card as one read instead of an open per sector.
struct OpenFile {
    const HostFile *file = nullptr;
    std::FILE *handle = nullptr;
    std::uint64_t used = 0;
};
OpenFile g_open[4];
std::uint64_t g_open_clock = 0;
std::mutex g_open_mutex;

void close_host_files() {
    const std::lock_guard<std::mutex> lock(g_open_mutex);
    for (OpenFile &o : g_open) {
        if (o.handle) std::fclose(o.handle);
        o = {};
    }
}

std::FILE *host_handle(const HostFile *file) {
    OpenFile *oldest = &g_open[0];
    for (OpenFile &o : g_open) {
        if (o.file == file) {
            o.used = ++g_open_clock;
            return o.handle;
        }
        if (o.used < oldest->used) oldest = &o;
    }
    std::FILE *handle = std::fopen(file->path.c_str(), "rb");
    if (!handle) {
        std::fprintf(stderr, "[disc] cannot open %s\n", file->path.c_str());
        return nullptr;
    }
    if (oldest->handle) std::fclose(oldest->handle);
    *oldest = {file, handle, ++g_open_clock};
    return handle;
}

std::size_t read_host(std::uint64_t offset_bytes, void *out, std::size_t bytes) {
    const std::lock_guard<std::mutex> lock(g_open_mutex);
    std::uint8_t *dst = static_cast<std::uint8_t *>(out);
    std::memset(dst, 0, bytes);
    std::size_t done = 0;
    while (done < bytes) {
        const std::uint64_t at = offset_bytes + done;
        const std::uint32_t lsn = static_cast<std::uint32_t>(at / kSector);
        const std::size_t in_sector = static_cast<std::size_t>(at % kSector);
        std::size_t want = std::min<std::size_t>(bytes - done, kSector - in_sector);
        if (const HostFile *file = find_host_file(lsn)) {
            const std::uint64_t file_off = static_cast<std::uint64_t>(lsn - file->sector) * kSector + in_sector;
            if (file_off < file->size) {
                const std::size_t can = static_cast<std::size_t>(std::min<std::uint64_t>(bytes - done, file->size - file_off));
                if (std::FILE *f = host_handle(file)) {
#if defined(_WIN32)
                    _fseeki64(f, static_cast<long long>(file_off), SEEK_SET);
#else
                    fseeko(f, static_cast<off_t>(file_off), SEEK_SET);
#endif
                    if (std::fread(dst + done, 1, can, f) != can) {
                        std::fprintf(stderr, "[disc] short read of %s at %llu\n", file->path.c_str(), static_cast<unsigned long long>(file_off));
                        std::clearerr(f);
                    }
                }
                want = can;
            }
        } else if (lsn < g_meta_sectors.size() && !g_meta_sectors[lsn].empty()) {
            std::memcpy(dst + done, g_meta_sectors[lsn].data() + in_sector, want);
        }
        done += want;
    }
    return bytes;
}
} // namespace

bool open_root(const std::string &path) {
    clear();
    std::error_code ec;
    if (!std::filesystem::is_directory(path, ec) || ec) return false;
    g_root = path;
    add_host_dir(std::filesystem::path(path), "");
    g_index[""] = Entry{0, 0, true};
    build_iso_metadata();
    g_reader = read_host;
    g_size = static_cast<std::uint64_t>(next_sector()) * kSector;
    std::fprintf(stderr, "[disc] root %s: %zu files, virtual sectors %llu (meta %zu)\n", path.c_str(), g_files.size(),
                 static_cast<unsigned long long>(g_size / kSector), g_meta_sectors.size());
    return !g_index.empty();
}

bool open(const std::string &path) {
    clear();
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec) && !ec) return open_root(path);

    g_file = std::fopen(path.c_str(), "rb");
    if (!g_file) return false;
#if defined(_WIN32)
    _fseeki64(g_file, 0, SEEK_END);
    const std::uint64_t size = static_cast<std::uint64_t>(_ftelli64(g_file));
#else
    fseeko(g_file, 0, SEEK_END);
    const std::uint64_t size = static_cast<std::uint64_t>(ftello(g_file));
#endif
    std::FILE *file = g_file;
    return open(path, size, [file](std::uint64_t offset, void *out, std::size_t bytes) {
#if defined(_WIN32)
        _fseeki64(file, static_cast<long long>(offset), SEEK_SET);
#else
        fseeko(file, static_cast<off_t>(offset), SEEK_SET);
#endif
        return std::fread(out, 1, bytes, file);
    });
}

bool open(const std::string &name, std::uint64_t size, Reader reader, Probe probe) {
    if (g_root.empty()) {
        g_index.clear();
        g_files.clear();
    }
    g_reader = std::move(reader);
    g_probe = std::move(probe);
    g_size = size;
    g_layer1 = 0;
    if (g_root.empty()) {
        index_layer(16, 0);
        std::uint8_t pvd[kSector];
        read(16, 1, pvd);
        const std::uint32_t layer0 = u32(pvd + 80);
        for (std::uint32_t s = layer0; s < layer0 + 64 && static_cast<std::uint64_t>(s) * kSector < g_size; ++s) {
            std::uint8_t probe_sector[kSector];
            if (read(s, 1, probe_sector) && std::memcmp(probe_sector, "\x01" "CD001", 6) == 0) {
                g_layer1 = s - 16;
                index_layer(s, g_layer1);
                break;
            }
        }
        std::fprintf(stderr, "[disc] %s: %zu files, %llu sectors, layer 1 at %u\n", name.c_str(), g_index.size(),
                     static_cast<unsigned long long>(g_size / kSector), g_layer1);
    }
    return true;
}

bool is_open() { return static_cast<bool>(g_reader); }

bool read(std::uint32_t sector, std::uint32_t count, void *out) {
    if (!g_reader) return false;
    const std::size_t want = static_cast<std::size_t>(count) * kSector;
    const std::size_t got = read_any(static_cast<std::uint64_t>(sector) * kSector, out, want);
    if (got < want) std::memset(static_cast<std::uint8_t *>(out) + got, 0, want - got);
    return got > 0 || !count;
}

bool ready(std::uint32_t sector, std::uint32_t count) {
    if (g_ahead && count) return ready_ahead(*g_ahead, static_cast<std::uint64_t>(sector) * kSector, static_cast<std::size_t>(count) * kSector);
    return !g_probe || g_probe(static_cast<std::uint64_t>(sector) * kSector, static_cast<std::size_t>(count) * kSector);
}

void start_read_thread() {
    if (g_ahead || g_probe || !g_reader) return;
    auto *t = new ReadThread;
#ifdef __SWITCH__
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 256u << 10);
    const int failed = pthread_create(&t->thread, &attr, [](void *p) -> void * {
        // It hardly computes, so it may go before the VU thread it shares the core with.
        svcSetThreadCoreMask(CUR_THREAD_HANDLE, 2, 1u << 2);
        svcSetThreadPriority(CUR_THREAD_HANDLE, 0x2B);
        read_ahead(*static_cast<ReadThread *>(p));
        return nullptr;
    }, t);
    pthread_attr_destroy(&attr);
    if (failed) {
        std::fprintf(stderr, "[disc] no thread for reading: %d\n", failed);
        delete t;
        return;
    }
#else
    t->thread = std::thread([t] { read_ahead(*t); });
#endif
    g_ahead = t;
    std::fprintf(stderr, "[disc] reads go to their own thread\n");
}

void stop_read_thread() {
    if (!g_ahead) return;
    ReadThread *t = g_ahead;
    {
        const std::lock_guard<std::mutex> lock(t->mutex);
        t->stop = true;
    }
    t->changed.notify_all();
#ifdef __SWITCH__
    pthread_join(t->thread, nullptr);
#else
    t->thread.join();
#endif
    g_ahead = nullptr;
    delete t;
}

std::optional<Entry> find(const std::string &raw) {
    const std::string path = normalize_path(raw);
    auto it = g_index.find(path);
    if (it != g_index.end()) return it->second;
    if (!g_root.empty()) {
        for (const auto &[name, entry] : g_index) {
            if (name == path) return entry;
        }
    }
    return std::nullopt;
}

std::uint32_t layer1_start() { return g_layer1; }
std::uint64_t sector_count() { return g_size / kSector; }

const std::string &root() { return g_root; }

std::string host_path(const std::string &raw) {
    const auto entry = find(raw);
    if (!entry || entry->directory || g_root.empty()) return {};
    const HostFile *file = find_host_file(entry->sector);
    return file ? file->path : std::string{};
}

}
