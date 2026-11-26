// annlite_update: insert / delete / compact for an ANNLite index (one writer at a time).
//
//   annlite_update insert  INDEX --vectors FILE.bin [--first-id ID] [--buffer-mb 4] [--copies 2]
//                          [--eps 2.0] [--beam 24] [--io-threads 8] [--direct 1]
//   annlite_update delete  INDEX --ids FILE [--mode log|flag] [--buffer-mb 4] [--io-threads 8]
//   annlite_update compact INDEX [--raw] [--no-leaf] [--io-threads 8]
//   annlite_update mkidmap INDEX
//
// Pages are updated in place; the file formats are those of docs/format.md. Insertion:
// the vector descends the routing levels like a query, its raw record is appended to
// raw.bin, and its PQ entry goes to the nearest leaf page: into a spare slot, else over the
// boundary copy (COPY flag) that was written last (the largest distance ratio at build
// time), else the page is split by a median cut and the parent receives one more entry
// (splits propagate upwards, the resident root grows by one entry when the top level
// splits). With --copies N the vector also gets boundary copies in its next N nearest leaves
// when their distance ratio is within --eps and a slot is spare.
// Deletion: --mode log appends the u32 raw slot to dellog.bin (4 B per delete, nothing else
// is touched); --mode flag also sets the DELETED flag in the raw record and records the slot
// in tomb.bin. Both are visible to the engine (it ORs the flag, tomb.bin and dellog.bin).
// compact folds dellog.bin into tomb.bin (and with --raw into the raw flags), truncates the
// log, and removes dead entries from the leaf pages.
//
// Operations are buffered in "waves": a wave of vectors is planned (routing and leaf pages
// are prefetched in parallel with pread), applied to in-memory page images, and written back
// in page order followed by fsync. The write order inside a wave is (A) raw / id map / newly
// allocated pages, (B) root files and meta.json, (C) changed routing pages, (D) changed
// leaf pages and tomb.bin, with a sync between phases, so no page that the durable index
// refers to is ever reused after a kill; a kill can still lose the vectors of the wave in
// flight (there is no log or recovery).
//
// idmap.bin (u32 raw slot per id, 0xFFFFFFFF = absent) is created on first use by scanning
// raw.bin and is maintained by insert. Only one writer may run: an advisory lock on
// INDEX/.update.lock is held. Searchers that are already open do not see the changes
// (root, deletion bitmap and pinned pages are loaded at open); reopen them.
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "annlite/annlite.h"
#include "common.h"

using json = nlohmann::json;
using namespace annlite;

namespace {

constexpr size_t PAGE = kPage;
constexpr int HEADER = kHeader;
constexpr uint32_t NONE = 0xFFFFFFFFu;
constexpr uint32_t ID_LIMIT = 0x80000000u;  // ids and raw slots must fit below the flag bit
enum FileId { F_ROUTE = 0, F_LEAF = 1, F_RAW = 2, F_IDMAP = 3, F_TOMB = 4, NF = 5 };
const char* const kFileNames[NF] = {"route.bin", "leaf.bin", "raw.bin", "idmap.bin", "tomb.bin"};
const char* const kDataFiles[] = {"raw.bin", "leaf.bin", "route.bin", "root_codes.bin", "root_ptr.bin", "pq.bin"};

double now_s() { return now_us() / 1e6; }

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

// ------------------------------------------------------------------ durability helpers
void sync_fd(int fd, const std::string& what) {
#if defined(__APPLE__) && defined(F_FULLFSYNC)
  if (fcntl(fd, F_FULLFSYNC) == 0) return;  // plain fsync does not reach the platter/flash on macOS
#endif
#if defined(__linux__)
  if (::fdatasync(fd) != 0) fail("fdatasync " + what + ": " + strerror(errno));
#else
  if (::fsync(fd) != 0) fail("fsync " + what + ": " + strerror(errno));
#endif
}

void sync_dir(const std::string& dir) {
  int fd = ::open(dir.c_str(), O_RDONLY);
  if (fd >= 0) {
    ::fsync(fd);
    ::close(fd);
  }
}

void write_all(int fd, const void* data, size_t n, const std::string& what) {
  const char* p = static_cast<const char*>(data);
  while (n) {
    ssize_t r = ::write(fd, p, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) fail("write " + what + ": " + strerror(errno));
    p += r;
    n -= size_t(r);
  }
}

// Write a small file atomically: temp file, fsync, rename, fsync of the directory.
void write_atomic(const std::string& dir, const std::string& name, const void* data, size_t n) {
  std::string path = dir + "/" + name, tmp = path + ".tmp";
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) fail("cannot create " + tmp + ": " + strerror(errno));
  write_all(fd, data, n, tmp);
  sync_fd(fd, tmp);
  ::close(fd);
  if (::rename(tmp.c_str(), path.c_str()) != 0) fail("rename " + tmp + ": " + strerror(errno));
  sync_dir(dir);
}

// Write NAME.new in full and fsync it; commit_new() later renames it over NAME.
void write_new(const std::string& dir, const std::string& name, const void* data, size_t n) {
  std::string path = dir + "/" + name + ".new";
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) fail("cannot create " + path + ": " + strerror(errno));
  write_all(fd, data, n, path);
  sync_fd(fd, path);
  ::close(fd);
}

bool exists(const std::string& path) { return ::access(path.c_str(), F_OK) == 0; }

struct FreeDeleter {
  void operator()(uint8_t* p) const { free(p); }
};
using PagePtr = std::unique_ptr<uint8_t, FreeDeleter>;

PagePtr alloc_pages(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, PAGE, n * PAGE) != 0) fail("out of memory");
  memset(p, 0, n * PAGE);
  return PagePtr(static_cast<uint8_t*>(p));
}

// Open a data file read-write, bypassing the page cache where the platform allows it
// (O_DIRECT, falling back to buffered when the file system refuses it; F_NOCACHE on macOS).
int open_data(const std::string& path, bool want_direct, bool create, bool& direct) {
  int flags = O_RDWR | (create ? O_CREAT : 0);
  direct = false;
#if defined(O_DIRECT)
  if (want_direct) {
    int fd = ::open(path.c_str(), flags | O_DIRECT, 0644);
    if (fd >= 0) {
      direct = true;
      return fd;
    }
    if (errno != EINVAL) return -1;
  }
#endif
  int fd = ::open(path.c_str(), flags, 0644);
#if defined(F_NOCACHE)
  if (fd >= 0 && want_direct && fcntl(fd, F_NOCACHE, 1) == 0) direct = true;
#endif
  return fd;
}

void pread_full(int fd, void* buf, size_t n, uint64_t off, const std::string& what) {
  char* p = static_cast<char*>(buf);
  while (n) {
    ssize_t r = ::pread(fd, p, n, off_t(off));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) fail("read " + what + " at " + std::to_string(off) + ": " + (r < 0 ? strerror(errno) : "unexpected end of file"));
    p += r;
    n -= size_t(r);
    off += uint64_t(r);
  }
}

void pwrite_full(int fd, const void* buf, size_t n, uint64_t off, const std::string& what) {
  const char* p = static_cast<const char*>(buf);
  while (n) {
    ssize_t r = ::pwrite(fd, p, n, off_t(off));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) fail("write " + what + " at " + std::to_string(off) + ": " + strerror(errno));
    p += r;
    n -= size_t(r);
    off += uint64_t(r);
  }
}

// ------------------------------------------------------------------ thread pool
// Runs f(0..n-1) on the calling thread plus the pool's workers; used to keep several page
// reads or writes in flight, which is what an SSD needs to reach its throughput.
class Pool {
 public:
  explicit Pool(int threads) {
    for (int i = 1; i < threads; i++) workers_.emplace_back([this] { loop(); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> l(m_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  void run(size_t n, const std::function<void(size_t)>& f) {
    if (n == 0) return;
    if (workers_.empty() || n == 1) {
      for (size_t i = 0; i < n; i++) f(i);
      return;
    }
    auto job = std::make_shared<Job>();
    job->fn = &f;
    job->n = n;
    {
      std::lock_guard<std::mutex> l(m_);
      job_ = job;
      gen_++;
    }
    cv_.notify_all();
    work(job);
    std::unique_lock<std::mutex> l(m_);
    done_cv_.wait(l, [&] { return job->done.load() == n; });
    if (job->err) std::rethrow_exception(job->err);
  }

 private:
  struct Job {
    const std::function<void(size_t)>* fn = nullptr;
    size_t n = 0;
    std::atomic<size_t> next{0}, done{0};
    std::exception_ptr err;
  };
  void work(const std::shared_ptr<Job>& job) {
    for (;;) {
      size_t i = job->next.fetch_add(1);
      if (i >= job->n) return;
      try {
        (*job->fn)(i);
      } catch (...) {
        std::lock_guard<std::mutex> l(m_);
        if (!job->err) job->err = std::current_exception();
      }
      if (job->done.fetch_add(1) + 1 == job->n) {
        std::lock_guard<std::mutex> l(m_);
        done_cv_.notify_all();
      }
    }
  }
  void loop() {
    uint64_t seen = 0;
    std::unique_lock<std::mutex> l(m_);
    for (;;) {
      cv_.wait(l, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      auto job = job_;
      l.unlock();
      work(job);
      l.lock();
    }
  }
  std::vector<std::thread> workers_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
  std::shared_ptr<Job> job_;
  uint64_t gen_ = 0;
  bool stop_ = false;
};

struct Options {
  double buffer_mb = 4;
  int copies = 2;       // boundary copies tried per inserted vector
  float eps = 2.0f;     // copy only if dist(v, leaf) <= eps * dist(v, nearest leaf)  (squared L2 ratio)
  int beam = 24;        // root entries / pages kept per routing level while descending
  int io_threads = 8;
  bool direct = true;
};

struct Stats {
  uint64_t bytes_read = 0, bytes_written = 0, page_reads = 0, page_writes = 0, flushes = 0;
  uint64_t leaf_splits = 0, route_splits = 0, root_growth = 0;
  uint64_t into_spare = 0, evicted_copies = 0, copies_placed = 0, purged = 0;
  uint64_t sync_reads = 0, peak_cache_pages = 0;
};

// ------------------------------------------------------------------ the updater
struct Updater {
  std::string dir;
  Options opt;
  json meta;
  int d = 0, m = 0, sub = 0, elem = 1, rec_bytes = 0, per_raw = 0, cap = 0, rcap = 0, E = 0, L = 0;
  bool u8 = true;
  std::vector<float> book;
  std::vector<uint8_t> root_codes;
  std::vector<uint32_t> root_ptr;
  uint64_t n_slots = 0, leaf_pages = 0, route_pages = 0;
  std::vector<uint64_t> level_nodes;  // routing pages per level, bottom-up (meta route_levels[].nodes)
  // values currently in meta.json, to decide whether it must be rewritten
  uint64_t m_slots = 0, m_leaf = 0, m_route = 0, m_root = 0;

  int fd[NF] = {-1, -1, -1, -1, -1};
  int lock_fd = -1;
  bool direct = false;
  uint64_t idmap_pages = 0;
  Pool pool;
  Stats st;

  std::unordered_map<uint64_t, PagePtr> cache;  // (file << 40 | page) -> image
  std::unordered_set<uint64_t> dirty;
  uint64_t base_leaf = 0, base_route = 0;  // page counts at the last flush: pages from here on are new
  bool root_dirty = false;

  std::vector<uint64_t> dead;  // 1 bit per raw slot: tomb.bin | dellog.bin, resident in this tool
  std::set<uint64_t> tomb_dirty;
  std::vector<uint32_t> log_slots;  // contents of dellog.bin at open
  uint64_t ndead = 0;

  std::vector<uint8_t> raw_pending;  // raw records of the current wave, contiguous slots from pend_slot0
  uint64_t pend_slot0 = 0;

  bool recovered = false, dirty_marker = false;

  // An update that changes the root files and meta.json writes NAME.new for each, then the file
  // update.commit (the list of names), then renames them. A kill before update.commit rolls the
  // update back (the .new files are removed); a kill after it is rolled forward by the next run.
  void recover_commit() {
    std::string marker = dir + "/update.commit";
    if (exists(marker)) {
      auto bytes = read_file(marker);
      std::string names(bytes.begin(), bytes.end());
      size_t pos = 0;
      while (pos < names.size()) {
        size_t e = names.find('\n', pos);
        if (e == std::string::npos) e = names.size();
        std::string name = names.substr(pos, e - pos);
        pos = e + 1;
        if (!name.empty() && exists(dir + "/" + name + ".new")) ::rename((dir + "/" + name + ".new").c_str(), (dir + "/" + name).c_str());
      }
      sync_dir(dir);
      ::unlink(marker.c_str());
      sync_dir(dir);
      recovered = true;
    }
    for (const char* name : {"root_codes.bin", "root_ptr.bin", "meta.json"})
      if (exists(dir + "/" + name + ".new")) ::unlink((dir + "/" + name + ".new").c_str());
  }
  // Called before the first change to the index files: marks the index as being updated.
  void touch() {
    if (dirty_marker) return;
    int fd = ::open((dir + "/.update.dirty").c_str(), O_WRONLY | O_CREAT, 0644);
    if (fd < 0) fail("cannot create " + dir + "/.update.dirty: " + strerror(errno));
    sync_fd(fd, ".update.dirty");
    ::close(fd);
    sync_dir(dir);
    dirty_marker = true;
  }
  void finish() {  // clean end of a run
    if (!dirty_marker) return;
    ::unlink((dir + "/.update.dirty").c_str());
    sync_dir(dir);
    dirty_marker = false;
  }
  // After a kill, id map entries may name slots that were never committed (a later insert reuses
  // those slots for other vectors): clear them.
  uint64_t scrub_idmap() {
    if (fd[F_IDMAP] < 0) return 0;
    uint64_t fixed = 0;
    PagePtr buf = alloc_pages(1);
    for (uint64_t p = 0; p < idmap_pages; p++) {
      pread_full(fd[F_IDMAP], buf.get(), PAGE, p * PAGE, "idmap.bin");
      uint32_t* e = reinterpret_cast<uint32_t*>(buf.get());
      bool changed = false;
      for (int i = 0; i < 1024; i++)
        if (e[i] != NONE && e[i] >= n_slots) e[i] = NONE, changed = true, fixed++;
      if (changed) {
        pwrite_full(fd[F_IDMAP], buf.get(), PAGE, p * PAGE, "idmap.bin");
        st.bytes_written += PAGE;
      }
    }
    sync_fd(fd[F_IDMAP], "idmap.bin");
    return fixed;
  }

  static uint64_t key(int f, uint64_t p) { return (uint64_t(f) << 40) | p; }

  Updater(const std::string& dir_, const Options& o) : dir(dir_), opt(o), pool(std::max(1, o.io_threads)) {
    lock_fd = ::open((dir + "/.update.lock").c_str(), O_RDWR | O_CREAT, 0644);
    if (lock_fd < 0) fail("cannot create " + dir + "/.update.lock: " + strerror(errno));
    if (flock(lock_fd, LOCK_EX | LOCK_NB) != 0) fail("another annlite_update is running on " + dir);

    recover_commit();
    meta = json::parse(read_file(dir + "/meta.json"));
    d = meta["d"];
    m = meta["pq_m"];
    sub = d / m;
    u8 = meta["dtype"] == "uint8";
    elem = u8 ? 1 : 4;
    rec_bytes = meta["raw_record"];
    per_raw = meta["raw_per_page"];
    E = 4 + m;
    rcap = (PAGE - HEADER) / E;
    cap = meta.value("leaf_cap", rcap);
    L = meta["route_levels"].size();
    for (auto& lv : meta["route_levels"]) level_nodes.push_back(lv["nodes"].get<uint64_t>());
    if (meta.value("root_code", std::string("pq")) != "pq") fail("the index has an uncompressed root; rebuild it with `annlite reroute`");
    if (meta.value("leaf_code", std::string("pq8")) != "pq8") fail("unsupported leaf code");
    if (meta.value("leaf_node_pages", 1) != 1) fail("indexes built with --leaf-node-pages > 1 cannot be updated");
    if (cap > rcap) fail("inconsistent leaf capacity in meta.json");

    auto bk = read_file(dir + "/pq.bin");
    if (bk.size() != size_t(m) * 256 * sub * 4) fail("inconsistent pq.bin");
    book.resize(bk.size() / 4);
    memcpy(book.data(), bk.data(), bk.size());
    auto rc = read_file(dir + "/root_codes.bin"), rp = read_file(dir + "/root_ptr.bin");
    root_codes.assign(rc.begin(), rc.end());
    root_ptr.resize(rp.size() / 4);
    memcpy(root_ptr.data(), rp.data(), root_ptr.size() * 4);
    if (root_codes.size() != root_ptr.size() * m || root_ptr.empty()) fail("inconsistent root files");

    n_slots = meta.value("n_slots", meta["n"].get<uint64_t>());
    leaf_pages = meta["leaf_pages"];
    route_pages = meta.value("route_pages", uint64_t(0));
    m_slots = n_slots;
    m_leaf = base_leaf = leaf_pages;
    m_route = base_route = route_pages;
    m_root = root_ptr.size();

    for (int f = 0; f < NF; f++) {
      bool got_direct;
      fd[f] = open_data(dir + "/" + kFileNames[f], opt.direct, f == F_TOMB, got_direct);
      if (f == F_LEAF) direct = got_direct;
      if (fd[f] < 0 && f != F_IDMAP && !(f == F_ROUTE && L == 0))
        fail(std::string("cannot open ") + kFileNames[f] + ": " + strerror(errno));
    }
    struct stat sb;
    if (fd[F_IDMAP] >= 0 && fstat(fd[F_IDMAP], &sb) == 0) idmap_pages = sb.st_size / PAGE;
    {  // the raw log must hold every slot the meta file claims
      if (fstat(fd[F_RAW], &sb) != 0 || uint64_t(sb.st_size) < (n_slots + per_raw - 1) / per_raw * PAGE) fail("raw.bin is shorter than meta.json says");
    }
    load_deletions();
    if (exists(dir + "/.update.dirty")) {  // the previous run was killed
      recovered = true;
      dirty_marker = true;
      uint64_t fixed = scrub_idmap();
      fprintf(stderr,
              "annlite_update: the previous update was interrupted; vectors of its last batch may be missing from "
              "the index (their raw records stay in raw.bin). Cleared %llu stale id map entries.\n",
              (unsigned long long)fixed);
    }
  }

  ~Updater() {
    for (int f = 0; f < NF; f++)
      if (fd[f] >= 0) ::close(fd[f]);
    if (lock_fd >= 0) ::close(lock_fd);
  }

  // ---------------------------------------------------------------- deletion state
  bool is_dead(uint64_t s) const { return (s >> 6) < dead.size() && ((dead[s >> 6] >> (s & 63)) & 1); }
  void reserve_dead(uint64_t slots) {
    if (dead.size() < (slots + 63) / 64) dead.resize((slots + 63) / 64 + 1024, 0);
  }
  // persist = false: the slot is recorded in dellog.bin only (the tomb page stays clean)
  void set_dead(uint64_t s, bool persist) {
    reserve_dead(s + 1);
    uint64_t& w = dead[s >> 6];
    if (!((w >> (s & 63)) & 1)) ndead++;
    w |= 1ull << (s & 63);
    if (persist) tomb_dirty.insert(s / (PAGE * 8));
  }
  void load_deletions() {
    std::vector<char> tomb, log;
    try {
      tomb = read_file(dir + "/tomb.bin");
    } catch (const std::exception&) {
    }
    try {
      log = read_file(dir + "/dellog.bin");
    } catch (const std::exception&) {
    }
    reserve_dead(n_slots);
    memcpy(dead.data(), tomb.data(), std::min(tomb.size() / 8 * 8, dead.size() * 8));
    for (uint64_t w : dead) ndead += __builtin_popcountll(w);
    log_slots.resize(log.size() / 4);  // a torn trailing record is ignored, as the engine does
    memcpy(log_slots.data(), log.data(), log_slots.size() * 4);
    for (uint32_t s : log_slots)
      if (s < n_slots) set_dead(s, false);
  }

  // ---------------------------------------------------------------- page cache and I/O
  void track() { st.peak_cache_pages = std::max<uint64_t>(st.peak_cache_pages, cache.size()); }

  // Read every missing page of file f (sorted, several reads in flight).
  void prefetch(int f, std::vector<uint64_t> pages) {
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    std::vector<uint64_t> need;
    for (uint64_t p : pages)
      if (!cache.count(key(f, p))) need.push_back(p);
    if (need.empty()) return;
    std::vector<PagePtr> bufs(need.size());
    for (auto& b : bufs) b = alloc_pages(1);
    pool.run(need.size(), [&](size_t i) { pread_full(fd[f], bufs[i].get(), PAGE, need[i] * PAGE, kFileNames[f]); });
    for (size_t i = 0; i < need.size(); i++) cache[key(f, need[i])] = std::move(bufs[i]);
    st.bytes_read += need.size() * PAGE;
    st.page_reads += need.size();
    track();
  }
  uint8_t* get(int f, uint64_t p) {
    auto it = cache.find(key(f, p));
    if (it != cache.end()) return it->second.get();
    st.sync_reads++;
    prefetch(f, {p});
    return cache[key(f, p)].get();
  }
  uint8_t* fresh(int f, uint64_t p) {  // a new page: no read
    PagePtr b = alloc_pages(1);
    uint8_t* r = b.get();
    cache[key(f, p)] = std::move(b);
    dirty.insert(key(f, p));
    track();
    return r;
  }
  void mark(int f, uint64_t p) { dirty.insert(key(f, p)); }
  void drop(int f, const std::vector<uint64_t>& pages) {
    for (uint64_t p : pages) {
      cache.erase(key(f, p));
      dirty.erase(key(f, p));
    }
  }

  // Write the given dirty pages (sorted by file, then page) and sync the files touched.
  void write_pages(std::vector<uint64_t>& keys) {
    if (keys.empty()) return;
    touch();
    std::sort(keys.begin(), keys.end());
    pool.run(keys.size(), [&](size_t i) {
      int f = keys[i] >> 40;
      uint64_t p = keys[i] & ((1ull << 40) - 1);
      pwrite_full(fd[f], cache.at(keys[i]).get(), PAGE, p * PAGE, kFileNames[f]);
    });
    st.bytes_written += keys.size() * PAGE;
    st.page_writes += keys.size();
    bool touched[NF] = {};
    for (uint64_t k : keys) touched[k >> 40] = true;
    for (int f = 0; f < NF; f++)
      if (touched[f]) sync_fd(fd[f], kFileNames[f]);
  }

  void stage_tomb_pages() {  // copy the changed pages of the in-memory bitmap into the page cache
    for (uint64_t tp : tomb_dirty) {
      uint8_t* b = fresh(F_TOMB, tp);
      size_t bytes = std::min<size_t>(PAGE, dead.size() * 8 - tp * PAGE);
      memcpy(b, reinterpret_cast<const uint8_t*>(dead.data()) + tp * PAGE, bytes);
    }
    tomb_dirty.clear();
  }

  // Make the buffered changes durable: (A) raw records, id map and new pages, (B) root files and
  // meta.json, (C) changed routing pages, (D) changed leaf pages and tomb.bin.
  void flush() {
    if (!raw_pending.empty()) write_raw_pending();
    stage_tomb_pages();
    std::vector<uint64_t> A, C, D;
    for (uint64_t k : dirty) {
      int f = k >> 40;
      uint64_t p = k & ((1ull << 40) - 1);
      if (f == F_RAW || f == F_IDMAP) A.push_back(k);
      else if (f == F_LEAF) (p >= base_leaf ? A : D).push_back(k);
      else if (f == F_ROUTE) (p >= base_route ? A : C).push_back(k);
      else D.push_back(k);
    }
    write_pages(A);
    bool structural = root_dirty || n_slots != m_slots || leaf_pages != m_leaf || route_pages != m_route || root_ptr.size() != m_root;
    if (structural) write_root_and_meta();
    write_pages(C);
    write_pages(D);
    if (!dirty.empty() || structural) st.flushes++;
    base_leaf = leaf_pages;
    base_route = route_pages;
    cache.clear();
    dirty.clear();
  }

  void write_root_and_meta() {
    touch();
    std::string names;
    uint64_t rc_bytes = root_codes.size(), rp_bytes = root_ptr.size() * 4;
    if (root_dirty) {
      write_new(dir, "root_codes.bin", root_codes.data(), rc_bytes);
      write_new(dir, "root_ptr.bin", root_ptr.data(), rp_bytes);
      names += "root_codes.bin\nroot_ptr.bin\n";
      st.bytes_written += rc_bytes + rp_bytes;
    }
    meta["n"] = n_slots;  // slots in use, deleted ones included
    meta["n_slots"] = n_slots;
    meta["leaf_pages"] = leaf_pages;
    meta["route_pages"] = route_pages;
    meta["raw_pages"] = (n_slots + per_raw - 1) / per_raw;
    meta["root"] = root_ptr.size();
    meta["copy_flag"] = true;
    for (size_t l = 0; l < level_nodes.size(); l++) meta["route_levels"][l]["nodes"] = level_nodes[l];
    json files = json::object();
    uint64_t total = 0;
    for (const char* name : kDataFiles) {
      struct stat sb;
      uint64_t sz = ::stat((dir + "/" + name).c_str(), &sb) == 0 ? uint64_t(sb.st_size) : 0;
      if (!strcmp(name, "root_codes.bin")) sz = rc_bytes;
      if (!strcmp(name, "root_ptr.bin")) sz = rp_bytes;
      files[name] = sz;
      total += sz;
    }
    meta["files"] = files;
    meta["storage_amplification"] = double(total) / (double(n_slots) * d * elem);
    meta["resident_bytes"] = uint64_t(rc_bytes + rp_bytes + book.size() * 4);
    std::string ms = meta.dump(1);
    write_new(dir, "meta.json", ms.data(), ms.size());
    names += "meta.json\n";
    st.bytes_written += ms.size();
    write_atomic(dir, "update.commit", names.data(), names.size());  // the commit point
    for (size_t pos = 0; pos < names.size();) {
      size_t e = names.find('\n', pos);
      std::string name = names.substr(pos, e - pos);
      pos = e + 1;
      if (::rename((dir + "/" + name + ".new").c_str(), (dir + "/" + name).c_str()) != 0) fail("rename " + name + ".new: " + strerror(errno));
    }
    sync_dir(dir);
    ::unlink((dir + "/update.commit").c_str());
    sync_dir(dir);
    root_dirty = false;
    m_slots = n_slots;
    m_leaf = leaf_pages;
    m_route = route_pages;
    m_root = root_ptr.size();
  }

  // ---------------------------------------------------------------- product quantization
  void lut(const float* v, float* out) const {
    for (int j = 0; j < m; j++)
      for (int c = 0; c < 256; c++) {
        const float* b = &book[(size_t(j) * 256 + c) * sub];
        float s = 0;
        for (int t = 0; t < sub; t++) {
          float x = v[j * sub + t] - b[t];
          s += x * x;
        }
        out[j * 256 + c] = s;
      }
  }
  void encode_lut(const float* l, uint8_t* code) const {
    for (int j = 0; j < m; j++) {
      int best = 0;
      float bd = l[j * 256];
      for (int c = 1; c < 256; c++)
        if (l[j * 256 + c] < bd) bd = l[j * 256 + c], best = c;
      code[j] = uint8_t(best);
    }
  }
  void encode(const float* v, uint8_t* code) const {
    std::vector<float> l(size_t(m) * 256);
    lut(v, l.data());
    encode_lut(l.data(), code);
  }
  void decode(const uint8_t* code, float* out) const {
    for (int j = 0; j < m; j++) memcpy(out + j * sub, &book[(size_t(j) * 256 + code[j]) * sub], sub * 4);
  }
  float adc(const float* l, const uint8_t* code) const {
    float s = 0;
    for (int j = 0; j < m; j++) s += l[j * 256 + code[j]];
    return s;
  }
  void to_float(const uint8_t* raw, float* out) const {
    if (u8)
      for (int i = 0; i < d; i++) out[i] = raw[i];
    else
      memcpy(out, raw, size_t(d) * 4);
  }

  static uint16_t cnt_of(const uint8_t* pg) {
    uint16_t c;
    memcpy(&c, pg, 2);
    return c;
  }
  static void set_cnt(uint8_t* pg, int c) {
    uint16_t x = uint16_t(c);
    memcpy(pg, &x, 2);
  }
  static uint32_t u32_at(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
  }

  // ---------------------------------------------------------------- descent
  struct Top {
    uint32_t page;
    float dist;
  };
  struct Path {
    std::vector<uint32_t> route;  // routing pages above the nearest leaf, lowest level first
    int64_t root_idx = -1;        // root entry the descent started from
    std::vector<Top> leaves;      // nearest leaves, nearest first (the ones eligible for copies follow the first)
  };
  struct Cand {
    float dist;
    uint32_t child, parent;
  };
  std::vector<std::pair<float, uint32_t>> rd_;

  // The `want` root entries nearest to the LUT's vector, as indexes into the root.
  void nearest_root(const float* l, size_t want, std::vector<uint32_t>& out) {
    size_t g = root_ptr.size();
    rd_.resize(g);
    for (size_t i = 0; i < g; i++) rd_[i] = {adc(l, &root_codes[i * m]), uint32_t(i)};
    size_t nb = std::min(want, g);
    std::partial_sort(rd_.begin(), rd_.begin() + nb, rd_.end());
    out.clear();
    for (size_t i = 0; i < nb; i++) out.push_back(rd_[i].second);
  }
  size_t leaf_keep() const { return 1 + size_t(std::max(0, opt.copies)); }

  // Expand `beam` (routing pages of one level) into the `keep` nearest children.
  void expand(const float* l, const std::vector<uint32_t>& beam, size_t keep, std::vector<Cand>& cands) {
    cands.clear();
    for (uint32_t pg : beam) {
      const uint8_t* b = get(F_ROUTE, pg);
      int c = cnt_of(b);
      for (int j = 0; j < c; j++) {
        const uint8_t* e = b + HEADER + size_t(j) * E;
        cands.push_back({adc(l, e + 4), u32_at(e), pg});
      }
    }
    keep = std::min(keep, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(), [](const Cand& a, const Cand& b) { return a.dist < b.dist; });
    cands.resize(keep);
  }

  void descend(const float* l, Path& P) {
    P.route.clear();
    P.leaves.clear();
    std::vector<uint32_t> top;
    nearest_root(l, L == 0 ? leaf_keep() : size_t(opt.beam), top);
    if (L == 0) {  // the root points at leaf pages
      for (size_t i = 0; i < top.size(); i++) P.leaves.push_back({root_ptr[top[i]], rd_[i].first});
      P.root_idx = top[0];
      return;
    }
    std::unordered_map<uint32_t, std::pair<uint32_t, int64_t>> parent_of;  // routing page -> {parent page, root idx}
    std::vector<uint32_t> beam;
    for (uint32_t ri : top) {
      beam.push_back(root_ptr[ri]);
      parent_of[root_ptr[ri]] = {NONE, int64_t(ri)};
    }
    std::vector<Cand> cands;
    for (int lev = L - 1; lev >= 0; lev--) {
      expand(l, beam, lev == 0 ? leaf_keep() : size_t(opt.beam), cands);
      if (cands.empty()) fail("empty routing page: the index is corrupt");
      if (lev == 0) {
        for (auto& c : cands) P.leaves.push_back({c.child, c.dist});
        for (uint32_t cur = cands[0].parent; cur != NONE; cur = parent_of[cur].first) P.route.push_back(cur);
        P.root_idx = parent_of[P.route.back()].second;
        return;
      }
      beam.clear();
      for (auto& c : cands) {
        beam.push_back(c.child);
        parent_of[c.child] = {c.parent, -1};
      }
    }
  }

  // Descend all vectors of a wave level by level, reading each level's pages in one parallel
  // batch, so that the apply step finds its routing and leaf pages in memory.
  void plan_wave(const uint8_t* vecs, int w) {
    std::vector<float> l(size_t(m) * 256), vf(d);
    std::vector<std::vector<uint32_t>> beams(w);
    std::vector<uint32_t> top;
    auto lut_of = [&](int i) {
      to_float(vecs + size_t(i) * d * elem, vf.data());
      lut(vf.data(), l.data());
    };
    for (int i = 0; i < w; i++) {
      lut_of(i);
      nearest_root(l.data(), L == 0 ? leaf_keep() : size_t(opt.beam), top);
      for (uint32_t ri : top) beams[i].push_back(root_ptr[ri]);
    }
    std::vector<Cand> cands;
    for (int lev = L - 1; lev >= 0; lev--) {
      std::vector<uint64_t> need;
      for (auto& b : beams) need.insert(need.end(), b.begin(), b.end());
      prefetch(F_ROUTE, std::move(need));
      for (int i = 0; i < w; i++) {
        lut_of(i);
        expand(l.data(), beams[i], lev == 0 ? leaf_keep() : size_t(opt.beam), cands);
        beams[i].clear();
        for (auto& c : cands) beams[i].push_back(c.child);
      }
    }
    std::vector<uint64_t> need;
    for (auto& b : beams) need.insert(need.end(), b.begin(), b.end());
    prefetch(F_LEAF, std::move(need));
  }

  // ---------------------------------------------------------------- splits
  // Median cut of the points idx (rows of v, d floats each) along the axis of largest variance.
  void median_cut(const std::vector<float>& v, std::vector<int>& idx, std::vector<int>& A, std::vector<int>& B) const {
    size_t n = idx.size();
    std::vector<double> mean(d, 0), var(d, 0);
    for (int i : idx)
      for (int t = 0; t < d; t++) mean[t] += v[size_t(i) * d + t];
    for (int t = 0; t < d; t++) mean[t] /= double(n);
    for (int i : idx)
      for (int t = 0; t < d; t++) {
        double x = v[size_t(i) * d + t] - mean[t];
        var[t] += x * x;
      }
    int ax = int(std::max_element(var.begin(), var.end()) - var.begin());
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return v[size_t(a) * d + ax] < v[size_t(b) * d + ax]; });
    A.assign(idx.begin(), idx.begin() + n / 2);
    B.assign(idx.begin() + n / 2, idx.end());
  }
  void mean_of(const std::vector<float>& v, const std::vector<int>& idx, std::vector<float>& out) const {
    out.assign(d, 0);
    for (int i : idx)
      for (int t = 0; t < d; t++) out[t] += v[size_t(i) * d + t];
    for (int t = 0; t < d; t++) out[t] /= float(std::max<size_t>(1, idx.size()));
  }

  // The root (resident) gets one more entry: entry idx now describes the first half.
  void grow_root(int64_t idx, const uint8_t* code_a, uint32_t new_child, const uint8_t* code_b) {
    st.root_growth++;
    memcpy(&root_codes[size_t(idx) * m], code_a, m);
    root_codes.insert(root_codes.end(), code_b, code_b + m);
    root_ptr.push_back(new_child);
    root_dirty = true;
  }

  // Page `old_child` (a child of path.route[lev], or of the root when the path ends) was split:
  // its entry takes `code_old`, and a new entry (new_child, code_new) is added to the parent,
  // which splits in turn when it is full.
  void insert_child(Path& path, int lev, uint32_t old_child, const uint8_t* code_old, uint32_t new_child, const uint8_t* code_new) {
    if (lev >= int(path.route.size())) {
      grow_root(path.root_idx, code_old, new_child, code_new);
      return;
    }
    uint32_t P = path.route[lev];
    uint8_t* pg = get(F_ROUTE, P);
    int c = cnt_of(pg);
    bool found = false;
    for (int j = 0; j < c && !found; j++) {
      uint8_t* e = pg + HEADER + size_t(j) * E;
      if (u32_at(e) == old_child) {
        memcpy(e + 4, code_old, m);
        found = true;
      }
    }
    if (!found) fail("routing page does not list the page that was split: the index is corrupt");
    mark(F_ROUTE, P);
    if (c < rcap) {
      uint8_t* e = pg + HEADER + size_t(c) * E;
      memcpy(e, &new_child, 4);
      memcpy(e + 4, code_new, m);
      set_cnt(pg, c + 1);
      return;
    }
    // Full routing page: cut the entries plus the new one on the decoded child centers.
    st.route_splits++;
    int n = c + 1;
    std::vector<float> v(size_t(n) * d);
    std::vector<uint32_t> ch(n);
    std::vector<uint8_t> codes(size_t(n) * m);
    for (int j = 0; j < c; j++) {
      const uint8_t* e = pg + HEADER + size_t(j) * E;
      ch[j] = u32_at(e);
      memcpy(&codes[size_t(j) * m], e + 4, m);
    }
    ch[c] = new_child;
    memcpy(&codes[size_t(c) * m], code_new, m);
    for (int j = 0; j < n; j++) decode(&codes[size_t(j) * m], &v[size_t(j) * d]);
    std::vector<int> idx(n), A, B;
    std::iota(idx.begin(), idx.end(), 0);
    median_cut(v, idx, A, B);
    uint32_t R = uint32_t(route_pages++);  // appended at the end of route.bin, whatever the level
    level_nodes[lev]++;
    uint8_t* rp = fresh(F_ROUTE, R);
    auto fill = [&](uint8_t* page, const std::vector<int>& S) {
      memset(page, 0, PAGE);
      set_cnt(page, int(S.size()));
      for (size_t k = 0; k < S.size(); k++) {
        uint8_t* e = page + HEADER + k * E;
        memcpy(e, &ch[S[k]], 4);
        memcpy(e + 4, &codes[size_t(S[k]) * m], m);
      }
    };
    fill(pg, A);
    fill(rp, B);
    std::vector<float> cA, cB;
    mean_of(v, A, cA);
    mean_of(v, B, cB);
    std::vector<uint8_t> kA(m), kB(m);
    encode(cA.data(), kA.data());
    encode(cB.data(), kB.data());
    insert_child(path, lev + 1, P, kA.data(), R, kB.data());
  }

  // Split a full leaf page without copies: median cut of its entries (PQ-decoded, the new vector
  // exact); the new page gets the upper half and its own entry in the parent.
  void split_leaf(Path& path, uint32_t p, uint8_t* pg, const float* v, const uint8_t* vcode, uint32_t slot) {
    st.leaf_splits++;
    int c = cnt_of(pg);
    std::vector<uint8_t> codes;
    std::vector<uint32_t> slots;
    std::vector<int> prim, cop;
    for (int j = 0; j < c; j++) {
      const uint8_t* e = pg + HEADER + size_t(j) * E;
      slots.push_back(u32_at(e));
      codes.insert(codes.end(), e + 4, e + 4 + m);
      (slots.back() & kCopyFlag ? cop : prim).push_back(j);
    }
    slots.push_back(slot);
    codes.insert(codes.end(), vcode, vcode + m);
    prim.push_back(c);
    int n = int(slots.size());
    std::vector<float> vec(size_t(n) * d);
    for (int j = 0; j < n; j++) decode(&codes[size_t(j) * m], &vec[size_t(j) * d]);
    memcpy(&vec[size_t(c) * d], v, size_t(d) * 4);
    std::vector<int> A, B;
    median_cut(vec, prim, A, B);
    std::vector<float> cA, cB;
    mean_of(vec, A, cA);
    mean_of(vec, B, cB);
    auto dist2 = [&](int j, const std::vector<float>& cen) {
      float s = 0;
      for (int t = 0; t < d; t++) {
        float x = vec[size_t(j) * d + t] - cen[t];
        s += x * x;
      }
      return s;
    };
    for (int j : cop) (dist2(j, cA) <= dist2(j, cB) ? A : B).push_back(j);  // copies follow the nearer half
    uint32_t q = uint32_t(leaf_pages++);
    uint8_t* qp = fresh(F_LEAF, q);
    auto fill = [&](uint8_t* page, const std::vector<int>& S) {
      memset(page, 0, PAGE);
      set_cnt(page, int(S.size()));
      for (size_t k = 0; k < S.size(); k++) {
        uint8_t* e = page + HEADER + k * E;
        memcpy(e, &slots[S[k]], 4);
        memcpy(e + 4, &codes[size_t(S[k]) * m], m);
      }
    };
    fill(pg, A);
    fill(qp, B);
    mark(F_LEAF, p);
    std::vector<uint8_t> kA(m), kB(m);
    encode(cA.data(), kA.data());
    encode(cB.data(), kB.data());
    insert_child(path, 0, p, kA.data(), q, kB.data());
  }

  // Drop the entries of deleted vectors from a leaf page image; returns the number removed.
  int purge(uint8_t* pg) {
    if (ndead == 0) return 0;
    int c = cnt_of(pg), w = 0;
    for (int j = 0; j < c; j++) {
      uint8_t* e = pg + HEADER + size_t(j) * E;
      if (is_dead(u32_at(e) & ~kCopyFlag)) continue;
      if (w != j) memmove(pg + HEADER + size_t(w) * E, e, E);
      w++;
    }
    if (w != c) {
      memset(pg + HEADER + size_t(w) * E, 0, size_t(c - w) * E);
      set_cnt(pg, w);
      st.purged += c - w;
    }
    return c - w;
  }

  // Put the primary entry into leaf page p: a spare slot, else the last boundary copy (copies
  // are written in order of increasing distance ratio), else split.
  void place(Path& path, uint32_t p, const float* v, const uint8_t* code, uint32_t slot) {
    uint8_t* pg = get(F_LEAF, p);
    purge(pg);
    int c = cnt_of(pg);
    mark(F_LEAF, p);
    if (c < cap) {
      uint8_t* e = pg + HEADER + size_t(c) * E;
      memcpy(e, &slot, 4);
      memcpy(e + 4, code, m);
      set_cnt(pg, c + 1);
      st.into_spare++;
      return;
    }
    for (int j = c - 1; j >= 0; j--) {
      uint8_t* e = pg + HEADER + size_t(j) * E;
      if (u32_at(e) & kCopyFlag) {
        memcpy(e, &slot, 4);
        memcpy(e + 4, code, m);
        st.evicted_copies++;
        return;
      }
    }
    split_leaf(path, p, pg, v, code, slot);
  }

  // ---------------------------------------------------------------- raw log and id map
  void append_raw(const uint8_t* vec_bytes, uint32_t id) {
    size_t o = raw_pending.size();
    raw_pending.resize(o + rec_bytes);
    memcpy(&raw_pending[o], vec_bytes, size_t(d) * elem);
    memcpy(&raw_pending[o + size_t(d) * elem], &id, 4);
  }
  void write_raw_pending() {
    uint64_t nrec = raw_pending.size() / rec_bytes, s0 = pend_slot0;
    uint64_t pg0 = s0 / per_raw, pg1 = (s0 + nrec - 1) / per_raw;
    for (uint64_t pg = pg0; pg <= pg1; pg++) {
      uint8_t* b = (pg == pg0 && s0 % per_raw != 0) ? get(F_RAW, pg) : fresh(F_RAW, pg);
      mark(F_RAW, pg);
      for (int r = 0; r < per_raw; r++) {
        uint64_t s = pg * per_raw + r;
        if (s >= s0 && s < s0 + nrec) memcpy(b + size_t(r) * rec_bytes, &raw_pending[(s - s0) * rec_bytes], rec_bytes);
      }
    }
    raw_pending.clear();
  }

  // idmap.bin: pages of 1024 u32 slots, indexed by vector id.
  void idmap_set(uint32_t id, uint32_t slot) {
    uint8_t* pg = get(F_IDMAP, id / 1024);
    memcpy(pg + size_t(id % 1024) * 4, &slot, 4);
    mark(F_IDMAP, id / 1024);
  }
  uint32_t idmap_get(uint32_t id) { return u32_at(get(F_IDMAP, id / 1024) + size_t(id % 1024) * 4); }

  // Build idmap.bin from the ids in raw.bin (later slots win over earlier ones with the same id).
  void make_idmap() {
    std::vector<uint32_t> map;
    const uint64_t pages = (n_slots + per_raw - 1) / per_raw;
    const size_t chunk = 256;
    PagePtr buf = alloc_pages(chunk);
    for (uint64_t p = 0; p < pages; p += chunk) {
      size_t np = size_t(std::min<uint64_t>(chunk, pages - p));
      pread_full(fd[F_RAW], buf.get(), np * PAGE, p * PAGE, "raw.bin");
      st.bytes_read += np * PAGE;
      for (size_t q = 0; q < np; q++)
        for (int r = 0; r < per_raw; r++) {
          uint64_t s = (p + q) * per_raw + r;
          if (s >= n_slots) break;
          uint32_t id = u32_at(buf.get() + q * PAGE + size_t(r) * rec_bytes + size_t(d) * elem) & ~kDeletedFlag;
          if (id >= map.size()) map.resize(std::max<size_t>(size_t(id) + 1, map.size() * 2), NONE);
          map[id] = uint32_t(s);
        }
    }
    map.resize((map.size() + 1023) / 1024 * 1024 + (map.empty() ? 1024 : 0), NONE);
    write_atomic(dir, "idmap.bin", map.data(), map.size() * 4);
    if (fd[F_IDMAP] >= 0) ::close(fd[F_IDMAP]);
    bool dd;
    fd[F_IDMAP] = open_data(dir + "/idmap.bin", opt.direct, false, dd);
    if (fd[F_IDMAP] < 0) fail("cannot open idmap.bin");
    idmap_pages = map.size() / 1024;
  }
  void ensure_idmap() {
    if (fd[F_IDMAP] < 0 || idmap_pages == 0) make_idmap();
  }
  // Extend idmap.bin with empty (absent) entries so that it covers ids up to max_id.
  void idmap_cover(uint64_t max_id) {
    uint64_t need = max_id / 1024 + 1;
    if (need <= idmap_pages) return;
    touch();
    const uint64_t step = 256;
    PagePtr buf = alloc_pages(step);
    std::fill_n(reinterpret_cast<uint32_t*>(buf.get()), step * PAGE / 4, NONE);
    for (uint64_t p = idmap_pages; p < need; p += step) {
      uint64_t np = std::min(step, need - p);
      pwrite_full(fd[F_IDMAP], buf.get(), np * PAGE, p * PAGE, "idmap.bin");
    }
    sync_fd(fd[F_IDMAP], "idmap.bin");
    st.bytes_written += (need - idmap_pages) * PAGE;
    idmap_pages = need;
  }
  // Largest id with an entry in the id map, or -1.
  int64_t max_id() {
    PagePtr buf = alloc_pages(1);
    for (uint64_t p = idmap_pages; p-- > 0;) {
      pread_full(fd[F_IDMAP], buf.get(), PAGE, p * PAGE, "idmap.bin");
      for (int i = 1023; i >= 0; i--)
        if (u32_at(buf.get() + size_t(i) * 4) != NONE) return int64_t(p) * 1024 + i;
    }
    return -1;
  }

  // ---------------------------------------------------------------- insert
  void insert_wave(const uint8_t* vecs, uint32_t id0, int w) {
    idmap_cover(uint64_t(id0) + w - 1);
    reserve_dead(n_slots + w);
    {  // refuse ids that are already live before changing anything
      std::vector<uint64_t> ip;
      for (uint64_t p = id0 / 1024; p <= (uint64_t(id0) + w - 1) / 1024; p++) ip.push_back(p);
      prefetch(F_IDMAP, ip);
      for (int i = 0; i < w; i++) {
        uint32_t s = idmap_get(id0 + i);
        if (s != NONE && s < n_slots && !is_dead(s)) fail("id " + std::to_string(id0 + i) + " is already in the index");
      }
    }
    plan_wave(vecs, w);
    pend_slot0 = n_slots;
    std::vector<float> l(size_t(m) * 256), vf(d);
    std::vector<uint8_t> code(m);
    Path P;
    for (int i = 0; i < w; i++) {
      const uint8_t* vb = vecs + size_t(i) * d * elem;
      to_float(vb, vf.data());
      lut(vf.data(), l.data());
      encode_lut(l.data(), code.data());
      uint32_t slot = uint32_t(n_slots++), id = id0 + i;
      append_raw(vb, id);
      idmap_set(id, slot);
      descend(l.data(), P);
      uint32_t leaf = P.leaves[0].page;
      float d1 = P.leaves[0].dist;
      place(P, leaf, vf.data(), code.data(), slot);
      for (size_t t = 1; t < P.leaves.size() && P.leaves.size() > 1; t++) {  // boundary copies into spare slots
        if (P.leaves[t].dist > opt.eps * std::max(d1, 1e-6f)) break;
        uint8_t* pg2 = get(F_LEAF, P.leaves[t].page);
        bool changed = purge(pg2) > 0;
        int c = cnt_of(pg2);
        if (c < cap) {
          uint8_t* e = pg2 + HEADER + size_t(c) * E;
          uint32_t cs = slot | kCopyFlag;
          memcpy(e, &cs, 4);
          memcpy(e + 4, code.data(), m);
          set_cnt(pg2, c + 1);
          changed = true;
          st.copies_placed++;
        }
        if (changed) mark(F_LEAF, P.leaves[t].page);
      }
    }
    track();
    flush();
  }

  // ---------------------------------------------------------------- delete
  // Set the DELETED flag in the raw records of `v` (page-sorted, in groups of raw pages that are
  // read and written once) and record the slots in tomb.bin.
  uint64_t flag_slots(std::vector<uint32_t>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    uint64_t applied = 0;
    const size_t group = 1024;
    size_t i = 0;
    while (i < v.size()) {
      std::vector<uint64_t> pages;
      size_t j = i;
      while (j < v.size() && (pages.empty() || v[j] / per_raw == pages.back() || pages.size() < group)) {
        uint64_t pg = v[j] / per_raw;
        if (pages.empty() || pages.back() != pg) pages.push_back(pg);
        j++;
      }
      prefetch(F_RAW, pages);
      for (size_t k = i; k < j; k++) {
        uint32_t s = v[k];
        if (s >= n_slots) continue;
        uint8_t* pg = get(F_RAW, s / per_raw);
        uint8_t* r = pg + size_t(s % per_raw) * rec_bytes + size_t(d) * elem;
        uint32_t id = u32_at(r);
        if (!(id & kDeletedFlag)) {
          id |= kDeletedFlag;
          memcpy(r, &id, 4);
          mark(F_RAW, s / per_raw);
        }
        set_dead(s, true);
        applied++;
      }
      track();
      flush();
      i = j;
    }
    return applied;
  }

  int log_fd = -1;
  uint64_t log_bytes = 0, log_syncs = 0;
  void append_log(std::vector<uint32_t>& pend) {
    if (pend.empty()) return;
    touch();
    if (log_fd < 0) {
      log_fd = ::open((dir + "/dellog.bin").c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
      if (log_fd < 0) fail("cannot open dellog.bin: " + std::string(strerror(errno)));
      // a torn record from an earlier kill would shift every later one: cut the file back to whole records
      struct stat sb;
      if (fstat(log_fd, &sb) == 0 && sb.st_size % 4 != 0 && ::ftruncate(log_fd, sb.st_size / 4 * 4) != 0) fail("cannot repair dellog.bin");
    }
    write_all(log_fd, pend.data(), pend.size() * 4, "dellog.bin");
    sync_fd(log_fd, "dellog.bin");
    log_bytes += pend.size() * 4;
    st.bytes_written += pend.size() * 4;
    log_syncs++;
    pend.clear();
  }
  void close_log() {
    if (log_fd >= 0) ::close(log_fd);
    log_fd = -1;
  }
};

// ------------------------------------------------------------------ command line
struct Args {
  std::string op, index;
  std::map<std::string, std::string> kv;
  std::set<std::string> flags;
  std::string get(const std::string& k, const std::string& def = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
  bool has(const std::string& k) const { return kv.count(k) || flags.count(k); }
};

Args parse(int argc, char** argv) {
  Args a;
  if (argc < 3) fail("usage: annlite_update insert|delete|compact|mkidmap INDEX [options] (see tools/update.cpp)");
  a.op = argv[1];
  a.index = argv[2];
  static const std::set<std::string> bools = {"--raw", "--no-leaf"};
  for (int i = 3; i < argc; i++) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) fail("unexpected argument " + k);
    if (bools.count(k)) {
      a.flags.insert(k);
    } else {
      if (i + 1 >= argc) fail("missing value for " + k);
      a.kv[k] = argv[++i];
    }
  }
  return a;
}

std::vector<uint32_t> load_ids(const std::string& path) {
  auto bytes = read_file(path);
  std::vector<uint32_t> ids;
  bool binary = path.size() > 4 && path.compare(path.size() - 4, 4, ".u32") == 0;
  if (binary) {
    if (bytes.size() % 4) fail(path + ": size is not a multiple of 4");
    ids.resize(bytes.size() / 4);
    memcpy(ids.data(), bytes.data(), bytes.size());
  } else {  // text: one id per line
    std::string text(bytes.begin(), bytes.end());
    size_t pos = 0;
    int line = 0;
    while (pos < text.size()) {
      size_t end = text.find('\n', pos);
      if (end == std::string::npos) end = text.size();
      std::string s = text.substr(pos, end - pos);
      pos = end + 1;
      line++;
      size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
      if (a == std::string::npos) continue;
      s = s.substr(a, b - a + 1);
      char* e = nullptr;
      errno = 0;
      unsigned long long v = strtoull(s.c_str(), &e, 10);
      if (*e || s[0] == '-' || errno || v >= ID_LIMIT) fail(path + ":" + std::to_string(line) + ": not a valid id: " + s);
      ids.push_back(uint32_t(v));
    }
  }
  for (uint32_t v : ids)
    if (v >= ID_LIMIT) fail("ids must be below 2^31 (the top bit is a flag)");
  return ids;
}

json stats_json(const Updater& u) {
  const Stats& s = u.st;
  return {{"bytes_read", s.bytes_read},     {"bytes_written", s.bytes_written}, {"page_reads", s.page_reads},
          {"page_writes", s.page_writes},   {"flushes", s.flushes},             {"leaf_splits", s.leaf_splits},
          {"route_splits", s.route_splits}, {"root_growth", s.root_growth},     {"absorbed_spare", s.into_spare},
          {"absorbed_evict", s.evicted_copies}, {"copies_placed", s.copies_placed}, {"entries_purged", s.purged},
          {"sync_reads", s.sync_reads},     {"peak_cache_pages", s.peak_cache_pages}};
}

json run_insert(Updater& u, const Args& a) {
  std::string path = a.get("--vectors");
  if (path.empty()) fail("insert needs --vectors FILE.bin");
  int vfd = ::open(path.c_str(), O_RDONLY);
  if (vfd < 0) fail("cannot open " + path);
  int32_t hdr[2];
  pread_full(vfd, hdr, 8, 0, path);
  struct stat sb;
  fstat(vfd, &sb);
  const size_t rb = size_t(u.d) * u.elem;
  if (hdr[1] != u.d) fail(path + ": dimension " + std::to_string(hdr[1]) + " differs from the index (" + std::to_string(u.d) + ")");
  uint64_t count = uint64_t(uint32_t(hdr[0]));
  if (uint64_t(sb.st_size) < 8 + count * rb)
    fail(path + ": file is shorter than its header says (the index holds " + (u.u8 ? "uint8" : "float32") + " vectors)");
  u.ensure_idmap();
  int64_t first = a.has("--first-id") ? atoll(a.get("--first-id").c_str()) : u.max_id() + 1;
  if (first < 0) fail("--first-id must not be negative");
  if (uint64_t(first) + count > ID_LIMIT) fail("ids would exceed 2^31 - 1");
  if (u.n_slots + count >= ID_LIMIT) fail("the index would exceed 2^31 raw slots");
  size_t wave = std::max<size_t>(1, size_t(u.opt.buffer_mb * 1048576.0 / double(PAGE + rb + 64)));
  std::vector<uint8_t> buf(wave * rb);
  double t0 = now_s();
  for (uint64_t s = 0; s < count; s += wave) {
    int w = int(std::min<uint64_t>(wave, count - s));
    pread_full(vfd, buf.data(), size_t(w) * rb, 8 + s * rb, path);
    u.insert_wave(buf.data(), uint32_t(first + s), w);
  }
  double dt = now_s() - t0;
  ::close(vfd);
  json out = {{"inserted", count}, {"first_id", first}, {"last_id", count ? first + int64_t(count) - 1 : first}, {"wave", wave},
              {"seconds", dt}, {"vec_per_s", count / std::max(dt, 1e-9)}};
  out["bytes_written_per_insert"] = count ? double(u.st.bytes_written) / count : 0.0;
  out["bytes_read_per_insert"] = count ? double(u.st.bytes_read) / count : 0.0;
  return out;
}

json run_delete(Updater& u, const Args& a) {
  std::string path = a.get("--ids"), mode = a.get("--mode", "log");
  if (path.empty()) fail("delete needs --ids FILE (text, one id per line, or .u32)");
  if (mode != "log" && mode != "flag") fail("--mode must be log or flag");
  std::vector<uint32_t> ids = load_ids(path);
  const uint64_t requested = ids.size();
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  u.ensure_idmap();
  const size_t batch = std::max<size_t>(256, size_t(u.opt.buffer_mb * 1048576.0 / PAGE));  // ids resolved per idmap read
  const size_t pend_cap = std::max<size_t>(1024, size_t(u.opt.buffer_mb * 1048576.0 / 4));  // slots buffered per write
  std::vector<uint32_t> pend;
  uint64_t missing = 0, already = 0, deleted = 0;
  double t0 = now_s();
  auto drain = [&] {
    if (mode == "log") {
      deleted += pend.size();
      u.append_log(pend);
    } else {
      deleted += u.flag_slots(pend);
      pend.clear();
    }
  };
  for (size_t s = 0; s < ids.size(); s += batch) {  // sorted ids: every id-map page is read about once
    size_t e = std::min(ids.size(), s + batch);
    std::vector<uint64_t> pages;
    for (size_t i = s; i < e; i++)
      if (ids[i] / 1024 < u.idmap_pages) pages.push_back(ids[i] / 1024);
    u.prefetch(F_IDMAP, pages);
    for (size_t i = s; i < e; i++) {
      uint32_t slot = ids[i] / 1024 < u.idmap_pages ? u.idmap_get(ids[i]) : NONE;
      if (slot == NONE || slot >= u.n_slots) missing++;
      else if (u.is_dead(slot)) already++;
      else {
        pend.push_back(slot);
        if (mode == "log") u.set_dead(slot, false);
      }
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    u.drop(F_IDMAP, pages);
    if (pend.size() >= pend_cap) drain();
  }
  drain();
  u.close_log();
  double dt = now_s() - t0;
  return {{"mode", mode},         {"requested", requested},   {"deleted", deleted},
          {"missing_ids", missing}, {"already_deleted", already}, {"seconds", dt},
          {"del_per_s", double(deleted) / std::max(dt, 1e-9)}, {"deleted_total", u.ndead},
          {"deletion_bitmap_bytes", (u.n_slots + 7) / 8}, {"log_bytes_appended", u.log_bytes}, {"log_syncs", u.log_syncs},
          {"bytes_written_per_delete", deleted ? double(u.st.bytes_written) / deleted : 0.0}};
}

json run_compact(Updater& u, const Args& a) {
  const bool do_raw = a.has("--raw"), do_leaf = !a.has("--no-leaf");
  double t0 = now_s();
  u.touch();
  // 1. Fold dellog.bin into tomb.bin (and, with --raw, into the raw DELETED flags).
  std::vector<uint32_t> slots = u.log_slots;
  std::sort(slots.begin(), slots.end());
  slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
  slots.erase(std::remove_if(slots.begin(), slots.end(), [&](uint32_t s) { return s >= u.n_slots; }), slots.end());
  const uint64_t log_entries = u.log_slots.size();
  uint64_t folded = 0;
  if (do_raw) {
    folded = u.flag_slots(slots);
  } else if (!slots.empty()) {
    for (uint32_t s : slots) u.set_dead(s, true);
    folded = slots.size();
    u.flush();
  }
  if (access((u.dir + "/dellog.bin").c_str(), F_OK) == 0) {
    int fd = ::open((u.dir + "/dellog.bin").c_str(), O_WRONLY | O_TRUNC);
    if (fd >= 0) {
      sync_fd(fd, "dellog.bin");
      ::close(fd);
    }
  }
  u.log_slots.clear();
  const uint64_t fold_bytes = u.st.bytes_written;
  // 2. Remove dead entries from the leaf pages (sequential pass).
  uint64_t removed = 0, rewritten = 0, emptied = 0;
  if (do_leaf && u.ndead > 0) {
    const size_t chunk = 256;
    PagePtr buf = alloc_pages(chunk);
    for (uint64_t p = 0; p < u.leaf_pages; p += chunk) {
      size_t np = size_t(std::min<uint64_t>(chunk, u.leaf_pages - p));
      pread_full(u.fd[F_LEAF], buf.get(), np * PAGE, p * PAGE, "leaf.bin");
      u.st.bytes_read += np * PAGE;
      for (size_t q = 0; q < np; q++) {
        uint8_t* pg = buf.get() + q * PAGE;
        int r = u.purge(pg);
        if (!r) continue;
        removed += r;
        rewritten++;
        if (Updater::cnt_of(pg) == 0) emptied++;
        pwrite_full(u.fd[F_LEAF], pg, PAGE, (p + q) * PAGE, "leaf.bin");
        u.st.bytes_written += PAGE;
      }
    }
    sync_fd(u.fd[F_LEAF], "leaf.bin");
  }
  return {{"log_entries_folded", log_entries}, {"slots_folded", folded}, {"raw_flags_set", do_raw},
          {"fold_bytes_written", fold_bytes},  {"entries_removed", removed}, {"pages_rewritten", rewritten},
          {"pages_emptied", emptied},          {"leaf_pages", u.leaf_pages}, {"deleted_total", u.ndead},
          {"seconds", now_s() - t0}};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Args a = parse(argc, argv);
    Options o;
    o.buffer_mb = atof(a.get("--buffer-mb", "4").c_str());
    o.copies = atoi(a.get("--copies", "2").c_str());
    o.eps = float(atof(a.get("--eps", "2.0").c_str()));
    o.beam = atoi(a.get("--beam", "24").c_str());
    o.io_threads = atoi(a.get("--io-threads", "8").c_str());
    o.direct = atoi(a.get("--direct", "1").c_str()) != 0;
    if (o.buffer_mb <= 0 || o.beam < 1 || o.copies < 0 || o.io_threads < 1) fail("invalid option value");
    if (o.io_threads > 8) o.io_threads = 8;
    Updater u(a.index, o);
    double t0 = now_s();
    json out;
    if (a.op == "insert") out = run_insert(u, a);
    else if (a.op == "delete") out = run_delete(u, a);
    else if (a.op == "compact") out = run_compact(u, a);
    else if (a.op == "mkidmap") {
      u.make_idmap();
      out = {{"ids", u.idmap_pages * 1024}};
    } else fail("unknown operation " + a.op + " (insert, delete, compact, mkidmap)");
    out["op"] = a.op;
    out["buffer_mb"] = o.buffer_mb;
    out["io_threads"] = o.io_threads;
    out["direct_io"] = u.direct;
    out["total_seconds"] = now_s() - t0;
    json st = stats_json(u);
    for (auto it = st.begin(); it != st.end(); ++it) out[it.key()] = it.value();
    out["n_slots"] = u.n_slots;
    out["leaf_pages_after"] = u.leaf_pages;
    out["route_pages_after"] = u.route_pages;
    out["root_after"] = u.root_ptr.size();
    u.finish();
    if (u.recovered) out["recovered_from_interrupted_update"] = true;
    printf("%s\n", out.dump().c_str());
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "annlite_update: %s\n", e.what());
    return 2;
  }
}
