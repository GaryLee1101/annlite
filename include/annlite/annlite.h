// ANNLite public C++ API.
//
//   auto index = annlite::Index::open("sift.idx");
//   annlite::Searcher s(*index);
//   auto ids = s.search(query, params);
//
// An Index is immutable and shared; a Searcher owns an I/O queue and per-query scratch
// space, is used by one thread at a time, and must be used from the thread that created it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace annlite {

inline constexpr size_t kPage = 4096;

struct OpenOptions {
  // Bypass the OS page cache (O_DIRECT, F_NOCACHE on macOS). Falls back to buffered reads
  // when the file system refuses; Index::direct_io() reports which one is in effect.
  bool direct_io = true;
  // DRAM for pinned pages: the top routing levels first, then the pages with the highest
  // read counts in the heat file. 0 keeps only the root resident.
  size_t cache_bytes = 0;
  std::string heat_file;  // default: <index>/heat.bin
};

class Index {
 public:
  static std::unique_ptr<Index> open(const std::string& dir, const OpenOptions& opt = {});
  ~Index();
  Index(const Index&) = delete;
  Index& operator=(const Index&) = delete;

  uint64_t size() const;      // number of vectors
  int dim() const;
  bool is_uint8() const;      // otherwise float32
  int route_levels() const;   // physical routing (L2) levels on the SSD
  size_t leaf_nodes() const;
  size_t raw_pages() const;
  size_t resident_bytes() const;  // root, codebook and pinned pages
  bool direct_io() const;
  const std::string& dir() const;

  struct Impl;
  Impl& impl() { return *impl_; }
  const Impl& impl() const { return *impl_; }

 private:
  Index();
  std::unique_ptr<Impl> impl_;
};

struct SearchParams {
  std::vector<int> probe;  // pages kept from the root and after each routing level but the last
                           // (one entry per routing level)
  int leaf_probe = 64;     // leaf pages kept after the last routing level
  int rerank = 64;         // candidate vectors re-ranked with raw vectors
  int k = 10;
  double slack = 1.0;      // progress-scaled admission: 0 = level-synchronous, 1 = default
  // Merged reads for serial storage: leaf/raw pages at most merge_gap pages apart are read
  // with one request of at most merge_max pages. -1 disables merging.
  int merge_gap = -1, merge_max = 8, merge_gap_raw = 0;
};

enum class IoBackend { Auto, IoUring, Pread };

struct SearcherOptions {
  // 0: sleep until completions arrive, 1: busy-poll completions (one core),
  // 2: kernel submission-polling thread plus busy-poll (two cores; io_uring only).
  int io_mode = 0;
  int arena_pages = 256;   // 4 KiB read buffers per searcher; a full arena defers reads
  int adc_workers = 0;     // extra threads that compute PQ distances of completed pages
  IoBackend backend = IoBackend::Auto;
  int pread_threads = 16;  // I/O threads of the pread backend (each keeps one read in flight)
};

struct LevelStats {
  int reads = 0;         // pages requested at this level (routing levels..., leaf, raw)
  int ssd_reads = 0;     // of which served by the device (not pinned)
  int ios = 0;           // device requests (a merged run is one)
  int wasted = 0;        // admitted early and outside the level's final selection
  double proc_us = 0;    // CPU time spent processing this level's pages
  double drained_us = 0; // time from query start until the level was fully read
};

struct QueryStats {
  double total_us = 0, root_us = 0, lut_us = 0, wait_us = 0, proc_us = 0, final_us = 0;
  int loops = 0;         // completion waits
  int codes = 0;         // PQ codes scanned in leaf pages
  int peak_pages = 0;    // arena pages in use at the peak
  std::vector<LevelStats> levels;
};

class Searcher {
 public:
  Searcher(const Index& index, const SearcherOptions& opt = {});
  ~Searcher();
  Searcher(const Searcher&) = delete;
  Searcher& operator=(const Searcher&) = delete;

  // `query` points to dim() values of the index's element type. Returns up to p.k original
  // vector ids, nearest first.
  std::vector<uint32_t> search(const void* query, const SearchParams& p, QueryStats* stats = nullptr);

  // Count, per leaf node and per raw page, how often queries read it (for the heat file).
  // Not thread-safe: use with one searcher.
  void trace_heat(std::vector<uint32_t>* leaf_counts, std::vector<uint32_t>* raw_counts);

  size_t working_bytes() const;  // arena and per-query scratch

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace annlite
