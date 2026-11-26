// Query execution for the page-per-node hierarchy written by `annlite build`.
//
// A query scans the in-memory root, descends through the SSD routing levels to leaf
// pages of PQ codes, and re-ranks a few candidates with raw vectors. Every SSD node is
// one 4 KiB page (a leaf node may span several consecutive pages). Reads are submitted
// through an IoQueue and processed in completion order.
//
// Descent policy. Level l keeps the k_l best children of level l-1. When a fraction f
// of level l-1 has been processed, a known child is read as soon as it ranks inside the
// best ceil(slack * f * k_l) known children of its level. If the processed parents are
// a random sample of the level, the j-th best of the known children has expected final
// rank j / f, so slack = 1 admits children whose expected final rank is within k_l.
//   slack = 0  barrier: a level is read only after its parent level drained, i.e. the
//              level-synchronous beam search of hierarchical indexes;
//   slack > 0  streaming; larger values speculate earlier.
// When a level drains, the missing children of its final top-k are issued.
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <memory>
#include <thread>
#include <unordered_map>

#include "common.h"
#include "distance.h"
#include "index_impl.h"
#include "io.h"

namespace annlite {

struct Searcher::Impl {
  Impl(const Index& index, const SearcherOptions& opt);
  ~Impl();

  std::vector<uint32_t> search(const void* q, const SearchParams& P, QueryStats* st);

 private:
  struct Cand {
    float dist;
    uint32_t page;  // node page (list levels)
    uint8_t state;  // 0 = known, 1 = issued
  };
  struct Req {
    int level;
    int cand;  // candidate index at that level (list levels), raw request index, or -2 for a bonus page
    int slot;  // arena page, or -1 for a pinned page
    const uint8_t* mem = nullptr;  // pinned page in DRAM
    float* pre = nullptr;          // distances precomputed by an ADC worker
  };
  struct RawReq {
    uint32_t page;
    int slot;
    bool done;
    std::vector<uint32_t> want;
    const uint8_t* mem = nullptr;  // pinned page in DRAM (no arena slot, no I/O)
  };
  struct Run {
    int first_req, npages;
  };
  using HeapItem = std::pair<float, uint32_t>;  // (dist, candidate index or raw slot)

  static constexpr uint64_t kRunTag = 1ull << 63;  // completion tag of a merged read

  void build_lut();
  int keep_of(int level) const;  // children kept below `level` (level = -1: root)
  void issue(int level, int ci);
  void issue_raw(uint32_t slot);
  void submit_node(int level, int ci);
  void submit_raw(int ri);
  void offer_batch(int level, HeapItem* items, int n);
  float threshold(int level) const { return (int)best_[level].size() < keep_[level] ? INFINITY : best_[level].back(); }
  void admit(int level);
  void flush_leaf();
  void flush_raw();
  void process(const Req& r);
  void exact_from(const RawReq& rr, uint32_t slot);
  float* page_dist(const uint8_t* e, int cnt, int stride, float t = INFINITY, float* outbuf = nullptr);

  // Arena. Pages are recycled once processed; merged or multi-page reads allocate by
  // bumping (no reuse within a query).
  bool bump_mode() const { return merge_gap_ >= 0 || ix_.leaf_node_pages > 1; }
  int take_run(int len) {
    if (bump_ + len > max_pages_) throw std::runtime_error("arena too small for merged or multi-page reads: raise arena_pages");
    int s = bump_;
    bump_ += len;
    used_ += len;
    peak_ = std::max(peak_, used_);
    return s;
  }
  int take_slot() {
    if (bump_mode()) return take_run(1);
    if (free_.empty()) throw std::runtime_error("arena too small");
    int s = free_.back();
    free_.pop_back();
    used_++;
    peak_ = std::max(peak_, used_);
    return s;
  }
  void give_slot(int s) {
    if (bump_mode()) return;
    free_.push_back(s);
    used_--;
    drain_deferred();
  }
  // Raw pages stay resident so that late candidates on a read page cost nothing; when the
  // arena is full, the oldest of them are evicted (and re-read if needed again).
  bool arena_full() {
    if (bump_mode()) return false;
    while (free_.empty() && done_raw_head_ < done_raw_.size()) {
      RawReq& rr = raw_[done_raw_[done_raw_head_++]];
      if (rr.slot < 0) continue;
      free_.push_back(rr.slot);
      used_--;
      rr.slot = -2;  // evicted: done, but its page is no longer in the arena
    }
    return free_.empty();
  }
  // A full arena defers new reads; they are submitted as slots return.
  void drain_deferred() {
    while (deferred_head_ < deferred_.size() && !arena_full()) {
      auto d = deferred_[deferred_head_++];
      if (d.first < 0) submit_raw(d.second);
      else submit_node(d.first, d.second);
    }
    if (deferred_head_ == deferred_.size()) deferred_.clear(), deferred_head_ = 0;
  }
  void push_read(int file, uint64_t page, int slot, int npages, uint64_t tag) {
    io_->read(file, page * kPage, arena_ + size_t(slot) * kPage, uint32_t(npages) * kPage, tag);
  }

  // ADC workers: compute page distances for a batch of completed list pages in parallel;
  // the query thread then merges candidates in completion order.
  void start_workers(int n);
  void stop_workers();
  void run_tasks(uint32_t gen);
  void worker_loop();

 public:
  const Index::Impl& ix_;
  int max_pages_, nl_;
  std::unique_ptr<void, decltype(&std::free)> arena_owner_{nullptr, std::free};
  std::unique_ptr<IoQueue> io_;
  bool spin_ = false;
  uint8_t* arena_ = nullptr;
  std::vector<int> free_;
  int used_ = 0, peak_ = 0, bump_ = 0;
  std::vector<float> lut_, qf_;
  std::vector<uint8_t> lut8_;  // uint8 version of lut_: d ~= sum / lut8_scale_ + lut8_bias_
  float lut8_scale_ = 1, lut8_bias_ = 0;
  const uint8_t* qraw_ = nullptr;
  double t0_ = 0;
  int merge_gap_ = -1, merge_max_ = 8, merge_gap_raw_ = 0;
  double slack_ = 0;
  const SearchParams* P_ = nullptr;

  // Per-query state (index = level; nl_-1 is the raw level), reused across queries.
  std::vector<Req> reqs_;
  std::vector<std::vector<Cand>> cands_;  // list levels: nodes to read at that level
  std::vector<StampMap> seen_;            // node page (list levels) or raw slot -> candidate
  std::vector<std::vector<float>> best_;  // sorted k_l smallest distances of known candidates
  std::vector<std::vector<HeapItem>> heap_;  // min-heaps of candidates not issued yet
  std::vector<int> inflight_, processed_, issued_, keep_, ssd_, ios_;
  std::vector<char> drained_;
  int codes_ = 0, raw_done_ = 0, raw_pinned_ = 0;
  StampMap raw_page_;  // raw page -> RawReq index
  std::vector<RawReq> raw_;
  std::deque<int> ready_;  // pinned requests waiting to be processed
  std::vector<std::pair<int, int>> deferred_;  // (level, cand) node pages; level == -1: raw_ index
  size_t deferred_head_ = 0;
  std::vector<int> done_raw_;
  size_t done_raw_head_ = 0;
  std::vector<Run> runs_;
  std::vector<int> pend_leaf_;      // candidate indices at the leaf level awaiting issue
  std::vector<uint32_t> pend_raw_;  // raw slots awaiting issue
  std::vector<HeapItem> batch_ = std::vector<HeapItem>(kPage / 4);
  std::vector<float> dist_ = std::vector<float>(kPage / 4);
  std::vector<std::pair<float, uint32_t>> exact_;  // (exact dist, original id)
  std::vector<IoDone> cqes_;
  std::vector<int> done_;  // requests whose pages arrived
  std::vector<uint32_t>* heat_leaf_ = nullptr;
  std::vector<uint32_t>* heat_raw_ = nullptr;

  // Worker pool.
  std::vector<std::thread> workers_;
  std::vector<float> preb_;    // per-arena-slot distance buffers
  std::vector<int> task_;      // request indices of the current batch
  std::vector<float> task_t_;  // threshold snapshot per task
  std::atomic<uint32_t> gen_{0};
  std::atomic<uint64_t> ctl_{0};  // (batch generation << 32) | next unclaimed task
  std::atomic<int> ntask_{0}, left_task_{0};
  std::atomic<bool> quit_{false};
};

// ---------------------------------------------------------------- construction
Searcher::Impl::Impl(const Index& index, const SearcherOptions& opt)
    : ix_(index.impl()), max_pages_(opt.arena_pages), raw_page_(14) {
  if (max_pages_ < 8) throw std::runtime_error("arena_pages must be at least 8");
  if (opt.io_mode < 0 || opt.io_mode > 2) throw std::runtime_error("io_mode must be 0, 1 or 2");
  void* arena = nullptr;
  if (posix_memalign(&arena, kPage, size_t(max_pages_) * kPage))
    throw std::runtime_error("cannot allocate the read arena");
  arena_owner_.reset(arena);
  arena_ = static_cast<uint8_t*>(arena);
  memset(arena_, 0, size_t(max_pages_) * kPage);  // fault pages in outside the timed path
  io_ = make_io_queue(ix_.fd, arena_, size_t(max_pages_) * kPage, opt);
  spin_ = opt.io_mode >= 1;
  lut_.resize(size_t(ix_.m) * 256);
  lut8_.resize(size_t(ix_.m) * 256);
  qf_.resize(ix_.d);
  nl_ = ix_.levels + 2;
  cands_.resize(nl_);
  seen_.resize(nl_);
  best_.resize(nl_);
  heap_.resize(nl_);
  inflight_.resize(nl_);
  processed_.resize(nl_);
  issued_.resize(nl_);
  drained_.resize(nl_);
  cqes_.resize(1024);
  if (opt.adc_workers > 0) start_workers(opt.adc_workers);
}

Searcher::Impl::~Impl() {
  stop_workers();
}

void Searcher::Impl::start_workers(int n) {
  preb_.assign(size_t(max_pages_) * (kPage / 4), 0.0f);
  task_.assign(max_pages_, 0);  // fixed storage: a late worker never sees a reallocation
  task_t_.assign(max_pages_, 0);
  try {
    for (int i = 0; i < n; i++) workers_.emplace_back([this] { worker_loop(); });
  } catch (...) {
    stop_workers();
    throw;
  }
}

void Searcher::Impl::stop_workers() {
  if (workers_.empty()) return;
  quit_ = true;
  for (auto& t : workers_) t.join();
  workers_.clear();
}

// Tasks are claimed with a compare-and-swap on (generation, index), so a worker that wakes
// late can never take a task of a newer batch with stale bounds.
void Searcher::Impl::run_tasks(uint32_t gen) {
  while (true) {
    uint64_t cur = ctl_.load(std::memory_order_acquire);
    if (uint32_t(cur >> 32) != gen || uint32_t(cur) >= uint32_t(ntask_.load(std::memory_order_acquire))) return;
    if (!ctl_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) continue;
    int i = int(uint32_t(cur));
    Req& r = reqs_[task_[i]];
    const uint8_t* page = arena_ + size_t(r.slot) * kPage;
    uint16_t cnt;
    memcpy(&cnt, page, 2);
    float* out = &preb_[size_t(r.slot) * (kPage / 4)];
    page_dist(page + kHeader, cnt, r.level < ix_.levels ? ix_.route_entry : ix_.leaf_entry, task_t_[i], out);
    r.pre = out;
    left_task_.fetch_sub(1, std::memory_order_release);
  }
}

void Searcher::Impl::worker_loop() {
  uint32_t seen = gen_.load();
  while (true) {
    int spins = 0;
    while (gen_.load(std::memory_order_acquire) == seen) {
      if (quit_.load(std::memory_order_acquire)) return;
      if (++spins > 20000) std::this_thread::sleep_for(std::chrono::microseconds(50));  // idle between queries
      else if (spins % 256 == 0) std::this_thread::yield();
    }
    seen = gen_.load(std::memory_order_acquire);
    run_tasks(seen);
  }
}

// ---------------------------------------------------------------- distances
// ADC distances of the cnt entries (id u32 + code) starting at e.
// With a finite threshold t, the first half of the sub-quantizers gives a lower bound
// (remaining table entries are >= 0 once each sub-quantizer's minimum is folded into the
// bias); codes whose bound already reaches t skip the second half and get +inf.
float* Searcher::Impl::page_dist(const uint8_t* e, int cnt, int stride, float t, float* outbuf) {
  float* dist = outbuf ? outbuf : dist_.data();
  if (ix_.m == 32 && t < INFINITY) {
    float inv = 1.0f / lut8_scale_;
    uint32_t lim = t <= lut8_bias_ ? 0 : uint32_t(std::ceil(std::min(4.0e9f, (t - lut8_bias_) * lut8_scale_)));
    const uint8_t* L = lut8_.data();
    for (int i = 0; i < cnt; i++) {
      const uint8_t* c = e + 4 + size_t(i) * stride;
      uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (int j = 0; j < 16; j += 4) {
        s0 += L[(j + 0) * 256 + c[j + 0]];
        s1 += L[(j + 1) * 256 + c[j + 1]];
        s2 += L[(j + 2) * 256 + c[j + 2]];
        s3 += L[(j + 3) * 256 + c[j + 3]];
      }
      uint32_t s = (s0 + s1) + (s2 + s3);
      if (s >= lim) {
        dist[i] = INFINITY;
        continue;
      }
      for (int j = 16; j < 32; j += 4) {
        s0 = L[(j + 0) * 256 + c[j + 0]] + L[(j + 1) * 256 + c[j + 1]];
        s1 = L[(j + 2) * 256 + c[j + 2]] + L[(j + 3) * 256 + c[j + 3]];
        s += s0 + s1;
      }
      dist[i] = s * inv + lut8_bias_;
    }
    return dist;
  }
  adc8_page(lut8_.data(), e + 4, stride, cnt, ix_.m, dist);
  float inv = 1.0f / lut8_scale_;
  for (int j = 0; j < cnt; j++) dist[j] = dist[j] * inv + lut8_bias_;
  return dist;
}

void Searcher::Impl::build_lut() {
  const Index::Impl& ix = ix_;
  if (ix.sub == 4) {  // fixed-size inner loop (d/m = 4, e.g. 128-d with m = 32): unrolled, vectorizable
    for (int j = 0; j < ix.m; j++) {
      const float q0 = qf_[j * 4], q1 = qf_[j * 4 + 1], q2 = qf_[j * 4 + 2], q3 = qf_[j * 4 + 3];
      const float* bk = &ix.book[size_t(j) * 1024];
      float* out = &lut_[j * 256];
      for (int c = 0; c < 256; c++) {
        float d0 = q0 - bk[4 * c], d1 = q1 - bk[4 * c + 1], d2 = q2 - bk[4 * c + 2], d3 = q3 - bk[4 * c + 3];
        out[c] = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
      }
    }
  } else {
    for (int j = 0; j < ix.m; j++) {
      const float* qs = &qf_[j * ix.sub];
      const float* bk = &ix.book[size_t(j) * 256 * ix.sub];
      for (int c = 0; c < 256; c++) {
        float s = 0;
        for (int t = 0; t < ix.sub; t++) {
          float df = qs[t] - bk[c * ix.sub + t];
          s += df * df;
        }
        lut_[j * 256 + c] = s;
      }
    }
  }
  // Shared-scale uint8 table: subtract each sub-quantizer's minimum, scale the largest
  // remaining range to 255.
  float bias = 0, range = 0;
  std::vector<float> lo(ix.m);
  for (int j = 0; j < ix.m; j++) {
    float a = INFINITY, b = -INFINITY;
    for (int c = 0; c < 256; c++) a = std::min(a, lut_[j * 256 + c]), b = std::max(b, lut_[j * 256 + c]);
    lo[j] = a;
    bias += a;
    range = std::max(range, b - a);
  }
  lut8_scale_ = range > 0 ? 255.0f / range : 1.0f;
  lut8_bias_ = bias;
  for (int j = 0; j < ix.m; j++)
    for (int c = 0; c < 256; c++)
      lut8_[j * 256 + c] = uint8_t(std::min(255.0f, (lut_[j * 256 + c] - lo[j]) * lut8_scale_ + 0.5f));  // round half up; values are >= 0
}

int Searcher::Impl::keep_of(int level) const {
  int L = ix_.levels;
  const SearchParams& P = *P_;
  if (level + 1 < L) return P.probe[std::min<size_t>(level + 1, P.probe.size() - 1)];
  if (level + 1 == L) return P.leaf_probe;
  return P.rerank;  // level == L: leaf -> raw
}

// ---------------------------------------------------------------- reads
void Searcher::Impl::issue(int level, int ci) {
  Cand& c = cands_[level][ci];
  c.state = 1;
  issued_[level]++;
  inflight_[level]++;
  if (heat_leaf_ && level == ix_.levels) (*heat_leaf_)[c.page / ix_.leaf_node_pages]++;
  if (const uint8_t* mem = ix_.pinned(level, c.page)) {
    reqs_.push_back({level, ci, -1, mem});
    ready_.push_back(reqs_.size() - 1);
    return;
  }
  int k = level == ix_.levels ? ix_.leaf_node_pages : 1;
  if (k > 1) {  // multi-page leaf node: one request; only the last page counts as the node
    int slot = take_run(k), first = reqs_.size();
    inflight_[level] += k - 1;
    for (int q = 0; q < k; q++) reqs_.push_back({level, q == k - 1 ? ci : -2, slot + q});
    runs_.push_back({first, k});
    ssd_[level] += k;
    ios_[level]++;
    push_read(1, c.page, slot, k, kRunTag | (runs_.size() - 1));
    return;
  }
  if (arena_full()) {
    deferred_.push_back({level, ci});
    return;
  }
  submit_node(level, ci);
}

void Searcher::Impl::submit_node(int level, int ci) {
  int slot = take_slot();
  ssd_[level]++;
  ios_[level]++;
  reqs_.push_back({level, ci, slot});
  push_read(level < ix_.levels ? 0 : 1, cands_[level][ci].page, slot, 1, reqs_.size() - 1);
}

void Searcher::Impl::submit_raw(int ri) {
  int lvl = nl_ - 1;
  raw_[ri].slot = take_slot();
  reqs_.push_back({lvl, ri, raw_[ri].slot});
  push_read(2, raw_[ri].page, raw_[ri].slot, 1, reqs_.size() - 1);
}

void Searcher::Impl::exact_from(const RawReq& rr, uint32_t slot) {
  const uint8_t* r = (rr.mem ? rr.mem : arena_ + size_t(rr.slot) * kPage) + size_t(slot % ix_.raw_per_page) * ix_.raw_record;
  float dist = ix_.u8 ? l2_u8(qraw_, r, ix_.d) : l2_f32(qf_.data(), (const float*)r, ix_.d);
  uint32_t id;
  memcpy(&id, r + size_t(ix_.d) * ix_.elem, 4);
  if ((id & kDeletedFlag) || ix_.deleted(slot)) return;
  exact_.push_back({dist, id});
}

void Searcher::Impl::issue_raw(uint32_t slot) {
  bool ins;
  int lvl = nl_ - 1;
  issued_[lvl]++;
  uint32_t page = slot / ix_.raw_per_page;
  int* ri = raw_page_.find_or_insert(page, ins);
  if (ins) {
    *ri = raw_.size();
    if (raw_.size() == raw_.capacity()) raw_.reserve(raw_.size() * 2 + 16);
    if (heat_raw_) (*heat_raw_)[page]++;
    int pr = ix_.raw_pin_set.empty() ? -1 : ix_.raw_pin_set.find(page);
    if (pr >= 0) {  // pinned: no I/O, no arena slot
      raw_.push_back({page, -1, true, {}, &ix_.pin_raw[size_t(pr) * kPage]});
      raw_done_++;
      raw_pinned_++;
      exact_from(raw_.back(), slot);
      return;
    }
    raw_.push_back({page, -1, false, {}});
    raw_.back().want.push_back(slot);
    inflight_[lvl]++;
    ios_[lvl]++;
    if (arena_full()) deferred_.push_back({-1, *ri});
    else submit_raw(*ri);
  } else if (raw_[*ri].done && raw_[*ri].slot == -2) {  // evicted earlier: read the page again
    RawReq& rr = raw_[*ri];
    rr.done = false;
    raw_done_--;
    rr.slot = -1;
    rr.want.assign(1, slot);
    inflight_[lvl]++;
    ios_[lvl]++;
    if (arena_full()) deferred_.push_back({-1, *ri});
    else submit_raw(*ri);
  } else if (raw_[*ri].done) {
    exact_from(raw_[*ri], slot);
  } else {
    raw_[*ri].want.push_back(slot);
  }
}

// Offer a page worth of candidates at once: sort them, then merge into the level's top-k.
// Replicated routing entries and leaf codes of the same vector are seen once.
void Searcher::Impl::offer_batch(int level, HeapItem* items, int n) {
  if (n == 0) return;
  std::sort(items, items + n);
  auto& b = best_[level];
  int k = keep_[level];
  for (int i = 0; i < n; i++) {
    float dist = items[i].first;
    if ((int)b.size() >= k && dist >= b.back()) break;  // sorted: the rest cannot enter
    bool ins;
    int* ci = seen_[level].find_or_insert(items[i].second, ins);
    if (!ins) continue;
    uint32_t item = items[i].second;
    if (level < nl_ - 1) {
      *ci = cands_[level].size();
      cands_[level].push_back({dist, item, 0});
      item = *ci;
    } else {
      *ci = 0;
    }
    if ((int)b.size() >= k) b.pop_back();
    b.insert(std::upper_bound(b.begin(), b.end(), dist), dist);
    heap_[level].push_back({dist, item});
    std::push_heap(heap_[level].begin(), heap_[level].end(), std::greater<HeapItem>());
  }
}

// Issue the unread candidates of `level` that rank inside the admission window.
void Searcher::Impl::admit(int level) {
  auto& b = best_[level];
  if (b.empty()) return;
  int k = keep_[level];
  int window;
  if (drained_[level - 1]) {
    window = k;
  } else {
    if (slack_ <= 0) return;
    double f = std::min(1.0, double(processed_[level - 1]) / std::max(1, keep_[level - 1]));
    window = std::min(k, int(std::ceil(slack_ * f * k)));
    if (window <= 0) return;
  }
  float t = b[std::min<int>(window, b.size()) - 1];
  auto& h = heap_[level];
  bool merge = merge_gap_ >= 0 && level >= ix_.levels && !(level == ix_.levels && ix_.leaf_node_pages > 1);
  while (!h.empty() && h.front().first <= t) {
    uint32_t item = h.front().second;
    std::pop_heap(h.begin(), h.end(), std::greater<HeapItem>());
    h.pop_back();
    if (level < nl_ - 1) {
      if (cands_[level][item].state != 0) continue;  // already read as part of a merged run
      if (merge) pend_leaf_.push_back(item);
      else issue(level, item);
    } else {
      if (merge) pend_raw_.push_back(item);
      else issue_raw(item);
    }
  }
  if (!pend_leaf_.empty()) flush_leaf();
  if (!pend_raw_.empty()) flush_raw();
}

// Issue pending leaf candidates as merged runs. Pages inside a run that are not selected
// ("bonus" pages) are read and scanned too; they never count towards admission progress.
void Searcher::Impl::flush_leaf() {
  int lvl = ix_.levels;
  auto& cs = cands_[lvl];
  std::sort(pend_leaf_.begin(), pend_leaf_.end(), [&](int a, int b) { return cs[a].page < cs[b].page; });
  size_t i = 0;
  while (i < pend_leaf_.size()) {
    uint32_t p0 = cs[pend_leaf_[i]].page, pe = p0;
    size_t j = i + 1;
    while (j < pend_leaf_.size()) {
      uint32_t p = cs[pend_leaf_[j]].page;
      if (p - pe > uint32_t(merge_gap_) + 1 || p - p0 + 1 > uint32_t(merge_max_)) break;
      pe = p;
      j++;
    }
    int len = pe - p0 + 1;
    int slot = take_run(len);
    int first = reqs_.size();
    size_t k = i;
    for (uint32_t p = p0; p <= pe; p++) {
      int ci = -2;
      if (k < j && cs[pend_leaf_[k]].page == p) {
        ci = pend_leaf_[k++];
      } else {
        bool ins;
        int* v = seen_[lvl].find_or_insert(p, ins);
        if (ins) {  // unknown page: remember it so a later offer does not read it again
          *v = cs.size();
          cs.push_back({INFINITY, p, 1});
        } else if (cs[*v].state == 0) {
          ci = *v;  // known but not yet admitted: it becomes a regular read
        }
      }
      if (ci >= 0) {
        cs[ci].state = 1;
        issued_[lvl]++;
      }
      if (heat_leaf_ && ci >= 0) (*heat_leaf_)[p]++;
      inflight_[lvl]++;
      ssd_[lvl]++;
      reqs_.push_back({lvl, ci, slot + int(p - p0)});
    }
    runs_.push_back({first, len});
    push_read(1, p0, slot, len, kRunTag | (runs_.size() - 1));
    ios_[lvl]++;
    i = j;
  }
  pend_leaf_.clear();
}

void Searcher::Impl::flush_raw() {
  int lvl = nl_ - 1;
  std::vector<uint32_t> pages;
  for (uint32_t s : pend_raw_) {
    issued_[lvl]++;
    uint32_t page = s / ix_.raw_per_page;
    bool ins;
    int* ri = raw_page_.find_or_insert(page, ins);
    if (ins) {
      *ri = raw_.size();
      raw_.push_back({page, -1, false, {}});
      pages.push_back(page);
    }
    if (raw_[*ri].done) exact_from(raw_[*ri], s);
    else raw_[*ri].want.push_back(s);
  }
  pend_raw_.clear();
  std::sort(pages.begin(), pages.end());
  size_t i = 0;
  while (i < pages.size()) {
    uint32_t p0 = pages[i], pe = p0;
    size_t j = i + 1;
    while (j < pages.size() && pages[j] - pe <= uint32_t(merge_gap_raw_) + 1 && pages[j] - p0 + 1 <= uint32_t(merge_max_)) pe = pages[j++];
    int len = pe - p0 + 1, slot = take_run(len), first = reqs_.size();
    for (uint32_t p = p0; p <= pe; p++) {
      bool ins;
      int* ri = raw_page_.find_or_insert(p, ins);
      if (ins) {  // gap page: nothing wanted in it
        *ri = raw_.size();
        raw_.push_back({p, -1, false, {}});
      }
      raw_[*ri].slot = slot + int(p - p0);
      inflight_[lvl]++;
      reqs_.push_back({lvl, *ri, raw_[*ri].slot});
    }
    runs_.push_back({first, len});
    push_read(2, p0, slot, len, kRunTag | (runs_.size() - 1));
    ios_[lvl]++;
    i = j;
  }
}

// ---------------------------------------------------------------- page processing
void Searcher::Impl::process(const Req& r) {
  const uint8_t* page = r.mem ? r.mem : arena_ + size_t(r.slot) * kPage;
  int L = ix_.levels;
  if (r.level == nl_ - 1) {  // raw page
    RawReq& rr = raw_[r.cand];
    rr.done = true;
    raw_done_++;
    for (uint32_t s : rr.want) exact_from(rr, s);
    rr.want.clear();
    if (!bump_mode()) done_raw_.push_back(r.cand);
    drain_deferred();
    return;  // raw pages stay resident until the query ends or the arena runs full
  }
  uint16_t cnt;
  memcpy(&cnt, page, 2);
  const uint8_t* e = page + kHeader;
  int nb = 0;
  if (r.level < L) {
    float t = threshold(r.level + 1);
    float* dist = r.pre ? r.pre : page_dist(e, cnt, ix_.route_entry);
    for (int j = 0; j < cnt; j++) {
      if (dist[j] >= t) continue;
      uint32_t p;
      memcpy(&p, e + size_t(j) * ix_.route_entry, 4);
      batch_[nb++] = {dist[j], p};
    }
    offer_batch(r.level + 1, batch_.data(), nb);
  } else {
    codes_ += cnt;
    float t = threshold(nl_ - 1);
    float* dist = r.pre ? r.pre : page_dist(e, cnt, ix_.leaf_entry, t);
    for (int j = 0; j < cnt; j++) {
      if (dist[j] >= t) continue;
      uint32_t s;
      memcpy(&s, e + size_t(j) * ix_.leaf_entry, 4);
      batch_[nb++] = {dist[j], s & ~kCopyFlag};
    }
    offer_batch(nl_ - 1, batch_.data(), nb);
  }
  if (!r.mem) give_slot(r.slot);
  if (r.cand != -2) processed_[r.level]++;
  admit(r.level + 1);
}

// ---------------------------------------------------------------- query
std::vector<uint32_t> Searcher::Impl::search(const void* q, const SearchParams& P, QueryStats* stp) {
  const Index::Impl& ix = ix_;
  QueryStats local;
  QueryStats& st = stp ? *stp : local;
  if (ix.levels > 0 && P.probe.empty()) throw std::runtime_error("SearchParams.probe needs one entry per routing level");
  if (P.merge_gap >= 0 && ix.has_leaf_or_raw_pins()) throw std::runtime_error("merged reads cannot be combined with pinned leaf or raw pages");
  P_ = &P;
  merge_gap_ = P.merge_gap;
  merge_max_ = P.merge_max;
  merge_gap_raw_ = P.merge_gap_raw;
  slack_ = P.slack;
  t0_ = now_us();
  qraw_ = (const uint8_t*)q;
  for (int i = 0; i < ix.d; i++) qf_[i] = ix.u8 ? float(((const uint8_t*)q)[i]) : ((const float*)q)[i];
  build_lut();
  st = QueryStats();
  st.lut_us = now_us() - t0_;
  free_.clear();
  for (int i = max_pages_ - 1; i >= 0; i--) free_.push_back(i);
  deferred_.clear();
  deferred_head_ = 0;
  done_raw_.clear();
  done_raw_head_ = 0;
  used_ = peak_ = bump_ = 0;
  runs_.clear();
  ios_.assign(nl_, 0);
  ssd_.assign(nl_, 0);
  reqs_.clear();
  ready_.clear();
  raw_done_ = raw_pinned_ = codes_ = 0;
  exact_.clear();
  raw_.clear();
  raw_page_.reset();
  keep_.assign(nl_, 0);
  for (int l = 0; l < nl_; l++) {
    cands_[l].clear();
    seen_[l].reset();
    best_[l].clear();
    heap_[l].clear();
    keep_[l] = keep_of(l - 1);
    inflight_[l] = processed_[l] = issued_[l] = 0;
    drained_[l] = 0;
  }
  st.levels.assign(nl_, LevelStats());

  // Root: ADC distances to the PQ codes of the top-level centroids, then the best k_0.
  int g = ix.root_page.size();
  std::vector<std::pair<float, uint32_t>> rc;
  {
    std::vector<float> rd(g);
    adc8_page(lut8_.data(), ix.root_codes.data(), ix.m, g, ix.m, rd.data());
    float inv = 1.0f / lut8_scale_;
    for (int i = 0; i < g; i++) rd[i] = rd[i] * inv + lut8_bias_;
    // Select the keep-th distance on the float array, then gather only the winners.
    int kk = std::min(keep_of(-1), g);
    std::vector<float> tmp(rd);
    std::nth_element(tmp.begin(), tmp.begin() + (kk - 1), tmp.end());
    float t = tmp[kk - 1];
    for (int i = 0; i < g; i++)
      if (rd[i] <= t) rc.push_back({rd[i], ix.root_page[i]});
  }
  int keep = std::min<int>(keep_of(-1), rc.size());
  std::partial_sort(rc.begin(), rc.begin() + keep, rc.end());
  for (int i = 0; i < keep; i++) {
    cands_[0].push_back({rc[i].first, rc[i].second, 0});
    issue(0, i);
  }
  st.root_us = now_us() - t0_;

  // Event loop.
  int next_drain = 0;  // lowest level not yet drained; levels drain in order
  while (next_drain < nl_) {
    // A level drains when its parent level drained and none of its reads is in flight;
    // its children then get the final admission window.
    while (next_drain < nl_ && inflight_[next_drain] == 0) {
      double tf = now_us();
      drained_[next_drain] = 1;
      st.levels[next_drain].drained_us = now_us() - t0_;
      if (next_drain + 1 < nl_) admit(next_drain + 1);
      st.final_us += now_us() - tf;
      next_drain++;
    }
    if (next_drain >= nl_) break;
    if (!ready_.empty()) {  // pinned pages: no I/O
      int ri = ready_.front();
      ready_.pop_front();
      Req r = reqs_[ri];
      inflight_[r.level]--;
      double tp = now_us();
      process(r);
      double dt = now_us() - tp;
      st.proc_us += dt;
      st.levels[r.level].proc_us += dt;
      continue;
    }
    double tw = now_us();
    st.loops++;
    int got = io_->reap(cqes_.data(), (int)cqes_.size(), spin_);
    st.wait_us += now_us() - tw;
    done_.clear();
    for (int i = 0; i < got; i++) {
      uint64_t tag = cqes_[i].tag;
      if (tag & kRunTag) {
        const Run& rn = runs_[tag & ~kRunTag];
        if (cqes_[i].res != int(kPage) * rn.npages) throw std::runtime_error("short or failed merged read");
        for (int k = 0; k < rn.npages; k++) done_.push_back(rn.first_req + k);
      } else {
        if (cqes_[i].res != (int)kPage) throw std::runtime_error("short or failed read");
        done_.push_back(int(tag));
      }
    }
    if (!workers_.empty()) {
      int nt = 0;
      for (int ri : done_) {
        const Req& r = reqs_[ri];
        if (r.level < nl_ - 1 && !r.mem && nt < max_pages_) {
          task_[nt] = ri;
          task_t_[nt++] = r.level == nl_ - 2 ? threshold(nl_ - 1) : INFINITY;
        }
      }
      if (nt >= 2) {
        double tp = now_us();
        uint32_t gen = gen_.load(std::memory_order_relaxed) + 1;
        ctl_.store(uint64_t(gen) << 32 | 0xFFFFFFFFu, std::memory_order_release);  // close: no claims while the batch changes
        left_task_.store(nt, std::memory_order_relaxed);
        ntask_.store(nt, std::memory_order_relaxed);
        ctl_.store(uint64_t(gen) << 32, std::memory_order_release);  // open
        gen_.store(gen, std::memory_order_release);
        run_tasks(gen);
        while (left_task_.load(std::memory_order_acquire) > 0) {
        }
        st.proc_us += now_us() - tp;
      }
    }
    for (int ri : done_) {
      Req r = reqs_[ri];
      inflight_[r.level]--;
      double tp = now_us();
      process(r);
      double dt = now_us() - tp;
      st.proc_us += dt;
      st.levels[r.level].proc_us += dt;
    }
  }

  // Statistics. wasted: issued candidates outside the level's final top-k (speculation that missed).
  for (int l = 0; l < nl_; l++) {
    auto& ls = st.levels[l];
    ls.reads = l < nl_ - 1 ? issued_[l] : raw_.size();
    ls.ssd_reads = l < nl_ - 1 ? ssd_[l] : raw_.size() - raw_pinned_;
    ls.ios = ios_[l];
    ls.wasted = l == 0 ? 0 : std::max(0, issued_[l] - std::min<int>(keep_[l], best_[l].size()));
  }
  st.codes = codes_;
  st.peak_pages = peak_;
  int kk = std::min<int>(P.k, exact_.size());
  std::partial_sort(exact_.begin(), exact_.begin() + kk, exact_.end());
  std::vector<uint32_t> out;
  for (int i = 0; i < kk; i++)
    if (std::find(out.begin(), out.end(), exact_[i].second) == out.end()) out.push_back(exact_[i].second);
  st.total_us = now_us() - t0_;
  return out;  // every issued read has been processed, so the queue is empty
}

// ---------------------------------------------------------------- public wrappers
Searcher::Searcher(const Index& index, const SearcherOptions& opt) : impl_(new Impl(index, opt)) {}
Searcher::~Searcher() = default;

std::vector<uint32_t> Searcher::search(const void* query, const SearchParams& p, QueryStats* stats) {
  return impl_->search(query, p, stats);
}

void Searcher::trace_heat(std::vector<uint32_t>* leaf_counts, std::vector<uint32_t>* raw_counts) {
  impl_->heat_leaf_ = leaf_counts;
  impl_->heat_raw_ = raw_counts;
}

size_t Searcher::working_bytes() const {
  return size_t(impl_->max_pages_) * kPage * (impl_->workers_.empty() ? 1 : 2);
}

}  // namespace annlite
