#include "io.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef ANNLITE_HAVE_URING
#include <liburing.h>
#endif

namespace annlite {

namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

// ---------------------------------------------------------------- pread thread pool
// Portable backend: I/O threads issue blocking pread calls and post completions.
class PreadQueue : public IoQueue {
 public:
  PreadQueue(const int fds[3], int threads) {
    for (int i = 0; i < 3; i++) fds_[i] = fds[i];
    for (int i = 0; i < std::max(1, threads); i++) pool_.emplace_back([this] { loop(); });
  }
  ~PreadQueue() override {
    {
      std::lock_guard<std::mutex> g(mu_);
      quit_ = true;
    }
    cv_req_.notify_all();
    for (auto& t : pool_) t.join();
  }
  const char* name() const override { return "pread"; }

  void read(int file, uint64_t off, void* buf, uint32_t len, uint64_t tag) override {
    staged_.push_back({file, off, buf, len, tag});
  }

  int reap(IoDone* out, int max, bool spin) override {
    if (!staged_.empty()) {
      {
        std::lock_guard<std::mutex> g(mu_);
        for (auto& r : staged_) reqs_.push_back(r);
      }
      if (staged_.size() == 1) cv_req_.notify_one();
      else cv_req_.notify_all();
      staged_.clear();
    }
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (spin) {
      while (ndone_.load(std::memory_order_acquire) == 0) cpu_relax();
      lk.lock();
    } else {
      lk.lock();
      cv_done_.wait(lk, [&] { return !done_.empty(); });
    }
    int n = std::min<int>(max, done_.size());
    for (int i = 0; i < n; i++) out[i] = done_[i];
    done_.erase(done_.begin(), done_.begin() + n);
    ndone_.store(int(done_.size()), std::memory_order_release);
    return n;
  }

 private:
  struct Req {
    int file;
    uint64_t off;
    void* buf;
    uint32_t len;
    uint64_t tag;
  };

  void loop() {
    while (true) {
      Req r;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_req_.wait(lk, [&] { return quit_ || !reqs_.empty(); });
        if (reqs_.empty()) return;
        r = reqs_.front();
        reqs_.pop_front();
      }
      ssize_t got;
      do {
        got = ::pread(fds_[r.file], r.buf, r.len, off_t(r.off));
      } while (got < 0 && errno == EINTR);
      {
        std::lock_guard<std::mutex> g(mu_);
        done_.push_back({r.tag, got < 0 ? -errno : int(got)});
        ndone_.store(int(done_.size()), std::memory_order_release);
      }
      cv_done_.notify_one();
    }
  }

  int fds_[3];
  std::vector<std::thread> pool_;
  std::mutex mu_;
  std::condition_variable cv_req_, cv_done_;
  std::deque<Req> reqs_;
  std::vector<IoDone> done_;
  std::vector<Req> staged_;  // owned by the querying thread until the next reap()
  std::atomic<int> ndone_{0};
  bool quit_ = false;
};

#ifdef ANNLITE_HAVE_URING
// ---------------------------------------------------------------- io_uring
class UringQueue : public IoQueue {
 public:
  UringQueue(const int fds[3], void* arena, size_t arena_bytes, int mode) {
    for (int i = 0; i < 3; i++) fds_[i] = fds[i];
    io_uring_params up;
    memset(&up, 0, sizeof(up));
    if (mode == 2) {
      up.flags = IORING_SETUP_SQPOLL;
      up.sq_thread_idle = 2000;
      if (io_uring_queue_init_params(1024, &ring_, &up) < 0) throw std::runtime_error("io_uring: SQPOLL is not available");
    } else {
      // Single-issuer deferred completion needs Linux 6.1; older kernels get the plain ring.
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
      up.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
      if (io_uring_queue_init_params(1024, &ring_, &up) == 0) {
        defer_ = true;
      } else
#endif
      {
        memset(&up, 0, sizeof(up));
        if (io_uring_queue_init_params(1024, &ring_, &up) < 0) throw std::runtime_error("io_uring: queue init failed");
      }
    }
    // A submitted read occupies at least one arena page until its CQE has been
    // consumed. Older kernels can lose CQEs, so size their CQ for the entire arena.
    may_drop_ = (ring_.features & IORING_FEAT_NODROP) == 0;
    const size_t arena_pages = arena_bytes / kPage;
    if (may_drop_ && arena_pages > up.cq_entries) {
      io_uring_queue_exit(&ring_);
      const size_t sq_entries = (arena_pages + 1) / 2;
      if (sq_entries > std::numeric_limits<unsigned>::max())
        throw std::runtime_error("io_uring: arena exceeds legacy CQ capacity");
      const unsigned flags = up.flags;
      const unsigned idle = up.sq_thread_idle;
      up = {};
      // The legacy kernel sizes the CQ at twice the SQ and may reject CQSIZE.
      up.flags = flags;
      up.sq_thread_idle = idle;
      const int ret = io_uring_queue_init_params(static_cast<unsigned>(sq_entries), &ring_, &up);
      if (ret < 0)
        throw std::runtime_error(std::string("io_uring: cannot size legacy CQ for the arena: ") + strerror(-ret));
      if (up.cq_entries < arena_pages) {
        io_uring_queue_exit(&ring_);
        throw std::runtime_error("io_uring: legacy CQ is smaller than the arena");
      }
    }
    fixed_file_ = io_uring_register_files(&ring_, fds_, 3) == 0;
    iovec iov{arena, arena_bytes};
    // Registration pins the arena and counts against RLIMIT_MEMLOCK; plain reads still work.
    fixed_buf_ = io_uring_register_buffers(&ring_, &iov, 1) == 0;
  }
  ~UringQueue() override { io_uring_queue_exit(&ring_); }
  const char* name() const override { return "io_uring"; }

  void read(int file, uint64_t off, void* buf, uint32_t len, uint64_t tag) override {
    io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
    while (!sqe) {
      const int submitted = retry_interrupted([&] { return io_uring_submit(&ring_); });
      check_result(submitted, "submit");
      const bool sqpoll = (ring_.flags & IORING_SETUP_SQPOLL) != 0;
      if (sqpoll) {
        // Publishing work does not make the asynchronous kernel thread advance SQ head immediately.
        check_result(retry_interrupted([&] { return io_uring_sqring_wait(&ring_); }), "wait for SQ space");
      }
      sqe = io_uring_get_sqe(&ring_);
      if (!sqe && !sqpoll && submitted == 0)
        throw std::runtime_error("io_uring: submission made no progress while the SQ is full");
    }
    int fd = fixed_file_ ? file : fds_[file];
    if (fixed_buf_) io_uring_prep_read_fixed(sqe, fd, buf, len, off, 0);
    else io_uring_prep_read(sqe, fd, buf, len, off);
    if (fixed_file_) sqe->flags |= IOSQE_FIXED_FILE;
    io_uring_sqe_set_data64(sqe, tag);
  }

  int reap(IoDone* out, int max, bool spin) override {
    verify_no_lost_completions();
    io_uring_cqe* cqe;
    if (spin) {  // busy-poll the completion queue: no sleep, no C-state exit on wake-up
      check_result(retry_interrupted([&] { return io_uring_submit(&ring_); }), "submit");
      while (io_uring_peek_cqe(&ring_, &cqe) != 0) {
        verify_no_lost_completions();
        if (defer_) check_result(retry_interrupted([&] { return io_uring_get_events(&ring_); }), "get_events");
      }
    } else if (io_uring_peek_cqe(&ring_, &cqe) != 0 || io_uring_sq_ready(&ring_)) {
      // One system call submits the new reads and waits for at least one completion.
      check_result(retry_interrupted([&] { return io_uring_submit_and_wait(&ring_, 1); }), "submit_and_wait");
      if (io_uring_peek_cqe(&ring_, &cqe) != 0)
        check_result(retry_interrupted([&] { return io_uring_wait_cqe(&ring_, &cqe); }), "wait_cqe");
    }
    unsigned head;
    int n = 0;
    io_uring_for_each_cqe(&ring_, head, cqe) {
      if (n == max) break;
      out[n++] = {io_uring_cqe_get_data64(cqe), cqe->res};
    }
    io_uring_cq_advance(&ring_, n);
    return n;
  }

 private:
  template <typename Call>
  static int retry_interrupted(Call call) {
    int result;
    do { result = call(); } while (result == -EINTR);
    return result;
  }

  void check_result(int result, const char* operation) {
    if (result >= 0) return;
    throw std::runtime_error(std::string("io_uring: ") + operation + " failed (" +
        std::to_string(-result) + ": " + strerror(-result) + "), SQ_pending=" +
        std::to_string(io_uring_sq_ready(&ring_)) + ", CQ_ready=" + std::to_string(io_uring_cq_ready(&ring_)));
  }

  void verify_no_lost_completions() const {
    if (may_drop_ && __atomic_load_n(ring_.cq.koverflow, __ATOMIC_RELAXED) != 0)
      throw std::runtime_error("io_uring: kernel dropped a completion from the CQ");
  }

  io_uring ring_;
  int fds_[3];
  bool defer_ = false, fixed_file_ = false, fixed_buf_ = false, may_drop_ = false;
};
#endif

}  // namespace

bool io_uring_available() {
#ifdef ANNLITE_HAVE_URING
  io_uring ring;
  if (io_uring_queue_init(8, &ring, 0) < 0) return false;
  io_uring_queue_exit(&ring);
  return true;
#else
  return false;
#endif
}

std::unique_ptr<IoQueue> make_io_queue(const int fds[3], void* arena, size_t arena_bytes, const SearcherOptions& opt) {
#ifdef ANNLITE_HAVE_URING
  if (opt.backend == IoBackend::IoUring || (opt.backend == IoBackend::Auto && io_uring_available()))
    return std::make_unique<UringQueue>(fds, arena, arena_bytes, opt.io_mode);
#else
  (void)arena;
  (void)arena_bytes;
  if (opt.backend == IoBackend::IoUring) throw std::runtime_error("built without io_uring support");
#endif
  if (opt.io_mode == 2) throw std::runtime_error("io_mode 2 (SQPOLL) needs the io_uring backend");
  return std::make_unique<PreadQueue>(fds, opt.pread_threads);
}

}  // namespace annlite
