// Asynchronous page reads. A queue accepts reads into a pre-allocated arena and returns
// completions in the order the device finishes them.
#pragma once
#include <cstdint>
#include <memory>

#include "annlite/annlite.h"

namespace annlite {

struct IoDone {
  uint64_t tag;
  int res;  // bytes read, or a negative errno
};

class IoQueue {
 public:
  virtual ~IoQueue() = default;
  // Queue a read of `len` bytes at `off` of file `file` (0 route, 1 leaf, 2 raw). `buf` lies
  // inside the arena the queue was created with. Reads start at the next reap().
  virtual void read(int file, uint64_t off, void* buf, uint32_t len, uint64_t tag) = 0;
  // Start queued reads and return 1..max completions, waiting for at least one. With
  // `spin` the wait is a busy loop on the calling core, otherwise the thread sleeps.
  virtual int reap(IoDone* out, int max, bool spin) = 0;
  virtual const char* name() const = 0;
};

// fds: route, leaf and raw file descriptors. Throws if the requested backend is unavailable.
std::unique_ptr<IoQueue> make_io_queue(const int fds[3], void* arena, size_t arena_bytes,
                                       const SearcherOptions& opt);

bool io_uring_available();  // compiled in and usable on this kernel

}  // namespace annlite
