// C interface for language bindings (the Python package loads it with ctypes).
#include <cstring>
#include <exception>

#include "annlite/annlite.h"
#include "annlite/annlite_c.h"

using namespace annlite;

namespace {
void set_err(char* err, size_t n, const char* msg) {
  if (err && n) {
    strncpy(err, msg, n - 1);
    err[n - 1] = 0;
  }
}
}  // namespace

struct annlite_index {
  std::unique_ptr<Index> ix;
};
struct annlite_searcher {
  Searcher s;
  annlite_searcher(const Index& ix, const SearcherOptions& o) : s(ix, o) {}
};

extern "C" {

annlite_index* annlite_open(const char* dir, size_t cache_bytes, int direct_io, char* err, size_t errlen) {
  try {
    OpenOptions o;
    o.cache_bytes = cache_bytes;
    o.direct_io = direct_io != 0;
    return new annlite_index{Index::open(dir, o)};
  } catch (const std::exception& e) {
    set_err(err, errlen, e.what());
    return nullptr;
  }
}

void annlite_close(annlite_index* ix) { delete ix; }
int annlite_dim(const annlite_index* ix) { return ix->ix->dim(); }
uint64_t annlite_size(const annlite_index* ix) { return ix->ix->size(); }
int annlite_is_uint8(const annlite_index* ix) { return ix->ix->is_uint8(); }
int annlite_route_levels(const annlite_index* ix) { return ix->ix->route_levels(); }
size_t annlite_resident_bytes(const annlite_index* ix) { return ix->ix->resident_bytes(); }

annlite_searcher* annlite_searcher_new(annlite_index* ix, int io_mode, int arena_pages, int adc_workers, int backend,
                                       int pread_threads, char* err, size_t errlen) {
  try {
    SearcherOptions o;
    o.io_mode = io_mode;
    o.arena_pages = arena_pages;
    o.adc_workers = adc_workers;
    o.backend = backend == 1 ? IoBackend::IoUring : backend == 2 ? IoBackend::Pread : IoBackend::Auto;
    o.pread_threads = pread_threads;
    return new annlite_searcher(*ix->ix, o);
  } catch (const std::exception& e) {
    set_err(err, errlen, e.what());
    return nullptr;
  }
}

void annlite_searcher_free(annlite_searcher* s) { delete s; }

int annlite_search(annlite_searcher* s, const void* query, const annlite_params* p, uint32_t* ids, char* err,
                   size_t errlen) {
  try {
    SearchParams P;
    P.probe.assign(p->probe, p->probe + p->nprobe);
    P.leaf_probe = p->leaf_probe;
    P.rerank = p->rerank;
    P.k = p->k;
    P.slack = p->slack;
    P.merge_gap = p->merge_gap;
    P.merge_max = p->merge_max;
    P.merge_gap_raw = p->merge_gap_raw;
    auto r = s->s.search(query, P);
    for (size_t i = 0; i < r.size(); i++) ids[i] = r[i];
    return int(r.size());
  } catch (const std::exception& e) {
    set_err(err, errlen, e.what());
    return -1;
  }
}

}  // extern "C"
