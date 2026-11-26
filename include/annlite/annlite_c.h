// C interface of the ANNLite library (libannlite.so / .dylib).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct annlite_index annlite_index;
typedef struct annlite_searcher annlite_searcher;

typedef struct {
  const int* probe;  // nprobe entries, one per routing level
  int nprobe;
  int leaf_probe;
  int rerank;
  int k;
  double slack;
  int merge_gap, merge_max, merge_gap_raw;  // merge_gap < 0: no merged reads
} annlite_params;

// Functions that can fail return NULL / -1 and write a message into err.
annlite_index* annlite_open(const char* dir, size_t cache_bytes, int direct_io, char* err, size_t errlen);
void annlite_close(annlite_index* index);
int annlite_dim(const annlite_index* index);
uint64_t annlite_size(const annlite_index* index);
int annlite_is_uint8(const annlite_index* index);
int annlite_route_levels(const annlite_index* index);
size_t annlite_resident_bytes(const annlite_index* index);

// io_mode: 0 sleep on completions, 1 busy-poll, 2 kernel submission polling.
// backend: 0 automatic, 1 io_uring, 2 pread thread pool (pread_threads threads).
annlite_searcher* annlite_searcher_new(annlite_index* index, int io_mode, int arena_pages, int adc_workers, int backend,
                                       int pread_threads, char* err, size_t errlen);
void annlite_searcher_free(annlite_searcher* searcher);

// Writes up to p->k ids and returns their number. A searcher is used by one thread, the
// one that created it.
int annlite_search(annlite_searcher* searcher, const void* query, const annlite_params* p, uint32_t* ids, char* err,
                   size_t errlen);

#ifdef __cplusplus
}
#endif
