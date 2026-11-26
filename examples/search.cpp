// Minimal use of the C++ API: open an index and search with the parameters of a tuned.json.
//   g++ -std=c++17 -O2 -I../include search.cpp -L../build -lannlite -o search_example
//   LD_LIBRARY_PATH=../build ./search_example base.idx query.fbin 192 90 48
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "annlite/annlite.h"

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: %s index query.fbin leaf_probe rerank [probe...]\n", argv[0]);
    return 1;
  }
  auto index = annlite::Index::open(argv[1]);
  const int d = index->dim();
  if (index->is_uint8()) {
    fprintf(stderr, "this example reads float32 queries\n");
    return 1;
  }
  std::ifstream f(argv[2], std::ios::binary);
  int32_t hdr[2];
  if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) || hdr[0] < 1 || hdr[1] != d) {
    fprintf(stderr, "invalid query header or dimension\n");
    return 1;
  }
  std::vector<float> q(d);
  if (!f.read(reinterpret_cast<char*>(q.data()), q.size() * sizeof(float))) {
    fprintf(stderr, "incomplete query vector\n");
    return 1;
  }

  annlite::SearchParams p;
  p.leaf_probe = atoi(argv[3]);
  p.rerank = atoi(argv[4]);
  for (int i = 5; i < argc; i++) p.probe.push_back(atoi(argv[i]));  // one width per routing level
  p.k = 10;

  annlite::Searcher searcher(*index);  // one per thread
  annlite::QueryStats st;
  auto ids = searcher.search(q.data(), p, &st);
  printf("resident %.3f MiB, %.0f us, ids:", index->resident_bytes() / 1048576.0, st.total_us);
  for (auto id : ids) printf(" %u", id);
  printf("\n");
  return d > 0 ? 0 : 1;
}
