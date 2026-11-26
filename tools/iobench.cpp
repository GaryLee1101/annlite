// annlite_iobench: completion time of a round of B concurrent random 4 KiB reads.
//
//   annlite_iobench FILE PAGES_PER_READ WIDTH... [--io-mode M] [--backend auto|io_uring|pread]
//
// Prints CSV: width, mean/p50/p99 time until the whole round completed, time to the first
// completion and to the median completion, and mean time per read. The file should be on
// the device under test and several times larger than the device cache.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "common.h"
#include "io.h"

using namespace annlite;

int main(int argc, char** argv) {
  std::vector<std::string> pos;
  SearcherOptions so;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--io-mode" && i + 1 < argc) so.io_mode = atoi(argv[++i]);
    else if (a == "--backend" && i + 1 < argc) {
      std::string b = argv[++i];
      so.backend = b == "io_uring" ? IoBackend::IoUring : b == "pread" ? IoBackend::Pread : IoBackend::Auto;
    } else if (a == "--pread-threads" && i + 1 < argc) so.pread_threads = atoi(argv[++i]);
    else pos.push_back(a);
  }
  if (pos.size() < 3) {
    fprintf(stderr, "usage: annlite_iobench FILE PAGES_PER_READ WIDTH... [--io-mode M] [--backend B] [--pread-threads N]\n");
    return 1;
  }
  try {
    int fd = -1;
    bool direct = false;
#ifdef O_DIRECT
    fd = open(pos[0].c_str(), O_RDONLY | O_DIRECT);
    direct = fd >= 0;
#endif
    if (fd < 0) fd = open(pos[0].c_str(), O_RDONLY);
#ifdef F_NOCACHE
    if (fd >= 0) direct = fcntl(fd, F_NOCACHE, 1) == 0;
#endif
    if (fd < 0) throw std::runtime_error("cannot open " + pos[0]);
    struct stat sb;
    fstat(fd, &sb);
    const int ppr = atoi(pos[1].c_str());
    const uint64_t pages = sb.st_size / kPage;
    if (pages < uint64_t(ppr) * 2) throw std::runtime_error("file too small");
    int maxw = 0;
    for (size_t a = 2; a < pos.size(); a++) maxw = std::max(maxw, atoi(pos[a].c_str()));
    char* arena;
    size_t bytes = size_t(maxw) * ppr * kPage;
    if (posix_memalign((void**)&arena, kPage, bytes)) throw std::runtime_error("alloc");
    memset(arena, 0, bytes);
    int fds[3] = {fd, fd, fd};
    auto io = make_io_queue(fds, arena, bytes, so);
    fprintf(stderr, "backend %s, direct %d\n", io->name(), int(direct));
    std::mt19937_64 rng(42);
    std::vector<IoDone> cq(maxw);
    printf("width,mean_us,p50_us,p99_us,first_us,median_read_us,per_read_us\n");
    for (size_t a = 2; a < pos.size(); a++) {
      int B = atoi(pos[a].c_str());
      int iters = std::max(200, 20000 / B);
      std::vector<double> tot, first, med;
      for (int it = 0; it < iters + 20; it++) {
        double t0 = now_us();
        for (int i = 0; i < B; i++)
          io->read(0, (rng() % (pages - ppr)) * kPage, arena + size_t(i) * ppr * kPage, uint32_t(kPage) * ppr, i);
        std::vector<double> done;
        while ((int)done.size() < B) {
          int n = io->reap(cq.data(), maxw, so.io_mode >= 1);
          for (int i = 0; i < n; i++) {
            if (cq[i].res != int(kPage) * ppr) throw std::runtime_error("short read");
            done.push_back(now_us() - t0);
          }
        }
        if (it < 20) continue;
        tot.push_back(done.back());
        first.push_back(done.front());
        med.push_back(done[B / 2]);
      }
      std::sort(tot.begin(), tot.end());
      double m = 0, f = 0, md = 0;
      for (size_t i = 0; i < tot.size(); i++) m += tot[i], f += first[i], md += med[i];
      m /= tot.size();
      printf("%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f\n", B, m, tot[tot.size() / 2], tot[tot.size() * 99 / 100], f / tot.size(),
             md / tot.size(), m / B);
      fflush(stdout);
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "annlite_iobench: %s\n", e.what());
    return 2;
  }
  return 0;
}
