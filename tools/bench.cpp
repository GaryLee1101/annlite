// annlite_bench: run search configurations against a query set and report recall,
// latency and throughput as one JSON line per configuration.
//
//   annlite_bench run.json
//
// Config keys (see docs/search.md): index, query, gt, nq, warmup, threads, k, arena_pages,
// io_mode, adc_workers, backend, pread_threads, cache_mb, heat_file, direct_io, affinity,
// self_ids, heat_out, out, params[]. Each params entry: probe[], leaf_probe, rerank, slack,
// merge_gap, merge_max, merge_gap_raw.
#include <atomic>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include "annlite/annlite.h"
#include "common.h"

#ifdef __linux__
#include <sched.h>
#endif

using json = nlohmann::json;
using namespace annlite;

template <class T>
static std::vector<T> read_matrix(const std::string& path, int& n, int& d) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  int32_t hdr[2];
  f.read((char*)hdr, 8);
  n = hdr[0];
  d = hdr[1];
  std::vector<T> v(size_t(n) * d);
  f.read((char*)v.data(), v.size() * sizeof(T));
  if (!f) throw std::runtime_error("short file " + path);
  return v;
}

// "2", "1-3", "0,2-3": restrict the process (and the threads it creates) to these CPUs.
static void set_affinity(const std::string& spec) {
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t end = spec.find(',', pos);
    if (end == std::string::npos) end = spec.size();
    std::string part = spec.substr(pos, end - pos);
    size_t dash = part.find('-');
    int a = std::stoi(part.substr(0, dash)), b = dash == std::string::npos ? a : std::stoi(part.substr(dash + 1));
    for (int c = a; c <= b; c++) CPU_SET(c, &set);
    pos = end + 1;
  }
  if (sched_setaffinity(0, sizeof(set), &set) != 0) throw std::runtime_error("sched_setaffinity failed for " + spec);
#else
  fprintf(stderr, "warning: affinity is only supported on Linux; ignoring '%s'\n", spec.c_str());
#endif
}

static int get_int(const json& c, const char* a, const char* b, int def) { return c.value(a, c.value(b, def)); }

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: annlite_bench run.json\n");
    return 1;
  }
  try {
    json cfg = json::parse(read_file(argv[1]));
    if (cfg.contains("affinity")) set_affinity(cfg["affinity"].get<std::string>());
    OpenOptions oo;
    oo.direct_io = cfg.value("direct_io", true);
    oo.cache_bytes = size_t(cfg.value("cache_mb", 0.0) * 1048576.0);
    oo.heat_file = cfg.value("heat_file", std::string());
    auto index = Index::open(cfg["index"], oo);
    const int d = index->dim(), elem = index->is_uint8() ? 1 : 4;

    int nq, qd, gn, gk;
    std::vector<uint8_t> qraw;
    {
      std::ifstream f(cfg["query"].get<std::string>(), std::ios::binary);
      if (!f) throw std::runtime_error("cannot open query file");
      int32_t hdr[2];
      f.read((char*)hdr, 8);
      nq = hdr[0];
      qd = hdr[1];
      if (qd != d) throw std::runtime_error("query dimension differs from the index");
      qraw.resize(size_t(nq) * qd * elem);
      f.read((char*)qraw.data(), qraw.size());
    }
    auto gt = read_matrix<int32_t>(cfg["gt"], gn, gk);
    const int use = std::min<int>(cfg.value("nq", nq), nq);
    const int warm = cfg.value("warmup", 200);
    const int threads = cfg.value("threads", 1);
    const int k = cfg.value("k", 10);
    if (k > gk) throw std::runtime_error("ground truth has fewer than k neighbors");
    SearcherOptions so;
    so.io_mode = get_int(cfg, "io_mode", "io", 0);
    so.arena_pages = get_int(cfg, "arena_pages", "max_pages", 256);
    so.adc_workers = cfg.value("adc_workers", 0);
    so.pread_threads = cfg.value("pread_threads", 16);
    std::string be = cfg.value("backend", std::string("auto"));
    so.backend = be == "io_uring" ? IoBackend::IoUring : be == "pread" ? IoBackend::Pread : IoBackend::Auto;

    std::vector<uint32_t> self_ids;  // pseudo-queries: drop the query's own id from results
    if (cfg.contains("self_ids")) {
      auto b = read_file(cfg["self_ids"]);
      self_ids.resize(b.size() / 4);
      memcpy(self_ids.data(), b.data(), b.size());
    }
    const bool heat = cfg.contains("heat_out");
    if (heat && threads != 1) throw std::runtime_error("heat_out needs threads = 1");
    std::vector<uint32_t> heat_leaf, heat_raw;
    if (heat) {
      heat_leaf.assign(index->leaf_nodes(), 0);
      heat_raw.assign(index->raw_pages(), 0);
    }

    json results = json::array();
    for (auto& pj : cfg["params"]) {
      SearchParams P;
      P.probe = pj["probe"].get<std::vector<int>>();
      P.leaf_probe = pj["leaf_probe"];
      P.rerank = pj["rerank"];
      P.slack = pj.value("slack", 1.0);
      P.k = self_ids.empty() ? k : k + 1;
      P.merge_gap = pj.value("merge_gap", cfg.value("merge_gap", -1));
      P.merge_max = pj.value("merge_max", cfg.value("merge_max", 8));
      P.merge_gap_raw = pj.value("merge_gap_raw", cfg.value("merge_gap_raw", 0));

      std::vector<std::vector<uint32_t>> ans(use);
      std::vector<QueryStats> stats(use);
      std::atomic<int> next{0};
      std::mutex err_mu;
      std::string error;
      double wall0 = 0, wall1 = 0;
      auto worker = [&](bool warmup) {
        try {
          Searcher s(*index, so);
          if (heat && !warmup) s.trace_heat(&heat_leaf, &heat_raw);
          int limit = warmup ? std::min(warm, nq - use) : use;
          while (true) {
            int i = next.fetch_add(1);
            if (i >= limit) break;
            int qi = warmup ? (nq - 1 - i) : i;  // warm-up queries come from the tail, never measured
            QueryStats st;
            auto r = s.search(&qraw[size_t(qi) * qd * elem], P, &st);
            if (!self_ids.empty() && qi < (int)self_ids.size()) {
              r.erase(std::remove(r.begin(), r.end(), self_ids[qi]), r.end());
              r.resize(std::min<size_t>(r.size(), k));
            }
            if (!warmup) {
              ans[i] = std::move(r);
              stats[i] = std::move(st);
            }
          }
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> g(err_mu);
          error = e.what();
          next = 1 << 30;
        }
      };
      for (int pass = 0; pass < 2; pass++) {
        bool warmup = pass == 0;
        next = 0;
        if (!warmup) wall0 = now_us();
        std::vector<std::thread> ts;
        for (int t = 0; t < threads; t++) ts.emplace_back(worker, warmup);
        for (auto& t : ts) t.join();
        if (!warmup) wall1 = now_us();
        if (!error.empty()) throw std::runtime_error(error);
      }

      double hit = 0, lat = 0, root = 0, wait = 0, codes = 0, peak = 0, proc = 0, fin = 0, lutt = 0, loops = 0;
      std::vector<double> lats;
      int nl = stats[0].levels.size();
      std::vector<double> reads(nl), wasted(nl), drained(nl), lproc(nl), ssd(nl), ios(nl);
      for (int i = 0; i < use; i++) {
        std::unordered_set<int> truth(&gt[size_t(i) * gk], &gt[size_t(i) * gk] + k);
        for (auto id : ans[i]) hit += truth.count(id);
        lat += stats[i].total_us;
        lats.push_back(stats[i].total_us);
        root += stats[i].root_us;
        wait += stats[i].wait_us;
        proc += stats[i].proc_us;
        fin += stats[i].final_us;
        lutt += stats[i].lut_us;
        loops += stats[i].loops;
        codes += stats[i].codes;
        peak = std::max<double>(peak, stats[i].peak_pages);
        for (int l = 0; l < nl; l++) {
          const auto& ls = stats[i].levels[l];
          reads[l] += ls.reads;
          wasted[l] += ls.wasted;
          drained[l] += ls.drained_us;
          lproc[l] += ls.proc_us;
          ssd[l] += ls.ssd_reads;
          ios[l] += ls.ios;
        }
      }
      std::sort(lats.begin(), lats.end());
      for (int l = 0; l < nl; l++) {
        reads[l] /= use;
        wasted[l] /= use;
        drained[l] /= use;
        lproc[l] /= use;
        ssd[l] /= use;
        ios[l] /= use;
      }
      json row = pj;
      row["recall"] = hit / use / k;
      row["mean_us"] = lat / use;
      row["p50_us"] = lats[use / 2];
      row["p99_us"] = lats[size_t(use * 0.99)];
      row["qps"] = use / ((wall1 - wall0) / 1e6);
      row["root_us"] = root / use;
      row["wait_us"] = wait / use;
      row["proc_us"] = proc / use;
      row["final_us"] = fin / use;
      row["lut_us"] = lutt / use;
      row["loops"] = loops / use;
      row["codes"] = codes / use;
      row["reads"] = reads;
      row["wasted"] = wasted;
      row["drained_us"] = drained;
      row["level_proc_us"] = lproc;
      row["ssd_reads"] = ssd;
      row["ios"] = ios;
      row["peak_pages"] = peak;
      row["resident_bytes"] = index->resident_bytes();
      row["threads"] = threads;
      row["direct_io"] = index->direct_io();
      results.push_back(row);
      printf("%s\n", row.dump().c_str());
      fflush(stdout);
    }
    if (cfg.contains("out")) std::ofstream(cfg["out"].get<std::string>()) << results.dump(1);
    if (heat) {  // u32 counts per leaf node, then per raw page
      std::ofstream f(cfg["heat_out"].get<std::string>(), std::ios::binary);
      f.write((const char*)heat_leaf.data(), heat_leaf.size() * 4);
      f.write((const char*)heat_raw.data(), heat_raw.size() * 4);
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "annlite_bench: %s\n", e.what());
    return 2;
  }
  return 0;
}
