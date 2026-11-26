#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <numeric>

#include <nlohmann/json.hpp>

#include "index_impl.h"

namespace annlite {

using json = nlohmann::json;

Index::Index() : impl_(new Impl) {}
Index::~Index() = default;

Index::Impl::~Impl() {
  for (int f : fd)
    if (f >= 0) ::close(f);
}

uint64_t Index::size() const { return impl_->n; }
int Index::dim() const { return impl_->d; }
bool Index::is_uint8() const { return impl_->u8; }
int Index::route_levels() const { return impl_->levels; }
size_t Index::leaf_nodes() const { return impl_->leaf_nodes; }
size_t Index::raw_pages() const { return impl_->raw_pages; }
size_t Index::resident_bytes() const { return impl_->resident_bytes; }
bool Index::direct_io() const { return impl_->direct; }
const std::string& Index::dir() const { return impl_->dir; }

std::unique_ptr<Index> Index::open(const std::string& dir, const OpenOptions& opt) {
  std::unique_ptr<Index> ix(new Index);
  ix->impl_->load(dir, opt);
  return ix;
}

static int open_data(const std::string& path, bool direct, bool& used_direct) {
  int fd = -1;
#if defined(O_DIRECT)
  if (direct) {
    fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
      used_direct = true;
      return fd;
    }
    if (errno != EINVAL) return -1;  // EINVAL: this file system has no direct I/O
  }
#endif
  fd = ::open(path.c_str(), O_RDONLY);
#if defined(F_NOCACHE)
  if (fd >= 0 && direct && fcntl(fd, F_NOCACHE, 1) == 0) used_direct = true;
#endif
  return fd;
}

void Index::Impl::load(const std::string& index_dir, const OpenOptions& opt) {
  dir = index_dir;
  json meta = json::parse(read_file(dir + "/meta.json"));
  if (meta.value("leaf_code", std::string("pq8")) != "pq8") throw std::runtime_error("unsupported leaf code in " + dir);
  if (meta.value("root_code", std::string("pq")) != "pq")
    throw std::runtime_error("index has an uncompressed root; rebuild the routing with `annlite reroute`");
  n = meta["n"];
  d = meta["d"];
  m = meta["pq_m"];
  if (d <= 0 || m <= 0 || d % m != 0)
    throw std::runtime_error("invalid vector dimension or PQ code length in " + dir);
  sub = d / m;
  const std::string dtype = meta["dtype"];
  if (dtype != "float32" && dtype != "uint8")
    throw std::runtime_error("unsupported vector type in " + dir);
  u8 = dtype == "uint8";
  elem = u8 ? 1 : 4;
  leaf_entry = meta["leaf_entry"];
  route_entry = meta["route_entry"];
  raw_record = meta["raw_record"];
  raw_per_page = meta["raw_per_page"];
  leaf_node_pages = meta.value("leaf_node_pages", 1);
  leaf_nodes = meta["leaf_pages"];
  raw_pages = meta["raw_pages"];
  for (auto& lv : meta["route_levels"]) level_nodes.push_back(lv["nodes"]);
  levels = level_nodes.size();

  size_t g = meta["root"];
  auto rc = read_file(dir + "/root_codes.bin");
  auto rp = read_file(dir + "/root_ptr.bin");
  auto bk = read_file(dir + "/pq.bin");
  if (rc.size() != g * m || rp.size() != g * 4 || bk.size() != size_t(m) * 256 * sub * 4)
    throw std::runtime_error("inconsistent root or codebook files in " + dir);
  root_codes.assign(rc.begin(), rc.end());
  root_page.resize(g);
  memcpy(root_page.data(), rp.data(), rp.size());
  book.resize(bk.size() / 4);
  memcpy(book.data(), bk.data(), bk.size());

  const char* names[3] = {"/route.bin", "/leaf.bin", "/raw.bin"};
  bool first = true;
  for (int i = 0; i < 3; i++) {
    bool used = false;
    fd[i] = open_data(dir + names[i], opt.direct_io && (first || direct), used);
    if (fd[i] < 0) throw std::runtime_error("cannot open " + dir + names[i]);
    if (first) direct = used;
    first = false;
  }
  resident_bytes = root_codes.size() + root_page.size() * 4 + book.size() * 4;
  load_deletions(meta.value("n_slots", uint64_t(n)));
  if (opt.cache_bytes > 0) pin(opt.cache_bytes, opt.heat_file.empty() ? dir + "/heat.bin" : opt.heat_file);
}

void Index::Impl::load_deletions(uint64_t n_slots) {
  std::vector<char> tomb, log;
  try {
    tomb = read_file(dir + "/tomb.bin");
  } catch (const std::exception&) {
  }
  try {
    log = read_file(dir + "/dellog.bin");
  } catch (const std::exception&) {
  }
  if (tomb.empty() && log.empty()) return;
  const uint32_t* lv = reinterpret_cast<const uint32_t*>(log.data());
  size_t nlog = log.size() / 4, bits = n_slots;
  for (size_t i = 0; i < nlog; i++) bits = std::max<size_t>(bits, size_t(lv[i]) + 1);
  del_bits.assign((bits + 63) / 64, 0);
  memcpy(del_bits.data(), tomb.data(), std::min(tomb.size() / 8 * 8, del_bits.size() * 8));
  for (size_t i = 0; i < nlog; i++) del_bits[lv[i] >> 6] |= 1ull << (lv[i] & 63);
  resident_bytes += del_bits.size() * 8;
}

// Read `count` pages with the given ids (sorted) from a data file through a buffered descriptor.
static std::vector<uint8_t> read_pages(const std::string& path, const std::vector<uint32_t>& ids) {
  std::vector<uint8_t> out(ids.size() * kPage);
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  for (size_t i = 0; i < ids.size(); i++)
    if (pread(fd, &out[i * kPage], kPage, off_t(ids[i]) * kPage) != (ssize_t)kPage) {
      ::close(fd);
      throw std::runtime_error("short read while pinning " + path);
    }
  ::close(fd);
  return out;
}

// Pin the top routing levels that fit the budget, then the pages with the highest read
// counts in the heat file (leaf node counts followed by raw page counts).
void Index::Impl::pin(size_t budget, const std::string& heat_file) {
  size_t used = 0;
  int nlev = 0;
  for (int j = levels - 1; j >= 0 && used + size_t(level_nodes[j]) * kPage <= budget; j--) {
    used += size_t(level_nodes[j]) * kPage;
    nlev++;
  }
  if (nlev > 0) {
    uint32_t start = 0;
    for (int j = 0; j < levels - nlev; j++) start += level_nodes[j];
    uint32_t end = start;
    for (int j = levels - nlev; j < levels; j++) end += level_nodes[j];
    std::vector<uint32_t> ids(end - start);
    std::iota(ids.begin(), ids.end(), start);
    pin_route = read_pages(dir + "/route.bin", ids);
    pin_route_lo = start;
    pin_route_hi = end;
  }
  size_t left = budget - used;
  bool pin_leaf_ok = leaf_node_pages == 1;
  std::vector<char> heat;
  try {
    heat = read_file(heat_file);
  } catch (const std::exception&) {
    heat.clear();  // no heat file: only routing levels are pinned
  }
  size_t nl = pin_leaf_ok ? leaf_nodes : 0;
  if (heat.size() != (leaf_nodes + raw_pages) * 4 || left < kPage) {
    resident_bytes += pin_route.size();
    return;
  }
  const uint32_t* cnt = reinterpret_cast<const uint32_t*>(heat.data());
  struct Page {
    uint32_t count;
    uint32_t id;
    bool raw;
  };
  std::vector<Page> all;
  all.reserve(nl + raw_pages);
  for (size_t i = 0; i < nl; i++) all.push_back({cnt[i], uint32_t(i), false});
  for (size_t i = 0; i < raw_pages; i++) all.push_back({cnt[leaf_nodes + i], uint32_t(i), true});
  // The rank structures cost about 1.5 bits per page of each set; reserve them up front.
  left -= std::min(left, (nl + raw_pages) / 8 * 3 / 2 + 64);
  size_t take = std::min(all.size(), left / kPage);
  std::stable_sort(all.begin(), all.end(), [](const Page& a, const Page& b) { return a.count > b.count; });
  std::vector<uint32_t> lids, rids;
  for (size_t i = 0; i < take; i++) (all[i].raw ? rids : lids).push_back(all[i].id);
  std::sort(lids.begin(), lids.end());
  std::sort(rids.begin(), rids.end());
  if (!lids.empty()) {
    leaf_pin_set.build(leaf_nodes, lids);
    pin_leaf = read_pages(dir + "/leaf.bin", lids);
  }
  if (!rids.empty()) {
    raw_pin_set.build(raw_pages, rids);
    pin_raw = read_pages(dir + "/raw.bin", rids);
  }
  resident_bytes += pin_route.size() + pin_leaf.size() + pin_raw.size() + leaf_pin_set.bytes() + raw_pin_set.bytes();
}

}  // namespace annlite
