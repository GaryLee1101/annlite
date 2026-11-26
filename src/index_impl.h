// Index state shared by all searchers. The file layout is described in docs/format.md.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "annlite/annlite.h"
#include "common.h"

namespace annlite {

struct Index::Impl {
  std::string dir;
  int n = 0, d = 0, m = 0, sub = 0, elem = 1;
  bool u8 = true;
  int leaf_entry = 0, route_entry = 0, raw_record = 0, raw_per_page = 0;
  int levels = 0;           // routing levels on the SSD
  int leaf_node_pages = 1;  // a leaf node is this many consecutive pages
  size_t leaf_nodes = 0, raw_pages = 0;
  std::vector<uint32_t> level_nodes;  // pages of each routing level, bottom-up

  // Resident: root PQ codes with the page each points to, and the PQ codebook.
  std::vector<uint8_t> root_codes;
  std::vector<uint32_t> root_page;
  std::vector<float> book;  // m x 256 x sub

  // Deleted raw slots, one bit each, from tomb.bin (checkpointed deletes) and dellog.bin
  // (u32 slots appended since); empty when the index has no deletions.
  std::vector<uint64_t> del_bits;
  bool deleted(uint32_t slot) const {
    size_t w = slot >> 6;
    return w < del_bits.size() && ((del_bits[w] >> (slot & 63)) & 1);
  }

  int fd[3] = {-1, -1, -1};  // route, leaf, raw
  bool direct = false;
  size_t resident_bytes = 0;

  // Pinned pages served from DRAM.
  std::vector<uint8_t> pin_route;  // pages [pin_route_lo, pin_route_hi) of route.bin
  uint32_t pin_route_lo = 0, pin_route_hi = 0;
  std::vector<uint8_t> pin_leaf;
  PageSet leaf_pin_set;
  std::vector<uint8_t> pin_raw;
  PageSet raw_pin_set;

  ~Impl();
  void load(const std::string& dir, const OpenOptions& opt);
  void load_deletions(uint64_t n_slots);
  void pin(size_t budget_bytes, const std::string& heat_file);

  const uint8_t* pinned(int level, uint32_t page) const {
    if (level < levels) {
      if (page >= pin_route_lo && page < pin_route_hi) return &pin_route[size_t(page - pin_route_lo) * kPage];
      return nullptr;
    }
    if (!leaf_pin_set.empty()) {
      int r = leaf_pin_set.find(page);
      if (r >= 0) return &pin_leaf[size_t(r) * kPage];
    }
    return nullptr;
  }
  bool has_leaf_or_raw_pins() const { return !leaf_pin_set.empty() || !raw_pin_set.empty(); }
};

}  // namespace annlite
