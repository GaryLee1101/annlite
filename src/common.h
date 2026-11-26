// Small utilities shared by the engine.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "annlite/annlite.h"

namespace annlite {

inline constexpr int kHeader = 4;  // page header: u16 entry count, u16 reserved
// Top bit of a leaf entry's slot: a disposable boundary copy (updates may evict it). Top bit
// of a raw record's id: the vector was deleted.
inline constexpr uint32_t kCopyFlag = 0x80000000u, kDeletedFlag = 0x80000000u;

inline double now_us() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline std::vector<char> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// Open-addressing map from u32 keys to i32 values with generation stamps, so a query
// clears it in O(1).
class StampMap {
 public:
  explicit StampMap(int log2 = 14) { resize(1u << log2); }
  void reset() {
    if (++gen_ == 0) {
      std::fill(stamp_.begin(), stamp_.end(), 0);
      gen_ = 1;
    }
    size_ = 0;
  }
  // Returns a pointer to the value; inserted reports whether the key is new.
  int* find_or_insert(uint32_t key, bool& inserted) {
    if ((size_ + 1) * 2 > keys_.size()) grow();
    uint32_t h = hash(key);
    while (stamp_[h] == gen_) {
      if (keys_[h] == key) {
        inserted = false;
        return &vals_[h];
      }
      h = (h + 1) & mask_;
    }
    stamp_[h] = gen_;
    keys_[h] = key;
    vals_[h] = -1;
    size_++;
    inserted = true;
    return &vals_[h];
  }

 private:
  uint32_t hash(uint32_t k) const { return uint32_t((k * 0x9E3779B97F4A7C15ull) >> 40) & mask_; }
  void resize(size_t cap) {
    keys_.assign(cap, 0);
    vals_.assign(cap, 0);
    stamp_.assign(cap, 0);
    mask_ = cap - 1;
    gen_ = 1;
    size_ = 0;
  }
  void grow() {
    std::vector<std::pair<uint32_t, int>> live;
    for (size_t i = 0; i < keys_.size(); i++)
      if (stamp_[i] == gen_) live.push_back({keys_[i], vals_[i]});
    resize(keys_.size() * 2);
    for (auto& kv : live) {
      bool ins;
      *find_or_insert(kv.first, ins) = kv.second;
    }
  }
  std::vector<uint32_t> keys_;
  std::vector<int> vals_;
  std::vector<uint32_t> stamp_;
  uint32_t mask_ = 0, gen_ = 1;
  size_t size_ = 0;
};

// Set of page ids with rank lookup (1 bit + 0.5 bit of prefix counts per page). Pinned
// pages are stored in id order, so a page's rank is its index in the pinned array.
struct PageSet {
  std::vector<uint64_t> bits;
  std::vector<uint32_t> pre;  // pre[w] = number of members in words < w
  void build(size_t total, std::vector<uint32_t> ids) {
    bits.assign((total + 63) / 64, 0);
    pre.assign(bits.size() + 1, 0);
    for (uint32_t i : ids) bits[i >> 6] |= 1ull << (i & 63);
    for (size_t w = 0; w < bits.size(); w++) pre[w + 1] = pre[w] + __builtin_popcountll(bits[w]);
  }
  bool empty() const { return bits.empty(); }
  int find(uint32_t i) const {  // rank among members, or -1
    uint64_t w = bits[i >> 6], m = 1ull << (i & 63);
    if (!(w & m)) return -1;
    return int(pre[i >> 6] + __builtin_popcountll(w & (m - 1)));
  }
  size_t bytes() const { return bits.size() * 8 + pre.size() * 4; }
};

}  // namespace annlite
