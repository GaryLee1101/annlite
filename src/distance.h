// Distance kernels: exact L2 for the re-rank and 8-bit table lookups for PQ codes.
#pragma once
#include <cmath>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#define ANNLITE_AVX2 1
#endif

namespace annlite {

#ifdef ANNLITE_AVX2
inline float l2_f32(const float* a, const float* b, int d) {
  __m256 acc = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= d; i += 8) {
    __m256 t = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    acc = _mm256_fmadd_ps(t, t, acc);
  }
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  float r = _mm_cvtss_f32(s);
  for (; i < d; i++) r += (a[i] - b[i]) * (a[i] - b[i]);
  return r;
}

inline float l2_u8(const uint8_t* a, const uint8_t* b, int d) {
  __m256i acc = _mm256_setzero_si256();
  int i = 0;
  for (; i + 16 <= d; i += 16) {
    __m256i x = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(a + i)));
    __m256i y = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(b + i)));
    __m256i t = _mm256_sub_epi16(x, y);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(t, t));
  }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s = _mm_hadd_epi32(s, s);
  s = _mm_hadd_epi32(s, s);
  int r = _mm_cvtsi128_si32(s);
  for (; i < d; i++) r += (int(a[i]) - int(b[i])) * (int(a[i]) - int(b[i]));
  return float(r);
}
#else
// Portable versions; the compiler vectorizes them (NEON on ARM) at -O3.
inline float l2_f32(const float* a, const float* b, int d) {
  float s = 0;
  for (int i = 0; i < d; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
  return s;
}

inline float l2_u8(const uint8_t* a, const uint8_t* b, int d) {
  int s = 0;
  for (int i = 0; i < d; i++) {
    int t = int(a[i]) - int(b[i]);
    s += t * t;
  }
  return float(s);
}
#endif

// Sum of 8-bit table entries for one code (m sub-quantizers, table m x 256).
inline uint32_t adc8(const uint8_t* lut, const uint8_t* code, int m) {
  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int j = 0;
  for (; j + 4 <= m; j += 4) {
    s0 += lut[(j + 0) * 256 + code[j + 0]];
    s1 += lut[(j + 1) * 256 + code[j + 1]];
    s2 += lut[(j + 2) * 256 + code[j + 2]];
    s3 += lut[(j + 3) * 256 + code[j + 3]];
  }
  for (; j < m; j++) s0 += lut[j * 256 + code[j]];
  return (s0 + s1) + (s2 + s3);
}

// adc8 over n codes with a fixed stride; M is a compile-time constant so the inner loop
// is fully unrolled.
template <int M>
inline void adc8_n(const uint8_t* lut, const uint8_t* codes, int stride, int n, float* out) {
  for (int i = 0; i < n; i++) {
    const uint8_t* c = codes + size_t(i) * stride;
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < M; j += 4) {
      s0 += lut[(j + 0) * 256 + c[j + 0]];
      s1 += lut[(j + 1) * 256 + c[j + 1]];
      s2 += lut[(j + 2) * 256 + c[j + 2]];
      s3 += lut[(j + 3) * 256 + c[j + 3]];
    }
    out[i] = float((s0 + s1) + (s2 + s3));
  }
}

// Raw integer sums of n codes of m sub-quantizers.
inline void adc8_page(const uint8_t* lut, const uint8_t* codes, int stride, int n, int m, float* out) {
  switch (m) {
    case 8: return adc8_n<8>(lut, codes, stride, n, out);
    case 12: return adc8_n<12>(lut, codes, stride, n, out);
    case 16: return adc8_n<16>(lut, codes, stride, n, out);
    case 20: return adc8_n<20>(lut, codes, stride, n, out);
    case 24: return adc8_n<24>(lut, codes, stride, n, out);
    case 28: return adc8_n<28>(lut, codes, stride, n, out);
    case 32: return adc8_n<32>(lut, codes, stride, n, out);
    case 48: return adc8_n<48>(lut, codes, stride, n, out);
    case 64: return adc8_n<64>(lut, codes, stride, n, out);
  }
  for (int i = 0; i < n; i++) out[i] = float(adc8(lut, codes + size_t(i) * stride, m));
}

}  // namespace annlite
