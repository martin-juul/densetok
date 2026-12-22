// Copyright 2026 Martin Juul Christiansen
// SPDX-License-Identifier: Apache-2.0

// densetok.hpp: a greedy longest-match tokenizer whose token stream is compressed.
// Header-only C++20, built on bpe.hpp (pre-tokenizer, SIMD kernels, BPE trainer).
//
// Design:
//   Vocabulary  trained for greedy matching: BPE to vocab_size * overshoot tokens,
//               then pruning, each round removing the tokens whose removal costs
//               the fewest extra tokens on the corpus (measured, not estimated).
//               Ids are then ordered by use (id 0 = most common).
//   Encoding    SIMD pre-tokenizer, then per unit: whole-unit table lookup (one
//               cache line per bucket), a result cache shared by the threads
//               under one L3, else greedy longest-match over a trie. Units are
//               batched and prefetched.
//   Streams     text -> compressed token stream -> text or ids, in independent,
//               CRC32C-checked blocks:
//                 Codec::Dense      byte-aligned (s,c)-dense code: the s most common
//                                   tokens take 1 byte; s is tuned to the corpus.
//                 Codec::DenseZstd  Dense, then zstd per block (DENSETOK_ZSTD, -lzstd).
//                                   Byte-aligned codes compress better under LZ than
//                                   16-bit ids do.
//                 Codec::Rans       4-way interleaved rANS over a static model of
//                                   token frequencies.
//   Hardware    Dense decode: AVX-512, AVX2, NEON kernels, branch-free portable
//               fallback. Dense encode: table-driven, AVX-512 VBMI2 compress-store.
//               CRC32C: SSE4.2 / ARM CRC, three interleaved streams. Large inputs
//               use all cores (encode, compress, decompress, decode), with output
//               identical to the single-threaded result.
// Units, word-boundary markers and special tokens behave as in bpe.hpp, and any
// byte string round-trips exactly.

#pragma once

#include <cmath>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <functional>
#include <memory>
#include <mutex>
#include <atomic>
#include <cstdlib>
#include <new>

#include "bpe.hpp"

// Codec::DenseZstd needs libzstd: define DENSETOK_ZSTD and link with -lzstd.
#if defined(DENSETOK_ZSTD)
#include <zstd.h>
#endif

namespace densetok {

using bpe::Boundary;

enum class Codec : uint8_t {
  Dense = 1,      // byte-aligned dense code: fast, self-delimiting, ~1.4 bytes/token
  Rans = 2,       // order-0 rANS: ~10% smaller than Dense, slower; mainly for comparison
  DenseZstd = 3,  // Dense, then zstd per block: smallest; needs DENSETOK_ZSTD
};

struct TrainOptions {
  /// Vocabulary size: 256 bytes + the marker + learned tokens + special tokens.
  size_t vocab_size = 0;
  Boundary boundary = Boundary::Prefix;
  std::vector<std::string> special_tokens;
  /// Threads for counting the corpus. 0 = all cores.
  unsigned threads = 0;
  /// Greedy-matched vocabulary: train BPE to vocab_size * overshoot tokens,
  /// then repeatedly drop the tokens greedy encoding uses least (recounting
  /// after each round) until vocab_size remain. 1 keeps the BPE vocabulary.
  double overshoot = 2.0;
  /// Called after each pruning round with (vocabulary size, corpus tokens).
  std::function<void(size_t, uint64_t)> on_prune;
};

namespace detail {
using namespace bpe::detail;

inline constexpr uint32_t kNone = ~0u;
inline constexpr uint32_t kMarker = bpe::kBoundaryId;  // symbol 256
inline constexpr uint32_t kBlockTokens = 1u << 16;     // tokens per Dense/Rans block
inline constexpr uint32_t kZstdBlockTokens = 1u << 20;  // DenseZstd: larger blocks give zstd more context
inline constexpr uint32_t kMaxBlockTokens = 1u << 20;
inline constexpr char kMagicV1[4] = {'D', 'T', 'K', '1'};  // no checksums; still readable
inline constexpr char kMagic[4] = {'D', 'T', 'K', '2'};

inline void put_u32(std::string& out, uint32_t v) {
  char b[4];
  std::memcpy(b, &v, 4);
  out.append(b, 4);
}
inline uint32_t get_u32(const char* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
inline void put_u64(std::string& out, uint64_t v) {
  char b[8];
  std::memcpy(b, &v, 8);
  out.append(b, 8);
}
inline uint64_t get_u64(const char* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

// ---------------------------------------------------------------- CRC32C
// Castagnoli CRC (reflected polynomial 0x82F63B78), zlib-style chaining:
// crc32c(crc32c(0, a), b) == crc32c(0, a + b). Hardware: SSE4.2 on x86, the
// CRC extension on ARM64, three independent streams interleaved to hide the
// instruction's 3-cycle latency, joined with crc32c_combine. Software:
// slicing-by-8.

inline constexpr uint32_t kCrcPoly = 0x82F63B78u;

inline const std::array<std::array<uint32_t, 256>, 8>& crc_tables() {
  static const auto t = [] {
    std::array<std::array<uint32_t, 256>, 8> a{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = c & 1 ? (c >> 1) ^ kCrcPoly : c >> 1;
      a[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i)
      for (int k = 1; k < 8; ++k) a[k][i] = (a[k - 1][i] >> 8) ^ a[0][a[k - 1][i] & 0xFF];
    return a;
  }();
  return t;
}

/// Raw (unconditioned) software update.
inline uint32_t crc_raw_sw(uint32_t c, const uint8_t* p, size_t n) {
  const auto& t = crc_tables();
  for (; n >= 8; p += 8, n -= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    w ^= c;
    c = t[7][w & 0xFF] ^ t[6][(w >> 8) & 0xFF] ^ t[5][(w >> 16) & 0xFF] ^ t[4][(w >> 24) & 0xFF] ^
        t[3][(w >> 32) & 0xFF] ^ t[2][(w >> 40) & 0xFF] ^ t[1][(w >> 48) & 0xFF] ^ t[0][w >> 56];
  }
  for (; n; --n) c = (c >> 8) ^ t[0][(c ^ *p++) & 0xFF];
  return c;
}

/// a * b modulo the polynomial (reflected bit order), as in zlib's crc32_combine.
inline uint32_t crc_multmodp(uint32_t a, uint32_t b) {
  uint32_t m = 1u << 31, p = 0;
  for (;;) {
    if (a & m) {
      p ^= b;
      if ((a & (m - 1)) == 0) break;
    }
    m >>= 1;
    b = b & 1 ? (b >> 1) ^ kCrcPoly : b >> 1;
  }
  return p;
}
/// x^(n * 8) modulo the polynomial: the operator that shifts a CRC past n bytes.
inline uint32_t crc_shift_op(size_t n) {
  static const auto x2n = [] {
    std::array<uint32_t, 64> t{};
    uint32_t p = 1u << 30;  // x^1
    for (auto& e : t) e = p, p = crc_multmodp(p, p);
    return t;
  }();
  uint32_t p = 1u << 31;  // x^0
  for (unsigned k = 3; n; n >>= 1, ++k)
    if (n & 1) p = crc_multmodp(x2n[k & 63], p);
  return p;
}
/// CRC of a + b from crc(a), crc(b) and |b|.
inline uint32_t crc32c_combine(uint32_t crc_a, uint32_t crc_b, size_t len_b) {
  return crc_multmodp(crc_shift_op(len_b), crc_a) ^ crc_b;
}

inline uint32_t crc32c_sw(uint32_t crc, const void* data, size_t n) {
  return ~crc_raw_sw(~crc, static_cast<const uint8_t*>(data), n);
}

/// Splits [p, p + n) into three equal word-aligned lanes, runs `raw3` over
/// them at once, joins the three CRCs and finishes the tail with `raw1`.
template <class Raw3, class Raw1>
inline uint32_t crc32c_3way(uint32_t crc, const uint8_t* p, size_t n, Raw3&& raw3, Raw1&& raw1) {
  if (n < 3 * 256) return ~raw1(~crc, p, n);
  const size_t lane = (n / 3) & ~size_t(7);
  uint32_t a = ~crc, b = ~0u, c = ~0u;
  raw3(a, b, c, p, lane);
  a = ~a, b = ~b, c = ~c;  // three finished CRCs: (prior + lane 1), lane 2, lane 3
  uint32_t r = crc32c_combine(crc32c_combine(a, b, lane), c, lane);
  return ~raw1(~r, p + 3 * lane, n - 3 * lane);
}

#if defined(BPE_DISPATCH)
BPE_TARGET("sse4.2") inline uint32_t crc_raw_sse42(uint32_t c, const uint8_t* p, size_t n) {
  uint64_t x = c;
  for (; n >= 8; p += 8, n -= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    x = _mm_crc32_u64(x, w);
  }
  c = uint32_t(x);
  for (; n; --n) c = _mm_crc32_u8(c, *p++);
  return c;
}
BPE_TARGET("sse4.2")
inline void crc_raw3_sse42(uint32_t& a, uint32_t& b, uint32_t& c, const uint8_t* p, size_t lane) {
  uint64_t x = a, y = b, z = c;
  for (size_t i = 0; i < lane; i += 8) {
    uint64_t u, v, w;
    std::memcpy(&u, p + i, 8);
    std::memcpy(&v, p + lane + i, 8);
    std::memcpy(&w, p + 2 * lane + i, 8);
    x = _mm_crc32_u64(x, u);
    y = _mm_crc32_u64(y, v);
    z = _mm_crc32_u64(z, w);
  }
  a = uint32_t(x), b = uint32_t(y), c = uint32_t(z);
}
inline uint32_t crc32c_x86(uint32_t crc, const void* data, size_t n) {
  return crc32c_3way(crc, static_cast<const uint8_t*>(data), n, crc_raw3_sse42, crc_raw_sse42);
}
#endif

#if defined(BPE_NEON) && defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define DENSETOK_ARM_CRC 1
#define DENSETOK_CRC_TARGET __attribute__((target("+crc")))
DENSETOK_CRC_TARGET inline uint32_t crc_raw_arm(uint32_t c, const uint8_t* p, size_t n) {
  for (; n >= 8; p += 8, n -= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    c = __builtin_aarch64_crc32cx(c, w);
  }
  for (; n; --n) c = __builtin_aarch64_crc32cb(c, *p++);
  return c;
}
DENSETOK_CRC_TARGET
inline void crc_raw3_arm(uint32_t& a, uint32_t& b, uint32_t& c, const uint8_t* p, size_t lane) {
  uint32_t x = a, y = b, z = c;
  for (size_t i = 0; i < lane; i += 8) {
    uint64_t u, v, w;
    std::memcpy(&u, p + i, 8);
    std::memcpy(&v, p + lane + i, 8);
    std::memcpy(&w, p + 2 * lane + i, 8);
    x = __builtin_aarch64_crc32cx(x, u);
    y = __builtin_aarch64_crc32cx(y, v);
    z = __builtin_aarch64_crc32cx(z, w);
  }
  a = x, b = y, c = z;
}
inline uint32_t crc32c_arm(uint32_t crc, const void* data, size_t n) {
  return crc32c_3way(crc, static_cast<const uint8_t*>(data), n, crc_raw3_arm, crc_raw_arm);
}
inline bool arm_has_crc() {
#if defined(__APPLE__)
  return true;
#elif defined(__linux__)
  return getauxval(AT_HWCAP) & (1ul << 7);  // HWCAP_CRC32
#else
  return false;
#endif
}
#endif

using CrcFn = uint32_t (*)(uint32_t, const void*, size_t);
/// Which CRC32C implementation is in use: "SSE4.2", "ARM CRC" or "software".
inline const char*& crc32c_impl_name() {
  static const char* name = "software";
  return name;
}
inline CrcFn& crc32c_fn() {
  static CrcFn f = [] {
#if defined(BPE_DISPATCH)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("sse4.2")) return crc32c_impl_name() = "SSE4.2", CrcFn(crc32c_x86);
#elif defined(DENSETOK_ARM_CRC)
    if (arm_has_crc()) return crc32c_impl_name() = "ARM CRC", CrcFn(crc32c_arm);
#endif
    return CrcFn(crc32c_sw);
  }();
  return f;
}
inline uint32_t crc32c(uint32_t crc, const void* data, size_t n) { return crc32c_fn()(crc, data, n); }

[[noreturn]] inline void corrupt(const char* what) {
  throw std::runtime_error(std::string("Corrupt densetok stream: ") + what);
}

// ---------------------------------------------------------------- (s,c)-dense code
// Byte values below s are stoppers and end a codeword; the c = 256 - s others
// continue it. Rank r < s takes 1 byte, the next s*c ranks 2 bytes, and so on.
// (Brisaboa, Farina, Navarro et al., "(s,c)-Dense Code", 2003.)

struct DenseCode {
  uint32_t s = 128, c = 128;
  uint64_t W[7] = {};  // W[k] = number of ranks whose codeword has at most k bytes

  void init(uint32_t s_) {
    s = s_;
    c = 256 - s;
    W[0] = 0;
    uint64_t span = s;
    for (int k = 1; k < 7; ++k, span *= c) W[k] = W[k - 1] + span;
  }

  /// s minimizing total bytes for counts sorted by rank (most common first).
  static uint32_t best_s(const std::vector<uint64_t>& counts) {
    std::vector<uint64_t> cum(counts.size() + 1, 0);
    for (size_t i = 0; i < counts.size(); ++i) cum[i + 1] = cum[i] + counts[i];
    uint32_t best = 128;
    long double best_cost = -1;
    for (uint32_t s = 1; s < 256; ++s) {
      DenseCode d;
      d.init(s);
      if (d.W[6] < counts.size()) continue;
      long double cost = 0;
      for (int k = 1; k < 7; ++k) {
        const size_t lo = std::min<uint64_t>(d.W[k - 1], counts.size());
        const size_t hi = std::min<uint64_t>(d.W[k], counts.size());
        cost += (long double)k * (cum[hi] - cum[lo]);
      }
      if (best_cost < 0 || cost < best_cost) best_cost = cost, best = s;
    }
    return best;
  }

  /// Writes the codeword for rank r; returns its length (1-6).
  size_t encode(uint32_t r, uint8_t* out) const {
    if (r < s) {
      out[0] = uint8_t(r);
      return 1;
    }
    size_t k = 2;
    while (r >= W[k]) ++k;
    const uint64_t x = r - W[k - 1];
    uint64_t q = x / s;
    for (size_t d = k - 1; d-- > 0;) {
      out[d] = uint8_t(s + q % c);
      q /= c;
    }
    out[k - 1] = uint8_t(x % s);
    return k;
  }
};

// ---------------------------------------------------------------- rANS
// 64-bit states, 32-bit renormalization (after Fabian Giesen's public-domain rans64).

inline constexpr uint64_t kRansL = 1ull << 31;

struct RansModel {
  uint32_t bits = 16;
  std::vector<uint32_t> start, freq;  // by rank
  std::vector<uint32_t> slot_rank;    // 2^bits entries: slot -> rank
  struct Sym {
    uint32_t freq, start;
  };
  std::vector<Sym> sym;  // by rank: both fields in one load

  void build(const std::vector<uint64_t>& counts) {
    const size_t n = counts.size();
    bits = 12;
    while ((size_t(1) << bits) < n * 8 && bits < 24) ++bits;
    const uint64_t total_slots = uint64_t(1) << bits;
    // Every token gets at least one slot; the rest follow the counts.
    long double sum = 0;
    for (uint64_t c : counts) sum += (long double)c + 0.5L;
    freq.assign(n, 1);
    uint64_t used = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double share = ((long double)counts[i] + 0.5L) / sum * (long double)total_slots;
      freq[i] = uint32_t(std::max<long double>(1, std::floor(share)));
      used += freq[i];
    }
    // Hand out the remainder (or take back the excess) by largest share first.
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
    for (size_t k = 0; used < total_slots; k = (k + 1) % n) ++freq[order[k]], ++used;
    while (used > total_slots) {
      bool any = false;
      for (uint32_t i : order)
        if (used > total_slots && freq[i] > 1) --freq[i], --used, any = true;
      if (!any) throw std::runtime_error("rANS model: too many symbols for the table");
    }
    start.assign(n, 0);
    slot_rank.assign(total_slots, 0);
    uint32_t pos = 0;
    for (uint32_t i = 0; i < n; ++i) {
      start[i] = pos;
      std::fill(slot_rank.begin() + pos, slot_rank.begin() + pos + freq[i], i);
      pos += freq[i];
    }
    sym.resize(n);
    for (uint32_t i = 0; i < n; ++i) sym[i] = {freq[i], start[i]};
  }
};

inline void rans_put(uint64_t& x, uint32_t*& ptr, uint32_t start, uint32_t freq, uint32_t bits) {
  const uint64_t x_max = ((kRansL >> bits) << 32) * freq;
  if (x >= x_max) {
    *--ptr = uint32_t(x);
    x >>= 32;
  }
  x = ((x / freq) << bits) + (x % freq) + start;
}

/// Direct-mapped cache of encoded units that need more than one token (up to
/// 10 ids per 64-byte slot; a new entry overwrites the old), shared by every
/// thread in one cache domain (CPUs under one L3 and NUMA node: a whole Intel
/// client chip, one Xeon compute die under sub-NUMA clustering, one AMD CCX).
///
/// Why shared and L3-sized: the units that miss the whole-unit table are
/// mostly distinct words, far more of them than an L2-sized table holds; on a
/// 20 MB corpus a 1 MB per-thread table missed 49% of them on every pass,
/// while 16 MB missed 25%. A cache hit costs about a quarter of a trie walk
/// even when it comes from L3 (the slot is prefetched a batch ahead), so the
/// table is sized from the L3. One copy per domain instead of one per thread
/// keeps that affordable, and threads warm it for each other.
///
/// Concurrency: each 64-byte slot is a seqlock. Word 2 holds a sequence
/// number (odd while being written) and the id count; readers check it before
/// and after copying, so a torn slot reads as a miss. A writer that finds the
/// slot being written skips it. Every word is accessed atomically (acquire
/// loads, release stores), so there is no data race; on x86 these are plain
/// moves, on ARM64 ldar/stlr.
class SharedUnitCache {
 public:
  static constexpr uint32_t kIds = 10;

  explicit SharedUnitCache(size_t bytes) {
    size_t n = 1;
    while (n * 2 * sizeof(Slot) <= bytes) n *= 2;
    const size_t total = n * sizeof(Slot);
    // Zeroed memory is an empty cache (no valid key is zero). On Linux it
    // comes from mmap: the OS zeroes pages on first touch, so creating a 32 MB
    // cache costs nothing up front and only the slots used are ever faulted in.
#if defined(__linux__)
    void* mem = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) throw std::bad_alloc();
#if defined(MADV_HUGEPAGE)
    if (total >= (size_t(2) << 20) && !std::getenv("DENSETOK_NO_HUGEPAGES")) madvise(mem, total, MADV_HUGEPAGE);
#endif
#else
    void* mem = std::aligned_alloc(64, total);
    if (!mem) throw std::bad_alloc();
    std::memset(mem, 0, total);
#endif
    slots_.reset(static_cast<Slot*>(mem));
    mask_ = n - 1;
  }
  ~SharedUnitCache() {
#if defined(__linux__)
    if (slots_) munmap(slots_.release(), (mask_ + 1) * sizeof(Slot));
#endif
  }
  SharedUnitCache(const SharedUnitCache&) = delete;
  SharedUnitCache& operator=(const SharedUnitCache&) = delete;
  size_t bytes() const { return (mask_ + 1) * sizeof(Slot); }

  void prefetch(uint64_t h) const { __builtin_prefetch(&slots_[index(h)]); }

  /// Copies the cached ids for `key` to `out` (room for kIds) and returns the
  /// count, or returns 0 when the key is absent or the slot is being written.
  uint32_t get(Key16 key, uint64_t h, uint32_t* out) const {
    Slot& s = slots_[index(h)];
    const uint64_t w2 = ref(s, 2).load(std::memory_order_acquire);
    // Acquire loads keep the second sequence read after the data reads; on
    // x86 they are plain moves. (No fences: ThreadSanitizer can't model them.)
    const uint64_t k0 = ref(s, 0).load(std::memory_order_acquire);
    const uint64_t k1 = ref(s, 1).load(std::memory_order_acquire);
    uint64_t d[5];
    for (int i = 0; i < 5; ++i) d[i] = ref(s, 3 + i).load(std::memory_order_acquire);
    const bool ok = !(w2 & 1) & (ref(s, 2).load(std::memory_order_relaxed) == w2) & (k0 == key.lo) & (k1 == key.hi);
    if (!ok) return 0;
    std::memcpy(out, d, sizeof d);
    return uint32_t(w2 >> 32);
  }

  /// Stores `n` ids (1 <= n <= kIds) for `key`, replacing the slot's entry.
  void put(Key16 key, uint64_t h, const uint32_t* ids, uint32_t n) {
    Slot& s = slots_[index(h)];
    uint64_t w2 = ref(s, 2).load(std::memory_order_relaxed);
    if ((w2 & 1) || !ref(s, 2).compare_exchange_strong(w2, w2 + 1, std::memory_order_relaxed)) return;
    // Release stores: a reader that sees any of them also sees the odd
    // sequence number stored before, so its second check fails.
    uint64_t d[5] = {};
    std::memcpy(d, ids, n * sizeof(uint32_t));
    ref(s, 0).store(key.lo, std::memory_order_release);
    ref(s, 1).store(key.hi, std::memory_order_release);
    for (int i = 0; i < 5; ++i) ref(s, 3 + i).store(d[i], std::memory_order_release);
    ref(s, 2).store(((w2 + 2) & 0xFFFFFFFFull) | uint64_t(n) << 32, std::memory_order_release);
  }

 private:
  struct alignas(64) Slot {
    uint64_t w[8];  // key lo, key hi, seq | n << 32, 10 ids; accessed through atomic_ref
  };
  static_assert(sizeof(Slot) == 64);
  static std::atomic_ref<uint64_t> ref(Slot& s, int i) { return std::atomic_ref<uint64_t>(s.w[i]); }
  struct Free {
    void operator()(Slot* p) const { std::free(p); }
  };
  size_t index(uint64_t h) const { return (h >> 32) & mask_; }
  std::unique_ptr<Slot[], Free> slots_;  // Linux: munmap'ed in the destructor instead
  size_t mask_ = 0;
};

/// One SharedUnitCache per cache domain, each allocated on first use there.
/// Size: an eighth of that domain's L3, 4 to 32 MB (16 MB if unknown);
/// DENSETOK_CACHE_KB sets it.
class UnitCaches {
 public:
  UnitCaches() : n_(size_t(bpe::detail::CpuTopology::get().domains)), once_(new std::once_flag[n_]), caches_(n_) {}

  SharedUnitCache& here() {
    const auto& topo = bpe::detail::CpuTopology::get();
    const size_t d = std::min(size_t(topo.domain_here()), n_ - 1);
    std::call_once(once_[d], [&] { caches_[d] = std::make_unique<SharedUnitCache>(size_for(topo.llc_size(int(d)))); });
    return *caches_[d];
  }
  static size_t size_for(size_t llc) {
    if (const char* kb = std::getenv("DENSETOK_CACHE_KB")) return std::max<size_t>(64, size_t(std::atoll(kb))) << 10;
    return llc ? std::clamp<size_t>(llc / 8, size_t(4) << 20, size_t(32) << 20) : size_t(16) << 20;
  }

 private:
  size_t n_;
  std::unique_ptr<std::once_flag[]> once_;
  std::vector<std::unique_ptr<SharedUnitCache>> caches_;
};

inline constexpr unsigned kBatch = 64;

/// One token for decoding, in 16 bytes: four per cache line, one load each.
/// Tokens of up to 12 bytes are stored inline, so writing one is a single
/// 16-byte load and store; longer tokens and special tokens keep their bytes
/// in the arena (offset in the first 4 bytes).
struct alignas(16) TokEntry {
  uint8_t bytes[12];
  uint16_t len;
  uint8_t flags;
  uint8_t pad;
  static constexpr uint8_t kSpecial = 1, kLong = 2, kSlow = kSpecial | kLong;  // not on the fast path
  static constexpr uint8_t kLeadSpace = 4, kTailSpace = 8;
  static constexpr size_t kInline = 12;
};
static_assert(sizeof(TokEntry) == 16);

using bpe::detail::parallel_for;
using bpe::detail::parallel_for_slots;
using bpe::detail::parallel_slots;
using bpe::detail::pool_threads;

/// A value on cache lines of its own, for results written by different threads.
template <class T>
struct alignas(bpe::detail::kNoFalseSharing) Padded {
  T v{};
};

/// Sets s.size() to n, leaving new bytes unwritten where the library allows
/// (C++23 resize_and_overwrite): the caller overwrites them anyway, and
/// zero-filling first doubles the memory writes.
inline void resize_uninit(std::string& s, size_t n) {
#if defined(__cpp_lib_string_resize_and_overwrite)
  s.resize_and_overwrite(n, [](char*, size_t k) { return k; });
#else
  s.resize(n);
#endif
}

/// Sizes s to n bytes. Large buffers are first marked for 2 MB pages (Linux
/// transparent huge pages in "madvise" mode), so filling them takes a few
/// hundred page faults instead of a few thousand and fewer TLB misses after.
inline void alloc_buffer(std::string& s, size_t n) {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && !defined(DENSETOK_NO_HUGEPAGES)
  if (n >= (size_t(8) << 20) && s.capacity() < n) {
    s.clear();
    s.reserve(n);
    const auto lo = (reinterpret_cast<uintptr_t>(s.data()) + (size_t(2) << 20) - 1) & ~((uintptr_t(2) << 20) - 1);
    const auto hi = (reinterpret_cast<uintptr_t>(s.data()) + n) & ~((uintptr_t(2) << 20) - 1);
    if (hi > lo) madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_HUGEPAGE);
  }
#endif
  resize_uninit(s, n);
}

/// Below this many bytes (or tokens x 4), work stays on the calling thread.
inline constexpr size_t kParallelMin = size_t(1) << 20;

/// Whether text can be split before position j (text[j] == ' ') without
/// changing any token: a single space between two ASCII non-space bytes.
/// In prefix mode the space is the next word's marker, which the dummy space
/// at the start of the second piece recreates; in suffix mode it is the
/// previous word's marker, which the dummy space at the end of the first
/// piece recreates. Neither word depends on anything beyond the space.
inline bool safe_split(std::string_view t, size_t j) {
  if (j == 0 || j + 1 >= t.size() || t[j] != ' ') return false;
  const auto a = uint8_t(t[j - 1]), b = uint8_t(t[j + 1]);
  return a < 0x80 && b < 0x80 && kAscii[a] != kS && kAscii[b] != kS;
}

// ---------------------------------------------------------------- Dense decoders
// Portable decoder (SSE2-only x86, no-SIMD builds, other CPUs): same chunk
// rule, one byte at a time without branches. Every byte stores a candidate
// value and the output position advances only on a stopper; a chunk that held
// a 3+ byte codeword is rolled back for the general loop.
inline uint32_t dense_decode_portable(const uint8_t*& q, const uint8_t* e, uint32_t t, uint32_t n, uint32_t* out,
                                      uint32_t s, uint32_t w1, uint32_t vocab) {
  uint32_t prev = 0;  // the byte before q; 0 (a stopper) at the start of the run
  while (q + 64 <= e && t + 64 <= n) {
    const uint32_t t0 = t, prev0 = prev;
    uint32_t longcw = 0, bad = 0;
    for (unsigned k = 0; k < 64; ++k) {
      const uint32_t b = q[k];
      const uint32_t stop = b < s, pc = prev >= s;
      const uint32_t val = b + ((0u - pc) & (w1 + (prev - s) * s));  // mask, not a branch
      out[t] = val;
      t += stop;
      bad |= stop & (val >= vocab);
      longcw |= pc & (1 - stop);
      prev = b;
    }
    if (longcw) {
      t = t0;  // leave this chunk to the general loop
      prev = prev0;
      break;
    }
    if (bad) corrupt("id out of range");
    q += 64;
  }
  // A codeword whose stopper lies beyond q starts again at its first byte.
  if (prev >= s) --q;
  return t;
}

// All SIMD decoders share one chunk algorithm for 1- and 2-byte codewords:
//   stop  = bytes below s (each ends a codeword); cont = the others
//   a chunk holding two adjacent continuers (a 3+ byte codeword) is left to
//   the scalar path; otherwise every value is computed at once as
//   value = byte + (previous byte continues ? W1 + (previous - s) * s : 0)
//   and the values at stop positions are packed into the output.
// Each decodes whole 64-byte chunks while q + 64 <= e and t + 72 <= n, stops
// at a codeword boundary and returns the new t.

/// Previous-byte vector source: bytes q-1 .. q+62, with a zero before the payload.
struct PrevBytes {
  alignas(64) uint8_t buf[80];
  const uint8_t* at(const uint8_t* q, const uint8_t* base) {
    if (q != base) return q - 1;
    buf[0] = 0;
    std::memcpy(buf + 1, q, 64);
    return buf;
  }
};

#if defined(BPE_X86)
/// 8-lane compress table: for an 8-bit mask, the indices of its set bits.
inline const uint32_t* compress8_table() {
  static const auto t = [] {
    std::array<uint32_t, 256 * 8> a{};
    for (unsigned m = 0; m < 256; ++m) {
      unsigned k = 0;
      for (unsigned b = 0; b < 8; ++b)
        if (m >> b & 1) a[m * 8 + k++] = b;
    }
    return a;
  }();
  return t.data();
}
#endif

#if defined(BPE_DISPATCH)
BPE_TARGET("avx2")
inline uint32_t dense_decode_avx2(const uint8_t*& q, const uint8_t* e, const uint8_t* base, uint32_t t, uint32_t n,
                                  uint32_t* out, uint32_t s, uint32_t w1, uint32_t vocab) {
  const __m256i s8 = _mm256_set1_epi8(char(s - 1));
  const __m256i s32 = _mm256_set1_epi32(int(s)), w1_32 = _mm256_set1_epi32(int(w1));
  const __m256i vmax = _mm256_set1_epi32(int(vocab - 1));
  const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const uint32_t* lut = compress8_table();
  PrevBytes prev;
  uint64_t carry = 0;
  while (q + 64 <= e && t + 72 <= n) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 32));
    // byte <= s-1 (unsigned): min(byte, s-1) == byte
    const uint64_t stop = uint64_t(uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(a, s8), a)))) |
                          uint64_t(uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(b, s8), b)))) << 32;
    const uint64_t cont = ~stop;
    const uint64_t prev_cont = (cont << 1) | carry;
    if (cont & prev_cont) break;
    const uint8_t* pq = prev.at(q, base);
    __m256i bad = _mm256_setzero_si256();
    for (unsigned g = 0; g < 8; ++g) {
      const __m256i cur = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 8 * g)));
      const __m256i prv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pq + 8 * g)));
      const __m256i pc = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int(prev_cont >> (8 * g) & 0xFF)), bit), bit);
      const __m256i hi = _mm256_add_epi32(w1_32, _mm256_mullo_epi32(_mm256_sub_epi32(prv, s32), s32));
      const __m256i val = _mm256_add_epi32(cur, _mm256_and_si256(pc, hi));
      const unsigned st = unsigned(stop >> (8 * g)) & 0xFF;
      const __m256i sel = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int(st)), bit), bit);
      // Out of range: val > vocab-1 (signed compare is fine: values stay below 2^31).
      bad = _mm256_or_si256(bad, _mm256_and_si256(sel, _mm256_cmpgt_epi32(val, vmax)));
      const __m256i perm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut + st * 8));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + t), _mm256_permutevar8x32_epi32(val, perm));
      t += uint32_t(std::popcount(st));
    }
    if (!_mm256_testz_si256(bad, bad)) corrupt("id out of range");
    carry = cont >> 63;
    q += 64;
  }
  q -= carry;
  return t;
}
#endif

#if defined(BPE_NEON)
inline uint32_t dense_decode_neon(const uint8_t*& q, const uint8_t* e, const uint8_t* base, uint32_t t, uint32_t n,
                                  uint32_t* out, uint32_t s, uint32_t w1, uint32_t vocab) {
  // 4-lane compress table: byte shuffles moving the set lanes of a 4-bit mask to the front.
  static const auto lut = [] {
    std::array<uint8_t, 16 * 16> a{};
    for (unsigned m = 0; m < 16; ++m) {
      unsigned k = 0;
      for (unsigned b = 0; b < 4; ++b)
        if (m >> b & 1) {
          for (unsigned j = 0; j < 4; ++j) a[m * 16 + k * 4 + j] = uint8_t(b * 4 + j);
          ++k;
        }
    }
    return a;
  }();
  const uint8x16_t vs = vdupq_n_u8(uint8_t(s));
  const uint32x4_t s32 = vdupq_n_u32(s), w1_32 = vdupq_n_u32(w1), vocab32 = vdupq_n_u32(vocab);
  const uint32x4_t bit = {1, 2, 4, 8};
  PrevBytes prev;
  uint64_t carry = 0;
  while (q + 64 <= e && t + 72 <= n) {
    uint8x16_t st8[4];
    for (unsigned k = 0; k < 4; ++k) st8[k] = vcltq_u8(vld1q_u8(q + 16 * k), vs);
    const uint64_t stop = bpe::detail::movemask64_neon(st8[0], st8[1], st8[2], st8[3]);
    const uint64_t cont = ~stop;
    const uint64_t prev_cont = (cont << 1) | carry;
    if (cont & prev_cont) break;
    const uint8_t* pq = prev.at(q, base);
    uint32x4_t bad = vdupq_n_u32(0);
    for (unsigned g = 0; g < 16; ++g) {
      const uint8_t* c4 = q + 4 * g;
      const uint8_t* p4 = pq + 4 * g;
      const uint32x4_t cur = {c4[0], c4[1], c4[2], c4[3]};
      const uint32x4_t prv = {p4[0], p4[1], p4[2], p4[3]};
      const uint32x4_t pc = vtstq_u32(vdupq_n_u32(uint32_t(prev_cont >> (4 * g)) & 0xF), bit);
      const uint32x4_t hi = vaddq_u32(w1_32, vmulq_u32(vsubq_u32(prv, s32), s32));
      const uint32x4_t val = vaddq_u32(cur, vandq_u32(pc, hi));
      const unsigned st = unsigned(stop >> (4 * g)) & 0xF;
      const uint32x4_t sel = vtstq_u32(vdupq_n_u32(st), bit);
      bad = vorrq_u32(bad, vandq_u32(sel, vcgeq_u32(val, vocab32)));
      const uint8x16_t packed = vqtbl1q_u8(vreinterpretq_u8_u32(val), vld1q_u8(lut.data() + st * 16));
      vst1q_u32(out + t, vreinterpretq_u32_u8(packed));
      t += uint32_t(std::popcount(st));
    }
    if (vmaxvq_u32(bad)) corrupt("id out of range");
    carry = cont >> 63;
    q += 64;
  }
  q -= carry;
  return t;
}
#endif

#if defined(BPE_DISPATCH)
/// Shuffle masks packing four 4-byte codewords of lengths l0..l3 (1-4 each),
/// indexed by (l0-1) | (l1-1) << 2 | (l2-1) << 4 | (l3-1) << 6, with the
/// packed byte count.
struct Pack4 {
  alignas(16) uint8_t mask[256][16];
  uint8_t bytes[256];
};
inline const Pack4& pack4_table() {
  static const Pack4 t = [] {
    Pack4 p{};
    for (unsigned idx = 0; idx < 256; ++idx) {
      unsigned k = 0;
      for (unsigned lane = 0; lane < 4; ++lane) {
        const unsigned len = ((idx >> (2 * lane)) & 3) + 1;
        for (unsigned b = 0; b < len; ++b) p.mask[idx][k++] = uint8_t(lane * 4 + b);
      }
      p.bytes[idx] = uint8_t(k);
      for (; k < 16; ++k) p.mask[idx][k] = 0x80;  // zero fill
    }
    return p;
  }();
  return t;
}

/// AVX2 dense encoder for CPUs without AVX-512 (Intel hybrid clients up to
/// Panther Lake): 8 ids per step. Codewords come from the table, lengths from
/// vector compares, and one byte shuffle per 4 ids packs their valid bytes.
/// Returns how many ids it encoded (a multiple of 8) and advances dst.
BPE_TARGET("avx2")
inline size_t dense_encode_avx2(const uint32_t* ids, size_t n, const uint32_t* code, uint32_t w1, uint32_t w2,
                                uint32_t w3, uint32_t vocab, uint8_t*& dst, bool& bad) {
  const Pack4& pk = pack4_table();
  const __m256i v1 = _mm256_set1_epi32(int(w1 - 1)), v2 = _mm256_set1_epi32(int(w2 - 1));
  const __m256i v3 = _mm256_set1_epi32(int(w3 - 1));
  const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
  const __m256i top = _mm256_set1_epi32(int(vocab - 1));
  __m256i seen = _mm256_setzero_si256();  // max id, unsigned
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids + i));
    seen = _mm256_max_epu32(seen, raw);
    const __m256i id = _mm256_min_epu32(raw, top);  // never gather outside the table
    const __m256i cw = _mm256_i32gather_epi32(reinterpret_cast<const int*>(code), id, 4);
    // len - 1 = (id >= w1) + (id >= w2) + (id >= w3); compares give -1 when true.
    __m256i l = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_cmpgt_epi32(id, v1));
    l = _mm256_sub_epi32(l, _mm256_cmpgt_epi32(id, v2));
    l = _mm256_sub_epi32(l, _mm256_cmpgt_epi32(id, v3));
    // Shuffle index per 4 lanes: OR of (len-1) << 2k across each 128-bit half.
    __m256i x = _mm256_sllv_epi32(l, shifts);
    x = _mm256_or_si256(x, _mm256_shuffle_epi32(x, 0xB1));
    x = _mm256_or_si256(x, _mm256_shuffle_epi32(x, 0x4E));
    const unsigned lo = unsigned(_mm256_extract_epi32(x, 0)), hi = unsigned(_mm256_extract_epi32(x, 4));
    const __m128i a = _mm_shuffle_epi8(_mm256_castsi256_si128(cw), _mm_load_si128(reinterpret_cast<const __m128i*>(pk.mask[lo])));
    const __m128i b = _mm_shuffle_epi8(_mm256_extracti128_si256(cw, 1), _mm_load_si128(reinterpret_cast<const __m128i*>(pk.mask[hi])));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), a);
    dst += pk.bytes[lo];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), b);
    dst += pk.bytes[hi];
  }
  alignas(32) uint32_t m[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(m), seen);
  for (uint32_t v : m) bad |= v >= vocab;
  return i;
}

/// AVX-512 VBMI2 dense encoder: 16 ids per step. Codewords (up to 4 bytes,
/// first byte lowest) are gathered from a table, lengths come from comparing
/// ids against the length boundaries, and one byte compress-store packs the
/// valid bytes. Returns how many ids it encoded (a multiple of 16) and
/// advances dst.
BPE_TARGET("avx512f,avx512bw,avx512vbmi2,bmi2")
inline size_t dense_encode_avx512(const uint32_t* ids, size_t n, const uint32_t* code, uint32_t w1, uint32_t w2,
                                  uint32_t w3, uint32_t vocab, uint8_t*& dst, bool& bad) {
  const __m512i v1 = _mm512_set1_epi32(int(w1)), v2 = _mm512_set1_epi32(int(w2)), v3 = _mm512_set1_epi32(int(w3));
  const __m512i one = _mm512_set1_epi32(1);
  // For a codeword of length L (1-4) in a 32-bit lane, keep its low L bytes.
  const __m512i len_bits = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xF, 0x7, 0x3, 0x1);
  const __m512i top = _mm512_set1_epi32(int(vocab - 1));
  __m512i seen = _mm512_setzero_si512();
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512i raw = _mm512_loadu_si512(ids + i);
    seen = _mm512_max_epu32(seen, raw);
    const __m512i id = _mm512_min_epu32(raw, top);  // never gather outside the table
    const __m512i cw = _mm512_i32gather_epi32(id, code, 4);
    __m512i len = _mm512_mask_add_epi32(one, _mm512_cmpge_epu32_mask(id, v1), one, one);
    len = _mm512_mask_add_epi32(len, _mm512_cmpge_epu32_mask(id, v2), len, one);
    len = _mm512_mask_add_epi32(len, _mm512_cmpge_epu32_mask(id, v3), len, one);
    // Per-lane byte masks (4 bits per lane), packed into a 64-bit mask.
    // Narrow to one byte per lane, then gather the 16 low nibbles with PEXT
    // (fast on Intel; on AMD before Zen 3 it is microcoded and slow).
    const __m128i nib = _mm512_cvtepi32_epi8(_mm512_permutexvar_epi32(_mm512_sub_epi32(len, one), len_bits));
    const uint64_t lo = uint64_t(_mm_cvtsi128_si64(nib)), hi = uint64_t(_mm_extract_epi64(nib, 1));
    const uint64_t mask = _pext_u64(lo, 0x0F0F0F0F0F0F0F0Full) | _pext_u64(hi, 0x0F0F0F0F0F0F0F0Full) << 32;
    _mm512_mask_compressstoreu_epi8(dst, mask, cw);
    dst += std::popcount(mask);
  }
  bad |= _mm512_reduce_max_epu32(seen) >= vocab;
  return i;
}

/// One 16-byte quarter of a chunk: token values for its stoppers, compress-stored.
template <int K>
BPE_TARGET("avx512f,avx512bw")
inline void dense_quarter_avx512(const __m512i& v, const __m512i& pv, uint64_t prev_cont, uint64_t stop,
                                 const __m512i& s32, const __m512i& w1_32, const __m512i& vocab32, uint32_t* out,
                                 uint32_t& t, uint64_t& bad) {
  const __m512i cur = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(v, K));
  const __m512i prv = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(pv, K));
  const __mmask16 pc = __mmask16(prev_cont >> (16 * K));
  const __mmask16 st = __mmask16(stop >> (16 * K));
  // value = byte + (previous byte continues ? W1 + (previous - s) * s : 0)
  const __m512i hi = _mm512_add_epi32(w1_32, _mm512_mullo_epi32(_mm512_sub_epi32(prv, s32), s32));
  const __m512i val = _mm512_mask_add_epi32(cur, pc, cur, hi);
  bad |= _mm512_mask_cmpge_epu32_mask(st, val, vocab32);
  _mm512_mask_compressstoreu_epi32(out + t, st, val);
  t += uint32_t(std::popcount(unsigned(st)));
}

/// AVX-512 dense decoder for 1- and 2-byte codewords, 64 input bytes per step.
/// Decodes whole chunks while q + 64 <= e and t + 64 <= n; stops at a codeword
/// boundary (or at a chunk holding a 3+ byte codeword) and returns the new t.
/// The caller's scalar loop handles what is left. base is the payload start.
BPE_TARGET("avx512f,avx512bw")
inline uint32_t dense_decode_avx512(const uint8_t*& q, const uint8_t* e, const uint8_t* base, uint32_t t, uint32_t n,
                                    uint32_t* out, uint32_t s, uint32_t w1, uint32_t vocab) {
  const __m512i vs = _mm512_set1_epi8(char(s));
  const __m512i s32 = _mm512_set1_epi32(int(s)), w1_32 = _mm512_set1_epi32(int(w1));
  const __m512i vocab32 = _mm512_set1_epi32(int(vocab));
  uint64_t carry = 0;  // 1 if the byte before q continues a codeword
  while (q + 64 <= e && t + 64 <= n) {
    const __m512i v = _mm512_loadu_si512(q);
    const uint64_t stop = _mm512_cmplt_epu8_mask(v, vs);
    const uint64_t cont = ~stop;
    const uint64_t prev_cont = (cont << 1) | carry;
    if (cont & prev_cont) break;  // a codeword of 3+ bytes: leave it to the scalar path
    // Previous byte of each position; lane 0 at the payload start is never used.
    const __m512i pv = _mm512_maskz_loadu_epi8(q == base ? ~1ull : ~0ull, q - 1);
    uint64_t bad = 0;
    // Four 16-byte quarters, widened to 32-bit lanes.
    dense_quarter_avx512<0>(v, pv, prev_cont, stop, s32, w1_32, vocab32, out, t, bad);
    dense_quarter_avx512<1>(v, pv, prev_cont, stop, s32, w1_32, vocab32, out, t, bad);
    dense_quarter_avx512<2>(v, pv, prev_cont, stop, s32, w1_32, vocab32, out, t, bad);
    dense_quarter_avx512<3>(v, pv, prev_cont, stop, s32, w1_32, vocab32, out, t, bad);
    if (bad) corrupt("id out of range");
    carry = cont >> 63;
    q += 64;
  }
  q -= carry;  // a codeword whose stopper is in the next chunk starts again there
  return t;
}
#endif

}  // namespace detail

class Tokenizer {
 public:
  Boundary boundary() const { return boundary_; }
  size_t vocab_size() const { return tok_len_.size(); }
  /// Codec::Dense parameter: ids below this take one byte.
  uint32_t dense_one_byte_ids() const { return dense_.s; }
  /// Training-corpus count of each id (ids are ordered by it).
  const std::vector<uint64_t>& counts() const { return counts_; }

  /// Trains a BPE vocabulary, then orders ids by greedy usage on the same corpus.
  template <class Docs>
    requires(!std::is_convertible_v<const Docs&, std::string_view> &&
             requires(const Docs& d) { std::string_view(*std::begin(d)); })
  static Tokenizer train(const Docs& docs, const TrainOptions& opt) {
    std::vector<std::string_view> views;
    for (const auto& d : docs) views.emplace_back(d);
    return train_views(views, opt);
  }
  static Tokenizer train(std::string_view text, const TrainOptions& opt) {
    return train_views(std::span<const std::string_view>(&text, 1), opt);
  }

  // ------------------------------------------------------------ ids

  std::vector<uint32_t> encode(std::string_view text, bool allow_special = true) const {
    std::vector<uint32_t> out;
    out.reserve(text.size() / 3 + 8);
    encode(text, out, allow_special);
    return out;
  }

  /// Same ids as encode(), using up to `threads` cores (0 = all) on large texts.
  /// The text is cut only where a cut cannot change any token (see safe_split).
  std::vector<uint32_t> encode_parallel(std::string_view text, unsigned threads = 0, bool allow_special = true) const {
    const unsigned t = threads ? threads : std::max(1u, detail::pool_threads());
    if (t <= 1 || text.size() < detail::kParallelMin) return encode(text, allow_special);
    // Pieces: [begin, end) of text, plus a special token id that follows (or none).
    struct Piece {
      size_t begin, end;
      uint32_t special;
    };
    std::vector<Piece> pieces;
    const size_t target = std::max(detail::kParallelMin / 2, text.size() / (size_t(t) * 4));
    auto add_part = [&](size_t begin, size_t end, uint32_t special) {
      while (end - begin > 2 * target) {
        size_t j = begin + target;
        const size_t limit = std::min(end - 1, j + target);
        while (j < limit && !detail::safe_split(text.substr(0, end), j)) ++j;
        if (j >= limit) break;  // no safe point nearby: keep the rest whole
        pieces.push_back({begin, j, detail::kNone});
        begin = j + 1;          // the space itself becomes a marker on one side
      }
      pieces.push_back({begin, end, special});
    };
    size_t pos = 0;
    for (;;) {
      uint32_t which = 0;
      const size_t at = allow_special ? specials_.find(text, pos, which) : std::string_view::npos;
      if (at == std::string_view::npos) {
        add_part(pos, text.size(), detail::kNone);
        break;
      }
      add_part(pos, at, special_rank_[which]);
      pos = at + special_text_[which].size();
    }
    std::vector<detail::Padded<std::vector<uint32_t>>> parts(pieces.size());
    detail::parallel_for(pieces.size(), t, [&](size_t i) {
      const Piece& p = pieces[i];
      auto& ids = parts[i].v;
      ids.reserve((p.end - p.begin) / 3 + 8);
      if (p.end > p.begin) encode_part(text.substr(p.begin, p.end - p.begin), ids, scratch());
      if (p.special != detail::kNone) ids.push_back(p.special);
    });
    size_t total = 0;
    for (const auto& p : parts) total += p.v.size();
    std::vector<uint32_t> out(total);
    std::vector<size_t> at(parts.size() + 1, 0);
    for (size_t i = 0; i < parts.size(); ++i) at[i + 1] = at[i] + parts[i].v.size();
    detail::parallel_for(parts.size(), t, [&](size_t i) { std::copy(parts[i].v.begin(), parts[i].v.end(), out.begin() + at[i]); });
    return out;
  }

  void encode(std::string_view text, std::vector<uint32_t>& out, bool allow_special = true) const {
    Scratch& sc = scratch();
    size_t pos = 0;
    for (;;) {
      uint32_t which = 0;
      const size_t at = allow_special ? specials_.find(text, pos, which) : std::string_view::npos;
      const size_t end = at == std::string_view::npos ? text.size() : at;
      if (end > pos) encode_part(text.substr(pos, end - pos), out, sc);
      if (at == std::string_view::npos) return;
      out.push_back(special_rank_[which]);
      pos = at + special_text_[which].size();
    }
  }

  /// Decodes ids to text; large inputs use up to `threads` cores (0 = all).
  /// A first pass finds each chunk's exact text size, then every chunk is
  /// written straight into its slice of the result.
  std::string decode(std::span<const uint32_t> ids, unsigned threads) const {
    const unsigned t = threads ? threads : std::max(1u, detail::pool_threads());
    if (t <= 1 || ids.size() * 4 < detail::kParallelMin) return decode(ids);
    const size_t chunks = size_t(t) * 4, per = (ids.size() + chunks - 1) / chunks;
    auto lo_of = [&](size_t c) { return std::min(ids.size(), c * per); };
    std::vector<detail::Padded<size_t>> sizes(chunks);
    detail::parallel_for(chunks, t, [&](size_t c) {
      check_ids(ids.subspan(lo_of(c), lo_of(c + 1) - lo_of(c)));  // before any table lookup
      sizes[c].v = text_size(ids, lo_of(c), lo_of(c + 1));
    });
    std::vector<size_t> at(chunks + 1, 0);
    for (size_t c = 0; c < chunks; ++c) at[c + 1] = at[c] + sizes[c].v;
    std::string out;
    detail::alloc_buffer(out, at[chunks]);
    detail::parallel_for(chunks, t, [&](size_t c) {
      const size_t lo = lo_of(c), hi = lo_of(c + 1);
      TextState st;
      st.seg_start = lo == 0 || is_special_[ids[lo - 1]];
      write_text<true>(ids.subspan(lo, hi - lo), out.data() + at[c], st, at[c + 1] - at[c]);
      // Segment end: decided from the token, since the bounded write never
      // stores a trailing space that falls past the chunk's exact size.
      if (lo < hi && (hi == ids.size() || is_special_[ids[hi]]) && boundary_ == Boundary::Suffix) {
        const uint32_t r = ids[hi - 1];
        if (!is_special_[r] && tok_len_[r] && arena_[tok_off_[r] + tok_len_[r] - 1] == ' ') --st.pos;
      }
      if (st.pos != at[c + 1] - at[c]) throw std::logic_error("densetok: chunk size mismatch");
    });
    return out;
  }

  /// Exact bytes decode() produces for ids[lo, hi) as part of the whole of `ids`:
  /// token lengths, minus the edge spaces dropped next to special tokens and
  /// at the ends.
  size_t text_size(std::span<const uint32_t> ids, size_t lo, size_t hi) const {
    using E = detail::TokEntry;
    const E* const tab = toks_.data();
    const bool prefix = boundary_ == Boundary::Prefix;
    // prefix: a segment's first token loses a leading space; suffix: its last loses a trailing one.
    auto first_space = [&](size_t i) { return (tab[ids[i]].flags & (E::kSpecial | E::kLeadSpace)) == E::kLeadSpace; };
    auto last_space = [&](size_t i) { return (tab[ids[i]].flags & (E::kSpecial | E::kTailSpace)) == E::kTailSpace; };
    size_t total = 0;
    for (size_t i = lo; i < hi; ++i) {
      const E& e = tab[ids[i]];
      total += e.len;
      if (e.flags & E::kSpecial) [[unlikely]] {
        if (prefix && i + 1 < hi) total -= first_space(i + 1);
        if (!prefix && i > lo) total -= last_space(i - 1);
      }
    }
    if (lo < hi) {
      if (prefix && (lo == 0 || (tab[ids[lo - 1]].flags & E::kSpecial))) total -= first_space(lo);
      if (!prefix && (hi == ids.size() || (tab[ids[hi]].flags & E::kSpecial))) total -= last_space(hi - 1);
    }
    return total;
  }


  std::string decode(std::span<const uint32_t> ids) const {
    check_ids(ids);  // a separate pass: it vectorizes, a fused one cannot
    std::string out;
    detail::alloc_buffer(out, text_bound(ids));
    TextState st;
    write_text(ids, out.data(), st);
    finish_segment(out.data(), st);
    out.resize(st.pos);
    return out;
  }

  /// Visible form of a token: "▁the" / "the</w>", raw bytes otherwise.
  std::string token_to_string(uint32_t id) const {
    if (id >= vocab_size()) throw std::out_of_range("Unknown token id " + std::to_string(id));
    if (is_special_[id]) return std::string(arena_.data() + tok_off_[id], tok_len_[id]);
    std::string s;
    for (uint32_t x : symbols_[id]) s += x == detail::kMarker ? std::string(marker_string()) : std::string(1, char(x));
    return s;
  }
  std::string_view marker_string() const { return boundary_ == Boundary::Prefix ? "▁" : "</w>"; }
  /// Base symbols of a non-special token (bytes, 256 = marker); empty for specials.
  const std::vector<uint32_t>& token_symbols(uint32_t id) const { return symbols_.at(id); }

  // ------------------------------------------------------------ compressed streams
  // Format v2 (all integers little-endian):
  //   header  "DTK2", codec byte, 3 zero bytes, u64 total tokens, u32 CRC32C of those 16 bytes
  //   blocks  u32 token count, u32 payload bytes, u32 CRC32C of (count, bytes, payload), payload
  // Any changed, missing or extra byte is reported as corruption (barring a
  // CRC32C collision, about 1 in 4 billion). Blocks are independent, so they
  // are checked and decoded in parallel. v1 streams ("DTK1", no checksums)
  // can still be read.
  // zstd_level applies to Codec::DenseZstd only.

  std::string compress(std::string_view text, Codec codec = Codec::Dense, bool allow_special = true,
                       int zstd_level = 3) const {
    return compress_ids(encode(text, allow_special), codec, zstd_level);
  }

  std::string compress(std::string_view text, Codec codec, bool allow_special, int zstd_level, unsigned threads) const {
    return compress_ids(encode_parallel(text, threads, allow_special), codec, zstd_level, threads);
  }

  /// Blocks are compressed in parallel on large inputs (threads: 0 = all cores, 1 = this thread).
  std::string compress_ids(std::span<const uint32_t> ids, Codec codec = Codec::Dense, int zstd_level = 3,
                           unsigned threads = 0) const {
    if (codec != Codec::Dense && codec != Codec::Rans && codec != Codec::DenseZstd)
      throw std::invalid_argument("Unknown codec");
#if !defined(DENSETOK_ZSTD)
    (void)zstd_level;
    if (codec == Codec::DenseZstd) throw std::invalid_argument("Codec::DenseZstd needs DENSETOK_ZSTD and libzstd");
#endif
    if (codec == Codec::Rans) check_ids(ids);  // the Dense encoder checks ids itself
    const size_t per_block = codec == Codec::DenseZstd ? detail::kZstdBlockTokens : detail::kBlockTokens;
    const size_t blocks = (ids.size() + per_block - 1) / per_block;
    std::vector<detail::Padded<std::string>> payload(blocks);
    detail::parallel_for(blocks, ids.size() * 4 < detail::kParallelMin ? 1 : threads, [&](size_t b) {
      const auto block = ids.subspan(b * per_block, std::min(per_block, ids.size() - b * per_block));
      std::string& out = payload[b].v;
      out.assign(12, '\0');  // block header: token count, payload bytes, CRC32C
      if (codec == Codec::Dense) {
        put_dense(block, out);
      } else if (codec == Codec::Rans) {
        put_rans(block, out);
      } else {
#if defined(DENSETOK_ZSTD)
        std::string dense;
        put_dense(block, dense);
        out.resize(12 + ZSTD_compressBound(dense.size()));
        const size_t zn = ZSTD_compress(out.data() + 12, out.size() - 12, dense.data(), dense.size(), zstd_level);
        if (ZSTD_isError(zn)) throw std::runtime_error(ZSTD_getErrorName(zn));
        out.resize(12 + zn);
#endif
      }
      const uint32_t count = uint32_t(block.size()), bytes = uint32_t(out.size() - 12);
      std::memcpy(out.data(), &count, 4);
      std::memcpy(out.data() + 4, &bytes, 4);
      const uint32_t crc = block_crc(out.data(), out.data() + 12, bytes);
      std::memcpy(out.data() + 8, &crc, 4);
    });
    // Stream header: magic, codec, 3 zero bytes, total tokens, CRC32C of the first 16 bytes.
    std::string out(detail::kMagic, 4);
    out += char(codec);
    out.append(3, '\0');
    detail::put_u64(out, ids.size());
    detail::put_u32(out, detail::crc32c(0, out.data(), 16));
    size_t size = out.size();
    for (const auto& p : payload) size += p.v.size();
    out.reserve(size);
    for (const auto& p : payload) out += p.v;
    return out;
  }

  /// Decodes a stream to text. Large streams use up to `threads` cores
  /// (0 = all): ids are decoded per block in parallel, then text in parallel.
  std::string decompress(std::string_view stream, unsigned threads = 0) const {
    const size_t n = stream_tokens(stream);
    if (threads != 1 && n * 4 >= detail::kParallelMin) return decompress_parallel(stream, threads);
    // Serial: one block of ids at a time, written straight into the result.
    std::string out, scratch;
    std::vector<uint32_t> ids;
    TextState st;
    for_each_block(stream, [&](Codec codec, uint32_t k, const char* p, const char* end) {
      ids.resize(k);
      if (codec == Codec::Dense) {
        read_dense_ids(k, p, end, ids.data());
      } else {
        uint32_t* o = ids.data();
        read_block(codec, k, p, end, scratch, [&](uint32_t r) { *o++ = r; });
      }
      const size_t need = st.pos + text_bound(ids);
      if (need > out.size()) out.resize(std::max(need, out.size() + out.size() / 2));
      write_text(ids, out.data(), st);
    });
    finish_segment(out.data(), st);
    out.resize(st.pos);
    return out;
  }

  /// Each block goes from bytes to text on its own thread. Blocks interact
  /// only through the edge spaces next to special tokens, so each records
  /// whether its first or last byte is such a space, and the join drops them.
  std::string decompress_parallel(std::string_view stream, unsigned threads) const {
    struct alignas(bpe::detail::kNoFalseSharing) Block {  // written by different threads
      Codec codec;
      uint32_t n;
      const char *p, *end;
      std::string text;
      size_t len = 0;
      uint32_t first = 0, last = 0;
      bool lead_space = false, tail_space = false;
    };
    const std::vector<BlockRef> refs = parse_stream(stream);
    std::vector<Block> blocks;
    for (const BlockRef& r : refs) blocks.push_back({r.codec, r.n, r.p, r.end, {}});
    const bool prefix = boundary_ == Boundary::Prefix;
    detail::parallel_for(blocks.size(), threads, [&](size_t i) {
      verify(refs[i]);
      Block& b = blocks[i];
      thread_local std::vector<uint32_t> ids;
      thread_local std::string scratch;
      ids.resize(b.n);
      if (b.codec == Codec::Dense) {
        read_dense_ids(b.n, b.p, b.end, ids.data());
      } else {
        uint32_t* o = ids.data();
        read_block(b.codec, b.n, b.p, b.end, scratch, [&](uint32_t r) { *o++ = r; });
      }
      b.text.resize(text_bound(ids));
      TextState st;
      st.seg_start = i == 0;  // other blocks: decided at the join
      write_text(ids, b.text.data(), st);
      b.len = st.pos;
      b.first = ids.front();
      b.last = ids.back();
      b.lead_space = prefix && i > 0 && !is_special_[b.first] && b.len && b.text[0] == ' ';
      b.tail_space = !prefix && !is_special_[b.last] && st.pos > st.seg_begin && b.text[b.len - 1] == ' ';
    });
    std::vector<size_t> at(blocks.size() + 1, 0);
    std::vector<size_t> skip(blocks.size(), 0), keep(blocks.size(), 0);
    for (size_t i = 0; i < blocks.size(); ++i) {
      const Block& b = blocks[i];
      skip[i] = b.lead_space && is_special_[blocks[i - 1].last];
      const bool seg_end = i + 1 == blocks.size() || is_special_[blocks[i + 1].first];
      keep[i] = b.len - skip[i] - (b.tail_space && seg_end);
      at[i + 1] = at[i] + keep[i];
    }
    std::string out(at.back(), '\0');
    detail::parallel_for(blocks.size(), threads, [&](size_t i) {
      std::memcpy(out.data() + at[i], blocks[i].text.data() + skip[i], keep[i]);
    });
    return out;
  }

  /// Decodes a stream to ids; blocks are decoded in parallel on large streams.
  std::vector<uint32_t> decompress_ids(std::string_view stream, unsigned threads = 0) const {
    struct Block {
      Codec codec;
      uint32_t n;
      const char *p, *end;
      size_t at;
    };
    const std::vector<BlockRef> refs = parse_stream(stream);
    std::vector<Block> blocks;
    size_t total = 0;
    for (const BlockRef& r : refs) {
      blocks.push_back({r.codec, r.n, r.p, r.end, total});
      total += r.n;
    }
    std::vector<uint32_t> ids(total);
    detail::parallel_for(blocks.size(), total * 4 < detail::kParallelMin ? 1 : threads, [&](size_t i) {
      verify(refs[i]);
      const Block& b = blocks[i];
      uint32_t* out = ids.data() + b.at;
      if (b.codec == Codec::Dense) {
        read_dense_ids(b.n, b.p, b.end, out);
      } else {
        thread_local std::string scratch;
        read_block(b.codec, b.n, b.p, b.end, scratch, [&](uint32_t r) { *out++ = r; });
      }
    });
    return ids;
  }

  /// Number of tokens in a stream, from its headers (block checksums are not read).
  static size_t stream_tokens(std::string_view stream) {
    size_t total = 0;
    parse_stream(stream, &total);
    return total;
  }

  /// Checks a whole stream (structure and every checksum) without decoding it.
  /// v1 streams have no checksums, so only their structure is checked.
  static void validate(std::string_view stream) { for_each_block(stream, [](Codec, uint32_t, const char*, const char*) {}); }

  // ------------------------------------------------------------ persistence

  std::string to_json() const {
    std::string o = "{\"format\":\"densetok\",\"version\":1,\"boundary\":\"";
    o += boundary_ == Boundary::Prefix ? "prefix" : "suffix";
    o += "\",\"vocab\":[";
    for (uint32_t id = 0; id < vocab_size(); ++id) {
      if (id) o += ',';
      if (is_special_[id]) {
        bpe::detail::json_string(o, std::string_view(arena_.data() + tok_off_[id], tok_len_[id]));
        continue;
      }
      o += '[';
      for (size_t k = 0; k < symbols_[id].size(); ++k) {
        if (k) o += ',';
        o += std::to_string(symbols_[id][k]);
      }
      o += ']';
    }
    o += "],\"counts\":[";
    for (size_t i = 0; i < counts_.size(); ++i) {
      if (i) o += ',';
      o += std::to_string(counts_[i]);
    }
    o += "]}";
    return o;
  }

  static Tokenizer from_json(std::string_view json) {
    bpe::detail::JsonReader r{json};
    Boundary boundary = Boundary::Prefix;
    std::vector<Entry> vocab;
    std::vector<uint64_t> counts;
    std::string format;
    uint64_t version = 0;
    r.expect('{');
    if (!r.eat('}')) {
      do {
        const std::string key = r.string();
        r.expect(':');
        if (key == "format") {
          format = r.string();
        } else if (key == "version") {
          version = r.number();
        } else if (key == "boundary") {
          const std::string b = r.string();
          if (b == "prefix") boundary = Boundary::Prefix;
          else if (b == "suffix") boundary = Boundary::Suffix;
          else r.fail("boundary must be \"prefix\" or \"suffix\"");
        } else if (key == "vocab") {
          r.expect('[');
          if (!r.eat(']')) {
            do {
              r.ws();
              Entry e;
              if (r.i < r.s.size() && r.s[r.i] == '"') {
                e.special = true;
                e.text = r.string();
              } else {
                r.expect('[');
                if (!r.eat(']')) {
                  do {
                    const uint64_t x = r.number();
                    if (x > detail::kMarker) r.fail("symbol out of range");
                    e.symbols.push_back(uint32_t(x));
                  } while (r.eat(','));
                  r.expect(']');
                }
              }
              vocab.push_back(std::move(e));
            } while (r.eat(','));
            r.expect(']');
          }
        } else if (key == "counts") {
          r.expect('[');
          if (!r.eat(']')) {
            do counts.push_back(r.number());
            while (r.eat(','));
            r.expect(']');
          }
        } else {
          r.skip_value();
        }
      } while (r.eat(','));
      r.expect('}');
    }
    if (format != "densetok" || version != 1) throw std::runtime_error("Not a densetok v1 file");
    return Tokenizer(boundary, std::move(vocab), std::move(counts));
  }

 private:
  struct Entry {
    bool special = false;
    std::string text;               // special tokens
    std::vector<uint32_t> symbols;  // others: bytes and the marker (256)
  };

  struct Scratch {
    detail::SegmentScratch seg;
    std::vector<uint32_t> sym;
    bpe::detail::UnitRef batch[detail::kBatch];
    detail::Key16 keys[detail::kBatch];
    uint64_t hashes[detail::kBatch];
  };

  Tokenizer(Boundary boundary, std::vector<Entry> vocab, std::vector<uint64_t> counts)
      : boundary_(boundary), counts_(std::move(counts)), instance_(bpe::detail::next_instance_id()) {
    const uint32_t n = uint32_t(vocab.size());
    if (counts_.size() != n) throw std::invalid_argument("counts and vocab differ in length");
    std::vector<uint32_t> single(detail::kMarker + 1, detail::kNone);
    symbols_.resize(n);
    std::vector<std::string> special_texts;
    std::vector<uint32_t> special_ids;
    for (uint32_t id = 0; id < n; ++id) {
      Entry& e = vocab[id];
      if (e.special) {
        if (e.text.empty()) throw std::invalid_argument("empty special token");
        special_texts.push_back(e.text);
        special_ids.push_back(id);
        continue;
      }
      if (e.symbols.empty()) throw std::invalid_argument("empty token");
      // A unit has at most one marker, at its front (prefix) or back (suffix).
      for (size_t k = 0; k < e.symbols.size(); ++k) {
        const bool edge = boundary == Boundary::Prefix ? k == 0 : k + 1 == e.symbols.size();
        if (e.symbols[k] == detail::kMarker && !edge) throw std::invalid_argument("marker inside a token");
      }
      if (e.symbols.size() == 1) single[e.symbols[0]] = id;
      symbols_[id] = std::move(e.symbols);
    }
    for (uint32_t x = 0; x <= detail::kMarker; ++x)
      if (single[x] == detail::kNone) throw std::invalid_argument("every byte and the marker must be tokens");

    // Ids are ordered by frequency, so special tokens can sit anywhere: flag them.
    is_special_.assign(n, 0);
    for (uint32_t id : special_ids) is_special_[id] = 1;

    // Bytes of every token, for decoding (the marker decodes as a space).
    tok_off_.resize(n);
    tok_len_.resize(n);
    for (uint32_t id = 0; id < n; ++id) {
      tok_off_[id] = uint32_t(arena_.size());
      if (is_special_[id]) {
        arena_ += vocab[id].text;
      } else {
        for (uint32_t x : symbols_[id]) arena_ += x == detail::kMarker ? ' ' : char(x);
      }
      tok_len_[id] = uint32_t(arena_.size() - tok_off_[id]);
      max_len_ = std::max(max_len_, tok_len_[id]);
    }
    arena_.append(64, '\0');
    toks_.resize(n);
    for (uint32_t id = 0; id < n; ++id) {
      detail::TokEntry& e = toks_[id];
      std::memset(&e, 0, sizeof e);
      const char* b = arena_.data() + tok_off_[id];
      e.len = uint16_t(tok_len_[id]);
      if (tok_len_[id] > 0xFFFF) throw std::invalid_argument("token longer than 65535 bytes");
      if (is_special_[id]) e.flags |= detail::TokEntry::kSpecial;
      if (e.len > detail::TokEntry::kInline || is_special_[id]) {
        e.flags |= detail::TokEntry::kLong;
        std::memcpy(e.bytes, &tok_off_[id], 4);
      } else {
        std::memcpy(e.bytes, b, e.len);
      }
      if (e.len && b[0] == ' ') e.flags |= detail::TokEntry::kLeadSpace;
      if (e.len && b[e.len - 1] == ' ') e.flags |= detail::TokEntry::kTailSpace;
    }

    // Trie for greedy longest-match, plus a direct table of whole short units.
    trie_tok_.push_back(detail::kNone);  // root
    std::vector<std::pair<detail::Key16, uint32_t>> whole;
    uint8_t bytes[detail::kShortUnit + 16];
    for (uint32_t id = 0; id < n; ++id) {
      if (is_special_[id]) continue;
      uint32_t node = 0;
      for (uint32_t x : symbols_[id]) {
        const uint64_t key = bpe::detail::pair_key(node, x);
        uint32_t child = trie_.find(key);
        if (child == detail::PairMap::kNone) {
          child = uint32_t(trie_tok_.size());
          trie_tok_.push_back(detail::kNone);
          trie_.find_or_insert(key, child);
        }
        node = child;
      }
      trie_tok_[node] = id;
      // Whole-unit table: tokens shaped like a unit of up to 15 bytes.
      const auto& sy = symbols_[id];
      const bool marked = boundary == Boundary::Prefix ? sy.front() == detail::kMarker : sy.back() == detail::kMarker;
      const size_t nb = sy.size() - (marked ? 1 : 0);
      if (nb == 0 || nb > detail::kShortUnit) continue;
      std::fill(std::begin(bytes), std::end(bytes), 0);
      const size_t first = marked && boundary == Boundary::Prefix ? 1 : 0;
      for (size_t k = 0; k < nb; ++k) bytes[k] = uint8_t(sy[first + k]);
      whole.emplace_back(detail::make_key16(bytes, nb, marked), id);
    }
    // Each child slot also carries the token ending at that child, so a trie
    // step reads one cache line.
    for (uint32_t id = 0; id < n; ++id) {
      if (is_special_[id]) continue;
      uint32_t node = 0;
      for (uint32_t x : symbols_[id]) {
        const uint64_t key = bpe::detail::pair_key(node, x);
        const uint32_t child = trie_.find(key);
        trie_.set_aux(key, trie_tok_[child]);
        node = child;
      }
    }
    // Depth-2 table: 16-bit node ids when the trie is small enough (half the
    // bytes, so it competes less for L2), 32-bit otherwise.
    constexpr size_t kW = detail::kMarker + 1;
    narrow_depth2_ = trie_tok_.size() < 0xFFFF;
    if (narrow_depth2_) depth2n_.assign(kW * kW, 0xFFFF);
    else depth2_.assign(kW * kW, detail::kNone);
    for (uint32_t x = 0; x <= detail::kMarker; ++x) {
      root_[x] = trie_.find(bpe::detail::pair_key(0, x));
      for (uint32_t y = 0; y <= detail::kMarker; ++y) {
        const uint32_t node = trie_.find(bpe::detail::pair_key(root_[x], y));
        if (narrow_depth2_) depth2n_[x * kW + y] = node == detail::kNone ? 0xFFFF : uint16_t(node);
        else depth2_[x * kW + y] = node;
      }
    }
    whole_.build(std::move(whole));

    special_text_ = special_texts;
    special_rank_ = special_ids;
    specials_ = detail::SpecialMatcher(special_texts);

    dense_.init(detail::DenseCode::best_s(counts_));
    // Codeword table for the branch-free and SIMD encoders (all codewords <= 4 bytes).
    dense_code_ok_ = dense_.W[4] >= n;
    if (dense_code_ok_) {
      dense_code_.resize(n);
      for (uint32_t id = 0; id < n; ++id) {
        uint8_t b[8] = {};
        dense_.encode(id, b);
        std::memcpy(&dense_code_[id], b, 4);
      }
    }
#if defined(BPE_DISPATCH)
    __builtin_cpu_init();
    vbmi2_ = __builtin_cpu_supports("avx512vbmi2") && __builtin_cpu_supports("bmi2");
#endif
    rans_.build(counts_);
  }

  /// Distinct units of a corpus (marker included, as greedy sees them) with
  /// their counts, plus how often each special token occurs.
  struct UnitCounts {
    std::vector<uint32_t> symbols;  // all units back to back
    std::vector<uint32_t> off, len;
    std::vector<uint64_t> freq;
    std::vector<uint64_t> special;  // by position in the special token list
  };

  static UnitCounts count_units(std::span<const std::string_view> docs, Boundary mode,
                                const std::vector<std::string>& specials, unsigned threads) {
    const detail::SpecialMatcher matcher(specials);
    const size_t chunks = (docs.size() + 7) / 8;
    const unsigned t = unsigned(detail::parallel_slots(chunks, threads));
    std::vector<detail::Padded<bpe::detail::UnitMap>> maps(t);
    std::vector<detail::Padded<std::vector<uint64_t>>> spec(t);
    std::vector<detail::Padded<bpe::detail::SegmentScratch>> scr(t);
    for (auto& v : spec) v.v.assign(specials.size(), 0);
    detail::parallel_for_slots(chunks, threads, [&](size_t c, size_t me) {
      bpe::detail::SegmentScratch& sc = scr[me].v;
      auto part = [&](std::string_view p) {
        if (p.empty()) return;
        bpe::detail::segment(p, mode, sc, [&](const uint8_t* u, size_t n, bool m) { ++maps[me].v.upsert(u, n, m); });
      };
      for (size_t d = c * 8; d < std::min(c * 8 + 8, docs.size()); ++d) {
        size_t pos = 0;
        for (uint32_t which = 0;;) {
          const size_t at = matcher.find(docs[d], pos, which);
          if (at == std::string_view::npos) {
            part(docs[d].substr(pos));
            break;
          }
          part(docs[d].substr(pos, at - pos));
          ++spec[me].v[which];
          pos = at + specials[which].size();
        }
      }
    });
    for (unsigned k = 1; k < t; ++k) {
      maps[k].v.for_each([&](const uint8_t* u, size_t n, bool m, uint64_t f) { maps[0].v.upsert(u, n, m) += f; });
      maps[k].v = bpe::detail::UnitMap();
    }
    UnitCounts uc;
    uc.special.assign(specials.size(), 0);
    for (const auto& v : spec)
      for (size_t i = 0; i < v.v.size(); ++i) uc.special[i] += v.v[i];
    maps[0].v.for_each([&](const uint8_t* u, size_t n, bool m, uint64_t f) {
      uc.off.push_back(uint32_t(uc.symbols.size()));
      if (m && mode == Boundary::Prefix) uc.symbols.push_back(detail::kMarker);
      uc.symbols.insert(uc.symbols.end(), u, u + n);
      if (m && mode == Boundary::Suffix) uc.symbols.push_back(detail::kMarker);
      uc.len.push_back(uint32_t(uc.symbols.size() - uc.off.back()));
      uc.freq.push_back(f);
    });
    return uc;
  }

  /// How often greedy encoding uses each token of this tokenizer on the
  /// counted corpus. With `loss`, also how many more tokens the corpus would
  /// need if each token were removed (re-encoding exactly the units that use it).
  std::vector<uint64_t> greedy_counts(const UnitCounts& uc, unsigned threads, std::vector<uint64_t>* loss = nullptr) const {
    const size_t n = vocab_size(), units = uc.freq.size();
    constexpr size_t kChunk = 4096;
    const size_t chunks = (units + kChunk - 1) / kChunk;
    const size_t t = detail::parallel_slots(chunks, threads);
    std::vector<std::vector<uint64_t>> local(t, std::vector<uint64_t>(n, 0)), local_loss;
    if (loss) local_loss.assign(t, std::vector<uint64_t>(n, 0));
    std::vector<detail::Padded<std::vector<uint32_t>>> idbuf(t);
    detail::parallel_for_slots(chunks, threads, [&](size_t ch, size_t me) {
      std::vector<uint64_t>& c = local[me];
      std::vector<uint32_t>& ids = idbuf[me].v;
      for (size_t u = ch * kChunk; u < std::min(units, ch * kChunk + kChunk); ++u) {
        const uint32_t* sym = uc.symbols.data() + uc.off[u];
        ids.clear();
        greedy(sym, uc.len[u], ids);
        for (uint32_t id : ids) c[id] += uc.freq[u];
        if (!loss) continue;
        for (size_t k = 0; k < ids.size(); ++k) {
          const uint32_t id = ids[k];
          if (symbols_[id].size() < 2 || std::find(ids.begin(), ids.begin() + k, id) != ids.begin() + k) continue;
          const size_t without = greedy_count_without(sym, uc.len[u], id);
          local_loss[me][id] += uc.freq[u] * (without - ids.size());
        }
      }
    });
    std::vector<uint64_t> counts(n, 0);
    for (const auto& c : local)
      for (size_t i = 0; i < n; ++i) counts[i] += c[i];
    for (uint32_t k = 0; k < special_rank_.size(); ++k) counts[special_rank_[k]] = uc.special[k];
    if (loss) {
      loss->assign(n, 0);
      for (const auto& c : local_loss)
        for (size_t i = 0; i < n; ++i) (*loss)[i] += c[i];
    }
    return counts;
  }

  /// Number of tokens greedy matching gives these symbols if token `banned` did not exist.
  size_t greedy_count_without(const uint32_t* sym, size_t n, uint32_t banned) const {
    size_t count = 0;
    for (size_t i = 0; i < n; ++count) {
      uint32_t node = root_[sym[i]];
      size_t best_len = 1;  // single symbols are never banned
      for (size_t j = i + 1; j < n; ++j) {
        uint32_t tok;
        node = trie_.find(bpe::detail::pair_key(node, sym[j]), tok);
        if (node == detail::PairMap::kNone) break;
        if (tok != detail::kNone && tok != banned) best_len = j - i + 1;
      }
      i += best_len;
    }
    return count;
  }

  static Tokenizer train_views(std::span<const std::string_view> docs, const TrainOptions& opt) {
    std::vector<std::string> specials;
    for (const auto& sp : opt.special_tokens)
      if (std::find(specials.begin(), specials.end(), sp) == specials.end()) specials.push_back(sp);
    const size_t fixed = detail::kMarker + 1 + specials.size();  // bytes, marker, specials: never pruned
    if (opt.vocab_size < fixed) throw std::invalid_argument("vocab_size is smaller than 257 + special tokens");
    const size_t target = opt.vocab_size;
    const double over = std::max(1.0, opt.overshoot);
    const size_t start = std::max(target, size_t(double(target - fixed) * over) + fixed);

    bpe::TrainOptions bo;
    bo.vocab_size = start;
    bo.boundary = opt.boundary;
    bo.special_tokens = specials;
    bo.threads = opt.threads;
    const bpe::Tokenizer base = bpe::Tokenizer::train(docs, bo);
    std::vector<Entry> vocab;
    for (auto& sy : base.token_symbols()) vocab.push_back(Entry{false, {}, std::move(sy)});
    for (const auto& sp : base.special_tokens()) vocab.push_back(Entry{true, sp, {}});

    const UnitCounts uc = count_units(docs, opt.boundary, specials, opt.threads);
    std::vector<uint64_t> counts, loss;
    for (;;) {
      const Tokenizer current(opt.boundary, vocab, std::vector<uint64_t>(vocab.size(), 0));
      counts = current.greedy_counts(uc, opt.threads, vocab.size() > target ? &loss : nullptr);
      if (opt.on_prune) {
        uint64_t total = 0;
        for (uint64_t c : counts) total += c;
        opt.on_prune(vocab.size(), total);
      }
      if (vocab.size() <= target) break;
      // Drop the tokens whose removal costs the fewest extra tokens: first
      // those greedy never picks (removing them changes nothing), then by
      // measured loss. Losses interact, so remove only part of the excess per
      // round and measure again.
      const size_t excess = vocab.size() - target;
      std::vector<uint32_t> cand;
      for (uint32_t id = 0; id < vocab.size(); ++id)
        if (!vocab[id].special && vocab[id].symbols.size() > 1) cand.push_back(id);
      std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
        return loss[a] != loss[b] ? loss[a] < loss[b] : a > b;  // ties: later BPE merges first
      });
      size_t zeros = 0;
      while (zeros < cand.size() && counts[cand[zeros]] == 0) ++zeros;
      const size_t drop = std::min(excess, std::max<size_t>({zeros, excess / 8, 32}));
      std::vector<uint8_t> gone(vocab.size(), 0);
      for (size_t k = 0; k < drop; ++k) gone[cand[k]] = 1;
      std::vector<Entry> kept;
      for (uint32_t id = 0; id < vocab.size(); ++id)
        if (!gone[id]) kept.push_back(std::move(vocab[id]));
      vocab = std::move(kept);
    }

    // Most used first; ties keep BPE order, so training stays deterministic.
    const size_t n = vocab.size();
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return counts[a] > counts[b]; });
    std::vector<Entry> ranked;
    std::vector<uint64_t> ranked_counts;
    for (uint32_t i : order) ranked.push_back(std::move(vocab[i])), ranked_counts.push_back(counts[i]);
    return Tokenizer(opt.boundary, std::move(ranked), std::move(ranked_counts));
  }

  Scratch& scratch() const {
    thread_local Scratch sc;
    return sc;
  }

  /// Encodes one special-free part. Units are buffered in batches of 64: all
  /// their table slots are hashed and prefetched first, then resolved, so the
  /// cache misses overlap instead of being paid one after another.
  void encode_part(std::string_view part, std::vector<uint32_t>& out, Scratch& sc) const {
    detail::SharedUnitCache& cache = caches_->here();
    bpe::detail::segment_batched(part, boundary_, sc.seg, sc.batch,
                                 [&](const uint8_t* base, unsigned k) { resolve_batch(base, k, out, sc, cache); });
  }

  void resolve_batch(const uint8_t* base, unsigned k, std::vector<uint32_t>& out, Scratch& sc,
                     detail::SharedUnitCache& cache) const {
    // Stage 1: keys and hashes, prefetch the whole-unit slot and the cache slot.
    for (unsigned i = 0; i < k; ++i) {
      const bpe::detail::UnitRef& u = sc.batch[i];
      if (u.len > detail::kShortUnit) continue;
      sc.keys[i] = detail::make_key16(base + u.off, u.len, u.marked);
      sc.hashes[i] = detail::hash_key16(sc.keys[i]);
      whole_.prefetch(sc.hashes[i]);
      cache.prefetch(sc.hashes[i]);
    }
    // Stage 2: resolve in order.
    out.reserve(out.size() + k);
    for (unsigned i = 0; i < k; ++i) {
      const bpe::detail::UnitRef& u = sc.batch[i];
      if (u.len > detail::kShortUnit) {
        greedy_unit(base + u.off, u.len, u.marked, out, sc);
        continue;
      }
      const uint32_t id = whole_.find_hashed(sc.keys[i], sc.hashes[i]);
      if (id != detail::WholeTokenMap::kNone) {
        out.push_back(id);
        continue;
      }
      uint32_t v[detail::SharedUnitCache::kIds];
      if (const uint32_t n = cache.get(sc.keys[i], sc.hashes[i], v)) {
        out.insert(out.end(), v, v + n);
        continue;
      }
      const size_t before = out.size();
      greedy_unit(base + u.off, u.len, u.marked, out, sc);
      const size_t got = out.size() - before;
      if (got <= detail::SharedUnitCache::kIds) cache.put(sc.keys[i], sc.hashes[i], out.data() + before, uint32_t(got));
    }
  }

  void greedy_unit(const uint8_t* p, size_t n, bool marked, std::vector<uint32_t>& out, Scratch& sc) const {
    auto& sym = sc.sym;
    sym.clear();
    const bool prefix = boundary_ == Boundary::Prefix;
    if (marked && prefix) sym.push_back(detail::kMarker);
    sym.insert(sym.end(), p, p + n);
    if (marked && !prefix) sym.push_back(detail::kMarker);
    greedy(sym.data(), sym.size(), out);
  }

  /// Greedy left-to-right longest match. Every single symbol is a token, so
  /// each step consumes at least one symbol.
  void greedy(const uint32_t* sym, size_t n, std::vector<uint32_t>& out) const {
    for (size_t i = 0; i < n;) {
      uint32_t node = root_[sym[i]];
      uint32_t best = trie_tok_[node];
      size_t best_len = 1;
      if (i + 1 < n) {
        // Depth 2 from a direct table; deeper levels from the hashed trie.
        node = depth2(sym[i], sym[i + 1]);
        if (node == detail::kNone) {
          out.push_back(best);
          i += 1;
          continue;
        }
        if (trie_tok_[node] != detail::kNone) best = trie_tok_[node], best_len = 2;
      }
      for (size_t j = i + 2; j < n; ++j) {
        uint32_t tok;
        node = trie_.find(bpe::detail::pair_key(node, sym[j]), tok);
        if (node == detail::PairMap::kNone) break;
        if (tok != detail::kNone) best = tok, best_len = j - i + 1;
      }
      out.push_back(best);
      i += best_len;
    }
  }

  /// Where a run of text writing stands: bytes written, where the current
  /// stretch between special tokens began, and whether the next token opens one.
  struct TextState {
    size_t pos = 0, seg_begin = 0;
    bool seg_start = true;
  };

  void check_ids(std::span<const uint32_t> ids) const {
    const uint32_t v = uint32_t(vocab_size());
    uint32_t bad = 0;
    for (const uint32_t id : ids) bad |= uint32_t(id >= v);  // no early exit: vectorizes
    if (bad)
      for (const uint32_t id : ids)
        if (id >= v) throw std::out_of_range("Unknown token id " + std::to_string(id));
  }

  /// Bytes write_text may touch for these ids: their lengths plus room for the
  /// last wide store.
  size_t text_bound(std::span<const uint32_t> ids) const {
    size_t total = 0;
    const uint32_t* len = tok_len_.data();
    for (const uint32_t id : ids) total += len[id];
    return total + 64;
  }

  /// Appends the text of ids at dst + st.pos. dst must have text_bound(ids)
  /// bytes free past st.pos, or, with `limit`, the bytes up to dst + limit
  /// (nothing at or past limit is written). Most tokens take one predictable branch and one
  /// wide store; special tokens and the first token of a stretch go to the
  /// rare path, which drops the edge space that encoding added.
  template <bool Bounded = false>
  void write_text(std::span<const uint32_t> ids, char* dst, TextState& st, size_t limit = SIZE_MAX) const {
    using E = detail::TokEntry;
    const E* const tab = toks_.data();
    const char* const arena = arena_.data();
    const bool prefix = boundary_ == Boundary::Prefix;
    size_t pos = st.pos, seg_begin = st.seg_begin;
    bool seg_start = st.seg_start;
    for (const uint32_t r : ids) {
      const E& e = tab[r];
      if (!((e.flags & E::kSlow) | seg_start)) [[likely]] {
        // Fast path: copy the whole entry; bytes past len are overwritten next.
        if (!Bounded || pos + 16 <= limit) [[likely]] {
          std::memcpy(dst + pos, &e, 16);
        } else {
          std::memcpy(dst + pos, e.bytes, limit > pos ? std::min<size_t>(e.len, limit - pos) : 0);
        }
        pos += e.len;
        continue;
      }
      // Special tokens, long tokens, and the first token of a stretch.
      const char* src = e.flags & E::kLong ? arena + detail::get_u32(reinterpret_cast<const char*>(e.bytes))
                                           : reinterpret_cast<const char*>(e.bytes);
      size_t n = e.len;
      if (e.flags & E::kSpecial) {
        if (!prefix && pos > seg_begin && dst[pos - 1] == ' ') --pos;
        if (!Bounded || pos + n <= limit) std::memcpy(dst + pos, src, n);
        else std::memcpy(dst + pos, src, limit > pos ? std::min(n, limit - pos) : 0);
        pos += n;
        seg_begin = pos;
        seg_start = true;
        continue;
      }
      if (seg_start) {
        seg_start = false;
        if (prefix && (e.flags & E::kLeadSpace)) ++src, --n;
      }
      if (!Bounded || pos + 32 <= limit) detail::copy_small(dst + pos, src, n);
      else std::memcpy(dst + pos, src, limit > pos ? std::min(n, limit - pos) : 0);
      pos += n;
    }
    st.pos = pos;
    st.seg_begin = seg_begin;
    st.seg_start = seg_start;
  }

  /// End of a stretch (before a special token, or at the end): suffix mode
  /// drops the trailing space that encoding added.
  void finish_segment(const char* dst, TextState& st) const {
    if (boundary_ == Boundary::Suffix && st.pos > st.seg_begin && dst[st.pos - 1] == ' ') --st.pos;
  }

  template <class F>
  void read_block(Codec codec, uint32_t n, const char* p, const char* end, std::string& scratch, F&& emit) const {
    thread_local std::vector<uint32_t> ids;
    if (codec == Codec::Dense) {
      ids.resize(n);
      read_dense_ids(n, p, end, ids.data());
      for (uint32_t i = 0; i < n; ++i) emit(ids[i]);
    } else if (codec == Codec::Rans) {
      read_rans(n, p, end, emit);
    } else {
#if defined(DENSETOK_ZSTD)
      const unsigned long long size = ZSTD_getFrameContentSize(p, size_t(end - p));
      if (size == ZSTD_CONTENTSIZE_ERROR || size == ZSTD_CONTENTSIZE_UNKNOWN || size > uint64_t(n) * 6)
        detail::corrupt("bad zstd frame");
      scratch.resize(size_t(size) + 64);
      thread_local std::unique_ptr<ZSTD_DCtx, size_t (*)(ZSTD_DCtx*)> dctx(ZSTD_createDCtx(), ZSTD_freeDCtx);
      const size_t got = ZSTD_decompressDCtx(dctx.get(), scratch.data(), size_t(size), p, size_t(end - p));
      if (ZSTD_isError(got) || got != size) detail::corrupt("zstd frame does not decode");
      ids.resize(n);
      read_dense_ids(n, scratch.data(), scratch.data() + got, ids.data());
      for (uint32_t i = 0; i < n; ++i) emit(ids[i]);
#else
      (void)scratch;
      detail::corrupt("stream uses Codec::DenseZstd; build with DENSETOK_ZSTD");
#endif
    }
  }

  /// CRC32C of a block: its 8-byte header (token count, payload bytes), then the payload.
  static uint32_t block_crc(const char* header, const char* payload, size_t bytes) {
    return detail::crc32c(detail::crc32c(0, header, 8), payload, bytes);
  }

  /// Appends the Dense code of `block` to out. Ids are validated on the way
  /// (out of range throws), so callers need no separate pass over them.
  void put_dense(std::span<const uint32_t> block, std::string& out) const {
    // Encode into a reused per-thread buffer: growing `out` by the worst case
    // (6 bytes per id) would zero-fill four times what is finally kept.
    thread_local std::vector<uint8_t> scratch;
    if (scratch.size() < block.size() * 6 + 64) scratch.resize(block.size() * 6 + 64);
    uint8_t* dst = scratch.data();
    const uint32_t vocab = uint32_t(vocab_size());
    bool bad = false;
    size_t i = 0;
    if (dense_code_ok_) {
      const uint32_t w1 = uint32_t(dense_.W[1]), w2 = uint32_t(dense_.W[2]), w3 = uint32_t(dense_.W[3]);
#if defined(BPE_DISPATCH)
      if (bpe::simd_level() == bpe::Simd::AVX512 && vbmi2_)
        i = detail::dense_encode_avx512(block.data(), block.size(), dense_code_.data(), w1, w2, w3, vocab, dst, bad);
      else if (bpe::simd_level() >= bpe::Simd::AVX2 && bpe::simd_level() != bpe::Simd::NEON)
        i = detail::dense_encode_avx2(block.data(), block.size(), dense_code_.data(), w1, w2, w3, vocab, dst, bad);
#endif
      // Branch-free: store the 4-byte table entry, advance by the codeword length.
      for (; i < block.size(); ++i) {
        const uint32_t r = block[i];
        bad |= r >= vocab;
        std::memcpy(dst, &dense_code_[r < vocab ? r : 0], 4);
        dst += 1 + (r >= w1) + (r >= w2) + (r >= w3);
      }
    } else {
      for (; i < block.size(); ++i) {
        bad |= block[i] >= vocab;
        dst += dense_.encode(block[i] < vocab ? block[i] : 0, dst);
      }
    }
    if (bad) check_ids(block);  // throws, naming the id
    out.append(reinterpret_cast<const char*>(scratch.data()), size_t(dst - scratch.data()));
  }

  /// Decodes a Dense payload into ids[0, n), with the AVX-512 kernel when available.
  void read_dense_ids(uint32_t n, const char* p, const char* end, uint32_t* ids) const {
    auto* q = reinterpret_cast<const uint8_t*>(p);
    auto* e = reinterpret_cast<const uint8_t*>(end);
    const uint32_t vocab = uint32_t(vocab_size());
    uint32_t t = 0;
    [[maybe_unused]] const bpe::Simd level = bpe::simd_level();
    [[maybe_unused]] const auto* base = reinterpret_cast<const uint8_t*>(p);
    const uint32_t s = dense_.s, w1 = uint32_t(dense_.W[1]);
    while (t < n) {
#if defined(BPE_DISPATCH)
      if (level == bpe::Simd::AVX512) t = detail::dense_decode_avx512(q, e, base, t, n, ids, s, w1, vocab);
      else if (level == bpe::Simd::AVX2) t = detail::dense_decode_avx2(q, e, base, t, n, ids, s, w1, vocab);
      else t = detail::dense_decode_portable(q, e, t, n, ids, s, w1, vocab);
#elif defined(BPE_NEON)
      if (level == bpe::Simd::NEON) t = detail::dense_decode_neon(q, e, base, t, n, ids, s, w1, vocab);
      else t = detail::dense_decode_portable(q, e, t, n, ids, s, w1, vocab);
#else
      t = detail::dense_decode_portable(q, e, t, n, ids, s, w1, vocab);
#endif
      if (t >= n) break;
      // General loop: the tail, and chunks with long codewords (then back to the fast path).
      const uint8_t* resume = q + 64;
      while (t < n && q < resume) {
        if (q >= e) detail::corrupt("dense block ends early");
        uint32_t b = *q++;
        uint64_t v = 0;
        size_t k = 1;
        while (b >= dense_.s) {
          if (q >= e || k >= 6) detail::corrupt("bad dense codeword");
          v = v * dense_.c + (b - dense_.s);
          b = *q++;
          ++k;
        }
        const uint64_t r = dense_.W[k - 1] + v * dense_.s + b;
        if (r >= vocab) detail::corrupt("id out of range");
        ids[t++] = uint32_t(r);
      }
      if (t < n && q >= e) detail::corrupt("dense block ends early");
    }
    if (q != e) detail::corrupt("dense block has trailing bytes");
  }

  void put_rans(std::span<const uint32_t> block, std::string& out) const {
    std::vector<uint32_t> buf(block.size() + 16);
    uint32_t* end = buf.data() + buf.size();
    uint32_t* ptr = end;
    uint64_t st[4] = {detail::kRansL, detail::kRansL, detail::kRansL, detail::kRansL};
    const uint32_t bits = rans_.bits;
    for (size_t i = block.size(); i-- > 0;) {
      const uint32_t r = block[i];
      detail::rans_put(st[i & 3], ptr, rans_.start[r], rans_.freq[r], bits);
    }
    for (int k = 3; k >= 0; --k) {
      ptr -= 2;
      ptr[0] = uint32_t(st[k]);
      ptr[1] = uint32_t(st[k] >> 32);
    }
    out.append(reinterpret_cast<const char*>(ptr), (end - ptr) * sizeof(uint32_t));
  }

  template <class F>
  void read_rans(uint32_t n, const char* p, const char* end, F&& emit) const {
    if ((end - p) % 4 || end - p < 32) detail::corrupt("bad rANS block size");
    const size_t words = size_t(end - p) / 4;
    std::vector<uint32_t> w(words + 1, 0);  // one spare word: renormalization always reads one
    std::memcpy(w.data(), p, words * 4);
    const uint32_t* ptr = w.data();
    const uint32_t* wend = ptr + words;
    uint64_t st[4];
    for (int k = 0; k < 4; ++k, ptr += 2) st[k] = ptr[0] | (uint64_t(ptr[1]) << 32);
    const uint32_t bits = rans_.bits;
    const uint64_t mask = (uint64_t(1) << bits) - 1;
    const uint32_t* slot_rank = rans_.slot_rank.data();
    const detail::RansModel::Sym* sym = rans_.sym.data();
    for (uint32_t t = 0; t < n; ++t) {
      uint64_t& x = st[t & 3];
      const uint32_t slot = uint32_t(x & mask);
      const uint32_t r = slot_rank[slot];
      x = sym[r].freq * (x >> bits) + slot - sym[r].start;
      // Branchless renormalization: always read the next word, consume it if needed.
      const bool refill = x < detail::kRansL;
      const uint64_t next = (x << 32) | *ptr;
      x = refill ? next : x;
      ptr += refill;
      if (ptr > wend) detail::corrupt("rANS block ends early");
      emit(r);
    }
    if (ptr != wend) detail::corrupt("rANS block has trailing words");
    for (uint64_t x : st)
      if (x != detail::kRansL) detail::corrupt("rANS final state mismatch");
  }

  /// One block of a stream, located but not yet checked.
  struct BlockRef {
    Codec codec;
    uint32_t n;
    const char *p, *end;  // payload
    const char* header;   // its 8-byte header (count, bytes); nullptr in v1 streams
    uint32_t crc;
  };

  /// Locates every block and checks the structure: header CRC, block bounds,
  /// token total. Block CRCs are checked by verify(), so parallel decoders can
  /// check each block on the thread that decodes it.
  static std::vector<BlockRef> parse_stream(std::string_view stream, size_t* total_out = nullptr) {
    if (stream.size() < 8) detail::corrupt("bad header");
    const bool v1 = std::memcmp(stream.data(), detail::kMagicV1, 4) == 0;
    if (!v1 && std::memcmp(stream.data(), detail::kMagic, 4) != 0) detail::corrupt("bad header");
    const Codec codec = Codec(uint8_t(stream[4]));
    if (codec != Codec::Dense && codec != Codec::Rans && codec != Codec::DenseZstd) detail::corrupt("unknown codec");
    size_t pos = 8, declared = 0;
    if (!v1) {
      if (stream.size() < 20 || detail::get_u32(stream.data() + 16) != detail::crc32c(0, stream.data(), 16))
        detail::corrupt("header checksum mismatch");
      declared = detail::get_u64(stream.data() + 8);
      pos = 20;
    }
    const size_t head = v1 ? 8 : 12;
    std::vector<BlockRef> blocks;
    size_t total = 0;
    while (pos < stream.size()) {
      if (stream.size() - pos < head) detail::corrupt("truncated block header");
      const char* h = stream.data() + pos;
      const uint32_t n = detail::get_u32(h), bytes = detail::get_u32(h + 4);
      pos += head;
      if (n == 0 || n > detail::kMaxBlockTokens || bytes > stream.size() - pos) detail::corrupt("bad block header");
      blocks.push_back({codec, n, stream.data() + pos, stream.data() + pos + bytes, v1 ? nullptr : h,
                        v1 ? 0 : detail::get_u32(h + 8)});
      total += n;
      pos += bytes;
    }
    if (!v1 && total != declared) detail::corrupt("token total does not match (blocks missing or added)");
    if (total_out) *total_out = total;
    return blocks;
  }

  static void verify(const BlockRef& b) {
    if (b.header && block_crc(b.header, b.p, size_t(b.end - b.p)) != b.crc) detail::corrupt("block checksum mismatch");
  }

  /// Calls f(codec, n, payload, end) for each block, after checking it.
  template <class F>
  static void for_each_block(std::string_view stream, F&& f) {
    for (const BlockRef& b : parse_stream(stream)) {
      verify(b);
      f(b.codec, b.n, b.p, b.end);
    }
  }

  Boundary boundary_ = Boundary::Prefix;
  std::vector<std::vector<uint32_t>> symbols_;  // id -> symbols (empty for specials)
  std::vector<uint8_t> is_special_;
  std::vector<uint64_t> counts_;
  std::vector<uint32_t> tok_off_, tok_len_;
  std::vector<detail::TokEntry> toks_;  // decode table, 16 bytes per token
  std::string arena_;
  uint32_t max_len_ = 0;
  bpe::detail::PairMap trie_;  // (node, symbol) -> child node
  std::vector<uint32_t> trie_tok_;  // node -> token id ending there, or kNone
  uint32_t root_[detail::kMarker + 1] = {};
  std::vector<uint32_t> depth2_;   // (first, second symbol) -> trie node, if !narrow_depth2_
  std::vector<uint16_t> depth2n_;  // the same with 16-bit nodes (0xFFFF = none)
  bool narrow_depth2_ = false;
  uint32_t depth2(uint32_t x, uint32_t y) const {
    const size_t i = x * (detail::kMarker + 1) + y;
    if (narrow_depth2_) [[likely]] {
      const uint32_t v = depth2n_[i];
      return v == 0xFFFF ? detail::kNone : v;
    }
    return depth2_[i];
  }
  detail::WholeTokenMap whole_;
  std::vector<std::string> special_text_;
  std::vector<uint32_t> special_rank_;
  detail::SpecialMatcher specials_;
  detail::DenseCode dense_;
  std::vector<uint32_t> dense_code_;  // id -> codeword bytes, first byte lowest
  bool dense_code_ok_ = false;
  bool vbmi2_ = false;
  detail::RansModel rans_;
  uint64_t instance_ = 0;
  // Shared by copies of this tokenizer (same vocabulary, same results).
  std::shared_ptr<detail::UnitCaches> caches_ = std::make_shared<detail::UnitCaches>();
};

}  // namespace densetok
