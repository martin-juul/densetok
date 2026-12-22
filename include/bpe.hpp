// Copyright 2026 Martin Juul Christiansen
// SPDX-License-Identifier: Apache-2.0

// bpe.hpp: byte-level BPE tokenizer with an explicit word-boundary token.
// Header-only C++20. Output matches bpe.ts exactly (same merges, ids and JSON).
//
// Id layout: 0-255 raw bytes, 256 the boundary marker, 257+ learned merges,
// then special tokens. The marker stands for the single space between words:
//   Boundary::Prefix (SentencePiece style): "▁the ▁fox"
//   Boundary::Suffix (Sennrich BPE style):  "the</w> fox</w>"
// Encoding adds one invisible space at the text edge so the first (prefix) or
// last (suffix) word gets a marker too; decoding removes it. Any byte string,
// including invalid UTF-8, round-trips exactly.
//
// SIMD: one binary carries every kernel its architecture can run and picks
// the best at startup: AVX-512BW, AVX2 or SSE2 on x86-64 (GCC/Clang; other
// compilers get SSE2), NEON on ARM64, scalar elsewhere. No -march flag needed.
// Define BPE_NO_SIMD to build scalar only.
//
// Build: header-only, no dependencies. g++/clang++ -std=c++20 -O3 -pthread.
// No -march flag is needed: AVX2 and AVX-512 kernels are compiled in either way.
//
// Thread safety: a Tokenizer is immutable after train()/from_json(). encode()
// may run on many threads at once; each thread keeps its own cache of units
// that are not a single token (at most ~16 MB per thread, then it resets).

#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#if !defined(BPE_NO_SIMD)
#if defined(__x86_64__) || defined(_M_X64) || (defined(__i386__) && defined(__SSE2__))
#define BPE_X86 1
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON)
#define BPE_NEON 1
#include <arm_neon.h>
#endif
#endif
// GCC and Clang can compile AVX2/AVX-512 kernels into a baseline x86-64 build
// and pick one at runtime. Other compilers get SSE2, which every x86-64 has.
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if defined(BPE_X86) && (defined(__GNUC__) || defined(__clang__))
#define BPE_DISPATCH 1
#define BPE_TARGET(x) __attribute__((target(x)))
#else
#define BPE_TARGET(x)
#endif

namespace bpe {

enum class Boundary : uint8_t { Prefix, Suffix };

inline constexpr uint32_t kBoundaryId = 256;

/// Instruction sets with their own kernels. One binary carries all that its
/// target architecture can run and uses the best one the CPU supports.
enum class Simd : uint8_t { Scalar, SSE2, AVX2, AVX512, NEON };

inline const char* simd_name(Simd s) {
  switch (s) {
    case Simd::SSE2: return "SSE2";
    case Simd::AVX2: return "AVX2";
    case Simd::AVX512: return "AVX-512";
    case Simd::NEON: return "NEON";
    default: return "scalar";
  }
}

struct TrainOptions {
  /// Final vocabulary size, including 256 bytes, the marker and special tokens.
  size_t vocab_size = 0;
  Boundary boundary = Boundary::Prefix;
  /// Strings like "<|endoftext|>" that always map to a single id.
  std::vector<std::string> special_tokens;
  /// Stop early once the best pair occurs fewer than this many times.
  uint64_t min_frequency = 2;
  /// Threads for counting the corpus. 0 = all cores. Merging is sequential.
  unsigned threads = 0;
  std::function<void(size_t done, size_t total)> on_progress;
};

namespace detail {

inline constexpr uint32_t kFirstMergeId = 257;
inline constexpr size_t kPad = 64;  // readable zero bytes after every SIMD-scanned buffer
enum : uint8_t { kL = 0, kN = 1, kS = 2, kO = 3 };

// Unicode classes for the pre-tokenizer. Generated from Node v22.24.0 (Unicode 17.0) regex classes.
// Entry = (first code point << 2) | class; class 0=L 1=N 2=space 3=other.
inline constexpr uint32_t kUnicodeRanges[1627] = {0x3,0x26,0x3b,0x82,0x87,0xc1,0xeb,0x104,0x16f,0x184,0x1ef,0x282,0x287,0x2a8,0x2af,0x2c9,0x2d3,0x2d4,0x2db,0x2e5,0x2e8,0x2ef,0x2f1,0x2ff,0x300,0x35f,0x360,0x3df,0x3e0,0xb0b,0xb18,0xb4b,0xb80,0xb97,0xbb0,0xbb7,0xbb8,0xbbf,0xdc0,0xdd7,0xdd8,0xde3,0xde8,0xdfb,0xdfc,0xe03,0xe18,0xe1f,0xe20,0xe2f,0xe30,0xe37,0xe38,0xe8b,0xe8c,0xfdb,0xfdc,0x120b,0x1228,0x14c3,0x14c4,0x155f,0x1564,0x156b,0x1580,0x1627,0x1740,0x17af,0x17bc,0x17cf,0x1880,0x192f,0x1981,0x19ab,0x19b8,0x19c3,0x19c4,0x1b53,0x1b54,0x1b5b,0x1b94,0x1b9f,0x1bb8,0x1bc1,0x1be8,0x1bf7,0x1bfc,0x1c03,0x1c40,0x1c47,0x1c48,0x1cc3,0x1d34,0x1e9b,0x1ec4,0x1ecb,0x1f01,0x1f28,0x1faf,0x1fd0,0x1fdb,0x1fe8,0x1fef,0x2000,0x205b,0x2068,0x206f,0x2090,0x2097,0x20a0,0x20a7,0x2100,0x2167,0x2180,0x21af,0x21c0,0x2223,0x2224,0x2243,0x2280,0x232b,0x2410,0x24eb,0x24f4,0x24fb,0x2540,0x2547,0x2560,0x258b,0x2599,0x25c3,0x25c4,0x2607,0x2614,0x2637,0x263c,0x2647,0x264c,0x26a7,0x26a8,0x26c7,0x26c8,0x26cf,0x26d8,0x26eb,0x26f4,0x26fb,0x2738,0x273f,0x2770,0x277b,0x277c,0x278b,0x2799,0x27c0,0x27cb,0x27d1,0x27eb,0x27f0,0x27f7,0x2814,0x282f,0x283c,0x2847,0x284c,0x28a7,0x28a8,0x28c7,0x28c8,0x28d3,0x28d4,0x28df,0x28e0,0x28eb,0x2964,0x2977,0x2978,0x297f,0x2999,0x29c3,0x29c8,0x29d7,0x2a14,0x2a3b,0x2a3c,0x2a4b,0x2a4c,0x2aa7,0x2aa8,0x2ac7,0x2ac8,0x2ad3,0x2ad4,0x2aeb,0x2af4,0x2afb,0x2b40,0x2b47,0x2b80,0x2b8b,0x2b99,0x2bc3,0x2be4,0x2beb,0x2c14,0x2c37,0x2c3c,0x2c47,0x2c4c,0x2ca7,0x2ca8,0x2cc7,0x2cc8,0x2cd3,0x2cd4,0x2ceb,0x2cf4,0x2cfb,0x2d70,0x2d7b,0x2d7c,0x2d8b,0x2d99,0x2dc3,0x2dc4,0x2dc9,0x2de3,0x2e0c,0x2e13,0x2e14,0x2e2f,0x2e38,0x2e47,0x2e48,0x2e5b,0x2e64,0x2e6f,0x2e70,0x2e77,0x2e78,0x2e83,0x2e8c,0x2e97,0x2ea0,0x2eaf,0x2eb8,0x2eeb,0x2f40,0x2f47,0x2f99,0x2fcf,0x3014,0x3037,0x3038,0x3047,0x3048,0x30a7,0x30a8,0x30eb,0x30f4,0x30fb,0x3160,0x316f,0x3170,0x317b,0x3180,0x318b,0x3199,0x31c3,0x31e1,0x31ff,0x3200,0x3207,0x3214,0x3237,0x3238,0x3247,0x3248,0x32a7,0x32a8,0x32d3,0x32d4,0x32eb,0x32f4,0x32fb,0x3370,0x337f,0x3380,0x338b,0x3399,0x33c3,0x33c4,0x33cf,0x3410,0x3437,0x3438,0x3447,0x3448,0x34ef,0x34f4,0x34fb,0x3538,0x353f,0x3550,0x355f,0x3561,0x357c,0x358b,0x3599,0x35e7,0x35e8,0x3603,0x3614,0x365f,0x3668,0x36cb,0x36cc,0x36f3,0x36f4,0x36fb,0x3700,0x371f,0x3799,0x37c3,0x3804,0x38c7,0x38c8,0x38d3,0x3900,0x391f,0x3941,0x396b,0x3a04,0x3a0f,0x3a10,0x3a17,0x3a18,0x3a2f,0x3a30,0x3a93,0x3a94,0x3a9b,0x3a9c,0x3ac7,0x3ac8,0x3ad3,0x3af4,0x3afb,0x3b00,0x3b17,0x3b18,0x3b1f,0x3b41,0x3b6b,0x3b70,0x3b83,0x3c00,0x3c07,0x3c81,0x3cd3,0x3d00,0x3d23,0x3d24,0x3db7,0x3e20,0x3e37,0x4000,0x40af,0x40fc,0x4101,0x412b,0x4140,0x415b,0x4168,0x417b,0x4184,0x418b,0x4194,0x419f,0x41b8,0x41c7,0x41d4,0x420b,0x4238,0x423f,0x4241,0x426b,0x4280,0x431b,0x431c,0x4323,0x4334,0x433b,0x4340,0x43ef,0x43f0,0x4927,0x4928,0x493b,0x4940,0x495f,0x4960,0x4967,0x4968,0x497b,0x4980,0x4a27,0x4a28,0x4a3b,0x4a40,0x4ac7,0x4ac8,0x4adb,0x4ae0,0x4aff,0x4b00,0x4b07,0x4b08,0x4b1b,0x4b20,0x4b5f,0x4b60,0x4c47,0x4c48,0x4c5b,0x4c60,0x4d6f,0x4da5,0x4df7,0x4e00,0x4e43,0x4e80,0x4fdb,0x4fe0,0x4ffb,0x5004,0x59b7,0x59bc,0x5a02,0x5a04,0x5a6f,0x5a80,0x5baf,0x5bb9,0x5bc4,0x5be7,0x5c00,0x5c4b,0x5c7c,0x5ccb,0x5d00,0x5d4b,0x5d80,0x5db7,0x5db8,0x5dc7,0x5e00,0x5ed3,0x5f5c,0x5f63,0x5f70,0x5f77,0x5f81,0x5fab,0x5fc1,0x5feb,0x6041,0x606b,0x6080,0x61e7,0x6200,0x6217,0x621c,0x62a7,0x62a8,0x62af,0x62c0,0x63db,0x6400,0x647f,0x6519,0x6540,0x65bb,0x65c0,0x65d7,0x6600,0x66b3,0x66c0,0x672b,0x6741,0x676f,0x6800,0x685f,0x6880,0x6957,0x6a01,0x6a2b,0x6a41,0x6a6b,0x6a9c,0x6aa3,0x6c14,0x6cd3,0x6d14,0x6d37,0x6d41,0x6d6b,0x6e0c,0x6e87,0x6eb8,0x6ec1,0x6ee8,0x6f9b,0x7000,0x7093,0x7101,0x712b,0x7134,0x7141,0x7168,0x71fb,0x7200,0x722f,0x7240,0x72ef,0x72f4,0x7303,0x73a4,0x73b7,0x73b8,0x73d3,0x73d4,0x73df,0x73e8,0x73ef,0x7400,0x7703,0x7800,0x7c5b,0x7c60,0x7c7b,0x7c80,0x7d1b,0x7d20,0x7d3b,0x7d40,0x7d63,0x7d64,0x7d6b,0x7d6c,0x7d73,0x7d74,0x7d7b,0x7d7c,0x7dfb,0x7e00,0x7ed7,0x7ed8,0x7ef7,0x7ef8,0x7eff,0x7f08,0x7f17,0x7f18,0x7f37,0x7f40,0x7f53,0x7f58,0x7f73,0x7f80,0x7fb7,0x7fc8,0x7fd7,0x7fd8,0x7ff7,0x8002,0x802f,0x80a2,0x80ab,0x80be,0x80c3,0x817e,0x8183,0x81c1,0x81c4,0x81cb,0x81d1,0x81eb,0x81fc,0x8201,0x822b,0x8240,0x8277,0x8408,0x840f,0x841c,0x8423,0x8428,0x8453,0x8454,0x845b,0x8464,0x847b,0x8490,0x8497,0x8498,0x849f,0x84a0,0x84a7,0x84a8,0x84bb,0x84bc,0x84eb,0x84f0,0x8503,0x8514,0x852b,0x8538,0x853f,0x8541,0x860c,0x8615,0x862b,0x9181,0x9273,0x93a9,0x9403,0x9dd9,0x9e53,0xb000,0xb397,0xb3ac,0xb3bf,0xb3c8,0xb3d3,0xb3f5,0xb3fb,0xb400,0xb49b,0xb49c,0xb4a3,0xb4b4,0xb4bb,0xb4c0,0xb5a3,0xb5bc,0xb5c3,0xb600,0xb65f,0xb680,0xb69f,0xb6a0,0xb6bf,0xb6c0,0xb6df,0xb6e0,0xb6ff,0xb700,0xb71f,0xb720,0xb73f,0xb740,0xb75f,0xb760,0xb77f,0xb8bc,0xb8c3,0xc002,0xc007,0xc014,0xc01d,0xc023,0xc085,0xc0ab,0xc0c4,0xc0db,0xc0e1,0xc0ec,0xc0f7,0xc104,0xc25f,0xc274,0xc283,0xc284,0xc3ef,0xc3f0,0xc403,0xc414,0xc4c3,0xc4c4,0xc63f,0xc649,0xc65b,0xc680,0xc703,0xc7c0,0xc803,0xc881,0xc8ab,0xc921,0xc943,0xc945,0xc983,0xca01,0xca2b,0xcac5,0xcb03,0xd000,0x13703,0x13800,0x29237,0x29340,0x293fb,0x29400,0x29837,0x29840,0x29881,0x298a8,0x298b3,0x29900,0x299bf,0x299fc,0x29a7b,0x29a80,0x29b99,0x29bc3,0x29c5c,0x29c83,0x29c88,0x29e27,0x29e2c,0x29f77,0x29fc4,0x2a00b,0x2a00c,0x2a01b,0x2a01c,0x2a02f,0x2a030,0x2a08f,0x2a0c1,0x2a0db,0x2a100,0x2a1d3,0x2a208,0x2a2d3,0x2a341,0x2a36b,0x2a3c8,0x2a3e3,0x2a3ec,0x2a3f3,0x2a3f4,0x2a3ff,0x2a401,0x2a428,0x2a49b,0x2a4c0,0x2a51f,0x2a580,0x2a5f7,0x2a610,0x2a6cf,0x2a73c,0x2a741,0x2a76b,0x2a780,0x2a797,0x2a798,0x2a7c1,0x2a7e8,0x2a7ff,0x2a800,0x2a8a7,0x2a900,0x2a90f,0x2a910,0x2a933,0x2a941,0x2a96b,0x2a980,0x2a9df,0x2a9e8,0x2a9ef,0x2a9f8,0x2aac3,0x2aac4,0x2aacb,0x2aad4,0x2aadf,0x2aae4,0x2aafb,0x2ab00,0x2ab07,0x2ab08,0x2ab0f,0x2ab6c,0x2ab7b,0x2ab80,0x2abaf,0x2abc8,0x2abd7,0x2ac04,0x2ac1f,0x2ac24,0x2ac3f,0x2ac44,0x2ac5f,0x2ac80,0x2ac9f,0x2aca0,0x2acbf,0x2acc0,0x2ad6f,0x2ad70,0x2adab,0x2adc0,0x2af8f,0x2afc1,0x2afeb,0x2b000,0x35e93,0x35ec0,0x35f1f,0x35f2c,0x35ff3,0x3e400,0x3e9bb,0x3e9c0,0x3eb6b,0x3ec00,0x3ec1f,0x3ec4c,0x3ec63,0x3ec74,0x3ec7b,0x3ec7c,0x3eca7,0x3eca8,0x3ecdf,0x3ece0,0x3ecf7,0x3ecf8,0x3ecff,0x3ed00,0x3ed0b,0x3ed0c,0x3ed17,0x3ed18,0x3eecb,0x3ef4c,0x3f4fb,0x3f540,0x3f643,0x3f648,0x3f723,0x3f7c0,0x3f7f3,0x3f9c0,0x3f9d7,0x3f9d8,0x3fbf7,0x3fbfe,0x3fc03,0x3fc41,0x3fc6b,0x3fc84,0x3fcef,0x3fd04,0x3fd6f,0x3fd98,0x3feff,0x3ff08,0x3ff23,0x3ff28,0x3ff43,0x3ff48,0x3ff63,0x3ff68,0x3ff77,0x40000,0x40033,0x40034,0x4009f,0x400a0,0x400ef,0x400f0,0x400fb,0x400fc,0x4013b,0x40140,0x4017b,0x40200,0x403ef,0x4041d,0x404d3,0x40501,0x405e7,0x40629,0x40633,0x40a00,0x40a77,0x40a80,0x40b47,0x40b85,0x40bf3,0x40c00,0x40c81,0x40c93,0x40cb4,0x40d05,0x40d08,0x40d29,0x40d2f,0x40d40,0x40ddb,0x40e00,0x40e7b,0x40e80,0x40f13,0x40f20,0x40f43,0x40f45,0x40f5b,0x41000,0x4127b,0x41281,0x412ab,0x412c0,0x41353,0x41360,0x413f3,0x41400,0x414a3,0x414c0,0x41593,0x415c0,0x415ef,0x415f0,0x4162f,0x41630,0x4164f,0x41650,0x4165b,0x4165c,0x4168b,0x4168c,0x416cb,0x416cc,0x416eb,0x416ec,0x416f7,0x41700,0x417d3,0x41800,0x41cdf,0x41d00,0x41d5b,0x41d80,0x41da3,0x41e00,0x41e1b,0x41e1c,0x41ec7,0x41ec8,0x41eef,0x42000,0x4201b,0x42020,0x42027,0x42028,0x420db,0x420dc,0x420e7,0x420f0,0x420f7,0x420fc,0x4215b,0x42161,0x42180,0x421df,0x421e5,0x42200,0x4227f,0x4229d,0x422c3,0x42380,0x423cf,0x423d0,0x423db,0x423ed,0x42400,0x42459,0x42473,0x42480,0x424eb,0x42500,0x4256b,0x42600,0x426e3,0x426f1,0x426f8,0x42701,0x42743,0x42749,0x42800,0x42807,0x42840,0x42853,0x42854,0x42863,0x42864,0x428db,0x42901,0x42927,0x42980,0x429f5,0x429ff,0x42a00,0x42a75,0x42a83,0x42b00,0x42b23,0x42b24,0x42b97,0x42bad,0x42bc3,0x42c00,0x42cdb,0x42d00,0x42d5b,0x42d61,0x42d80,0x42dcf,0x42de1,0x42e00,0x42e4b,0x42ea5,0x42ec3,0x43000,0x43127,0x43200,0x432cf,0x43300,0x433cf,0x433e9,0x43400,0x43493,0x434c1,0x434eb,0x43501,0x43528,0x4359b,0x435bc,0x4361b,0x43981,0x439ff,0x43a00,0x43aab,0x43ac0,0x43acb,0x43b08,0x43b23,0x43c00,0x43c75,0x43c9c,0x43ca3,0x43cc0,0x43d1b,0x43d45,0x43d57,0x43dc0,0x43e0b,0x43ec0,0x43f15,0x43f33,0x43f80,0x43fdf,0x4400c,0x440e3,0x44149,0x441c3,0x441c4,0x441cf,0x441d4,0x441db,0x4420c,0x442c3,0x44340,0x443a7,0x443c1,0x443eb,0x4440c,0x4449f,0x444d9,0x44503,0x44510,0x44517,0x4451c,0x44523,0x44540,0x445cf,0x445d8,0x445df,0x4460c,0x446cf,0x44704,0x44717,0x44741,0x44768,0x4476f,0x44770,0x44777,0x44785,0x447d7,0x44800,0x4484b,0x4484c,0x448b3,0x448fc,0x44907,0x44a00,0x44a1f,0x44a20,0x44a27,0x44a28,0x44a3b,0x44a3c,0x44a7b,0x44a7c,0x44aa7,0x44ac0,0x44b7f,0x44bc1,0x44beb,0x44c14,0x44c37,0x44c3c,0x44c47,0x44c4c,0x44ca7,0x44ca8,0x44cc7,0x44cc8,0x44cd3,0x44cd4,0x44ceb,0x44cf4,0x44cfb,0x44d40,0x44d47,0x44d74,0x44d8b,0x44e00,0x44e2b,0x44e2c,0x44e33,0x44e38,0x44e3f,0x44e40,0x44edb,0x44edc,0x44ee3,0x44f44,0x44f4b,0x44f4c,0x44f53,0x45000,0x450d7,0x4511c,0x4512f,0x45141,0x4516b,0x4517c,0x4518b,0x45200,0x452c3,0x45310,0x4531b,0x4531c,0x45323,0x45341,0x4536b,0x45600,0x456bf,0x45760,0x45773,0x45800,0x458c3,0x45910,0x45917,0x45941,0x4596b,0x45a00,0x45aaf,0x45ae0,0x45ae7,0x45b01,0x45b2b,0x45b41,0x45b93,0x45c00,0x45c6f,0x45cc1,0x45cf3,0x45d00,0x45d1f,0x46000,0x460b3,0x46280,0x46381,0x463cf,0x463fc,0x4641f,0x46424,0x4642b,0x46430,0x46453,0x46454,0x4645f,0x46460,0x464c3,0x464fc,0x46503,0x46504,0x4650b,0x46541,0x4656b,0x46680,0x466a3,0x466a8,0x46747,0x46784,0x4678b,0x4678c,0x46793,0x46800,0x46807,0x4682c,0x468cf,0x468e8,0x468ef,0x46940,0x46947,0x46970,0x46a2b,0x46a74,0x46a7b,0x46ac0,0x46be7,0x46f00,0x46f87,0x46fc1,0x46feb,0x47000,0x47027,0x47028,0x470bf,0x47100,0x47107,0x47141,0x471b7,0x471c8,0x47243,0x47400,0x4741f,0x47420,0x4742b,0x4742c,0x474c7,0x47518,0x4751f,0x47541,0x4756b,0x47580,0x4759b,0x4759c,0x475a7,0x475a8,0x4762b,0x47660,0x47667,0x47681,0x476ab,0x476c0,0x47773,0x47781,0x477ab,0x47b80,0x47bcf,0x47c08,0x47c0f,0x47c10,0x47c47,0x47c48,0x47cd3,0x47d41,0x47d6b,0x47ec0,0x47ec7,0x47f01,0x47f57,0x48000,0x48e6b,0x49001,0x491bf,0x49200,0x49513,0x4be40,0x4bfc7,0x4c000,0x4d0c3,0x4d104,0x4d11f,0x4d180,0x50fef,0x51000,0x5191f,0x58400,0x5847b,0x584c1,0x584eb,0x5a000,0x5a8e7,0x5a900,0x5a97f,0x5a981,0x5a9ab,0x5a9c0,0x5aaff,0x5ab01,0x5ab2b,0x5ab40,0x5abbb,0x5ac00,0x5acc3,0x5ad00,0x5ad13,0x5ad41,0x5ad6b,0x5ad6d,0x5ad8b,0x5ad8c,0x5ade3,0x5adf4,0x5ae43,0x5b500,0x5b5b7,0x5b5c1,0x5b5eb,0x5b900,0x5ba01,0x5ba5f,0x5ba80,0x5bae7,0x5baec,0x5bb53,0x5bc00,0x5bd2f,0x5bd40,0x5bd47,0x5be4c,0x5be83,0x5bf80,0x5bf8b,0x5bf8c,0x5bf93,0x5bfc8,0x5bfd1,0x5bfdf,0x5c000,0x6335b,0x633fc,0x6347f,0x63600,0x637cf,0x6bfc0,0x6bfd3,0x6bfd4,0x6bff3,0x6bff4,0x6bfff,0x6c000,0x6c48f,0x6c4c8,0x6c4cf,0x6c540,0x6c54f,0x6c554,0x6c55b,0x6c590,0x6c5a3,0x6c5c0,0x6cbf3,0x6f000,0x6f1af,0x6f1c0,0x6f1f7,0x6f200,0x6f227,0x6f240,0x6f26b,0x733c1,0x733eb,0x74b01,0x74b53,0x74b81,0x74bd3,0x74d81,0x74de7,0x75000,0x75157,0x75158,0x75277,0x75278,0x75283,0x75288,0x7528f,0x75294,0x7529f,0x752a4,0x752b7,0x752b8,0x752eb,0x752ec,0x752f3,0x752f4,0x75313,0x75314,0x7541b,0x7541c,0x7542f,0x75434,0x75457,0x75458,0x75477,0x75478,0x754eb,0x754ec,0x754ff,0x75500,0x75517,0x75518,0x7551f,0x75528,0x75547,0x75548,0x75a9b,0x75aa0,0x75b07,0x75b08,0x75b6f,0x75b70,0x75bef,0x75bf0,0x75c57,0x75c58,0x75cd7,0x75cd8,0x75d3f,0x75d40,0x75dbf,0x75dc0,0x75e27,0x75e28,0x75ea7,0x75ea8,0x75f0f,0x75f10,0x75f33,0x75f39,0x76003,0x77c00,0x77c7f,0x77c94,0x77caf,0x780c0,0x781bb,0x78400,0x784b7,0x784dc,0x784fb,0x78501,0x7852b,0x78538,0x7853f,0x78a40,0x78abb,0x78b00,0x78bb3,0x78bc1,0x78beb,0x79340,0x793b3,0x793c1,0x793eb,0x79740,0x797bb,0x797c0,0x797c5,0x797ef,0x79b00,0x79b7f,0x79b80,0x79b8f,0x79b90,0x79b9b,0x79b9c,0x79bbb,0x79bc0,0x79bd7,0x79bf8,0x79c03,0x79f80,0x79f9f,0x79fa0,0x79fb3,0x79fb4,0x79fbf,0x79fc0,0x79fff,0x7a000,0x7a317,0x7a31d,0x7a343,0x7a400,0x7a513,0x7a52c,0x7a533,0x7a541,0x7a56b,0x7b1c5,0x7b2b3,0x7b2b5,0x7b2c3,0x7b2c5,0x7b2d7,0x7b405,0x7b4bb,0x7b4bd,0x7b4fb,0x7b800,0x7b813,0x7b814,0x7b883,0x7b884,0x7b88f,0x7b890,0x7b897,0x7b89c,0x7b8a3,0x7b8a4,0x7b8cf,0x7b8d0,0x7b8e3,0x7b8e4,0x7b8eb,0x7b8ec,0x7b8f3,0x7b908,0x7b90f,0x7b91c,0x7b923,0x7b924,0x7b92b,0x7b92c,0x7b933,0x7b934,0x7b943,0x7b944,0x7b94f,0x7b950,0x7b957,0x7b95c,0x7b963,0x7b964,0x7b96b,0x7b96c,0x7b973,0x7b974,0x7b97b,0x7b97c,0x7b983,0x7b984,0x7b98f,0x7b990,0x7b997,0x7b99c,0x7b9af,0x7b9b0,0x7b9cf,0x7b9d0,0x7b9e3,0x7b9e4,0x7b9f7,0x7b9f8,0x7b9ff,0x7ba00,0x7ba2b,0x7ba2c,0x7ba73,0x7ba84,0x7ba93,0x7ba94,0x7baab,0x7baac,0x7baf3,0x7c401,0x7c437,0x7efc1,0x7efeb,0x80000,0xa9b83,0xa9c00,0xae07b,0xae080,0xb3abb,0xb3ac0,0xbaf87,0xbafc0,0xbb97b,0xbe000,0xbe87b,0xc0000,0xc4d2f,0xc4d40,0xcd1eb};

// ---------------------------------------------------------------- classes

constexpr uint8_t ascii_class(uint32_t c) {
  if ((c | 0x20) - 'a' < 26) return kL;
  if (c - '0' < 10) return kN;
  if (c == ' ' || c - 9 < 5) return kS;
  return kO;
}
inline constexpr auto kAscii = [] {
  std::array<uint8_t, 128> a{};
  for (uint32_t c = 0; c < 128; ++c) a[c] = ascii_class(c);
  return a;
}();

// The SIMD paths hardcode the ASCII classes; prove they match the generated table.
constexpr bool ascii_matches_table() {
  for (uint32_t c = 0; c < 128; ++c) {
    uint8_t t = kO;
    for (uint32_t e : kUnicodeRanges)
      if ((e >> 2) <= c) t = e & 3;
    if (t != ascii_class(c)) return false;
  }
  return true;
}
static_assert(ascii_matches_table(), "ASCII classes disagree with the Unicode table");

inline uint8_t unicode_class(uint32_t cp) {
  static const auto bmp = [] {
    std::array<uint8_t, 65536> t{};
    const size_t n = std::size(kUnicodeRanges);
    for (size_t i = 0; i < n; ++i) {
      uint32_t lo = kUnicodeRanges[i] >> 2;
      uint32_t hi = i + 1 < n ? kUnicodeRanges[i + 1] >> 2 : 0x110000;
      if (lo >= 65536) break;
      std::fill(t.begin() + lo, t.begin() + std::min<uint32_t>(hi, 65536), kUnicodeRanges[i] & 3);
    }
    return t;
  }();
  if (cp < 65536) return bmp[cp];
  auto it = std::upper_bound(std::begin(kUnicodeRanges), std::end(kUnicodeRanges), (cp << 2) | 3);
  return *(it - 1) & 3;
}

/// Decodes one UTF-8 sequence. Invalid bytes count as one "other" character.
/// p must be followed by at least 3 readable bytes (zero padding is fine).
inline uint32_t utf8_class(const uint8_t* p, uint8_t& cls) {
  const uint32_t b0 = p[0];
  uint32_t cp, len;
  if (b0 < 0x80) {
    cls = kAscii[b0];
    return 1;
  } else if (b0 >= 0xC2 && b0 <= 0xDF) {
    if ((p[1] & 0xC0) != 0x80) goto bad;
    cp = ((b0 & 0x1F) << 6) | (p[1] & 0x3F);
    len = 2;
  } else if (b0 >= 0xE0 && b0 <= 0xEF) {
    if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) goto bad;
    cp = ((b0 & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) goto bad;
    len = 3;
  } else if (b0 >= 0xF0 && b0 <= 0xF4) {
    if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) goto bad;
    cp = ((b0 & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
    if (cp < 0x10000 || cp > 0x10FFFF) goto bad;
    len = 4;
  } else {
    goto bad;
  }
  cls = unicode_class(cp);
  return len;
bad:
  cls = kO;
  return 1;
}

// ---------------------------------------------------------------- SIMD kernels
// Two kernels per instruction set:
//   classify64(p, m): masks over 64 bytes, bit k for byte p[k]:
//     m[0] ASCII letter, m[1] digit, m[2] whitespace, m[3] other ASCII, m[4] non-ASCII.
//   find_pair(w, i, n, a, b): first i with w[i] == a && w[i+1] == b, or n.

using Classify64Fn = void (*)(const uint8_t*, uint64_t*);
using FindPairFn = size_t (*)(const uint32_t*, size_t, size_t, uint32_t, uint32_t);

inline void classify64_scalar(const uint8_t* p, uint64_t* m) {
  m[0] = m[1] = m[2] = m[3] = m[4] = 0;
  for (unsigned k = 0; k < 64; ++k) m[p[k] < 0x80 ? kAscii[p[k]] : 4] |= 1ull << k;
}
inline size_t find_pair_scalar(const uint32_t* w, size_t i, size_t n, uint32_t a, uint32_t b) {
  for (; i + 1 < n; ++i)
    if (w[i] == a && w[i + 1] == b) return i;
  return n;
}

#if defined(BPE_X86)
// SSE2: four 16-byte steps. Unsigned x < k is min(x, k-1) == x.
inline __m128i lt_u8_128(__m128i x, int k) { return _mm_cmpeq_epi8(_mm_min_epu8(x, _mm_set1_epi8(char(k - 1))), x); }
inline void classify64_sse2(const uint8_t* p, uint64_t* m) {
  m[0] = m[1] = m[2] = m[3] = m[4] = 0;
  for (unsigned q = 0; q < 4; ++q) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * q));
    const __m128i letter = lt_u8_128(_mm_sub_epi8(_mm_or_si128(v, _mm_set1_epi8(0x20)), _mm_set1_epi8('a')), 26);
    const __m128i digit = lt_u8_128(_mm_sub_epi8(v, _mm_set1_epi8('0')), 10);
    const __m128i space = _mm_or_si128(_mm_cmpeq_epi8(v, _mm_set1_epi8(' ')), lt_u8_128(_mm_sub_epi8(v, _mm_set1_epi8(9)), 5));
    const uint64_t L = uint32_t(_mm_movemask_epi8(letter)), N = uint32_t(_mm_movemask_epi8(digit));
    const uint64_t S = uint32_t(_mm_movemask_epi8(space)), X = uint32_t(_mm_movemask_epi8(v));
    m[0] |= L << (16 * q);
    m[1] |= N << (16 * q);
    m[2] |= S << (16 * q);
    m[3] |= (~(L | N | S | X) & 0xFFFF) << (16 * q);
    m[4] |= X << (16 * q);
  }
}
inline size_t find_pair_sse2(const uint32_t* w, size_t i, size_t n, uint32_t a, uint32_t b) {
  const __m128i va = _mm_set1_epi32(int(a)), vb = _mm_set1_epi32(int(b));
  for (; i + 5 <= n; i += 4) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
    const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 1));
    const int m = _mm_movemask_ps(_mm_castsi128_ps(_mm_and_si128(_mm_cmpeq_epi32(x, va), _mm_cmpeq_epi32(y, vb))));
    if (m) return i + std::countr_zero(unsigned(m));
  }
  return find_pair_scalar(w, i, n, a, b);
}
#endif

#if defined(BPE_DISPATCH)
// AVX2: two 32-byte steps.
BPE_TARGET("avx2") inline __m256i lt_u8_256(__m256i x, int k) {
  return _mm256_cmpeq_epi8(_mm256_min_epu8(x, _mm256_set1_epi8(char(k - 1))), x);
}
BPE_TARGET("avx2") inline void classify64_avx2(const uint8_t* p, uint64_t* m) {
  m[0] = m[1] = m[2] = m[3] = m[4] = 0;
  for (unsigned h = 0; h < 2; ++h) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 * h));
    const __m256i letter = lt_u8_256(_mm256_sub_epi8(_mm256_or_si256(v, _mm256_set1_epi8(0x20)), _mm256_set1_epi8('a')), 26);
    const __m256i digit = lt_u8_256(_mm256_sub_epi8(v, _mm256_set1_epi8('0')), 10);
    const __m256i space =
        _mm256_or_si256(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(' ')), lt_u8_256(_mm256_sub_epi8(v, _mm256_set1_epi8(9)), 5));
    const uint64_t L = uint32_t(_mm256_movemask_epi8(letter)), N = uint32_t(_mm256_movemask_epi8(digit));
    const uint64_t S = uint32_t(_mm256_movemask_epi8(space)), X = uint32_t(_mm256_movemask_epi8(v));
    m[0] |= L << (32 * h);
    m[1] |= N << (32 * h);
    m[2] |= S << (32 * h);
    m[3] |= (~(L | N | S | X) & 0xFFFFFFFFull) << (32 * h);
    m[4] |= X << (32 * h);
  }
}
BPE_TARGET("avx2") inline size_t find_pair_avx2(const uint32_t* w, size_t i, size_t n, uint32_t a, uint32_t b) {
  const __m256i va = _mm256_set1_epi32(int(a)), vb = _mm256_set1_epi32(int(b));
  for (; i + 9 <= n; i += 8) {
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
    const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 1));
    const int m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpeq_epi32(x, va), _mm256_cmpeq_epi32(y, vb))));
    if (m) return i + std::countr_zero(unsigned(m));
  }
  return find_pair_scalar(w, i, n, a, b);
}

// AVX-512BW: one 64-byte step, compares straight into mask registers.
#define BPE_AVX512_TARGET BPE_TARGET("avx512f,avx512bw")
BPE_AVX512_TARGET inline void classify64_avx512(const uint8_t* p, uint64_t* m) {
  const __m512i v = _mm512_loadu_si512(p);
  const uint64_t L = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(_mm512_or_si512(v, _mm512_set1_epi8(0x20)), _mm512_set1_epi8('a')),
                                            _mm512_set1_epi8(26));
  const uint64_t N = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, _mm512_set1_epi8('0')), _mm512_set1_epi8(10));
  const uint64_t S = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(' ')) |
                     _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, _mm512_set1_epi8(9)), _mm512_set1_epi8(5));
  const uint64_t X = _mm512_movepi8_mask(v);
  m[0] = L, m[1] = N, m[2] = S, m[3] = ~(L | N | S | X), m[4] = X;
}
BPE_AVX512_TARGET inline size_t find_pair_avx512(const uint32_t* w, size_t i, size_t n, uint32_t a, uint32_t b) {
  const __m512i va = _mm512_set1_epi32(int(a)), vb = _mm512_set1_epi32(int(b));
  for (; i + 17 <= n; i += 16) {
    const __mmask16 m = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(w + i), va) &
                        _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(w + i + 1), vb);
    if (m) return i + std::countr_zero(unsigned(m));
  }
  return find_pair_avx2(w, i, n, a, b);
}
#endif

#if defined(BPE_NEON)
// NEON: four 16-byte steps; masks packed to 64 bits with weighted pairwise adds.
inline uint64_t movemask64_neon(uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d) {
  static const uint8_t kWeights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t w = vld1q_u8(kWeights);
  uint8x16_t s0 = vpaddq_u8(vandq_u8(a, w), vandq_u8(b, w));
  const uint8x16_t s1 = vpaddq_u8(vandq_u8(c, w), vandq_u8(d, w));
  s0 = vpaddq_u8(s0, s1);
  s0 = vpaddq_u8(s0, s0);
  return vgetq_lane_u64(vreinterpretq_u64_u8(s0), 0);
}
inline void classify64_neon(const uint8_t* p, uint64_t* m) {
  uint8x16_t L[4], N[4], S[4], X[4];
  for (unsigned q = 0; q < 4; ++q) {
    const uint8x16_t v = vld1q_u8(p + 16 * q);
    L[q] = vcltq_u8(vsubq_u8(vorrq_u8(v, vdupq_n_u8(0x20)), vdupq_n_u8('a')), vdupq_n_u8(26));
    N[q] = vcltq_u8(vsubq_u8(v, vdupq_n_u8('0')), vdupq_n_u8(10));
    S[q] = vorrq_u8(vceqq_u8(v, vdupq_n_u8(' ')), vcltq_u8(vsubq_u8(v, vdupq_n_u8(9)), vdupq_n_u8(5)));
    X[q] = vcgeq_u8(v, vdupq_n_u8(0x80));
  }
  m[0] = movemask64_neon(L[0], L[1], L[2], L[3]);
  m[1] = movemask64_neon(N[0], N[1], N[2], N[3]);
  m[2] = movemask64_neon(S[0], S[1], S[2], S[3]);
  m[4] = movemask64_neon(X[0], X[1], X[2], X[3]);
  m[3] = ~(m[0] | m[1] | m[2] | m[4]);
}
inline size_t find_pair_neon(const uint32_t* w, size_t i, size_t n, uint32_t a, uint32_t b) {
  const uint32x4_t va = vdupq_n_u32(a), vb = vdupq_n_u32(b);
  for (; i + 5 <= n; i += 4) {
    const uint32x4_t m = vandq_u32(vceqq_u32(vld1q_u32(w + i), va), vceqq_u32(vld1q_u32(w + i + 1), vb));
    if (vmaxvq_u32(m)) break;  // the scalar tail finds which lane
  }
  return find_pair_scalar(w, i, n, a, b);
}
#endif

struct Kernels {
  Simd level;
  Classify64Fn classify64;
  FindPairFn find_pair;
};

inline Simd best_simd_supported() {
#if defined(BPE_NEON)
  return Simd::NEON;
#elif defined(BPE_DISPATCH)
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) return Simd::AVX512;
  if (__builtin_cpu_supports("avx2")) return Simd::AVX2;
  return Simd::SSE2;
#elif defined(BPE_X86)
  return Simd::SSE2;
#else
  return Simd::Scalar;
#endif
}

inline bool simd_supported(Simd s) {
  const Simd best = best_simd_supported();
  if (s == Simd::Scalar || s == best) return true;
  if (best == Simd::NEON || s == Simd::NEON) return false;
  return uint8_t(s) <= uint8_t(best);  // x86 levels are ordered
}

inline Kernels make_kernels(Simd s) {
  switch (s) {
#if defined(BPE_X86)
    case Simd::SSE2: return {s, classify64_sse2, find_pair_sse2};
#endif
#if defined(BPE_DISPATCH)
    case Simd::AVX2: return {s, classify64_avx2, find_pair_avx2};
    case Simd::AVX512: return {s, classify64_avx512, find_pair_avx512};
#endif
#if defined(BPE_NEON)
    case Simd::NEON: return {s, classify64_neon, find_pair_neon};
#endif
    default: return {Simd::Scalar, classify64_scalar, find_pair_scalar};
  }
}

inline Kernels& kernels() {
  static Kernels k = make_kernels(best_simd_supported());
  return k;
}

// ---------------------------------------------------------------- pre-tokenizer

/// Bitmap of piece starts for s[0, n), plus a sentinel bit at n. A piece is a
/// maximal run of one class (letter, digit, whitespace, other), so a piece
/// starts wherever a character's class differs from the previous one. ASCII
/// blocks take the SIMD path; blocks with non-ASCII bytes decode UTF-8.
/// s needs kPad readable bytes after n.
inline void piece_starts(const uint8_t* s, size_t n, Classify64Fn classify, std::vector<uint64_t>& starts) {
  const size_t blocks = (n + 63) / 64;
  starts.assign(blocks + 1, 0);
  uint8_t prev = 0xFF;  // class of the previous character; none at the start
  uint32_t cont = 0;    // continuation bytes left in the current UTF-8 character
  uint64_t m[5];
  for (size_t b = 0; b < blocks; ++b) {
    const uint8_t* p = s + 64 * b;
    classify(p, m);
    if (m[4] == 0 && cont == 0) {
      // Bit k stays in `same` if byte k has the class of byte k-1.
      uint64_t same = 0;
      for (unsigned c = 0; c < 4; ++c) same |= m[c] & ((m[c] << 1) | uint64_t(prev == c));
      starts[b] = ~same;
      prev = kAscii[p[63]];
    } else {
      uint64_t bits = 0;
      for (unsigned k = 0; k < 64; ++k) {
        if (cont) {
          --cont;
          continue;
        }
        uint8_t c;
        cont = utf8_class(p + k, c) - 1;
        bits |= uint64_t(c != prev) << k;
        prev = c;
      }
      starts[b] = bits;
    }
  }
  if (n % 64) starts[blocks - 1] &= (1ull << (n % 64)) - 1;
  starts[n / 64] |= 1ull << (n % 64);
}

/// First set bit after position `after`. The sentinel at n bounds the search.
inline size_t next_start(const uint64_t* starts, size_t after) {
  size_t w = (after + 1) / 64;
  uint64_t bits = starts[w] & (~0ull << ((after + 1) % 64));
  while (!bits) bits = starts[++w];
  return w * 64 + std::countr_zero(bits);
}

struct SegmentScratch {
  std::string buf;
  std::vector<uint64_t> starts;
};

/// Splits one special-token-free part into units, calling emit(ptr, len, marked).
/// Pieces follow /'(?:[sdmt]|ll|ve|re)|\p{L}+|\p{N}+|[^\s\p{L}\p{N}]+|\s+/u.
/// Units point into scratch.buf and have kPad readable bytes after them.
template <class F>
inline void segment(std::string_view part, Boundary mode, SegmentScratch& scratch, F&& emit) {
  const size_t n = part.size() + 1;
  scratch.buf.assign(n + kPad, '\0');
  auto* s = reinterpret_cast<uint8_t*>(scratch.buf.data());
  const bool prefix = mode == Boundary::Prefix;
  if (prefix) {
    s[0] = ' ';
    std::memcpy(s + 1, part.data(), part.size());
  } else {
    std::memcpy(s, part.data(), part.size());
    s[n - 1] = ' ';
  }
  piece_starts(s, n, kernels().classify64, scratch.starts);
  const uint64_t* starts = scratch.starts.data();

  bool flag = false;  // prefix: next word gets a marker; suffix: a space was consumed
  for (size_t i = 0; i < n;) {
    size_t e = next_start(starts, i);
    if (s[i] == '\'' && e == i + 1) {
      // A lone apostrophe before letters may start a contraction: 's 'd 'm 't 'll 've 're.
      const uint8_t c1 = s[i + 1], c2 = s[i + 2];
      if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') e = i + 2;
      else if ((c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') || (c1 == 'r' && c2 == 'e')) e = i + 3;
    }
    uint8_t c;
    if (s[i] < 0x80) c = kAscii[s[i]];
    else utf8_class(s + i, c);

    if (prefix) {
      if (c != kS) {
        emit(s + i, e - i, flag);
        flag = false;
      } else if (e < n && s[e - 1] == ' ') {
        // The space right before a word becomes that word's marker.
        if (e - i > 1) emit(s + i, e - i - 1, false);
        flag = true;
      } else {
        emit(s + i, e - i, false);
      }
    } else {
      if (c == kS) {
        // The space right after a word became that word's marker.
        const size_t start = i + (flag ? 1 : 0);
        flag = false;
        if (e > start) emit(s + start, e - start, false);
      } else {
        flag = e < n && s[e] == ' ';
        emit(s + i, e - i, flag);
      }
    }
    i = e;
  }
}

/// A unit found by segment_batched: offset into the segment buffer.
struct UnitRef {
  uint32_t off, len, marked;
};

/// Same units as segment(), written into batch[] instead of a callback, and
/// without branching on the piece kind: every piece is written and the count
/// advances by 0 or 1. flush(base, k) runs when the batch is full and at the
/// end; base is the start of the segment buffer (units have kPad readable
/// bytes after them).
template <unsigned Cap, class Flush>
inline void segment_batched(std::string_view part, Boundary mode, SegmentScratch& scratch, UnitRef (&batch)[Cap],
                            Flush&& flush) {
  const size_t n = part.size() + 1;
  scratch.buf.assign(n + kPad, '\0');
  auto* s = reinterpret_cast<uint8_t*>(scratch.buf.data());
  const bool prefix = mode == Boundary::Prefix;
  if (prefix) {
    s[0] = ' ';
    std::memcpy(s + 1, part.data(), part.size());
  } else {
    std::memcpy(s, part.data(), part.size());
    s[n - 1] = ' ';
  }
  piece_starts(s, n, kernels().classify64, scratch.starts);
  const uint64_t* starts = scratch.starts.data();
  unsigned k = 0;
  uint32_t flag = 0;  // prefix: next word gets a marker; suffix: this space run lost its first space
  for (size_t i = 0; i < n;) {
    size_t e = next_start(starts, i);
    const uint8_t c0 = s[i];
    if (c0 == '\'' && e == i + 1) [[unlikely]] {
      // A lone apostrophe may start a contraction: 's 'd 'm 't 'll 've 're.
      const uint8_t c1 = s[i + 1], c2 = s[i + 2];
      if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') e = i + 2;
      else if ((c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') || (c1 == 'r' && c2 == 'e')) e = i + 3;
    }
    uint8_t c;
    if (c0 < 0x80) c = kAscii[c0];
    else utf8_class(s + i, c);
    const uint32_t space = c == kS;
    const uint32_t more = e < n;
    uint32_t start, len, marked;
    if (prefix) {
      // A whitespace run ending in ' ' before a word gives that ' ' to the word as its marker.
      const uint32_t absorb = space & more & (s[e - 1] == ' ');
      start = uint32_t(i);
      len = uint32_t(e - i) - absorb;
      marked = (1 - space) & flag;
      flag = absorb;  // the next piece is a word, which consumes it
    } else {
      // A word followed by ' ' takes that ' ' as its marker; the run then starts one later.
      const uint32_t next_space = more & (s[e] == ' ');
      start = uint32_t(i) + (space & flag);
      len = uint32_t(e) - start;
      marked = (1 - space) & next_space;
      flag = (1 - space) & next_space;
    }
    batch[k] = {start, len, marked};
    k += len > 0;
    if (k == Cap) {
      flush(static_cast<const uint8_t*>(s), k);
      k = 0;
    }
    i = e;
  }
  if (k) flush(static_cast<const uint8_t*>(s), k);
}

// ---------------------------------------------------------------- short-unit keys

static_assert(std::endian::native == std::endian::little, "bpe.hpp assumes a little-endian CPU");

/// A unit of up to 15 bytes packed into 16 bytes: the bytes, zero-filled,
/// with byte 15 holding the length and marker flag. Built and compared
/// without branches.
struct Key16 {
  uint64_t lo, hi;
  bool operator==(const Key16& o) const { return ((lo ^ o.lo) | (hi ^ o.hi)) == 0; }
};
inline constexpr size_t kShortUnit = 15;

/// Byte masks keeping the first n bytes, for n = 0..15.
inline constexpr auto kKeyMasks = [] {
  std::array<std::pair<uint64_t, uint64_t>, 16> m{};
  for (size_t n = 0; n < 16; ++n) {
    m[n].first = n >= 8 ? ~0ull : (n ? ~0ull >> (64 - 8 * n) : 0);
    m[n].second = n <= 8 ? 0 : ~0ull >> (64 - 8 * (n - 8));
  }
  return m;
}();

/// p needs 16 readable bytes; n <= 15.
inline Key16 make_key16(const uint8_t* p, size_t n, bool marked) {
  uint64_t lo, hi;
  std::memcpy(&lo, p, 8);
  std::memcpy(&hi, p + 8, 8);
  lo &= kKeyMasks[n].first;
  hi &= kKeyMasks[n].second;
  hi |= uint64_t(0x80 | (marked ? 0x10 : 0) | n) << 56;
  return {lo, hi};
}
inline uint64_t hash_key16(Key16 k) {
  uint64_t h = (k.lo ^ 0x9E3779B97F4A7C15ull) * 0xbf58476d1ce4e5b9ull;
  h ^= (k.hi + (h >> 29)) * 0x94d049bb133111ebull;
  return h ^ (h >> 32);
}

/// Immutable map from short units to a token id. Each 64-byte bucket holds 3
/// keys and their ids, so a lookup reads one cache line and selects the id
/// with masks, not branches. A bucket that filled up during building sets its
/// overflow bit and lookups for it continue to the next bucket; at under half
/// load that is rare, so the branch on it predicts well.
class WholeTokenMap {
 public:
  static constexpr uint32_t kNone = ~0u;
  void build(std::vector<std::pair<Key16, uint32_t>> entries) {
    size_t buckets = 16;
    while (buckets * 3 < entries.size() * 2 + 2) buckets *= 2;  // under 50% of slots used
    buckets_.assign(buckets, Bucket{});
    mask_ = buckets - 1;
    for (const auto& [k, id] : entries) {
      for (size_t b = hash_key16(k) & mask_;; b = (b + 1) & mask_) {
        Bucket& bk = buckets_[b];
        const int free = !bk.key[0].hi ? 0 : !bk.key[1].hi ? 1 : !bk.key[2].hi ? 2 : -1;
        if (free < 0) {
          bk.overflow = 1;
          continue;
        }
        bk.key[free] = k;
        bk.id[free] = id;
        break;
      }
    }
  }
  uint32_t find(Key16 k) const { return find_hashed(k, hash_key16(k)); }
  /// Lookup with a precomputed hash_key16(k), for callers that prefetch first.
  uint32_t find_hashed(Key16 k, uint64_t h) const {
    for (size_t b = h & mask_;; b = (b + 1) & mask_) {
      const Bucket& bk = buckets_[b];
      const uint32_t m0 = 0u - uint32_t(bk.key[0] == k);
      const uint32_t m1 = 0u - uint32_t(bk.key[1] == k);
      const uint32_t m2 = 0u - uint32_t(bk.key[2] == k);
      const uint32_t id = (bk.id[0] & m0) | (bk.id[1] & m1) | (bk.id[2] & m2) | (kNone & ~(m0 | m1 | m2));
      if (id != kNone || !bk.overflow) [[likely]] return id;
    }
  }
  void prefetch(uint64_t h) const { __builtin_prefetch(&buckets_[h & mask_]); }
  size_t size() const { return buckets_.size() * 3; }
  size_t bytes() const { return buckets_.size() * sizeof(Bucket); }

 private:
  struct alignas(64) Bucket {
    Key16 key[3] = {{0, 0}, {0, 0}, {0, 0}};
    uint32_t id[3] = {kNone, kNone, kNone};
    uint32_t overflow = 0;
  };
  static_assert(sizeof(Bucket) == 64);
  std::vector<Bucket> buckets_ = std::vector<Bucket>(1);
  size_t mask_ = 0;
};



/// Copies n bytes with whole-register stores (SSE2 and NEON are baseline on
/// their architectures). Needs 32 readable bytes at src and 32 writable at dst.
inline void copy_small(char* dst, const char* src, size_t n) {
#if defined(BPE_X86)
  if (n <= 32) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
    if (n > 16)
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16)));
    return;
  }
#elif defined(BPE_NEON)
  if (n <= 32) {
    vst1q_u8(reinterpret_cast<uint8_t*>(dst), vld1q_u8(reinterpret_cast<const uint8_t*>(src)));
    if (n > 16) vst1q_u8(reinterpret_cast<uint8_t*>(dst + 16), vld1q_u8(reinterpret_cast<const uint8_t*>(src + 16)));
    return;
  }
#endif
  std::memcpy(dst, src, n);
}

// ---------------------------------------------------------------- CPU topology and thread pool

/// Padding that keeps data written by different threads on different cache
/// lines. 128 bytes, not 64: Intel's adjacent-line prefetcher pulls 64-byte
/// lines in pairs, and Apple's cores use 128-byte lines.
inline constexpr size_t kNoFalseSharing = 128;

/// CPUs this process may run on, grouped by the closest cache they share,
/// for placing threads and work:
///   - cores sharing an L2 form one group: an Intel E-core cluster (four
///     cores, one L2) or the two SMT threads of a core;
///   - otherwise cores sharing the last-level cache: an AMD Zen CCX, or an
///     Intel client chip's P-cores (private L2s, one L3);
///   - groups never span NUMA nodes, so Intel Xeon's sub-NUMA clusters (one
///     per compute die, each with its own L3 share and memory channels) and
///     multi-socket systems stay apart.
/// Groups are ordered so that groups under the same L3 and node are
/// neighbours (the pool steals in that order). On hybrid Intel chips each
/// group records whether it is made of E-cores (Linux cpu_atom), so the pool
/// can use P-cores first. Linux reads sysfs; elsewhere there is one group and
/// threads are not pinned. BPE_TOPOLOGY="0,1;e:2-5|6-7" overrides the groups
/// ("e:" = E-cores, "|" starts another cache domain; a virtual layout for
/// testing, never pinned);
/// BPE_NO_PIN=1 disables pinning.
struct CpuTopology {
  struct Group {
    std::vector<int> cpus;
    bool efficient = false;   // Intel E-cores
    int node = 0;             // NUMA node
    std::string llc;          // CPUs sharing the last-level cache (identifies it)
    size_t l2_share = 0;      // bytes of L2 per CPU in this group (0 = unknown)
    size_t llc_size = 0;      // bytes of the last-level cache (0 = unknown)
    int domain = 0;           // index of this group's (NUMA node, LLC) pair
  };
  std::vector<Group> groups;
  bool pin = false;
  int domains = 1;  // distinct (NUMA node, LLC) pairs: CPUs that share an L3 and memory

  /// Cache domain of the CPU this thread is running on. With sub-NUMA
  /// clustering each compute die is its own node, so its own domain.
  int domain_here() const {
#if defined(__linux__)
    if (domains > 1) {
      const int cpu = sched_getcpu();
      for (const auto& g : groups)
        if (std::find(g.cpus.begin(), g.cpus.end(), cpu) != g.cpus.end()) return g.domain;
    }
#endif
    return 0;
  }
  /// LLC bytes of a domain (0 if unknown).
  size_t llc_size(int domain) const {
    for (const auto& g : groups)
      if (g.domain == domain) return g.llc_size;
    return 0;
  }

  size_t cpus() const {
    size_t n = 0;
    for (const auto& g : groups) n += g.cpus.size();
    return n;
  }

  /// L2 bytes per CPU for the CPU this thread is running on (0 if unknown).
  size_t l2_share_here() const {
#if defined(__linux__)
    const int cpu = sched_getcpu();
    for (const auto& g : groups)
      if (std::find(g.cpus.begin(), g.cpus.end(), cpu) != g.cpus.end()) return g.l2_share;
#endif
    return groups.empty() ? 0 : groups[0].l2_share;
  }

  static const CpuTopology& get() {
    static const CpuTopology t = detect();
    return t;
  }

  /// Parses a Linux CPU list such as "0-3,8,10-11".
  static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> out;
    for (size_t i = 0; i < s.size();) {
      size_t j = i;
      while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
      if (j == i) {
        ++i;
        continue;
      }
      const int a = std::atoi(s.substr(i, j - i).c_str());
      int b = a;
      if (j < s.size() && s[j] == '-') {
        size_t k = ++j;
        while (k < s.size() && s[k] >= '0' && s[k] <= '9') ++k;
        b = std::atoi(s.substr(j, k - j).c_str());
        j = k;
      }
      for (int c = a; c <= b; ++c) out.push_back(c);
      i = j;
    }
    return out;
  }

  static CpuTopology detect() {
    CpuTopology t;
    if (const char* env = std::getenv("BPE_TOPOLOGY"); env && *env) {
      std::string list;
      int domain = 0;
      for (const char* c = env;; ++c) {
        if (*c == ';' || *c == '|' || !*c) {
          const bool e = list.rfind("e:", 0) == 0;  // "e:" marks an E-core group
          if (auto cpus = parse_list(e ? list.substr(2) : list); !cpus.empty()) {
            Group g;
            g.cpus = std::move(cpus);
            g.efficient = e;
            g.llc = "virtual";
            g.domain = domain;
            t.groups.push_back(std::move(g));
          }
          list.clear();
          if (*c == '|') ++domain;  // "|" starts a new cache domain (another L3 or node)
          t.domains = domain + 1;
          if (!*c) break;
        } else {
          list += *c;
        }
      }
      if (!t.groups.empty()) return t;  // virtual layout: placement only, no pinning
    }
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
      const std::vector<int> atoms = parse_list(read_line("/sys/devices/cpu_atom/cpus"));
      std::vector<std::string> keys;
      for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) continue;
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
        std::string l2, llc;
        size_t l2_size = 0, llc_size = 0;
        int llc_level = -1;
        for (int idx = 0; idx < 16; ++idx) {
          const std::string base = dir + "cache/index" + std::to_string(idx) + "/";
          const std::string level = read_line(base + "level");
          if (level.empty()) break;
          if (read_line(base + "type") == "Instruction") continue;
          const int lv = std::atoi(level.c_str());
          const std::string shared = read_line(base + "shared_cpu_list");
          if (lv == 2) l2 = shared, l2_size = parse_size(read_line(base + "size"));
          if (lv >= llc_level) llc_level = lv, llc = shared, llc_size = parse_size(read_line(base + "size"));
        }
        int node = 0;
        for (int n = 0; n < 1024; ++n)
          if (exists(dir + "node" + std::to_string(n))) {
            node = n;
            break;
          }
        const size_t l2_cpus = std::max<size_t>(1, parse_list(l2).size());
        // Closest shared cache: the L2 if more than one CPU shares it, else the LLC.
        const std::string key = std::to_string(node) + "|" + (l2_cpus > 1 ? "L2:" + l2 : "LLC:" + llc);
        size_t g = size_t(std::find(keys.begin(), keys.end(), key) - keys.begin());
        if (g == keys.size()) {
          keys.push_back(key);
          Group grp;
          grp.node = node;
          grp.llc = llc;
          grp.efficient = std::find(atoms.begin(), atoms.end(), cpu) != atoms.end();
          grp.l2_share = l2_size / l2_cpus;
          grp.llc_size = llc_size;
          t.groups.push_back(std::move(grp));
        }
        t.groups[g].cpus.push_back(cpu);
      }
      // Neighbours share an L3 and a node: order by node, LLC, then first CPU.
      std::stable_sort(t.groups.begin(), t.groups.end(), [](const Group& a, const Group& b) {
        if (a.node != b.node) return a.node < b.node;
        if (a.llc != b.llc) return parse_list(a.llc).front() < parse_list(b.llc).front();
        return a.cpus.front() < b.cpus.front();
      });
      std::vector<std::string> domain_keys;
      for (auto& g : t.groups) {
        const std::string dk = std::to_string(g.node) + "|" + g.llc;
        g.domain = int(std::find(domain_keys.begin(), domain_keys.end(), dk) - domain_keys.begin());
        if (size_t(g.domain) == domain_keys.size()) domain_keys.push_back(dk);
      }
      t.domains = std::max(1, int(domain_keys.size()));
      t.pin = !t.groups.empty() && !std::getenv("BPE_NO_PIN");
      if (!t.groups.empty()) return t;
    }
#endif
    Group g;
    for (unsigned c = 0; c < std::max(1u, std::thread::hardware_concurrency()); ++c) g.cpus.push_back(int(c));
    t.groups.push_back(std::move(g));
    return t;
  }

 private:
  static std::string read_line(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return {};
    char buf[512] = {};
    const bool ok = std::fgets(buf, sizeof buf, f) != nullptr;
    std::fclose(f);
    std::string s = ok ? buf : "";
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
  }
  static bool exists(const std::string& path) {
    std::FILE* f = std::fopen((path + "/cpulist").c_str(), "r");
    if (f) std::fclose(f);
    return f != nullptr;
  }
  static size_t parse_size(const std::string& s) {  // "2048K", "4M"
    size_t v = size_t(std::atoll(s.c_str()));
    if (s.find('K') != std::string::npos) v <<= 10;
    if (s.find('M') != std::string::npos) v <<= 20;
    return v;
  }
};

/// Persistent workers, one per CPU, pinned to it, grouped by shared cache.
/// run(n, threads, f) calls f(i) for every i in [0, n) and returns when all
/// are done; the first exception thrown by f is rethrown in the caller.
///
/// Placement: the participating workers are spread across cache groups; the
/// index range is split into one contiguous slice per group (neighbouring
/// items, which usually touch neighbouring memory, stay in one L3), and each
/// group claims its items from its own counter on its own cache line. A
/// worker crosses to another group's counter only to steal once its own
/// group's slice is used up, so cross-CCX coherence traffic is limited to
/// the end of a job.
///
/// Calls from inside a task, or while another thread's job is running, run
/// serially on the calling thread rather than wait.
class ThreadPool {
 public:
  static ThreadPool& get() {
    static ThreadPool pool;
    return pool;
  }

  size_t workers() const { return workers_.size(); }
  /// (group, cpu) of each worker, in participation order.
  std::vector<std::pair<size_t, int>> placement() const {
    std::vector<std::pair<size_t, int>> out;
    for (const auto& w : workers_) out.emplace_back(w.group, w.cpu);
    return out;
  }
  const CpuTopology& topology() const { return topo_; }

  /// Most slots run_slots(n, threads, ...) can pass: size per-slot state with this.
  size_t slots(size_t n, unsigned threads) const {
    return std::max<size_t>(1, std::min<size_t>({threads ? threads : workers_.size(), workers_.size(), n, 0xFFFF}));
  }

  template <class F>
  void run(size_t n, unsigned threads, F&& f) {
    run_slots(n, threads, [&](size_t i, size_t) { f(i); });
  }

  /// Like run, but f(i, slot) also gets the participant's slot, below
  /// slots(n, threads): one slot per thread, so per-slot accumulators need no
  /// atomics and sit in that thread's cache.
  template <class F>
  void run_slots(size_t n, unsigned threads, F&& f) {
    if (n == 0) return;
    const size_t t = slots(n, threads);
    if (t <= 1 || in_worker()) {
      for (size_t i = 0; i < n; ++i) f(i, 0);
      return;
    }
    std::unique_lock<std::mutex> busy(submit_, std::try_to_lock);
    if (!busy.owns_lock()) {
      for (size_t i = 0; i < n; ++i) f(i, 0);
      return;
    }
    // Participants: the first t workers of the interleaved order (one per group in turn).
    std::vector<size_t> per_group(queues_.size(), 0);
    for (size_t k = 0; k < t; ++k) ++per_group[workers_[order_[k]].group];
    size_t at = 0;
    for (size_t g = 0; g < queues_.size(); ++g) {  // contiguous slice per group, sized by its workers
      const size_t share = n * per_group[g] / t;
      queues_[g].next.store(at, std::memory_order_relaxed);
      queues_[g].end = at + share;
      at += share;
    }
    for (size_t g = queues_.size(); g-- > 0;)  // rounding remainder to the last used group
      if (per_group[g]) {
        queues_[g].end = n;
        break;
      }
    call_ = [](void* ctx, size_t i, size_t slot) { (*static_cast<std::remove_reference_t<F>*>(ctx))(i, slot); };
    ctx_ = const_cast<void*>(static_cast<const void*>(&f));
    error_ = nullptr;
    abort_.store(false, std::memory_order_relaxed);
    active_.store(int(t), std::memory_order_relaxed);
    // Publish the job: generation and participant count in one word, so a
    // worker always sees a matching pair, and everything above with it.
    const uint64_t job = ((job_.load(std::memory_order_relaxed) >> 16) + 1) << 16 | t;
    job_.store(job, std::memory_order_release);
    job_.notify_all();
    for (int a; (a = active_.load(std::memory_order_acquire)) != 0;) active_.wait(a);
    if (error_) std::rethrow_exception(error_);
  }

  ~ThreadPool() {
    stop_.store(true);
    job_.fetch_add(1 << 16);
    job_.notify_all();
    for (auto& w : workers_) w.thread.join();
  }

 private:
  struct alignas(kNoFalseSharing) Queue {
    std::atomic<size_t> next{0};
    size_t end = 0;
  };
  struct Worker {
    int cpu;
    size_t group;
    size_t rank;  // position in order_
    std::thread thread;
  };

  ThreadPool() : topo_(CpuTopology::get()), queues_(topo_.groups.size()) {
    // Participation order: P-core groups before E-core groups (a job asking
    // for fewer threads gets the fast cores), and within each kind one CPU
    // per group in turn, so the participants spread over as many caches as
    // possible.
    std::vector<std::pair<size_t, int>> placed;  // (group, cpu)
    for (const bool efficient : {false, true})
      for (size_t round = 0;; ++round) {
        bool any = false;
        for (size_t g = 0; g < topo_.groups.size(); ++g) {
          const auto& grp = topo_.groups[g];
          if (grp.efficient == efficient && round < grp.cpus.size()) placed.emplace_back(g, grp.cpus[round]), any = true;
        }
        if (!any) break;
      }
    workers_.reserve(placed.size());
    for (size_t k = 0; k < placed.size(); ++k) workers_.push_back({placed[k].second, placed[k].first, k, {}});
    order_.resize(workers_.size());
    for (size_t k = 0; k < order_.size(); ++k) order_[k] = k;
    for (size_t k = 0; k < workers_.size(); ++k) workers_[k].thread = std::thread([this, k] { loop(k); });
  }

  static bool& in_worker() {
    thread_local bool flag = false;
    return flag;
  }

  void loop(size_t me) {
    in_worker() = true;
    const Worker& w = workers_[me];
#if defined(__linux__)
    if (topo_.pin) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(w.cpu, &set);
      pthread_setaffinity_np(pthread_self(), sizeof set, &set);  // best effort
    }
#endif
    uint64_t seen = 0;
    for (;;) {
      job_.wait(seen, std::memory_order_acquire);
      seen = job_.load(std::memory_order_acquire);
      if (stop_.load()) return;
      if (w.rank >= (seen & 0xFFFF)) continue;
      // Own group first, then the others in ring order.
      for (size_t k = 0; k < queues_.size(); ++k) drain(queues_[(w.group + k) % queues_.size()], w.rank);
      if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) active_.notify_one();
    }
  }

  void drain(Queue& q, size_t slot) {
    for (size_t i; !abort_.load(std::memory_order_relaxed) && (i = q.next.fetch_add(1, std::memory_order_relaxed)) < q.end;) {
      try {
        call_(ctx_, i, slot);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mu_);
        if (!error_) error_ = std::current_exception();
        abort_.store(true, std::memory_order_relaxed);
      }
    }
  }

  CpuTopology topo_;
  std::vector<Queue> queues_;
  std::vector<Worker> workers_;
  std::vector<size_t> order_;
  std::mutex submit_, error_mu_;
  void (*call_)(void*, size_t, size_t) = nullptr;
  void* ctx_ = nullptr;
  std::exception_ptr error_;
  alignas(kNoFalseSharing) std::atomic<uint64_t> job_{0};  // generation << 16 | participants
  alignas(kNoFalseSharing) std::atomic<int> active_{0};
  alignas(kNoFalseSharing) std::atomic<bool> abort_{false};
  std::atomic<bool> stop_{false};
};

/// f(i) for i in [0, n) on up to `threads` pool workers (0 = all).
template <class F>
inline void parallel_for(size_t n, unsigned threads, F&& f) {
  ThreadPool::get().run(n, threads, f);
}

/// f(i, slot) for i in [0, n); slot < parallel_slots(n, threads), one per thread.
template <class F>
inline void parallel_for_slots(size_t n, unsigned threads, F&& f) {
  ThreadPool::get().run_slots(n, threads, f);
}
inline size_t parallel_slots(size_t n, unsigned threads) { return ThreadPool::get().slots(n, threads); }

/// Number of pool workers (CPUs this process may use).
inline unsigned pool_threads() { return unsigned(ThreadPool::get().workers()); }

// ---------------------------------------------------------------- hashing and flat maps

inline uint64_t fmix64(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ull;
  h ^= h >> 33;
  return h;
}

inline uint64_t hash_bytes(const uint8_t* p, size_t n, bool marked) {
  uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t(n) << 1 | marked);
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    h = (h ^ v) * 0xbf58476d1ce4e5b9ull;
    h ^= h >> 31;
    p += 8;
    n -= 8;
  }
  if (n) {
    uint64_t v = 0;
    std::memcpy(&v, p, n);
    h = (h ^ v) * 0x94d049bb133111ebull;
  }
  return fmix64(h);
}

/// Per-thread cache of short units that are not a single token. Slots are 32
/// bytes: the packed key, a count, and up to 3 ids inline (more go to an arena).
class ShortCache {
 public:
  struct Slot {
    Key16 key{0, 0};
    uint32_t n = 0;
    uint32_t v[3] = {0, 0, 0};
  };
  static constexpr size_t kMaxEntries = size_t(3) << 17;  // ~393k entries, 16 MB of slots

  /// Returns the slot for k, inserting an empty one (n == 0) if absent.
  Slot& upsert(Key16 k) {
    if (slots_.empty() || (size_ + 1) * 4 > slots_.size() * 3) grow();
    for (size_t i = hash_key16(k) & mask_;; i = (i + 1) & mask_) {
      Slot& s = slots_[i];
      if (s.key == k) return s;
      if (!s.key.hi) {
        s.key = k;
        ++size_;
        return s;
      }
    }
  }
  /// Appends the ids stored in s.
  void read(const Slot& s, std::vector<uint32_t>& out) const {
    if (s.n <= 3) out.insert(out.end(), s.v, s.v + s.n);
    else out.insert(out.end(), arena_.data() + s.v[0], arena_.data() + s.v[0] + s.n);
  }
  void store(Slot& s, const uint32_t* ids, uint32_t n) {
    s.n = n;
    if (n <= 3) {
      std::copy(ids, ids + n, s.v);
    } else {
      s.v[0] = uint32_t(arena_.size());
      arena_.insert(arena_.end(), ids, ids + n);
    }
  }
  bool full() const { return size_ >= kMaxEntries || arena_.size() >= (size_t(1) << 24); }
  void clear() {
    std::fill(slots_.begin(), slots_.end(), Slot{});
    arena_.clear();
    size_ = 0;
  }

 private:
  void grow() {
    std::vector<Slot> old(slots_.empty() ? 1024 : slots_.size() * 2);
    old.swap(slots_);
    mask_ = slots_.size() - 1;
    for (const Slot& s : old) {
      if (!s.key.hi) continue;
      size_t i = hash_key16(s.key) & mask_;
      while (slots_[i].key.hi) i = (i + 1) & mask_;
      slots_[i] = s;
    }
  }

  std::vector<Slot> slots_;
  std::vector<uint32_t> arena_;
  size_t mask_ = 0, size_ = 0;
};

/// Counts of short units during training, keyed by the packed 16-byte form.
class CountMap16 {
 public:
  struct Slot {
    Key16 key{0, 0};
    uint64_t count = 0;
  };
  void add(Key16 k, uint64_t c) {
    if (slots_.empty() || (size_ + 1) * 2 > slots_.size()) grow();
    for (size_t i = hash_key16(k) & mask_;; i = (i + 1) & mask_) {
      Slot& s = slots_[i];
      if (s.key == k) {
        s.count += c;
        return;
      }
      if (!s.key.hi) {
        s = {k, c};
        ++size_;
        return;
      }
    }
  }
  template <class F>
  void for_each(F&& f) const {
    for (const Slot& s : slots_)
      if (s.key.hi) f(s.key, s.count);
  }
  size_t size() const { return size_; }

 private:
  void grow() {
    std::vector<Slot> old(slots_.empty() ? 4096 : slots_.size() * 2);
    old.swap(slots_);
    mask_ = slots_.size() - 1;
    for (const Slot& s : old) {
      if (!s.key.hi) continue;
      size_t i = hash_key16(s.key) & mask_;
      while (slots_[i].key.hi) i = (i + 1) & mask_;
      slots_[i] = s;
    }
  }
  std::vector<Slot> slots_;
  size_t mask_ = 0, size_ = 0;
};

/// Unpacks a Key16 into its bytes; returns the length.
inline size_t unpack_key16(Key16 k, uint8_t* bytes, bool& marked) {
  const uint8_t meta = uint8_t(k.hi >> 56);
  marked = meta & 0x10;
  std::memcpy(bytes, &k.lo, 8);
  std::memcpy(bytes + 8, &k.hi, 8);
  return meta & 0x0F;
}

/// Open-addressing map from (bytes, marked) to a uint64 value. Keys live in an arena.
class UnitMap {
 public:
  struct Slot {
    uint64_t hash = 0;  // 0 = empty; real hashes have the top bit set
    uint32_t off = 0, len = 0;
    uint64_t value = 0;
  };

  UnitMap() { slots_.resize(1024); }

  /// Returns the value slot, inserting 0 if absent.
  uint64_t& upsert(const uint8_t* p, size_t n, bool marked, bool* inserted = nullptr) {
    if ((size_ + 1) * 2 > slots_.size()) grow();
    const uint64_t h = hash_bytes(p, n, marked) | (1ull << 63);
    const size_t mask = slots_.size() - 1;
    for (size_t i = h & mask;; i = (i + 1) & mask) {
      Slot& s = slots_[i];
      if (s.hash == 0) {
        s.hash = h;
        s.off = uint32_t(keys_.size());
        s.len = uint32_t(n + 1);
        keys_.push_back(char(marked));
        keys_.append(reinterpret_cast<const char*>(p), n);
        ++size_;
        if (inserted) *inserted = true;
        return s.value;
      }
      if (s.hash == h && s.len == n + 1 && keys_[s.off] == char(marked) &&
          std::memcmp(keys_.data() + s.off + 1, p, n) == 0) {
        if (inserted) *inserted = false;
        return s.value;
      }
    }
  }

  const uint64_t* find(const uint8_t* p, size_t n, bool marked) const {
    const uint64_t h = hash_bytes(p, n, marked) | (1ull << 63);
    const size_t mask = slots_.size() - 1;
    for (size_t i = h & mask;; i = (i + 1) & mask) {
      const Slot& s = slots_[i];
      if (s.hash == 0) return nullptr;
      if (s.hash == h && s.len == n + 1 && keys_[s.off] == char(marked) &&
          std::memcmp(keys_.data() + s.off + 1, p, n) == 0)
        return &s.value;
    }
  }

  /// f(bytes, len, marked, value)
  template <class F>
  void for_each(F&& f) const {
    for (const Slot& s : slots_)
      if (s.hash)
        f(reinterpret_cast<const uint8_t*>(keys_.data() + s.off + 1), size_t(s.len - 1), keys_[s.off] != 0, s.value);
  }

  size_t size() const { return size_; }
  size_t key_bytes() const { return keys_.size(); }
  void clear() {
    std::fill(slots_.begin(), slots_.end(), Slot{});
    keys_.clear();
    size_ = 0;
  }

 private:
  void grow() {
    std::vector<Slot> old(slots_.size() * 2);
    old.swap(slots_);
    const size_t mask = slots_.size() - 1;
    for (const Slot& s : old) {
      if (!s.hash) continue;
      size_t i = s.hash & mask;
      while (slots_[i].hash) i = (i + 1) & mask;
      slots_[i] = s;
    }
  }

  std::vector<Slot> slots_;
  std::string keys_;
  size_t size_ = 0;
};

/// Open-addressing map from a token pair to a uint32 value. Key and value share
/// a 16-byte slot, so a lookup touches one cache line.
class PairMap {
 public:
  static constexpr uint64_t kEmpty = ~0ull;
  static constexpr uint32_t kNone = ~0u;
  PairMap() { resize(10); }

  uint32_t find(uint64_t key) const {
    for (size_t i = slot_of(key);; i = (i + 1) & mask_) {
      const Slot& s = slots_[i];
      if (s.key == key) return s.val;
      if (s.key == kEmpty) return kNone;
    }
  }

  /// Lookup that also returns the slot's spare 32 bits (set_aux), which share
  /// the key's cache line: one load instead of a second table.
  uint32_t find(uint64_t key, uint32_t& aux) const {
    for (size_t i = slot_of(key);; i = (i + 1) & mask_) {
      const Slot& s = slots_[i];
      if (s.key == key) return aux = s.pad, s.val;
      if (s.key == kEmpty) return kNone;
    }
  }
  void set_aux(uint64_t key, uint32_t aux) {
    for (size_t i = slot_of(key);; i = (i + 1) & mask_) {
      if (slots_[i].key == key) {
        slots_[i].pad = aux;
        return;
      }
      if (slots_[i].key == kEmpty) return;
    }
  }

  /// Returns the existing value, or stores and returns `fresh`.
  uint32_t find_or_insert(uint64_t key, uint32_t fresh) {
    if ((size_ + 1) * 2 > slots_.size()) grow();
    for (size_t i = slot_of(key);; i = (i + 1) & mask_) {
      Slot& s = slots_[i];
      if (s.key == key) return s.val;
      if (s.key == kEmpty) {
        s = {key, fresh, kNone};
        ++size_;
        return fresh;
      }
    }
  }

 private:
  struct Slot {
    uint64_t key;
    uint32_t val, pad;
  };
  // Fibonacci hashing: the top bits of key * 2^64/phi.
  size_t slot_of(uint64_t key) const { return size_t(((key ^ (key >> 29)) * 0x9E3779B97F4A7C15ull) >> shift_); }
  void resize(unsigned bits) {
    slots_.assign(size_t(1) << bits, Slot{kEmpty, 0, 0});
    mask_ = slots_.size() - 1;
    shift_ = 64 - bits;
  }
  void grow() {
    std::vector<Slot> old;
    old.swap(slots_);
    resize(64 - shift_ + 1);
    for (const Slot& s : old) {
      if (s.key == kEmpty) continue;
      size_t i = slot_of(s.key);
      while (slots_[i].key != kEmpty) i = (i + 1) & mask_;
      slots_[i] = s;
    }
  }

  std::vector<Slot> slots_;
  size_t mask_ = 0, size_ = 0;
  unsigned shift_ = 64;
};

inline uint64_t pair_key(uint32_t a, uint32_t b) { return (uint64_t(a) << 32) | b; }

/// Finds special tokens: leftmost match, longest token at that position.
class SpecialMatcher {
 public:
  SpecialMatcher() = default;
  explicit SpecialMatcher(const std::vector<std::string>& tokens) {
    for (uint32_t i = 0; i < tokens.size(); ++i)
      if (!tokens[i].empty()) order_.push_back(i);
    std::stable_sort(order_.begin(), order_.end(),
                     [&](uint32_t x, uint32_t y) { return tokens[x].size() > tokens[y].size(); });
    tokens_ = tokens;
    for (uint32_t i : order_) first_[uint8_t(tokens[i][0])] = true;
    distinct_first_ = 0;
    for (int c = 0; c < 256; ++c)
      if (first_[c]) single_ = char(c), ++distinct_first_;
  }

  bool empty() const { return order_.empty(); }

  /// Position of the next match at or after `from`, or npos. Sets `which`.
  size_t find(std::string_view t, size_t from, uint32_t& which) const {
    if (order_.empty()) return std::string_view::npos;
    const char* base = t.data();
    for (size_t i = from; i < t.size(); ++i) {
      if (distinct_first_ == 1) {
        // memchr is SIMD in every mainstream libc.
        const void* hit = std::memchr(base + i, single_, t.size() - i);
        if (!hit) return std::string_view::npos;
        i = size_t(static_cast<const char*>(hit) - base);
      } else if (!first_[uint8_t(base[i])]) {
        continue;
      }
      for (uint32_t k : order_) {
        const std::string& s = tokens_[k];
        if (s.size() <= t.size() - i && std::memcmp(base + i, s.data(), s.size()) == 0) {
          which = k;
          return i;
        }
      }
    }
    return std::string_view::npos;
  }

 private:
  std::vector<std::string> tokens_;
  std::vector<uint32_t> order_;
  bool first_[256] = {};
  int distinct_first_ = 0;
  char single_ = 0;
};

inline std::vector<uint32_t> unit_ids(const uint8_t* p, size_t n, bool marked, Boundary mode) {
  std::vector<uint32_t> ids;
  ids.reserve(n + 1);
  if (marked && mode == Boundary::Prefix) ids.push_back(kBoundaryId);
  ids.insert(ids.end(), p, p + n);
  if (marked && mode == Boundary::Suffix) ids.push_back(kBoundaryId);
  return ids;
}

inline uint64_t next_instance_id() {
  static std::atomic<uint64_t> next{1};
  return next++;
}

// ---------------------------------------------------------------- JSON

inline void json_string(std::string& out, std::string_view s) {
  static const char* hex = "0123456789abcdef";
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out += hex[c >> 4];
          out += hex[c & 15];
        } else {
          out += char(c);
        }
    }
  }
  out += '"';
}

struct JsonReader {
  std::string_view s;
  size_t i = 0;

  [[noreturn]] void fail(const char* what) const {
    throw std::runtime_error(std::string("Invalid tokenizer JSON: ") + what + " at offset " + std::to_string(i));
  }
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  bool eat(char c) {
    ws();
    if (i < s.size() && s[i] == c) return ++i, true;
    return false;
  }
  void expect(char c) {
    if (!eat(c)) fail("unexpected character");
  }
  uint64_t number() {
    ws();
    if (i >= s.size() || s[i] < '0' || s[i] > '9') fail("expected a non-negative integer");
    uint64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      v = v * 10 + uint64_t(s[i++] - '0');
      if (v > (1ull << 40)) fail("number too large");
    }
    return v;
  }
  uint32_t hex4() {
    if (i + 4 > s.size()) fail("bad \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
      else if ((c | 0x20) >= 'a' && (c | 0x20) <= 'f') v |= uint32_t((c | 0x20) - 'a' + 10);
      else fail("bad \\u escape");
    }
    return v;
  }
  static void put_utf8(std::string& o, uint32_t cp) {
    if (cp < 0x80) {
      o += char(cp);
    } else if (cp < 0x800) {
      o += char(0xC0 | cp >> 6), o += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      o += char(0xE0 | cp >> 12), o += char(0x80 | ((cp >> 6) & 0x3F)), o += char(0x80 | (cp & 0x3F));
    } else {
      o += char(0xF0 | cp >> 18), o += char(0x80 | ((cp >> 12) & 0x3F));
      o += char(0x80 | ((cp >> 6) & 0x3F)), o += char(0x80 | (cp & 0x3F));
    }
  }
  std::string string() {
    expect('"');
    std::string o;
    for (;;) {
      if (i >= s.size()) fail("unterminated string");
      const char c = s[i++];
      if (c == '"') return o;
      if (c != '\\') {
        o += c;
        continue;
      }
      if (i >= s.size()) fail("unterminated escape");
      switch (const char e = s[i++]) {
        case '"': case '\\': case '/': o += e; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
            const size_t save = i;
            i += 2;
            const uint32_t lo = hex4();
            if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else i = save;
          }
          put_utf8(o, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
  }
  void skip_value() {
    ws();
    if (i >= s.size()) fail("unexpected end");
    const char c = s[i];
    if (c == '"') {
      string();
    } else if (c == '{' || c == '[') {
      const char close = c == '{' ? '}' : ']';
      ++i;
      if (eat(close)) return;
      do {
        if (close == '}') string(), expect(':');
        skip_value();
      } while (eat(','));
      expect(close);
    } else {
      while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }
  }
};

}  // namespace detail

/// The instruction set encode/decode/train use. Chosen once from the CPU.
inline Simd simd_level() { return detail::kernels().level; }
/// Best instruction set this binary can use on this CPU.
inline Simd best_simd() { return detail::best_simd_supported(); }
/// Overrides the instruction set, e.g. to benchmark or test each path. Returns
/// false if this CPU or build can't run it. Not safe while other threads encode.
inline bool set_simd_level(Simd s) {
  if (!detail::simd_supported(s)) return false;
  detail::kernels() = detail::make_kernels(s);
  return true;
}

class Tokenizer {
 public:
  Tokenizer() : Tokenizer(Boundary::Prefix, {}, {}) {}

  Boundary boundary() const { return boundary_; }
  size_t vocab_size() const { return tok_off_.size(); }
  std::string_view marker_string() const { return boundary_ == Boundary::Prefix ? "▁" : "</w>"; }

  /// Trains on any range of things convertible to std::string_view.
  template <class Docs>
    requires(!std::is_convertible_v<const Docs&, std::string_view> &&
             requires(const Docs& d) { std::string_view(*std::begin(d)); })
  static Tokenizer train(const Docs& docs, const TrainOptions& options) {
    std::vector<std::string_view> views;
    for (const auto& d : docs) views.emplace_back(d);
    return train_views(views, options);
  }
  static Tokenizer train(std::string_view text, const TrainOptions& options) {
    return train_views(std::span<const std::string_view>(&text, 1), options);
  }

  std::vector<uint32_t> encode(std::string_view text, bool allow_special = true) const {
    std::vector<uint32_t> out;
    out.reserve(text.size() / 3 + 8);
    encode(text, out, allow_special);
    return out;
  }

  /// Appends the ids for `text` to `out`.
  void encode(std::string_view text, std::vector<uint32_t>& out, bool allow_special = true) const {
    Cache& cache = thread_cache();
    size_t pos = 0;
    for (;;) {
      uint32_t which = 0;
      const size_t at = allow_special ? specials_.find(text, pos, which) : std::string_view::npos;
      const size_t end = at == std::string_view::npos ? text.size() : at;
      if (end > pos) encode_part(text.substr(pos, end - pos), out, cache);
      if (at == std::string_view::npos) return;
      out.push_back(special_first_ + which);
      pos = at + special_tokens_[which].size();
    }
  }

  /// Encodes many texts in parallel. threads = 0 uses all cores.
  std::vector<std::vector<uint32_t>> encode_batch(std::span<const std::string_view> texts, unsigned threads = 0,
                                                  bool allow_special = true) const {
    std::vector<std::vector<uint32_t>> out(texts.size());
    std::atomic<size_t> next{0};
    run_threads(threads, texts.size(), [&] {
      for (size_t i; (i = next.fetch_add(16)) < texts.size();)
        for (size_t j = i; j < std::min(i + 16, texts.size()); ++j) out[j] = encode(texts[j], allow_special);
    });
    return out;
  }

  /// Decodes a full sequence. Each stretch between special tokens drops the one
  /// edge space encode() added, so decode whole encode() results, not slices.
  std::string decode(std::span<const uint32_t> ids) const {
    size_t total = 0;
    const size_t n_vocab = tok_off_.size();
    for (uint32_t id : ids) {
      if (id >= n_vocab) throw std::out_of_range("Unknown token id " + std::to_string(id));
      total += tok_len_[id];
    }
    std::string out(total + 32, '\0');
    char* dst = out.data();
    const char* arena = arena_.data();
    const bool prefix = boundary_ == Boundary::Prefix;
    size_t pos = 0, seg_start = 0;
    bool at_seg_start = true;
    auto end_segment = [&] {
      if (!prefix && pos > seg_start && dst[pos - 1] == ' ') --pos;
    };
    for (uint32_t id : ids) {
      uint32_t off = tok_off_[id], len = tok_len_[id];
      if (id >= special_first_) {
        end_segment();
        std::memcpy(dst + pos, arena + off, len);
        pos += len;
        seg_start = pos;
        at_seg_start = true;
        continue;
      }
      if (at_seg_start) {
        at_seg_start = false;
        if (prefix && len && arena[off] == ' ') ++off, --len;
      }
      detail::copy_small(dst + pos, arena + off, len);
      pos += len;
    }
    end_segment();
    out.resize(pos);
    return out;
  }

  /// Visible form of one token, e.g. "▁the" or "the</w>". Raw bytes otherwise.
  std::string token_to_string(uint32_t id) const {
    if (id >= tok_off_.size()) throw std::out_of_range("Unknown token id " + std::to_string(id));
    if (id >= special_first_) return special_tokens_[id - special_first_];
    std::string s;
    expand(id, s);
    return s;
  }

  /// Base symbols of every non-special token, by id: bytes 0-255, kBoundaryId for the marker.
  std::vector<std::vector<uint32_t>> token_symbols() const {
    std::vector<std::vector<uint32_t>> out(special_first_);
    for (uint32_t id = 0; id < special_first_; ++id) expand_base(id, out[id]);
    return out;
  }
  const std::vector<std::string>& special_tokens() const { return special_tokens_; }

  std::vector<std::string> tokenize(std::string_view text, bool allow_special = true) const {
    std::vector<std::string> out;
    for (uint32_t id : encode(text, allow_special)) out.push_back(token_to_string(id));
    return out;
  }

  /// Same format as bpe.ts toJSON(): the two implementations can load each other's files.
  std::string to_json() const {
    std::string o = "{\"version\":2,\"boundary\":\"";
    o += boundary_ == Boundary::Prefix ? "prefix" : "suffix";
    o += "\",\"merges\":[";
    for (size_t i = 0; i < merges_.size(); ++i) {
      if (i) o += ',';
      o += '[';
      o += std::to_string(merges_[i].first);
      o += ',';
      o += std::to_string(merges_[i].second);
      o += ']';
    }
    o += "],\"specialTokens\":[";
    for (size_t i = 0; i < special_tokens_.size(); ++i) {
      if (i) o += ',';
      detail::json_string(o, special_tokens_[i]);
    }
    o += "]}";
    return o;
  }

  static Tokenizer from_json(std::string_view json) {
    detail::JsonReader r{json};
    Boundary boundary = Boundary::Prefix;
    std::vector<std::pair<uint32_t, uint32_t>> merges;
    std::vector<std::string> specials;
    uint64_t version = 0;
    r.expect('{');
    if (!r.eat('}')) {
      do {
        const std::string key = r.string();
        r.expect(':');
        if (key == "version") {
          version = r.number();
        } else if (key == "boundary") {
          const std::string b = r.string();
          if (b == "prefix") boundary = Boundary::Prefix;
          else if (b == "suffix") boundary = Boundary::Suffix;
          else r.fail("boundary must be \"prefix\" or \"suffix\"");
        } else if (key == "merges") {
          r.expect('[');
          if (!r.eat(']')) {
            do {
              r.expect('[');
              const uint64_t a = r.number();
              r.expect(',');
              const uint64_t b = r.number();
              r.expect(']');
              merges.emplace_back(uint32_t(a), uint32_t(b));
            } while (r.eat(','));
            r.expect(']');
          }
        } else if (key == "specialTokens") {
          r.expect('[');
          if (!r.eat(']')) {
            do specials.push_back(r.string());
            while (r.eat(','));
            r.expect(']');
          }
        } else {
          r.skip_value();
        }
      } while (r.eat(','));
      r.expect('}');
    }
    if (version != 2) throw std::runtime_error("Unsupported tokenizer version " + std::to_string(version));
    return Tokenizer(boundary, std::move(merges), std::move(specials));
  }

 private:
  struct Cache {
    uint64_t owner = 0;
    detail::UnitMap map;  // unit -> (offset << 32 | length) into ids
    std::vector<uint32_t> ids;
    detail::SegmentScratch seg;
    std::vector<uint32_t> scratch;
    detail::ShortCache short_units;
  };

  Tokenizer(Boundary boundary, std::vector<std::pair<uint32_t, uint32_t>> merges,
            std::vector<std::string> specials)
      : boundary_(boundary), merges_(std::move(merges)), instance_(detail::next_instance_id()) {
    if (merges_.size() > (1u << 30)) throw std::invalid_argument("Too many merges");
    auto add = [&](const char* p, size_t n) {
      tok_off_.push_back(uint32_t(arena_.size()));
      tok_len_.push_back(uint32_t(n));
      arena_.append(p, n);
    };
    for (int i = 0; i < 256; ++i) {
      const char c = char(i);
      add(&c, 1);
    }
    add(" ", 1);  // kBoundaryId decodes as a space
    for (size_t i = 0; i < merges_.size(); ++i) {
      const auto [a, b] = merges_[i];
      const uint32_t id = detail::kFirstMergeId + uint32_t(i);
      if (a >= id || b >= id) throw std::invalid_argument("Merge " + std::to_string(i) + " refers to a later id");
      ranks_.find_or_insert(detail::pair_key(a, b), uint32_t(i));
      const std::string bytes = arena_.substr(tok_off_[a], tok_len_[a]) + arena_.substr(tok_off_[b], tok_len_[b]);
      add(bytes.data(), bytes.size());
    }
    special_first_ = uint32_t(tok_off_.size());
    for (auto& s : specials) {
      if (std::find(special_tokens_.begin(), special_tokens_.end(), s) != special_tokens_.end()) continue;
      add(s.data(), s.size());
      special_tokens_.push_back(std::move(s));
    }
    arena_.append(64, '\0');  // copy_small reads past the end
    specials_ = detail::SpecialMatcher(special_tokens_);
    build_whole_token_map();
  }

  /// Records every short unit that BPE turns into exactly one token, by running
  /// BPE on it, so the encode fast path never disagrees with the merge rules.
  void build_whole_token_map() {
    std::vector<std::pair<detail::Key16, uint32_t>> entries;
    std::vector<uint32_t> base, ids, scratch;
    uint8_t bytes[detail::kShortUnit + 16];
    for (uint32_t id = 0; id < special_first_; ++id) {
      if (id == kBoundaryId) continue;
      base.clear();
      expand_base(id, base);
      // A unit is bytes with at most one marker, at the front (prefix) or back (suffix).
      bool marked = false;
      if (boundary_ == Boundary::Prefix && base.front() == kBoundaryId) marked = true, base.erase(base.begin());
      if (boundary_ == Boundary::Suffix && base.back() == kBoundaryId) marked = true, base.pop_back();
      if (base.empty() || base.size() > detail::kShortUnit ||
          std::find(base.begin(), base.end(), kBoundaryId) != base.end())
        continue;
      std::fill(std::begin(bytes), std::end(bytes), 0);
      for (size_t k = 0; k < base.size(); ++k) bytes[k] = uint8_t(base[k]);
      ids = detail::unit_ids(bytes, base.size(), marked, boundary_);
      apply_merges(ids, scratch);
      if (ids.size() == 1 && ids[0] == id) entries.emplace_back(detail::make_key16(bytes, base.size(), marked), id);
    }
    whole_.build(std::move(entries));
  }

  void expand_base(uint32_t id, std::vector<uint32_t>& out) const {
    if (id < detail::kFirstMergeId) {
      out.push_back(id);
    } else {
      const auto [a, b] = merges_[id - detail::kFirstMergeId];
      expand_base(a, out);
      expand_base(b, out);
    }
  }

  static Tokenizer train_views(std::span<const std::string_view> docs, const TrainOptions& opt) {
    using namespace detail;
    const Boundary mode = opt.boundary;
    std::vector<std::string> specials;
    for (const auto& s : opt.special_tokens)
      if (std::find(specials.begin(), specials.end(), s) == specials.end()) specials.push_back(s);
    if (opt.vocab_size < kFirstMergeId + specials.size())
      throw std::invalid_argument("vocab_size is smaller than 257 + special tokens");
    if (opt.vocab_size > (1u << 30)) throw std::invalid_argument("vocab_size too large");
    const size_t num_merges = opt.vocab_size - kFirstMergeId - specials.size();
    const SpecialMatcher matcher(specials);

    // 1. Count distinct units, in parallel across documents.
    // Documents in chunks of 8 through the pool's per-cache-group queues;
    // each thread counts into its own maps (by slot), so no shared counter.
    const size_t doc_chunks = (docs.size() + 7) / 8;
    const unsigned n_threads = unsigned(parallel_slots(doc_chunks, opt.threads));
    std::vector<UnitMap> local(n_threads);  // long units
    std::vector<CountMap16> local16(n_threads);  // units of up to 15 bytes
    std::vector<SegmentScratch> bufs(n_threads);
    parallel_for_slots(doc_chunks, opt.threads, [&](size_t c, size_t me) {
      UnitMap& counts = local[me];
      CountMap16& counts16 = local16[me];
      SegmentScratch& buf = bufs[me];
      auto count_part = [&](std::string_view part) {
        if (part.empty()) return;
        segment(part, mode, buf, [&](const uint8_t* p, size_t n, bool marked) {
          if (n <= kShortUnit) counts16.add(make_key16(p, n, marked), 1);
          else ++counts.upsert(p, n, marked);
        });
      };
      for (size_t d = c * 8; d < std::min(c * 8 + 8, docs.size()); ++d) {
        const std::string_view doc = docs[d];
        size_t pos = 0;
        for (uint32_t which = 0;;) {
          const size_t at = matcher.find(doc, pos, which);
          if (at == std::string_view::npos) {
            count_part(doc.substr(pos));
            break;
          }
          count_part(doc.substr(pos, at - pos));
          pos = at + specials[which].size();
        }
      }
    });
    for (unsigned t = 1; t < n_threads; ++t) {
      local[t].for_each([&](const uint8_t* p, size_t n, bool m, uint64_t f) { local[0].upsert(p, n, m) += f; });
      local[t] = UnitMap();
      local16[t].for_each([&](Key16 k, uint64_t f) { local16[0].add(k, f); });
      local16[t] = CountMap16();
    }

    // 2. Each distinct unit becomes a word: a run of ids that merges shrink in place.
    std::vector<uint32_t> ids;
    std::vector<size_t> word_off;
    std::vector<uint32_t> word_len;
    std::vector<uint64_t> freq;
    ids.reserve(local[0].key_bytes() + local[0].size() + local16[0].size() * 8);
    auto add_word = [&](const uint8_t* p, size_t n, bool marked, uint64_t f) {
      word_off.push_back(ids.size());
      if (marked && mode == Boundary::Prefix) ids.push_back(kBoundaryId);
      ids.insert(ids.end(), p, p + n);
      if (marked && mode == Boundary::Suffix) ids.push_back(kBoundaryId);
      word_len.push_back(uint32_t(ids.size() - word_off.back()));
      freq.push_back(f);
    };
    local16[0].for_each([&](Key16 k, uint64_t f) {
      uint8_t bytes[16];
      bool marked;
      const size_t n = unpack_key16(k, bytes, marked);
      add_word(bytes, n, marked, f);
    });
    local[0].for_each(add_word);
    local.clear();
    local16.clear();
    const size_t n_words = freq.size();

    // 3. Pair statistics. Each pair gets a dense index.
    PairMap index;
    std::vector<uint64_t> pair_keys;
    std::vector<int64_t> counts;
    std::vector<std::vector<uint32_t>> where;  // words that (may) contain the pair
    std::vector<uint32_t> stamp;               // last merge that touched the pair
    std::vector<int64_t> before;
    auto pair_index = [&](uint32_t a, uint32_t b) {
      const uint64_t key = pair_key(a, b);
      const uint32_t idx = index.find_or_insert(key, uint32_t(pair_keys.size()));
      if (idx == pair_keys.size()) {
        pair_keys.push_back(key);
        counts.push_back(0);
        where.emplace_back();
        stamp.push_back(~0u);
        before.push_back(0);
      }
      return idx;
    };
    for (uint32_t w = 0; w < n_words; ++w) {
      const uint32_t* p = ids.data() + word_off[w];
      for (uint32_t i = 0; i + 1 < word_len[w]; ++i) {
        const uint32_t idx = pair_index(p[i], p[i + 1]);
        counts[idx] += int64_t(freq[w]);
        if (where[idx].empty() || where[idx].back() != w) where[idx].push_back(w);
      }
    }

    // Max-heap on count; ties go to the smaller pair (deterministic, same as bpe.ts).
    struct Entry {
      int64_t count;
      uint64_t key;
      uint32_t idx;
    };
    auto worse = [](const Entry& x, const Entry& y) {
      return x.count < y.count || (x.count == y.count && x.key > y.key);
    };
    std::priority_queue<Entry, std::vector<Entry>, decltype(worse)> heap(worse);
    for (uint32_t i = 0; i < pair_keys.size(); ++i)
      if (counts[i] > 0) heap.push({counts[i], pair_keys[i], i});

    // 4. Merge loop.
    std::vector<std::pair<uint32_t, uint32_t>> merges;
    merges.reserve(num_merges);
    std::vector<uint32_t> touched;
    const FindPairFn find_pair = kernels().find_pair;
    while (merges.size() < num_merges) {
      uint32_t best = ~0u;
      while (!heap.empty()) {
        const Entry e = heap.top();
        heap.pop();
        if (counts[e.idx] == e.count) {
          best = e.idx;
          break;
        }
      }
      if (best == ~0u || uint64_t(counts[best]) < opt.min_frequency) break;

      const uint32_t a = uint32_t(pair_keys[best] >> 32), b = uint32_t(pair_keys[best]);
      const uint32_t new_id = kFirstMergeId + uint32_t(merges.size());
      const uint32_t merge_no = uint32_t(merges.size());
      merges.emplace_back(a, b);

      const std::vector<uint32_t> words = std::move(where[best]);
      where[best] = {};
      counts[best] = 0;
      touched.clear();
      auto touch = [&](uint32_t idx) {
        if (stamp[idx] != merge_no) {
          stamp[idx] = merge_no;
          before[idx] = counts[idx];
          touched.push_back(idx);
        }
      };
      for (const uint32_t w : words) {
        uint32_t* p = ids.data() + word_off[w];
        const uint32_t len = word_len[w];
        size_t i = find_pair(p, 0, len, a, b);
        if (i == len) continue;  // stale: an earlier merge consumed a or b here
        const int64_t f = int64_t(freq[w]);
        for (uint32_t k = 0; k + 1 < len; ++k) {
          const uint32_t idx = index.find(pair_key(p[k], p[k + 1]));
          if (idx == best) continue;
          touch(idx);
          counts[idx] -= f;
        }
        // Merge in place, jumping between occurrences with the SIMD pair search.
        size_t j = i;
        while (i < len) {
          p[j++] = new_id;
          i += 2;
          const size_t nx = find_pair(p, i, len, a, b);
          std::memmove(p + j, p + i, (nx - i) * sizeof(uint32_t));
          j += nx - i;
          i = nx;
        }
        word_len[w] = uint32_t(j);
        for (uint32_t k = 0; k + 1 < j; ++k) {
          const uint32_t x = p[k], y = p[k + 1];
          const uint32_t idx = pair_index(x, y);
          touch(idx);
          counts[idx] += f;
          if ((x == new_id || y == new_id) && (where[idx].empty() || where[idx].back() != w))
            where[idx].push_back(w);
        }
      }
      for (const uint32_t idx : touched)
        if (counts[idx] != before[idx] && counts[idx] > 0) heap.push({counts[idx], pair_keys[idx], idx});
      if (opt.on_progress) opt.on_progress(merges.size(), num_merges);
    }

    return Tokenizer(mode, std::move(merges), std::move(specials));
  }

  void encode_part(std::string_view part, std::vector<uint32_t>& out, Cache& cache) const {
    detail::segment(part, boundary_, cache.seg, [&](const uint8_t* p, size_t n, bool marked) {
      if (n <= detail::kShortUnit) {
        // Most units are one token: one lookup in a table that fits in L2.
        const detail::Key16 key = detail::make_key16(p, n, marked);
        const uint32_t id = whole_.find(key);
        if (id != detail::WholeTokenMap::kNone) {
          out.push_back(id);
          return;
        }
        // Otherwise the per-thread short-unit cache, then BPE on the stack.
        detail::ShortCache::Slot& slot = cache.short_units.upsert(key);
        if (slot.n) {
          cache.short_units.read(slot, out);
          return;
        }
        uint32_t ids[detail::kShortUnit + 1];
        size_t k = 0;
        if (marked && boundary_ == Boundary::Prefix) ids[k++] = kBoundaryId;
        for (size_t i = 0; i < n; ++i) ids[k++] = p[i];
        if (marked && boundary_ == Boundary::Suffix) ids[k++] = kBoundaryId;
        k = merge_small(ids, k);
        out.insert(out.end(), ids, ids + k);
        cache.short_units.store(slot, ids, uint32_t(k));
        if (cache.short_units.full()) cache.short_units.clear();
        return;
      }
      // Long units (indentation, long numbers, long words): per-thread cache.
      bool inserted;
      uint64_t& v = cache.map.upsert(p, n, marked, &inserted);
      if (!inserted) {
        const uint32_t* src = cache.ids.data() + (v >> 32);
        out.insert(out.end(), src, src + uint32_t(v));
        return;
      }
      std::vector<uint32_t> ids = detail::unit_ids(p, n, marked, boundary_);
      apply_merges(ids, cache.scratch);
      v = (uint64_t(cache.ids.size()) << 32) | ids.size();
      cache.ids.insert(cache.ids.end(), ids.begin(), ids.end());
      out.insert(out.end(), ids.begin(), ids.end());
      if (cache.map.size() > (1u << 16) || cache.ids.size() > (1u << 22)) {
        cache.map.clear();
        cache.ids.clear();
      }
    });
  }

  uint32_t rank(uint32_t a, uint32_t b) const { return ranks_.find(detail::pair_key(a, b)); }

  static constexpr size_t kSmallUnit = 64;

  /// BPE on up to kSmallUnit ids, in place; returns the new length. Keeps the
  /// rank of every adjacent pair and, after each merge round, looks up only the
  /// pairs next to merged positions, so a unit costs about n + 2 * merges lookups.
  size_t merge_small(uint32_t* ids, size_t n) const {
    constexpr uint32_t kNone = detail::PairMap::kNone;
    uint32_t r[kSmallUnit];
    for (size_t i = 0; i + 1 < n; ++i) r[i] = rank(ids[i], ids[i + 1]);
    while (n > 1) {
      uint32_t best = kNone;
      for (size_t i = 0; i + 1 < n; ++i) best = std::min(best, r[i]);
      if (best == kNone) break;
      const uint32_t new_id = detail::kFirstMergeId + best;
      // r[i] == best exactly when (ids[i], ids[i+1]) is the pair being merged.
      size_t j = 0, prev_old = 0;
      bool prev_merged = false;
      for (size_t i = 0; i < n; ++j) {
        const bool merged = i + 1 < n && r[i] == best;
        const size_t old = i;
        ids[j] = merged ? new_id : ids[i];
        i += merged ? 2 : 1;
        if (j > 0) r[j - 1] = (merged || prev_merged) ? rank(ids[j - 1], ids[j]) : r[prev_old];
        prev_old = old;
        prev_merged = merged;
      }
      n = j;
    }
    return n;
  }

  /// Applies merges lowest rank first, all occurrences left to right, as in training.
  void apply_merges(std::vector<uint32_t>& ids, std::vector<uint32_t>& scratch) const {
    constexpr uint32_t kNone = detail::PairMap::kNone;
    if (ids.size() <= kSmallUnit) {
      ids.resize(merge_small(ids.data(), ids.size()));
      return;
    }
    // Long units (long digit or whitespace runs): linked list + min-heap, O(n log n).
    // Ties in rank go to the leftmost position, which matches the left-to-right pass.
    const size_t n = ids.size();
    scratch.assign(2 * n, 0);
    int32_t* prev = reinterpret_cast<int32_t*>(scratch.data());
    int32_t* next = prev + n;
    for (size_t i = 0; i < n; ++i) prev[i] = int32_t(i) - 1, next[i] = i + 1 < n ? int32_t(i + 1) : -1;
    std::priority_queue<uint64_t, std::vector<uint64_t>, std::greater<>> heap;
    auto push = [&](int32_t i) {
      if (i < 0 || next[i] < 0) return;
      const uint32_t r = rank(ids[i], ids[next[i]]);
      if (r != kNone) heap.push((uint64_t(r) << 32) | uint32_t(i));
    };
    for (size_t i = 0; i + 1 < n; ++i) push(int32_t(i));
    while (!heap.empty()) {
      const uint64_t top = heap.top();
      heap.pop();
      const uint32_t r = uint32_t(top >> 32);
      const int32_t i = int32_t(uint32_t(top));
      if (ids[i] == kNone || next[i] < 0 || rank(ids[i], ids[next[i]]) != r) continue;
      const int32_t k = next[i];
      ids[i] = detail::kFirstMergeId + r;
      ids[k] = kNone;
      next[i] = next[k];
      if (next[k] >= 0) prev[next[k]] = i;
      push(prev[i]);
      push(i);
    }
    size_t j = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) ids[j++] = ids[i];
    ids.resize(j);
  }

  void expand(uint32_t id, std::string& s) const {
    if (id == kBoundaryId) {
      s += marker_string();
    } else if (id < 256) {
      s += char(id);
    } else {
      const auto [a, b] = merges_[id - detail::kFirstMergeId];
      expand(a, s);
      expand(b, s);
    }
  }

  Cache& thread_cache() const {
    thread_local Cache cache;
    if (cache.owner != instance_) {
      cache.owner = instance_;
      cache.map.clear();
      cache.ids.clear();
      cache.short_units.clear();
    }
    return cache;
  }

  static unsigned thread_count(unsigned requested, size_t work) {
    unsigned t = requested ? requested : std::max(1u, detail::pool_threads());
    return unsigned(std::max<size_t>(1, std::min<size_t>(t, work)));
  }

  /// Runs f once on each of up to `requested` pool workers (0 = all), at most `work`.
  template <class F>
  static void run_threads(unsigned requested, size_t work, F&& f) {
    detail::parallel_for(thread_count(requested, work), requested, [&](size_t) { f(); });
  }

  Boundary boundary_;
  std::vector<std::pair<uint32_t, uint32_t>> merges_;
  detail::PairMap ranks_;
  std::vector<uint32_t> tok_off_, tok_len_;  // id -> bytes in arena_
  std::string arena_;
  std::vector<std::string> special_tokens_;
  uint32_t special_first_ = 0;
  detail::SpecialMatcher specials_;
  detail::WholeTokenMap whole_;  // short unit -> its single token
  uint64_t instance_;
};

}  // namespace bpe
