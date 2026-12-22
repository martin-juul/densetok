// Copyright 2026 Martin Juul Christiansen
// SPDX-License-Identifier: Apache-2.0

// Command-line tool, test and benchmark driver for densetok.hpp.
//   dtk_test train <corpus> <vocab> <prefix|suffix> <out.json> [threads] [overshoot]
//                                              train a vocabulary (documents split by \0 bytes)
//   dtk_test count <vocab.json> <text>         token count of a file
//   dtk_test bench <vocab.json> <bpe.json> <text>  speed and size against bpe.hpp, zstd
//   dtk_test ref   <vocab.json> <text>         encoder vs an independent, slow reference
//   dtk_test codec <vocab.json>                every codec round-trips random id streams
//   dtk_test par   <vocab.json> <text> <vocab2.json>  parallel paths match the serial ones
//   dtk_test fuzz                              corrupted streams are always rejected
//   dtk_test crc                               CRC32C implementations agree
//   dtk_test topo                              CPU topology, thread pool and shared cache
// BPE_SIMD=scalar|sse2|avx2|avx512|neon forces one instruction set.
#include <thread>

#if !defined(DTK_NO_ZSTD)  // build with -DDTK_NO_ZSTD where libzstd is missing
#define DENSETOK_ZSTD 1
#include <zstd.h>
#endif
#include "densetok.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>

#if defined(DENSETOK_ZSTD)
static const std::vector<densetok::Codec> kCodecs = {densetok::Codec::Dense, densetok::Codec::Rans, densetok::Codec::DenseZstd};
#else
static const std::vector<densetok::Codec> kCodecs = {densetok::Codec::Dense, densetok::Codec::Rans};
#endif

static std::string read_file(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(std::string("cannot open ") + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    std::exit(1);
  }
}
template <class F>
static double best_of(int reps, F&& f) {
  double b = 1e9;
  for (int r = 0; r < reps; ++r) {
    const double t0 = now();
    f();
    b = std::min(b, now() - t0);
  }
  return b;
}
/// Rewrites a v2 stream in the v1 layout: 8-byte header, blocks without CRCs.
static std::string to_v1(const std::string& z) {
  std::string out = "DTK1";
  out += z[4];
  out.append(3, '\0');
  for (size_t pos = 20; pos < z.size();) {
    uint32_t bytes;
    std::memcpy(&bytes, z.data() + pos + 4, 4);
    out.append(z, pos, 8);
    out.append(z, pos + 12, bytes);
    pos += 12 + bytes;
  }
  return out;
}

static std::vector<std::string_view> split_docs(const std::string& s) {
  std::vector<std::string_view> docs;
  for (size_t pos = 0;;) {
    const size_t z = s.find('\0', pos);
    docs.push_back(std::string_view(s).substr(pos, z == std::string::npos ? std::string::npos : z - pos));
    if (z == std::string::npos) break;
    pos = z + 1;
  }
  return docs;
}

int main(int argc, char** argv) {
  if (const char* want = std::getenv("BPE_SIMD")) {
    const std::string w = want;
    const bpe::Simd s = w == "scalar" ? bpe::Simd::Scalar : w == "sse2" ? bpe::Simd::SSE2 : w == "avx2" ? bpe::Simd::AVX2
                      : w == "avx512" ? bpe::Simd::AVX512 : bpe::Simd::NEON;
    if (!bpe::set_simd_level(s)) return std::fprintf(stderr, "%s not supported here\n", want), 3;
  }
  const std::string cmd = argc > 1 ? argv[1] : "";

  if (cmd == "train") {
    const std::string corpus = read_file(argv[2]);
    densetok::TrainOptions opt;
    opt.vocab_size = std::stoul(argv[3]);
    opt.boundary = std::string(argv[4]) == "suffix" ? bpe::Boundary::Suffix : bpe::Boundary::Prefix;
    opt.special_tokens = {"<|endoftext|>"};
    opt.threads = argc > 6 ? std::stoul(argv[6]) : 0;
    if (argc > 7) opt.overshoot = std::stod(argv[7]);
    opt.on_prune = [](size_t v, uint64_t total) { std::fprintf(stderr, "  vocab %zu: %llu tokens\n", v, (unsigned long long)total); };
    const double t0 = now();
    const auto tok = densetok::Tokenizer::train(split_docs(corpus), opt);
    std::printf("train: %.2f s, vocab %zu, dense code: ids below %u take 1 byte\n", now() - t0, tok.vocab_size(),
                tok.dense_one_byte_ids());
    std::ofstream(argv[5], std::ios::binary) << tok.to_json();

  } else if (cmd == "crc") {
    namespace dd = densetok::detail;
    check(dd::crc32c_sw(0, "123456789", 9) == 0xE3069283u, "CRC32C check value (software)");
    check(dd::crc32c(0, "123456789", 9) == 0xE3069283u, "CRC32C check value (dispatched)");
    std::mt19937_64 rng(3);
    std::string buf(1 << 20, '\0');
    for (auto& c : buf) c = char(rng());
    size_t checked = 0;
    for (size_t n = 0; n < 4000; ++n, ++checked)
      check(dd::crc32c(0, buf.data() + (n % 7), n) == dd::crc32c_sw(0, buf.data() + (n % 7), n), "hw == sw");
    for (int k = 0; k < 200; ++k, ++checked) {
      const size_t n = rng() % buf.size(), off = rng() % (buf.size() - n + 1);
      const uint32_t seed = uint32_t(rng());
      check(dd::crc32c(seed, buf.data() + off, n) == dd::crc32c_sw(seed, buf.data() + off, n), "hw == sw (long)");
      const size_t cut = n ? rng() % n : 0;  // chaining and combining agree with one pass
      const uint32_t whole = dd::crc32c_sw(0, buf.data() + off, n);
      check(dd::crc32c(dd::crc32c(0, buf.data() + off, cut), buf.data() + off + cut, n - cut) == whole, "chaining");
      check(dd::crc32c_combine(dd::crc32c(0, buf.data() + off, cut), dd::crc32c(0, buf.data() + off + cut, n - cut),
                               n - cut) == whole, "combine");
    }
    double t0 = now();
    uint32_t c = 0;
    for (int r = 0; r < 20; ++r) c = dd::crc32c(c, buf.data(), buf.size());
    const double gbs = 20.0 * buf.size() / 1e9 / (now() - t0);
    std::printf("crc ok: %zu cases, %s, %.1f GB/s (check %08x)\n", checked, dd::crc32c_impl_name(), gbs, c);

  } else if (cmd == "topo") {
    const auto& topo = bpe::detail::CpuTopology::get();
    std::printf("%zu cpus in %zu groups (pinning %s)\n", topo.cpus(), topo.groups.size(), topo.pin ? "on" : "off");
    for (size_t g = 0; g < topo.groups.size(); ++g) {
      const auto& grp = topo.groups[g];
      std::printf("  group %zu: %s-cores, node %d, domain %d, L3 %s (%zu MB), %zu KB L2 per cpu, cpus", g,
                  grp.efficient ? "E" : "P", grp.node, grp.domain, grp.llc.c_str(), grp.llc_size >> 20, grp.l2_share >> 10);
      for (int c : grp.cpus) std::printf(" %d", c);
      std::printf("\n");
    }
    std::printf("participation order:");
    for (const auto& [g, c] : bpe::detail::ThreadPool::get().placement()) std::printf(" cpu%d(g%zu)", c, g);
    std::printf("\n");
    // Every index runs exactly once, whatever the thread count; slots stay in range.
    for (unsigned th : {1u, 2u, 3u, 0u})
      for (size_t n : {size_t(1), size_t(7), size_t(1000), size_t(100003)}) {
        std::vector<std::atomic<int>> hit(n);
        const size_t slots = bpe::detail::parallel_slots(n, th);
        std::atomic<bool> bad_slot{false};
        bpe::detail::parallel_for_slots(n, th, [&](size_t i, size_t slot) {
          hit[i]++;
          if (slot >= slots) bad_slot = true;
        });
        for (size_t i = 0; i < n; ++i) check(hit[i] == 1, "pool ran an index other than once");
        check(!bad_slot, "slot out of range");
      }
    // Exceptions reach the caller; the pool keeps working afterwards.
    bool caught = false;
    try {
      bpe::detail::parallel_for(1000, 0, [](size_t i) {
        if (i == 500) throw std::runtime_error("boom");
      });
    } catch (const std::runtime_error&) {
      caught = true;
    }
    check(caught, "exception from a task was not rethrown");
    std::atomic<size_t> sum{0};
    bpe::detail::parallel_for(100, 0, [&](size_t i) { sum += i; });
    check(sum == 4950, "pool broken after an exception");
    // Nested calls run inline instead of deadlocking.
    std::atomic<size_t> inner{0};
    bpe::detail::parallel_for(8, 0, [&](size_t) { bpe::detail::parallel_for(8, 0, [&](size_t) { inner++; }); });
    check(inner == 64, "nested parallel_for");
    std::printf("pool ok\n");
    {
      // Shared unit cache under contention: writers and readers race on a
      // small table; every hit must return exactly the ids that were stored.
      densetok::detail::SharedUnitCache cache(64 << 10);
      std::atomic<size_t> hits{0}, bad{0};
      auto key_of = [](uint32_t x) { return densetok::detail::Key16{0x9E3779B97F4A7C15ull * (x + 1), (uint64_t(0x80) << 56) | x}; };
      std::vector<std::thread> ts;
      for (unsigned t = 0; t < 4; ++t)
        ts.emplace_back([&, t] {
          uint64_t r = 88172645463325252ull + t;
          uint32_t ids[densetok::detail::SharedUnitCache::kIds], got[densetok::detail::SharedUnitCache::kIds];
          for (int op = 0; op < 300000; ++op) {
            r ^= r << 13, r ^= r >> 7, r ^= r << 17;
            const uint32_t x = uint32_t(r % 5000);
            const densetok::detail::Key16 k = key_of(x);
            const uint64_t h = densetok::detail::hash_key16(k);
            const uint32_t n = 1 + x % densetok::detail::SharedUnitCache::kIds;
            if (r >> 63) {
              for (uint32_t i = 0; i < n; ++i) ids[i] = x * 31 + i;
              cache.put(k, h, ids, n);
            } else if (const uint32_t m = cache.get(k, h, got)) {
              ++hits;
              bool ok = m == n;
              for (uint32_t i = 0; ok && i < n; ++i) ok = got[i] == x * 31 + i;
              if (!ok) ++bad;
            }
          }
        });
      for (auto& th : ts) th.join();
      if (bad || !hits) {
        std::printf("FAIL: shared cache returned %zu wrong entries (%zu hits)\n", size_t(bad), size_t(hits));
        return 1;
      }
      std::printf("shared cache ok: %zu hits under contention, 0 wrong\n", size_t(hits));
    }

  } else if (cmd == "count") {
    const auto tok = densetok::Tokenizer::from_json(read_file(argv[2]));
    const std::string text = read_file(argv[3]);
    const auto ids = tok.encode(text);
    std::printf("%zu tokens, %.4f bytes/token\n", ids.size(), double(text.size()) / ids.size());

  } else if (cmd == "ref") {
    const auto tok = densetok::Tokenizer::from_json(read_file(argv[2]));
    const std::string text = read_file(argv[3]);
    // Independent greedy: std::map from symbol strings to ids, longest prefix first.
    std::map<std::vector<uint32_t>, uint32_t> vocab;
    size_t max_len = 0;
    for (uint32_t id = 0; id < tok.vocab_size(); ++id) {
      const auto& s = tok.token_symbols(id);
      if (!s.empty()) vocab[s] = id, max_len = std::max(max_len, s.size());
    }
    std::vector<uint32_t> expect;
    bpe::detail::SegmentScratch sc;
    const bool prefix = tok.boundary() == bpe::Boundary::Prefix;
    // Specials: this text has none of them, so encode it as one part.
    check(text.find("<|endoftext|>") == std::string::npos, "ref text must not contain special tokens");
    bpe::detail::segment(text, tok.boundary(), sc, [&](const uint8_t* p, size_t n, bool marked) {
      std::vector<uint32_t> sym;
      if (marked && prefix) sym.push_back(bpe::kBoundaryId);
      sym.insert(sym.end(), p, p + n);
      if (marked && !prefix) sym.push_back(bpe::kBoundaryId);
      for (size_t i = 0; i < sym.size();) {
        for (size_t len = std::min(max_len, sym.size() - i); len >= 1; --len) {
          const auto it = vocab.find(std::vector<uint32_t>(sym.begin() + i, sym.begin() + i + len));
          if (it != vocab.end()) {
            expect.push_back(it->second);
            i += len;
            break;
          }
        }
      }
    });
    const auto got = tok.encode(text);
    check(got == expect, "greedy encoder disagrees with the std::map reference");
    std::printf("ref ok: %zu tokens identical\n", got.size());

  } else if (cmd == "bench") {
    const auto dtk = densetok::Tokenizer::from_json(read_file(argv[2]));
    const auto bpe_tok = bpe::Tokenizer::from_json(read_file(argv[3]));
    const std::string text = read_file(argv[4]);
    const double mb = text.size() / 1e6;
    const int reps = 5;

    std::vector<uint32_t> ids_bpe, ids_dtk;
    bpe_tok.encode(text);  // warm the BPE caches, as in steady use
    const double enc_bpe = best_of(reps, [&] { ids_bpe = bpe_tok.encode(text); });
    const double enc_dtk = best_of(reps, [&] { ids_dtk = dtk.encode(text); });
    std::string back;
    const double dec_bpe = best_of(reps, [&] { back = bpe_tok.decode(ids_bpe); });
    check(back == text, "bpe round trip");
    const double dec_dtk = best_of(reps, [&] { back = dtk.decode(ids_dtk); });
    check(back == text, "densetok round trip");
    const double nt = double(ids_dtk.size());

    std::printf("text: %.1f MB, SIMD %s\n\n", mb, bpe::simd_name(bpe::simd_level()));
    std::printf("%-30s %12s %12s %14s %14s\n", "", "tokens", "bytes/token", "encode MB/s", "decode MB/s");
    std::printf("%-30s %12zu %12.3f %14.0f %14.0f\n", "BPE (bpe.hpp, warm cache)", ids_bpe.size(),
                double(text.size()) / ids_bpe.size(), mb / enc_bpe, mb / dec_bpe);
    std::printf("%-30s %12zu %12.3f %14.0f %14.0f\n", "densetok greedy", ids_dtk.size(), text.size() / nt,
                mb / enc_dtk, mb / dec_dtk);

    std::printf("\n%-30s %10s %12s %10s %16s %16s\n", "token storage", "MB", "bytes/token", "% of text",
                "write MB/s", "read MB/s");
    auto row = [&](const char* name, size_t bytes, double wr, double rd) {
      std::printf("%-30s %10.2f %12.3f %10.1f %16s %16s\n", name, bytes / 1e6, bytes / nt, 100.0 * bytes / text.size(),
                  wr > 0 ? std::to_string(int(mb / wr)).c_str() : "-", rd > 0 ? std::to_string(int(mb / rd)).c_str() : "-");
    };
    row("ids as uint32", ids_dtk.size() * 4, 0, 0);
    row("ids as uint16", ids_dtk.size() * 2, 0, 0);
    for (const auto codec : kCodecs) {
      std::string z;
      const double wr = best_of(reps, [&] { z = dtk.compress(text, codec); });
      const double rd = best_of(reps, [&] { back = dtk.decompress(z); });
      check(back == text, "stream round trip");
      std::vector<uint32_t> ids2;
      const double rd_ids = best_of(reps, [&] { ids2 = dtk.decompress_ids(z); });
      check(ids2 == ids_dtk, "stream ids round trip");
      std::string zi;
      const double wr_ids = best_of(reps, [&] { zi = dtk.compress_ids(ids_dtk, codec); });
      const char* name = codec == densetok::Codec::Dense  ? "densetok Dense (text->stream)"
                       : codec == densetok::Codec::Rans ? "densetok rANS (text->stream)"
                                                        : "densetok DenseZstd -3";
      row(name, z.size(), wr, rd);
      std::printf("%-30s %10s %12s %10s %16.0f %16.0f   (ids<->stream, M tokens/s)\n", "", "", "", "",
                  nt / 1e6 / wr_ids, nt / 1e6 / rd_ids);
    }
#if defined(DENSETOK_ZSTD)
    // Reference: zstd on the uint16 id array, and on the text itself.
    std::vector<uint16_t> u16(ids_dtk.begin(), ids_dtk.end());
    for (int level : {3, 19}) {
      std::string z(ZSTD_compressBound(u16.size() * 2), '\0');
      size_t zn = 0;
      const double wr = best_of(level == 19 ? 1 : reps, [&] { zn = ZSTD_compress(z.data(), z.size(), u16.data(), u16.size() * 2, level); });
      std::vector<uint16_t> out(u16.size());
      const double rd = best_of(reps, [&] { ZSTD_decompress(out.data(), out.size() * 2, z.data(), zn); });
      check(out == u16, "zstd ids");
      row(level == 3 ? "zstd -3 of uint16 ids" : "zstd -19 of uint16 ids", zn, wr, rd);
    }
    std::printf("\n%-30s %10s %12s %10s %16s %16s\n", "text compressors (no tokens)", "MB", "", "% of text",
                "compress MB/s", "decompress MB/s");
    for (int level : {3, 19}) {
      std::string z(ZSTD_compressBound(text.size()), '\0');
      size_t zn = 0;
      const double wr = best_of(level == 19 ? 1 : reps, [&] { zn = ZSTD_compress(z.data(), z.size(), text.data(), text.size(), level); });
      std::string out(text.size(), '\0');
      const double rd = best_of(reps, [&] { ZSTD_decompress(out.data(), out.size(), z.data(), zn); });
      check(out == text, "zstd text");
      std::printf("%-30s %10.2f %12s %10.1f %16.0f %16.0f\n", level == 3 ? "zstd -3" : "zstd -19", zn / 1e6, "",
                  100.0 * zn / text.size(), mb / wr, mb / rd);
    }
#endif

  } else if (cmd == "codec") {
    // Random id sequences through every codec: lengths around block and chunk
    // edges, skewed and uniform distributions (uniform hits 3-byte codewords).
    const auto tok = densetok::Tokenizer::from_json(read_file(argv[2]));
    std::mt19937_64 rng(11);
    const uint32_t V = uint32_t(tok.vocab_size());
    size_t checked = 0;
    for (int trial = 0; trial < 300; ++trial) {
      const size_t lens[] = {0, 1, 63, 64, 65, 127, 1000, 65535, 65536, 65537, 200000};
      const size_t n = trial < 11 ? lens[trial] : rng() % 300000;
      std::vector<uint32_t> ids(n);
      const int dist = trial % 4;
      for (auto& x : ids) {
        if (dist == 0) x = uint32_t(rng() % V);                                 // uniform
        else if (dist == 1) x = uint32_t(std::min<uint64_t>(V - 1, rng() % 300));  // mostly 1-2 bytes
        else if (dist == 2) x = (rng() % 50 == 0) ? V - 1 - uint32_t(rng() % 300) : uint32_t(rng() % 200);
        else x = uint32_t(rng() % std::max<uint32_t>(1, tok.dense_one_byte_ids()));  // all 1 byte
      }
      for (const auto codec : kCodecs) {
        const std::string z = tok.compress_ids(ids, codec);
        check(tok.decompress_ids(z) == ids, "codec id round trip");
        check(tok.decompress(z) == tok.decode(ids), "codec text round trip");
        ++checked;
      }
    }
    std::printf("codec ok: %zu streams (SIMD %s)\n", checked, bpe::simd_name(bpe::simd_level()));

  } else if (cmd == "par") {
    // Every parallel path must give byte-identical results to the serial one.
    std::mt19937_64 rng(5);
    std::string synth;
    const std::vector<std::string> bits = {"the", " ", " ", " ", "  ", "\n", "\t", "fox", "it's", "<|endoftext|>", "é", "😀",
                                           "123", ".", "'s", " a b", "x", "\xff", "\u3000"};
    while (synth.size() < 6000000) synth += bits[rng() % bits.size()];
    std::vector<std::string> texts = {read_file(argv[3]), synth};
    for (const char* path : {argv[2], argv[4]}) {
      const auto tok = densetok::Tokenizer::from_json(read_file(path));
      for (const auto& text : texts) {
        const auto ids = tok.encode(text);
        const std::string serial_text = tok.decode(ids);
        check(serial_text == text, "serial round trip");
        for (unsigned th : {2u, 3u, 8u}) {
          check(tok.encode_parallel(text, th) == ids, "encode_parallel");
          check(tok.decode(ids, th) == text, "parallel decode");
          for (const auto codec : kCodecs) {
            const std::string z1 = tok.compress_ids(ids, codec, 3, 1);
            const std::string zn = tok.compress_ids(ids, codec, 3, th);
            check(z1 == zn, "parallel compress is byte-identical");
            check(tok.decompress_ids(zn, th) == ids, "parallel decompress_ids");
            check(tok.decompress(zn, th) == text, "parallel decompress");
            check(tok.decompress(zn, 1) == text, "serial decompress");
          }
        }
      }
      std::printf("par ok: %s (%s)\n", path, tok.boundary() == bpe::Boundary::Prefix ? "prefix" : "suffix");
    }

  } else if (cmd == "fuzz") {
    std::string seed;
    for (int i = 0; i < 400; ++i) seed += "the quick brown fox  jumps\n\tover 12345 æble øl 😀 it's <|end|>dog. ";
    std::mt19937_64 rng(7);
    for (const auto mode : {bpe::Boundary::Prefix, bpe::Boundary::Suffix}) {
      densetok::TrainOptions opt;
      opt.vocab_size = 600;
      opt.boundary = mode;
      opt.special_tokens = {"<|endoftext|>", "<|end|>", "<x>"};
      const auto tok = densetok::Tokenizer::train(seed, opt);
      check(densetok::Tokenizer::from_json(tok.to_json()).to_json() == tok.to_json(), "json round trip");
      const std::vector<std::string> alphabet = {" ", " ", " ", "\n", "\t", "a", "b", "the", ".", "'", "s", "ll",
                                                 "é", "😀", "1", "<|endoftext|>", "<|end|>", "<x", ">", "\xff",
                                                 "\xc3", "\xe2\x82", "\xf0\x9f", "\x80", std::string(1, '\0')};
      size_t corrupt_caught = 0, corrupt_decoded = 0;
      for (int n = 0; n < 60000; ++n) {
        std::string s;
        const int len = int(rng() % (n % 100 == 0 ? 3000 : 14));
        for (int i = 0; i < len; ++i) s += alphabet[rng() % alphabet.size()];
        if (n % 3 == 0)
          for (int i = 0; i < int(rng() % 8); ++i) s += char(rng());
        const bool specials = n % 2;
        const auto ids = tok.encode(s, specials);
        check(tok.decode(ids) == s, "ids round trip");
        for (const auto codec : kCodecs) {
          const std::string z = tok.compress(s, codec, specials);
          check(tok.decompress(z) == s, "stream round trip");
          check(tok.decompress_ids(z) == ids, "stream ids");
          // The same stream rewritten as v1 (no checksums) must still decode.
          check(tok.decompress(to_v1(z)) == s, "v1 stream round trip");
          // Corrupt the stream: flip, cut or extend. Every corruption must be reported.
          std::string bad = z;
          switch (rng() % 3) {
            case 0: if (!bad.empty()) bad[rng() % bad.size()] ^= char(1 + rng() % 255); break;
            case 1: bad.resize(rng() % (bad.size() + 1)); break;
            default: bad += char(rng());
          }
          if (bad == z) continue;  // a "truncation" to the full length changes nothing
          try {
            (void)tok.decompress(bad);
            ++corrupt_decoded;
          } catch (const std::exception&) {
            ++corrupt_caught;
          }
          bool ids_threw = false;
          try {
            (void)tok.decompress_ids(bad);
          } catch (const std::exception&) {
            ids_threw = true;
          }
          check(ids_threw, "a corrupted stream decoded to ids without error");
        }
      }
      // Long inputs span several 65536-token blocks.
      std::string big;
      while (big.size() < 600000) big += alphabet[rng() % alphabet.size()];
      for (const auto codec : kCodecs)
        check(tok.decompress(tok.compress(big, codec)) == big, "multi-block round trip");
      // Over a million tokens: several DenseZstd blocks.
      std::string huge;
      while (huge.size() < 3000000) huge += alphabet[rng() % alphabet.size()];
      for (const auto codec : kCodecs) check(tok.decompress(tok.compress(huge, codec)) == huge, "multi-block round trip");
      check(corrupt_decoded == 0, "a corrupted stream decoded to text without error");
      std::printf("%s fuzz ok (corrupted streams: %zu, all rejected)\n",
                  mode == bpe::Boundary::Prefix ? "prefix" : "suffix", corrupt_caught);
    }
  } else {
    std::fprintf(stderr, "usage: see header comment\n");
    return 2;
  }
}
