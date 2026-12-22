// Copyright 2026 Martin Juul Christiansen
// SPDX-License-Identifier: Apache-2.0

// Test and benchmark driver for bpe.hpp.
//   test train  <corpus> <vocab> <prefix|suffix> <out.json> [threads]
//   test encode <tok.json> <file> <out_ids.json>
//   test bench  <tok.json> <file>
//   test fuzz
// BPE_SIMD=scalar|sse2|avx2|avx512|neon forces one instruction set.
#include "bpe.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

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

int main(int argc, char** argv) {
  if (const char* want = std::getenv("BPE_SIMD")) {
    const std::string w = want;
    bpe::Simd s = w == "scalar" ? bpe::Simd::Scalar : w == "sse2" ? bpe::Simd::SSE2 : w == "avx2" ? bpe::Simd::AVX2
                : w == "avx512" ? bpe::Simd::AVX512 : bpe::Simd::NEON;
    if (!bpe::set_simd_level(s)) {
      std::fprintf(stderr, "%s not supported here\n", want);
      return 3;
    }
  }
  std::fprintf(stderr, "[simd: %s, best available: %s]\n", bpe::simd_name(bpe::simd_level()), bpe::simd_name(bpe::best_simd()));
  const std::string cmd = argc > 1 ? argv[1] : "";
  if (cmd == "train") {
    const std::string corpus = read_file(argv[2]);
    std::vector<std::string_view> docs;
    for (size_t pos = 0;;) {
      const size_t z = corpus.find('\0', pos);
      docs.push_back(std::string_view(corpus).substr(pos, z == std::string::npos ? std::string::npos : z - pos));
      if (z == std::string::npos) break;
      pos = z + 1;
    }
    bpe::TrainOptions opt;
    opt.vocab_size = std::stoul(argv[3]);
    opt.boundary = std::string(argv[4]) == "suffix" ? bpe::Boundary::Suffix : bpe::Boundary::Prefix;
    opt.special_tokens = {"<|endoftext|>"};
    opt.threads = argc > 6 ? std::stoul(argv[6]) : 0;
    const double t0 = now();
    const auto tok = bpe::Tokenizer::train(docs, opt);
    std::printf("train: %.2f s, %.1f MB/s, vocab %zu\n", now() - t0, corpus.size() / 1e6 / (now() - t0), tok.vocab_size());
    std::ofstream(argv[5], std::ios::binary) << tok.to_json();
  } else if (cmd == "encode") {
    const auto tok = bpe::Tokenizer::from_json(read_file(argv[2]));
    const std::string text = read_file(argv[3]);
    const auto ids = tok.encode(text);
    check(tok.decode(ids) == text, "round trip of " + std::string(argv[3]));
    std::ofstream out(argv[4]);
    out << '[';
    for (size_t i = 0; i < ids.size(); ++i) out << (i ? "," : "") << ids[i];
    out << ']';
  } else if (cmd == "bench") {
    const auto tok = bpe::Tokenizer::from_json(read_file(argv[2]));
    const std::string text = read_file(argv[3]);
    std::vector<std::string_view> docs;
    for (size_t pos = 0; pos < text.size();) {
      const size_t z = std::min(text.find('\0', pos), text.size());
      docs.push_back(std::string_view(text).substr(pos, z - pos));
      pos = z + 1;
    }
    auto best = [](auto&& f) {
      double b = 1e9;
      for (int r = 0; r < 3; ++r) {
        const double t0 = now();
        f();
        b = std::min(b, now() - t0);
      }
      return b;
    };
    std::vector<uint32_t> ids;
    tok.encode(text);  // warm the cache, as in steady-state use
    const double enc = best([&] { ids = tok.encode(text); });
    bpe::Tokenizer cold = bpe::Tokenizer::from_json(tok.to_json());
    const double t0 = now();
    (void)cold.encode(text);
    const double enc_cold = now() - t0;
    std::string back;
    const double dec = best([&] { back = tok.decode(ids); });
    check(back == text, "bench round trip");
    std::vector<std::vector<uint32_t>> batch;
    const double encb = best([&] { batch = tok.encode_batch(docs); });
    const double mb = text.size() / 1e6;
    std::printf("encode: %.0f MB/s warm, %.0f MB/s cold | batch(%u threads): %.0f MB/s | decode: %.0f MB/s | %.2f bytes/token\n",
                mb / enc, mb / enc_cold, std::thread::hardware_concurrency(), mb / encb, mb / dec,
                double(text.size()) / ids.size());
  } else if (cmd == "fuzz") {
    for (const char* mode : {"prefix", "suffix"}) {
      // A small tokenizer trained on synthetic text, in each boundary mode.
      bpe::TrainOptions opt;
      opt.vocab_size = 600;
      opt.boundary = std::string(mode) == "suffix" ? bpe::Boundary::Suffix : bpe::Boundary::Prefix;
      opt.special_tokens = {"<|endoftext|>", "<|end|>", "<x>"};
      std::string seedtext;
      for (int i = 0; i < 400; ++i) seedtext += "the quick brown fox  jumps\n\tover 12345 æble øl 😀 it's <|end|>dog. ";
      const auto tok = bpe::Tokenizer::train(seedtext, opt);
      const auto reloaded = bpe::Tokenizer::from_json(tok.to_json());
      check(reloaded.to_json() == tok.to_json(), "json round trip");

      std::mt19937_64 rng(42);
      const std::vector<std::string> alphabet = {" ", " ", " ", "\n", "\t", "a", "b", "the", ".", "'", "s", "ll",
                                                 "é", "😀", "1", "<|endoftext|>", "<|end|>", "<x", ">", "\xff",
                                                 "\xc3", "\xe2\x82", "\xf0\x9f", "\x80", std::string(1, '\0')};
      for (int n = 0; n < 200000; ++n) {
        std::string s;
        const int len = int(rng() % (n % 100 == 0 ? 400 : 14));
        for (int i = 0; i < len; ++i) s += alphabet[rng() % alphabet.size()];
        if (n % 3 == 0)
          for (int i = 0; i < int(rng() % 8); ++i) s += char(rng());
        check(tok.decode(tok.encode(s)) == s, std::string(mode) + " fuzz round trip");
        check(tok.decode(tok.encode(s, false)) == s, std::string(mode) + " fuzz round trip, no specials");
      }
      // Lengths around the switch from the small-unit merge to the heap-based one.
      for (int len = 50; len < 80; ++len) {
        const std::string spaces(len, ' '), digits(len, '7');
        check(tok.decode(tok.encode(spaces)) == spaces && tok.decode(tok.encode(digits)) == digits, "long runs");
      }
      // Thread safety: many threads encoding at once must match single-threaded output.
      std::vector<std::string> texts;
      for (int i = 0; i < 2000; ++i) texts.push_back(seedtext.substr(rng() % 5000, rng() % 3000));
      std::vector<std::string_view> views(texts.begin(), texts.end());
      const auto batch = tok.encode_batch(views, 8);
      for (size_t i = 0; i < texts.size(); ++i) check(batch[i] == tok.encode(texts[i]), "batch == serial");
      std::printf("%s: fuzz ok, vocab %zu, tokens of \"the fox dog.\":", mode, tok.vocab_size());
      for (auto& t : tok.tokenize("the fox dog.")) std::printf(" [%s]", t.c_str());
      std::printf("\n");
    }
  } else {
    std::fprintf(stderr, "usage: see header comment\n");
    return 2;
  }
}
