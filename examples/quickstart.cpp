// Copyright 2026 Martin Juul Christiansen
// SPDX-License-Identifier: Apache-2.0

// Quickstart: load a vocabulary, tokenize, compress, and get the text back.
//
//   g++ -std=c++20 -O2 -pthread -Iinclude examples/quickstart.cpp -o quickstart
//   ./quickstart vocab/prefix-8k.json
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "densetok.hpp"

static std::string read_file(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(std::string("cannot open ") + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

int main(int argc, char** argv) {
  const char* vocab = argc > 1 ? argv[1] : "vocab/prefix-8k.json";
  const auto tok = densetok::Tokenizer::from_json(read_file(vocab));
  std::printf("loaded %s: %zu tokens, %s boundary markers\n", vocab, tok.vocab_size(),
              tok.boundary() == densetok::Boundary::Prefix ? "prefix" : "suffix");

  const std::string text = "The quick brown fox jumps over the lazy dog.\n  Indented line, tabs\tand all.";

  // 1. Text -> token ids -> text.
  const std::vector<uint32_t> ids = tok.encode(text);
  std::printf("\n%zu bytes -> %zu tokens:\n", text.size(), ids.size());
  for (uint32_t id : ids) std::printf("[%s]", tok.token_to_string(id).c_str());
  std::printf("\n");
  if (tok.decode(ids) != text) return std::puts("round trip failed"), 1;

  // 2. Text -> compressed token stream -> text (or ids).
  const std::string stream = tok.compress(text);  // Codec::Dense by default
  std::printf("\ncompressed stream: %zu bytes (%.2f bytes per token)\n", stream.size(),
              double(stream.size()) / ids.size());
  if (tok.decompress(stream) != text) return std::puts("stream round trip failed"), 1;
  if (tok.decompress_ids(stream) != ids) return std::puts("stream ids differ"), 1;

  // 3. Corruption is detected, not silently decoded.
  std::string damaged = stream;
  damaged[damaged.size() / 2] ^= 0x10;
  try {
    tok.decompress(damaged);
    std::puts("corruption went unnoticed");
    return 1;
  } catch (const std::exception& e) {
    std::printf("damaged stream rejected: %s\n", e.what());
  }

  // 4. Training a small vocabulary of your own (normally on megabytes of text).
  densetok::TrainOptions opt;
  opt.vocab_size = 300;  // 256 bytes + the marker + 43 learned tokens
  opt.boundary = densetok::Boundary::Prefix;
  const auto mine = densetok::Tokenizer::train(std::string(200, ' ') + text + text + text, opt);
  std::printf("\ntrained a %zu-token vocabulary; the text is %zu tokens with it\n", mine.vocab_size(),
              mine.encode(text).size());
  return 0;
}
