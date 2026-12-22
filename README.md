# densetok

A fast, trainable tokenizer for C++ that can also store tokenized text in a compact, checksummed binary format.

You give it text, it gives you token ids, and it turns them back into exactly the same text. What sets it apart: the token stream itself is compressed. One call turns text into a stream about a third the size of the original, and reading that stream back to token ids runs at more than a billion tokens per second on one core.

It is two header-only libraries:

- **`densetok.hpp`**: the main tokenizer, with greedy longest-match encoding, a vocabulary trained for it, and compressed token streams.
- **`bpe.hpp`**: a classic byte-level BPE tokenizer (the kind GPT-style models use), with the same interface. densetok uses it to start training, and you can use it on its own.

> **Status:** experimental. The code is tested thoroughly (see [Testing](#testing)), but the API and the vocabulary file format may still change. It does not load the vocabularies of existing models (GPT, Llama, …); you train your own.

## What it's for

- **Storing and moving tokenized datasets.** A training corpus stored as densetok streams takes about 37% of the size of the text, or about 20% with the zstd codec, and decodes straight to ids for a training loop without re-tokenizing.
- **Tokenizing a lot of text quickly.** Encoding uses SIMD and every core; decoding runs at over 1 GB/s per core.
- **Data you need to trust.** Every block of a stream carries a CRC32C checksum. A damaged or truncated stream raises an error instead of decoding to wrong text.
- **Training a vocabulary for your own data**, such as code, logs or another language, with special tokens like `<|endoftext|>`.

It is probably not what you want if you need token ids compatible with an existing model, or if you mostly handle very short strings (a stream carries a few dozen bytes of headers and checksums).

## Quick start

It needs a C++20 compiler (tested with GCC 13 and Clang 18) and runs on Linux on x86-64 and ARM64. libzstd is optional.

The library is two headers in `include/`. Copy them into your project, or use CMake:

```cmake
add_subdirectory(densetok)
target_link_libraries(your_app PRIVATE densetok)
```

Then:

```cpp
#include "densetok.hpp"

// Load one of the included vocabularies (or one you trained, see below).
auto tok = densetok::Tokenizer::from_json(read_file("vocab/prefix-8k.json"));

// Text <-> token ids
std::vector<uint32_t> ids = tok.encode("The quick brown fox");
std::string text = tok.decode(ids);                  // exactly the input

// Text <-> compressed stream
std::string stream = tok.compress(big_text);         // ~37% of the text size
std::string back   = tok.decompress(stream);         // throws if the stream is damaged
std::vector<uint32_t> again = tok.decompress_ids(stream);
```

[`examples/quickstart.cpp`](examples/quickstart.cpp) is a complete program. To build and run it:

```sh
cmake -B build && cmake --build build -j
./build/quickstart vocab/prefix-8k.json
```

```
75 bytes -> 30 tokens:
[▁The][▁qu][ick][▁b][row][n][▁f][ox][▁j][ump][s][▁over][▁the][▁la][zy] ...
damaged stream rejected: Corrupt densetok stream: block checksum mismatch
```

`▁` marks the start of a word (more under [How it works](#how-it-works)).

## Training a vocabulary

From code:

```cpp
densetok::TrainOptions opt;
opt.vocab_size = 32000;                          // total, including the 256 byte tokens
opt.boundary = densetok::Boundary::Prefix;       // or Suffix
opt.special_tokens = {"<|endoftext|>"};

std::vector<std::string> documents = load_my_corpus();
auto tok = densetok::Tokenizer::train(documents, opt);
write_file("my-vocab.json", tok.to_json());
```

From the command line, with documents separated by `\0` bytes in one file:

```sh
./build/dtk_test train corpus.txt 32000 prefix my-vocab.json
```

Training first learns a BPE vocabulary twice the requested size. It then repeatedly removes the tokens whose removal costs the fewest extra tokens on your corpus, measured by actually re-encoding it, until the requested size is left. The result fits greedy encoding better than plain BPE does: about 2% fewer tokens at the same vocabulary size. Ids are numbered by how often they are used, which is what makes the compressed streams small. Training on 38 MB of text takes about 10 seconds on two cores.

The two included vocabularies (`vocab/prefix-8k.json` and `vocab/suffix-8k.json`, 8,000 tokens each) were trained on 38 MB of documentation and source code: Python, JavaScript, reStructuredText, Markdown and HTML. They are there for trying things out. For real use, train on text like yours.

## Compressed streams

`compress()` writes token ids in one of three codecs:

| Codec | Size on mixed text | Write (ids → stream) | Read (stream → ids) |
|---|---|---|---|
| `Codec::Dense` (default) | 37% of the text, ~1.5 bytes/token | ~1.1–1.8 G tokens/s | ~1.6–2.0 G tokens/s |
| `Codec::Rans` | 34%, ~1.3 bytes/token | ~200 M tokens/s | ~190 M tokens/s |
| `Codec::DenseZstd` | 20%, ~0.8 bytes/token | ~80 M tokens/s | ~430 M tokens/s |

For comparison, plain zstd -3 on the text itself gives 23%; uint32 ids take 101% and uint16 ids 51%.

- **Dense** is the one to use by default. Common tokens take one byte, rarer ones two or three, and reading it back is a few SIMD instructions per 16 tokens.
- **DenseZstd** runs zstd over Dense blocks. It's the smallest, but needs libzstd: define `DENSETOK_ZSTD` and link `-lzstd`. CMake does this for you when it finds libzstd.
- **Rans** is an entropy coder, kept mainly as a reference point.

Streams are split into independent blocks of 65,536 tokens (1M for DenseZstd), each with a CRC32C checksum. Blocks are written and read in parallel, so a large stream decodes on every core. `Tokenizer::validate(stream)` checks a stream without decoding it.

## Performance

Measured on one core of an Intel Xeon (Emerald Rapids) cloud VM with AVX-512, using the included 8k vocabulary on 1–20 MB of mixed code and prose. Treat these as rough numbers: the shared VM varied by about ±5% between runs.

| | Speed |
|---|---|
| Encode, text → ids | ~110–155 MB/s per core |
| Decode, ids → text | ~1.2–2.1 GB/s per core |
| Decompress, Dense stream → text | ~0.9–1.5 GB/s per core |
| Decompress, Dense stream → ids | ~1.6–2.0 G tokens/s per core |

All of these use every core when given more than one: `encode_parallel(text, threads)`, `decode(ids, threads)`, `compress(..., threads)` and `decompress(stream, threads)`. A thread count of 0 means all cores. Parallel results are byte-identical to single-threaded ones.

Encoding is the slowest step. Its speed is set by memory latency more than by instruction count; see the notes in `densetok.hpp` for what was tried.

## How it works

**Word boundaries.** Text is first split into words, numbers, punctuation runs and whitespace, much like GPT-2's pre-tokenizer. The single space before a word becomes a marker token, `▁` in prefix mode (`▁the`, SentencePiece style) or `</w>` in suffix mode (`the</w>`). So "the" gets the same tokens at the start of a text as in the middle. Any other whitespace is kept as ordinary byte tokens, and any byte string round-trips exactly, including invalid UTF-8.

**Encoding.** Most words are a single token. Those are found with one hash-table lookup, with the lookups for a batch of 64 words issued together so their memory accesses overlap. Words that need several tokens are looked up in a cache shared by all threads that share an L3 cache. Misses fall back to greedy longest-match over a trie.

**The compressed format** uses an (s,c)-dense code, a byte-oriented code where the most common ids take one byte and every codeword is self-delimiting. That is why it decodes with plain SIMD shuffles and no bit-level work.

**Hardware.** One binary carries AVX-512, AVX2, SSE2, NEON and scalar kernels and picks the best at startup. Worker threads are pinned to cores and grouped by shared cache: the cores of an Intel E-core cluster, the two threads of a core, an AMD CCX, or a sub-NUMA cluster on Xeon. Work stays local to a group, and P-cores are used before E-cores. Checksums use the CPU's CRC32C instructions (SSE4.2 or ARMv8 CRC).

`bpe.hpp` produces byte-identical results to the TypeScript reference implementation in [`reference/bpe.ts`](reference/bpe.ts), from which it was ported.

## Configuration

Everything works without configuration. These environment variables exist for tuning and testing:

| Variable | Effect |
|---|---|
| `DENSETOK_CACHE_KB` | Size of the shared word cache per L3 domain (default: an eighth of the L3, 4–32 MB) |
| `DENSETOK_NO_HUGEPAGES` | Don't request transparent huge pages for large buffers |
| `BPE_NO_PIN` | Don't pin worker threads to cores |
| `BPE_TOPOLOGY` | Pretend to have a different CPU layout, e.g. `"0,1;e:2-5\|6-7"` (for testing) |

In code, `bpe::set_simd_level(...)` forces a particular instruction set.

## Thread safety

A `Tokenizer` is immutable once trained or loaded, and its encoding and decoding methods are `const`, so one instance can be shared by any number of threads. Copies share the internal word cache, which is safe because they produce identical results.

## Testing

```sh
cmake -B build && cmake --build build -j && (cd build && ctest)   # quick: about 20 seconds
scripts/check.sh                                                  # full matrix: ~10 minutes on 2 cores
```

The full matrix covers:

- GCC and Clang, at every SIMD level, plus a build without SIMD.
- AddressSanitizer, UBSan and ThreadSanitizer.
- Simulated hybrid and multi-L3 CPU layouts.
- ARM64 under QEMU, when a cross compiler is installed.

The tests check that:

- the encoder matches an independent, slow reference implementation;
- every parallel path gives byte-identical results to the serial one;
- every codec round-trips random id streams;
- every corrupted or truncated stream is rejected.

`tests/dtk_test.cpp` doubles as a command-line tool (`train`, `count`, `bench`, …); its header comment lists the commands.

## Repository layout

```
include/densetok.hpp   the tokenizer and stream codecs
include/bpe.hpp        byte-level BPE, pre-tokenizer, SIMD dispatch, thread pool
examples/              quickstart.cpp
tests/                 dtk_test.cpp (tests + CLI), bpe_test.cpp
vocab/                 two small demo vocabularies
reference/bpe.ts       TypeScript reference for bpe.hpp
scripts/check.sh       full test matrix
```

## License

Copyright 2026 Martin Juul Christiansen.

Licensed under the [Apache License, Version 2.0](LICENSE). You may use, modify and distribute it, including commercially, as long as you keep the copyright and license notices (see [NOTICE](NOTICE)).
