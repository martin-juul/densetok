// Copyright 2026 Martin Juul Christiansen
// SPDX-License-Identifier: Apache-2.0

/**
 * Byte-level BPE tokenizer with an explicit word-boundary token.
 *
 * Id layout: 0-255 raw bytes, 256 the boundary marker, 257+ learned merges,
 * then special tokens.
 *
 * The marker stands for the single space between words:
 *   "prefix" (SentencePiece style): "▁the ▁fox"   — marks where a word starts
 *   "suffix" (Sennrich BPE style):  "the</w> fox</w>" — marks where a word ends
 *
 * A word at the start (prefix) or end (suffix) of the text gets a marker too,
 * so "the" tokenizes the same at the start of a text as in the middle. Encoding
 * adds one invisible space at that edge and decoding removes it, so any string
 * round-trips exactly. Other whitespace (newlines, tabs, runs of spaces) stays
 * as literal byte tokens.
 */

export type BoundaryMode = "prefix" | "suffix";

export const BOUNDARY_ID = 256;
const FIRST_MERGE_ID = 257;
const SPACE = 0x20;

/** Words, numbers, punctuation runs and whitespace runs. Covers every character. */
const PIECES = /'(?:[sdmt]|ll|ve|re)|\p{L}+|\p{N}+|[^\s\p{L}\p{N}]+|\s+/gu;
const isSpace = (piece: string) => /\s/u.test(piece[0]);

// Pair (a, b) packed into one number; supports ids up to 2^21.
const SHIFT = 2 ** 21;
const pairKey = (a: number, b: number) => a * SHIFT + b;

interface Unit {
  text: string;
  marked: boolean;
}

/** Splits text into the units merges stay inside, deciding which words get a marker. */
function* segment(part: string, mode: BoundaryMode): Generator<Unit> {
  if (mode === "prefix") {
    const pieces = (" " + part).match(PIECES)!;
    let mark = false;
    for (let i = 0; i < pieces.length; i++) {
      const p = pieces[i];
      if (!isSpace(p)) {
        yield { text: p, marked: mark };
        mark = false;
      } else if (i + 1 < pieces.length && p.endsWith(" ")) {
        // The space right before a word becomes that word's marker.
        if (p.length > 1) yield { text: p.slice(0, -1), marked: false };
        mark = true;
      } else {
        yield { text: p, marked: false };
      }
    }
  } else {
    const pieces = (part + " ").match(PIECES)!;
    let consumed = false;
    for (let i = 0; i < pieces.length; i++) {
      const p = pieces[i];
      if (isSpace(p)) {
        // The space right after a word became that word's marker.
        const rest = consumed ? p.slice(1) : p;
        consumed = false;
        if (rest) yield { text: rest, marked: false };
      } else {
        const next = pieces[i + 1];
        consumed = next !== undefined && next[0] === " ";
        yield { text: p, marked: consumed };
      }
    }
  }
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const escapeRegex = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function unitKey(u: Unit): string {
  return (u.marked ? "\u0001" : "\u0000") + u.text;
}

function unitIds(u: Unit, mode: BoundaryMode): number[] {
  const bytes = Array.from(encoder.encode(u.text));
  if (!u.marked) return bytes;
  return mode === "prefix" ? [BOUNDARY_ID, ...bytes] : [...bytes, BOUNDARY_ID];
}

export interface TrainOptions {
  /** Final vocabulary size, including 256 bytes, the marker and special tokens. */
  vocabSize: number;
  /** Where the marker goes. Default "prefix". */
  boundary?: BoundaryMode;
  /** Strings like "<|endoftext|>" that always map to a single id. */
  specialTokens?: string[];
  /** Stop early once the best pair occurs fewer than this many times. Default 2. */
  minFrequency?: number;
  onProgress?: (merges: number, total: number) => void;
}

export interface SavedTokenizer {
  version: 2;
  boundary: BoundaryMode;
  merges: [number, number][];
  specialTokens: string[];
}

export class BPETokenizer {
  readonly boundary: BoundaryMode;
  private readonly merges: [number, number][];
  private readonly ranks = new Map<number, number>(); // pairKey -> merge index
  private readonly vocab: Uint8Array[] = []; // id -> bytes (marker decodes as a space)
  private readonly specialIds = new Map<string, number>();
  private readonly specialById = new Map<number, string>();
  private readonly specialSplit: RegExp | null;
  private readonly cache = new Map<string, number[]>();
  private readonly display = new Map<number, string>();

  private constructor(boundary: BoundaryMode, merges: [number, number][], specialTokens: string[]) {
    this.boundary = boundary;
    this.merges = merges;
    for (let i = 0; i < 256; i++) this.vocab.push(Uint8Array.of(i));
    this.vocab.push(Uint8Array.of(SPACE)); // BOUNDARY_ID
    merges.forEach(([a, b], i) => {
      const id = FIRST_MERGE_ID + i;
      if (a >= id || b >= id) throw new Error(`Merge ${i} refers to a later id`);
      this.ranks.set(pairKey(a, b), i);
      const bytes = new Uint8Array(this.vocab[a].length + this.vocab[b].length);
      bytes.set(this.vocab[a]);
      bytes.set(this.vocab[b], this.vocab[a].length);
      this.vocab.push(bytes);
    });
    for (const s of specialTokens) {
      if (this.specialIds.has(s)) continue;
      const id = this.vocab.length;
      this.specialIds.set(s, id);
      this.specialById.set(id, s);
      this.vocab.push(encoder.encode(s));
    }
    // Longest first, so "<|a|>" never shadows "<|a|>x".
    const alternatives = [...this.specialIds.keys()]
      .sort((x, y) => y.length - x.length)
      .map(escapeRegex);
    this.specialSplit = alternatives.length ? new RegExp(`(${alternatives.join("|")})`) : null;
  }

  get vocabSize(): number {
    return this.vocab.length;
  }

  /** How the marker is shown by tokenToString and tokenize. */
  get markerString(): string {
    return this.boundary === "prefix" ? "▁" : "</w>";
  }

  static train(corpus: string | Iterable<string>, options: TrainOptions): BPETokenizer {
    const mode = options.boundary ?? "prefix";
    const specials = [...new Set(options.specialTokens ?? [])];
    const minFreq = options.minFrequency ?? 2;
    const numMerges = options.vocabSize - FIRST_MERGE_ID - specials.length;
    if (numMerges < 0) throw new Error("vocabSize is smaller than 257 + special tokens");
    if (options.vocabSize > SHIFT) throw new Error(`vocabSize must be at most ${SHIFT}`);

    // Count each distinct unit once; training cost then scales with unique units.
    const unitFreq = new Map<string, number>();
    const split = specials.length ? new RegExp(specials.map(escapeRegex).join("|")) : null;
    for (const doc of typeof corpus === "string" ? [corpus] : corpus) {
      for (const part of split ? doc.split(split) : [doc]) {
        if (!part) continue;
        for (const u of segment(part, mode)) {
          const k = unitKey(u);
          unitFreq.set(k, (unitFreq.get(k) ?? 0) + 1);
        }
      }
    }

    const words: number[][] = [];
    const freqs: number[] = [];
    for (const [k, f] of unitFreq) {
      words.push(unitIds({ marked: k[0] === "\u0001", text: k.slice(1) }, mode));
      freqs.push(f);
    }

    const counts = new Map<number, number>();
    const where = new Map<number, Set<number>>(); // pair -> indices of words containing it
    const heap = new MaxHeap();

    const addPairs = (w: number, sign: 1 | -1, touched: Set<number>) => {
      const ids = words[w];
      for (let i = 0; i + 1 < ids.length; i++) {
        const k = pairKey(ids[i], ids[i + 1]);
        counts.set(k, (counts.get(k) ?? 0) + sign * freqs[w]);
        if (sign === 1) {
          let set = where.get(k);
          if (!set) where.set(k, (set = new Set()));
          set.add(w);
        }
        touched.add(k);
      }
    };

    const initial = new Set<number>();
    for (let w = 0; w < words.length; w++) addPairs(w, 1, initial);
    for (const k of initial) heap.push(counts.get(k)!, k);

    const merges: [number, number][] = [];
    while (merges.length < numMerges) {
      // Lazy deletion: skip heap entries whose count has since changed.
      let best = -1;
      while (heap.size) {
        const [c, k] = heap.pop();
        if (counts.get(k) === c) {
          best = k;
          break;
        }
      }
      if (best === -1 || counts.get(best)! < minFreq) break;

      const a = Math.floor(best / SHIFT);
      const b = best % SHIFT;
      const newId = FIRST_MERGE_ID + merges.length;
      merges.push([a, b]);

      const touched = new Set<number>();
      for (const w of where.get(best)!) {
        const ids = words[w];
        addPairs(w, -1, touched);
        const merged: number[] = [];
        for (let i = 0; i < ids.length; i++) {
          if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) {
            merged.push(newId);
            i++;
          } else merged.push(ids[i]);
        }
        words[w] = merged;
        addPairs(w, 1, touched);
      }
      where.delete(best);
      counts.delete(best);
      for (const k of touched) {
        const c = counts.get(k);
        if (c === undefined) continue;
        if (c <= 0) counts.delete(k);
        else heap.push(c, k);
      }
      options.onProgress?.(merges.length, numMerges);
    }

    return new BPETokenizer(mode, merges, specials);
  }

  encode(text: string, { allowSpecial = true } = {}): number[] {
    const out: number[] = [];
    const parts = allowSpecial && this.specialSplit ? text.split(this.specialSplit) : [text];
    parts.forEach((part, i) => {
      // split() with a capture group puts the special tokens at odd indices.
      if (i % 2 === 1) out.push(this.specialIds.get(part)!);
      else if (part) for (const u of segment(part, this.boundary)) out.push(...this.encodeUnit(u));
    });
    return out;
  }

  /**
   * Decodes a full sequence. Each stretch of text between special tokens drops
   * the one edge space that encode added, so decode a whole encode() result
   * (or whole stretches between special tokens), not an arbitrary slice.
   */
  decode(ids: readonly number[]): string {
    const out: string[] = [];
    let segment: number[] = [];
    const flush = () => {
      if (!segment.length) return;
      let length = 0;
      for (const id of segment) length += this.vocab[id].length;
      const buf = new Uint8Array(length);
      let offset = 0;
      for (const id of segment) {
        buf.set(this.vocab[id], offset);
        offset += this.vocab[id].length;
      }
      let view = buf;
      if (this.boundary === "prefix" && buf[0] === SPACE) view = buf.subarray(1);
      if (this.boundary === "suffix" && buf[length - 1] === SPACE) view = buf.subarray(0, -1);
      out.push(decoder.decode(view));
      segment = [];
    };
    for (const id of ids) {
      if (!Number.isInteger(id) || !this.vocab[id]) throw new RangeError(`Unknown token id ${id}`);
      const special = this.specialById.get(id);
      if (special !== undefined) {
        flush();
        out.push(special);
      } else segment.push(id);
    }
    flush();
    return out.join("");
  }

  /** Visible form of one token, e.g. "▁the" or "the</w>". Partial UTF-8 shows as U+FFFD. */
  tokenToString(id: number): string {
    const cached = this.display.get(id);
    if (cached !== undefined) return cached;
    if (!Number.isInteger(id) || !this.vocab[id]) throw new RangeError(`Unknown token id ${id}`);

    let s = this.specialById.get(id);
    if (s === undefined) {
      const base: number[] = [];
      const expand = (t: number) => {
        if (t < FIRST_MERGE_ID) base.push(t);
        else {
          const [a, b] = this.merges[t - FIRST_MERGE_ID];
          expand(a);
          expand(b);
        }
      };
      expand(id);
      s = "";
      let bytes: number[] = [];
      const flushBytes = () => {
        s += decoder.decode(Uint8Array.from(bytes));
        bytes = [];
      };
      for (const t of base) {
        if (t === BOUNDARY_ID) {
          flushBytes();
          s += this.markerString;
        } else bytes.push(t);
      }
      flushBytes();
    }
    this.display.set(id, s);
    return s;
  }

  /** Encodes and returns the visible token strings, for inspection. */
  tokenize(text: string, options?: { allowSpecial?: boolean }): string[] {
    return this.encode(text, options).map((id) => this.tokenToString(id));
  }

  toJSON(): SavedTokenizer {
    return {
      version: 2,
      boundary: this.boundary,
      merges: this.merges,
      specialTokens: [...this.specialIds.keys()],
    };
  }

  static fromJSON(data: SavedTokenizer): BPETokenizer {
    if (data.version !== 2) throw new Error(`Unsupported tokenizer version ${data.version}`);
    return new BPETokenizer(data.boundary, data.merges, data.specialTokens);
  }

  private encodeUnit(u: Unit): number[] {
    const key = unitKey(u);
    const cached = this.cache.get(key);
    if (cached) return cached;

    const ids = unitIds(u, this.boundary);
    // Apply merges in the order they were learned, as in training.
    while (ids.length > 1) {
      let bestRank = Infinity;
      for (let i = 0; i + 1 < ids.length; i++) {
        const r = this.ranks.get(pairKey(ids[i], ids[i + 1]));
        if (r !== undefined && r < bestRank) bestRank = r;
      }
      if (bestRank === Infinity) break;
      const [a, b] = this.merges[bestRank];
      let j = 0;
      for (let i = 0; i < ids.length; i++) {
        if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) {
          ids[j++] = FIRST_MERGE_ID + bestRank;
          i++;
        } else ids[j++] = ids[i];
      }
      ids.length = j;
    }

    if (this.cache.size > 100_000) this.cache.clear();
    this.cache.set(key, ids);
    return ids;
  }
}

/** Max-heap on count; ties go to the smaller pair key so training is deterministic. */
class MaxHeap {
  private counts: number[] = [];
  private keys: number[] = [];

  get size() {
    return this.counts.length;
  }

  push(count: number, key: number) {
    this.counts.push(count);
    this.keys.push(key);
    let i = this.counts.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.above(i, p)) break;
      this.swap(i, p);
      i = p;
    }
  }

  pop(): [number, number] {
    const top: [number, number] = [this.counts[0], this.keys[0]];
    const lastC = this.counts.pop()!;
    const lastK = this.keys.pop()!;
    if (this.counts.length) {
      this.counts[0] = lastC;
      this.keys[0] = lastK;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < this.counts.length && this.above(l, m)) m = l;
        if (r < this.counts.length && this.above(r, m)) m = r;
        if (m === i) break;
        this.swap(i, m);
        i = m;
      }
    }
    return top;
  }

  private above(i: number, j: number) {
    return (
      this.counts[i] > this.counts[j] ||
      (this.counts[i] === this.counts[j] && this.keys[i] < this.keys[j])
    );
  }

  private swap(i: number, j: number) {
    [this.counts[i], this.counts[j]] = [this.counts[j], this.counts[i]];
    [this.keys[i], this.keys[j]] = [this.keys[j], this.keys[i]];
  }
}
