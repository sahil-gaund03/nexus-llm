/**
 * Exact ByteLevel BPE tokenizer matching Hugging Face `tokenizers==0.22.2` `tokenizer.json`.
 * Supports `add_prefix_space=false`, `use_regex=true`, special/added tokens, and UTF-8 decoding.
 */

interface AddedTokenSpec {
  id: number;
  content: string;
  single_word: boolean;
  lstrip: boolean;
  rstrip: boolean;
  normalized: boolean;
  special: boolean;
}

interface TokenizerJson {
  added_tokens?: AddedTokenSpec[];
  model: {
    type: string;
    unk_token?: string | null;
    vocab: Record<string, number>;
    merges: Array<string | [string, string]>;
  };
  pre_tokenizer?: {
    type: string;
    add_prefix_space?: boolean;
    use_regex?: boolean;
  } | null;
}

// GPT-2 ByteLevel pre-tokenization regex matching Hugging Face `tokenizers` default pattern.
const GPT2_SPLIT_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function buildByteToUnicode(): { byteToChar: string[]; charToByte: Map<string, number> } {
  const bs: number[] = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);

  const cs = [...bs];
  let n = 0;
  const present = new Set(bs);
  for (let b = 0; b < 256; b++) {
    if (!present.has(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }

  const byteToChar = new Array<string>(256);
  const charToByte = new Map<string, number>();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar: BYTE_TO_CHAR, charToByte: CHAR_TO_BYTE } = buildByteToUnicode();

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export class NexusByteLevelTokenizer {
  private readonly vocab: Map<string, number>;
  private readonly idToToken: string[];
  private readonly mergeRanks: Map<string, number>;
  private readonly specialIds: Set<number>;
  private readonly addedSplitRe: RegExp | null;
  private readonly addedLookup: Map<string, number>;
  private readonly unkId: number;
  private readonly encoder = new TextEncoder();
  private readonly decoder = new TextDecoder("utf-8", { fatal: false });
  private readonly bpeCache = new Map<string, string[]>();

  constructor(spec: TokenizerJson) {
    if (spec.model.type !== "BPE") {
      throw new Error(`Unsupported tokenizer model type: ${spec.model.type}`);
    }
    this.vocab = new Map(Object.entries(spec.model.vocab));
    this.idToToken = [];
    for (const [tok, id] of this.vocab.entries()) {
      this.idToToken[id] = tok;
    }

    this.addedLookup = new Map();
    this.specialIds = new Set();
    const addedTokens = [...(spec.added_tokens ?? [])].sort(
      (a, b) => b.content.length - a.content.length,
    );
    for (const t of addedTokens) {
      this.addedLookup.set(t.content, t.id);
      this.idToToken[t.id] = t.content;
      if (t.special) {
        this.specialIds.add(t.id);
      }
    }
    this.addedSplitRe =
      addedTokens.length > 0
        ? new RegExp(`(${addedTokens.map((t) => escapeRegExp(t.content)).join("|")})`, "g")
        : null;

    this.mergeRanks = new Map();
    for (let rank = 0; rank < spec.model.merges.length; rank++) {
      const m = spec.model.merges[rank];
      const key = typeof m === "string" ? m : `${m[0]} ${m[1]}`;
      if (!this.mergeRanks.has(key)) {
        this.mergeRanks.set(key, rank);
      }
    }

    const unkTok = spec.model.unk_token ?? "<|unk|>";
    this.unkId = this.vocab.get(unkTok) ?? this.addedLookup.get(unkTok) ?? 1;
  }

  static fromJsonText(jsonText: string): NexusByteLevelTokenizer {
    return new NexusByteLevelTokenizer(JSON.parse(jsonText) as TokenizerJson);
  }

  get vocabSize(): number {
    return this.idToToken.length;
  }

  tokenToId(token: string): number | undefined {
    return this.addedLookup.get(token) ?? this.vocab.get(token);
  }

  private bpe(word: string): string[] {
    const cached = this.bpeCache.get(word);
    if (cached) return cached;

    let symbols = Array.from(word);
    if (symbols.length <= 1) {
      return symbols;
    }

    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this.mergeRanks.get(`${symbols[i]} ${symbols[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;

      const merged = symbols[bestIdx] + symbols[bestIdx + 1];
      const next: string[] = [];
      for (let i = 0; i < symbols.length; ) {
        if (i < symbols.length - 1 && symbols[i] === symbols[bestIdx] && symbols[i + 1] === symbols[bestIdx + 1]) {
          next.push(merged);
          i += 2;
        } else {
          next.push(symbols[i]);
          i += 1;
        }
      }
      symbols = next;
    }

    if (this.bpeCache.size < 16384) {
      this.bpeCache.set(word, symbols);
    }
    return symbols;
  }

  encode(text: string): number[] {
    if (!text) return [];
    const segments = this.addedSplitRe ? text.split(this.addedSplitRe) : [text];
    const out: number[] = [];

    for (const seg of segments) {
      if (!seg) continue;
      const addedId = this.addedLookup.get(seg);
      if (addedId !== undefined) {
        out.push(addedId);
        continue;
      }

      const matches = seg.match(GPT2_SPLIT_RE) ?? [];
      for (const piece of matches) {
        const bytes = this.encoder.encode(piece);
        let mapped = "";
        for (let i = 0; i < bytes.length; i++) {
          mapped += BYTE_TO_CHAR[bytes[i]];
        }
        const subTokens = this.bpe(mapped);
        for (const sub of subTokens) {
          out.push(this.vocab.get(sub) ?? this.unkId);
        }
      }
    }
    return out;
  }

  decode(ids: readonly number[], skipSpecialTokens = true): string {
    if (ids.length === 0) return "";
    const byteChunks: number[] = [];
    const parts: string[] = [];

    const flushBytes = (): void => {
      if (byteChunks.length === 0) return;
      parts.push(this.decoder.decode(Uint8Array.from(byteChunks)));
      byteChunks.length = 0;
    };

    for (const id of ids) {
      if (skipSpecialTokens && this.specialIds.has(id)) {
        continue;
      }
      const tok = this.idToToken[id];
      if (tok === undefined) continue;
      if (this.addedLookup.has(tok) && this.specialIds.has(id)) {
        flushBytes();
        parts.push(tok);
        continue;
      }
      for (const ch of tok) {
        const b = CHAR_TO_BYTE.get(ch);
        if (b !== undefined) {
          byteChunks.push(b);
        } else {
          flushBytes();
          parts.push(ch);
        }
      }
    }
    flushBytes();
    return parts.join("");
  }
}
