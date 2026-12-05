/**
 * Qwen4 byte-level BPE tokenizer.
 *
 * The official tokenizer ships as `tokenizer.json` (byte-level BPE, 248,320
 * entries) plus a tiktoken-compatible reference implementation. This module
 * implements the same merge algorithm over the tokenizer.json data so no
 * Python runtime is required. Special tokens are taken from `added_tokens`, and
 * `formatChat` fails closed if the expected ChatML control tokens are absent.
 */
import { readFile } from 'node:fs/promises';

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

interface AddedToken {
  id: number;
  content: string;
  special?: boolean;
}

interface TokenizerJson {
  model?: {
    type?: string;
    vocab?: Record<string, number>;
    merges?: (string | [string, string])[];
  };
  added_tokens?: AddedToken[];
  pre_tokenizer?: unknown;
}

interface ByteMaps {
  byteToChar: string[];
  charToByte: Map<string, number>;
}

function buildByteMaps(): ByteMaps {
  const printable: number[] = [];
  for (let i = 33; i <= 126; i++) printable.push(i);
  for (let i = 161; i <= 172; i++) printable.push(i);
  for (let i = 174; i <= 255; i++) printable.push(i);
  const chars = printable.slice();
  let extra = 0;
  for (let byte = 0; byte < 256; byte++) {
    if (!printable.includes(byte)) {
      printable.push(byte);
      chars.push(256 + extra);
      extra++;
    }
  }
  const byteToChar: string[] = new Array(256);
  const charToByte = new Map<string, number>();
  for (let i = 0; i < printable.length; i++) {
    const char = String.fromCodePoint(chars[i]);
    byteToChar[printable[i]] = char;
    charToByte.set(char, printable[i]);
  }
  return { byteToChar, charToByte };
}

const BYTE_MAPS = buildByteMaps();
const CHAT_PATTERN =
  /(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+/gu;

export interface TokenizerInfo {
  vocabSize: number;
  mergeCount: number;
  specialTokens: string[];
  hasChatControlTokens: boolean;
}

export class QwenTokenizer {
  private readonly vocab: Map<string, number>;
  private readonly idToToken: string[];
  private readonly ranks: Map<string, number>;
  private readonly specials: AddedToken[];
  private readonly specialByContent: Map<string, AddedToken>;
  private readonly chatStart: number | null;
  private readonly chatEnd: number | null;

  constructor(json: TokenizerJson) {
    if (!json.model?.vocab) throw new Error('tokenizer.json has no model.vocab');
    const entries = Object.entries(json.model.vocab);
    this.vocab = new Map(entries);
    const maxId = entries.reduce((max, [, id]) => Math.max(max, id), 0);
    this.idToToken = new Array(maxId + 1).fill('');
    for (const [token, id] of entries) this.idToToken[id] = token;

    this.ranks = new Map();
    const merges = json.model.merges ?? [];
    merges.forEach((merge, index) => {
      const key = Array.isArray(merge) ? `${merge[0]} ${merge[1]}` : merge;
      this.ranks.set(key, index);
    });

    this.specials = (json.added_tokens ?? []).filter((token) => token.special);
    this.specialByContent = new Map(
      (json.added_tokens ?? []).map((token) => [token.content, token]),
    );
    for (const token of json.added_tokens ?? []) {
      if (token.id >= this.idToToken.length) this.idToToken[token.id] = token.content;
    }

    this.chatStart = this.specialByContent.get('<|im_start|>')?.id ?? null;
    this.chatEnd = this.specialByContent.get('<|im_end|>')?.id ?? null;
  }

  static async fromFile(path: string): Promise<QwenTokenizer> {
    return new QwenTokenizer(JSON.parse(await readFile(path, 'utf8')) as TokenizerJson);
  }

  /** Resolves an added token's id, used for the EOS/chat control tokens. */
  idFor(content: string): number | null {
    return this.specialByContent.get(content)?.id ?? null;
  }

  get info(): TokenizerInfo {
    return {
      vocabSize: this.vocab.size,
      mergeCount: this.ranks.size,
      specialTokens: this.specials.map((token) => token.content).slice(0, 16),
      hasChatControlTokens: this.chatStart !== null && this.chatEnd !== null,
    };
  }

  /** Encodes plain text; special-token strings are matched literally. */
  encode(text: string): number[] {
    const segments = this.splitOnSpecials(text);
    const ids: number[] = [];
    for (const segment of segments) {
      if (segment.special !== undefined) {
        ids.push(segment.special);
        continue;
      }
      for (const piece of segment.text.match(CHAT_PATTERN) ?? []) {
        ids.push(...this.encodePiece(piece));
      }
    }
    return ids;
  }

  private splitOnSpecials(text: string): { text: string; special?: number }[] {
    if (this.specialByContent.size === 0) return [{ text }];
    const names = [...this.specialByContent.keys()].sort((a, b) => b.length - a.length);
    const segments: { text: string; special?: number }[] = [];
    let cursor = 0;
    let plain = '';
    while (cursor < text.length) {
      const match = names.find((name) => text.startsWith(name, cursor));
      if (match) {
        if (plain) {
          segments.push({ text: plain });
          plain = '';
        }
        segments.push({ text: match, special: this.specialByContent.get(match)!.id });
        cursor += match.length;
      } else {
        plain += text[cursor];
        cursor++;
      }
    }
    if (plain) segments.push({ text: plain });
    return segments;
  }

  private encodePiece(piece: string): number[] {
    const bytes = Buffer.from(piece, 'utf8');
    let symbols = [...bytes].map((byte) => BYTE_MAPS.byteToChar[byte]);
    if (symbols.length === 0) return [];
    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestIndex = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this.ranks.get(`${symbols[i]} ${symbols[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIndex = i;
        }
      }
      if (bestIndex === -1) break;
      const merged = symbols[bestIndex] + symbols[bestIndex + 1];
      const next: string[] = [];
      for (let i = 0; i < symbols.length; i++) {
        if (i === bestIndex) {
          next.push(merged);
          i++;
        } else {
          next.push(symbols[i]);
        }
      }
      symbols = next;
    }
    const ids: number[] = [];
    for (const symbol of symbols) {
      const id = this.vocab.get(symbol);
      if (id !== undefined) {
        ids.push(id);
        continue;
      }
      // Unknown symbol: fall back to individual bytes rather than dropping text.
      for (const byte of Buffer.from(symbol, 'utf8')) {
        const fallback = this.vocab.get(BYTE_MAPS.byteToChar[byte]);
        if (fallback !== undefined) ids.push(fallback);
      }
    }
    return ids;
  }

  decode(ids: number[]): string {
    const bytes: number[] = [];
    for (const id of ids) {
      const special = this.specials.find((token) => token.id === id);
      if (special) {
        bytes.push(...Buffer.from(special.content, 'utf8'));
        continue;
      }
      const token = this.idToToken[id];
      if (!token) continue;
      for (const char of token) {
        const byte = BYTE_MAPS.charToByte.get(char);
        if (byte !== undefined) bytes.push(byte);
        else bytes.push(...Buffer.from(char, 'utf8'));
      }
    }
    return new TextDecoder('utf-8', { fatal: false }).decode(Uint8Array.from(bytes));
  }

  /** ChatML formatting with the checkpoint's real control-token ids. */
  formatChat(messages: ChatMessage[]): number[] {
    if (this.chatStart === null || this.chatEnd === null) {
      throw new Error(
        'tokenizer.json does not expose <|im_start|>/<|im_end|>; refusing to guess the Qwen4 chat template',
      );
    }
    const ids: number[] = [];
    for (const message of messages) {
      ids.push(this.chatStart);
      ids.push(...this.encode(message.role));
      ids.push(...this.encode('\n'));
      ids.push(...this.encode(message.content));
      ids.push(this.chatEnd);
      ids.push(...this.encode('\n'));
    }
    ids.push(this.chatStart);
    ids.push(...this.encode('assistant'));
    ids.push(...this.encode('\n'));
    return ids;
  }
}
