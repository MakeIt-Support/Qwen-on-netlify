import test from 'node:test';
import assert from 'node:assert/strict';
import { QwenTokenizer } from '../engine/tokenizer.ts';

/**
 * Minimal byte-level BPE fixture. "h" and "i" are printable ASCII, so the
 * byte-to-unicode map is the identity for them, and the merge "h i" -> "hi"
 * exercises the merge loop deterministically.
 */
function fixture(): QwenTokenizer {
  return new QwenTokenizer({
    model: {
      type: 'BPE',
      vocab: { h: 0, i: 1, hi: 2 },
      merges: ['h i'],
    },
    added_tokens: [
      { id: 3, content: '<|im_start|>', special: true },
      { id: 4, content: '<|im_end|>', special: true },
    ],
  });
}

test('BPE encoding applies merges by rank', () => {
  const tokenizer = fixture();
  assert.deepEqual(tokenizer.encode('hi'), [2]);
  assert.deepEqual(tokenizer.encode('hihi'), [2, 2]);
});

test('decoding reconstructs UTF-8 text', () => {
  const tokenizer = fixture();
  assert.equal(tokenizer.decode([2]), 'hi');
  assert.equal(tokenizer.decode(tokenizer.encode('hihi')), 'hihi');
});

test('special tokens are segmented, not BPE-encoded', () => {
  const tokenizer = fixture();
  const ids = tokenizer.encode('<|im_end|>hi');
  assert.deepEqual(ids, [4, 2]);
  assert.equal(tokenizer.decode(ids), '<|im_end|>hi');
});

test('chat formatting uses the checkpoint control tokens', () => {
  const tokenizer = fixture();
  const ids = tokenizer.formatChat([{ role: 'user', content: 'hi' }]);
  assert.equal(ids[0], 3);
  assert.ok(ids.includes(4));
  assert.equal(ids.filter((id) => id === 3).length, 2); // user + assistant headers
  assert.equal(tokenizer.info.hasChatControlTokens, true);
});

test('chat formatting fails closed without control tokens', () => {
  const tokenizer = new QwenTokenizer({ model: { vocab: { h: 0 }, merges: [] } });
  assert.throws(() => tokenizer.formatChat([{ role: 'user', content: 'h' }]), /im_start/);
});
