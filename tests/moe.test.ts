import test from 'node:test';
import assert from 'node:assert/strict';
import { applyExpert, mixStreams, route } from '../engine/moe.ts';
import { ByteLru, DeltaNetState, QsaKvCache, type ExpertWeights } from '../engine/memory.ts';
import { softmaxInPlace } from '../engine/tensor.ts';

test('router selects the top-k experts and renormalizes', () => {
  const logits = new Float32Array(256).fill(0);
  logits[7] = 5;
  logits[42] = 4;
  logits[200] = 3;
  const result = route(logits, 256, 3);
  assert.deepEqual(Array.from(result.indices), [7, 42, 200]);
  const sum = result.weights.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-6);
  assert.ok(result.weights[0] > result.weights[1]);
});

test('router probabilities are a valid distribution before top-k', () => {
  const logits = new Float32Array(64).map((_, index) => index / 10);
  const result = route(logits, 64, 8);
  const sum = result.probabilities.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-5);
  const expected = new Float32Array(logits);
  softmaxInPlace(expected, 64);
  assert.ok(Math.abs(result.probabilities[5] - expected[5]) < 1e-8);
});

test('expert SwiGLU produces the declared shape', () => {
  const hiddenSize = 4;
  const intermediate = 3;
  const expert: ExpertWeights = {
    layer: 0,
    expert: 0,
    gate: new Float32Array(intermediate * hiddenSize).fill(0.1),
    up: new Float32Array(intermediate * hiddenSize).fill(0.2),
    down: new Float32Array(hiddenSize * intermediate).fill(0.3),
    bytes: (2 * intermediate * hiddenSize + hiddenSize * intermediate) * 4,
  };
  const out = new Float32Array(hiddenSize);
  applyExpert(expert, new Float32Array([1, 0, -1, 0.5]), hiddenSize, intermediate, out);
  assert.equal(out.length, hiddenSize);
  assert.ok(out.every((value) => Number.isFinite(value)));
  assert.ok(out.some((value) => value !== 0));
});

test('gated residual mixing yields a convex combination of streams', () => {
  const streams = [new Float32Array([2, 0]), new Float32Array([0, 4])];
  const down = new Float32Array(2 * 4).fill(0);
  down[0] = 1; // rank-2 bottleneck reads stream 0
  const up = new Float32Array(2 * 2).fill(0); // equal gate logits -> 50/50
  const mixed = mixStreams(streams, down, up, 2, 2);
  assert.ok(Math.abs(mixed[0] - 1) < 1e-5);
  assert.ok(Math.abs(mixed[1] - 2) < 1e-5);
});

test('ByteLru evicts least-recently-used entries to respect the budget', () => {
  const cache = new ByteLru<number>(10);
  cache.set('a', 1, 4);
  cache.set('b', 2, 4);
  assert.equal(cache.get('a'), 1); // touch a so b is LRU
  cache.set('c', 3, 4);
  assert.equal(cache.bytes, 8);
  assert.equal(cache.peek('b'), undefined);
  assert.equal(cache.peek('a'), 1);
  assert.equal(cache.peek('c'), 3);
  cache.setBudget(4);
  assert.equal(cache.bytes, 4);
  assert.equal(cache.peek('c'), 3);
});

test('KV cache accounts per-token bytes for the sparse layers only', () => {
  const cache = new QsaKvCache(10, 1024, 2, 256);
  assert.equal(cache.bytesPerToken, 10 * 2 * 2 * 256 * 4);
  cache.write(0, 0, new Float32Array(512).fill(1), new Float32Array(512).fill(2));
  assert.equal(cache.length, 1);
  assert.equal(cache.value(0, 0)[0], 2);
  cache.write(0, 1, new Float32Array(512).fill(3), new Float32Array(512).fill(4));
  assert.equal(cache.length, 2);
  cache.reset();
  assert.equal(cache.length, 0);
});

test('DeltaNet state is fixed-size regardless of context length', () => {
  const state = new DeltaNetState(30, 32, 128, 4, 6144);
  const expected = 30 * (32 * 128 * 128 + 4 * 6144) * 4;
  assert.equal(state.bytes, expected);
  assert.equal(state.state.length, 30);
});
