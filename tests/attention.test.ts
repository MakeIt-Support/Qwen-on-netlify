import test from 'node:test';
import assert from 'node:assert/strict';
import { deltaNetStep, qsaStep, selectSparseBlocks } from '../engine/attention.ts';
import { DeltaNetState, QsaKvCache } from '../engine/memory.ts';

test('sparse block selection keeps the highest-scoring causal blocks', () => {
  const scores = new Float32Array([1, 9, 2, 8, 3]);
  const blocks = selectSparseBlocks(scores, 4, 2);
  assert.deepEqual(blocks, [1, 3]);
  // The current block is always among the candidates, and unavailable future
  // blocks are never selected.
  assert.ok(selectSparseBlocks(scores, 2, 8).every((block) => block <= 2));
});

test('Qwen Sparse Attention step runs within its KV budget', () => {
  const hiddenSize = 8;
  const heads = 2;
  const kvHeads = 1;
  const headDim = 4;
  const cache = new QsaKvCache(1, 8, kvHeads, headDim);
  const weights = {
    q: new Float32Array(heads * headDim * hiddenSize).fill(0.1),
    k: new Float32Array(kvHeads * headDim * hiddenSize).fill(0.1),
    v: new Float32Array(kvHeads * headDim * hiddenSize).fill(0.1),
    o: new Float32Array(hiddenSize * heads * headDim).fill(0.1),
    qNorm: new Float32Array(headDim).fill(1),
    kNorm: new Float32Array(headDim).fill(1),
    indexerQ: new Float32Array(4 * 2 * hiddenSize).fill(0.1),
    indexerK: new Float32Array(2 * hiddenSize).fill(0.1),
    indexerProj: new Float32Array(0),
  };
  const hidden = new Float32Array(hiddenSize).fill(0.5);
  for (let position = 0; position < 3; position++) {
    const out = qsaStep({
      hidden,
      position,
      weights,
      cache,
      layerIndex: 0,
      geometry: {
        hiddenSize,
        heads,
        kvHeads,
        headDim,
        ropeDim: 2,
        blockSize: 2,
        topBlocks: 1,
        indexerHeads: 4,
        indexerHeadDim: 2,
      },
    });
    assert.equal(out.length, hiddenSize);
    assert.ok(out.every((value) => Number.isFinite(value)));
  }
  assert.equal(cache.length, 3);
});

test('Gated DeltaNet step updates its recurrent state with a fixed footprint', () => {
  const hiddenSize = 8;
  const vHeads = 2;
  const qkHeads = 1;
  const headDim = 4;
  const convKernel = 4;
  const channels = 2 * qkHeads * headDim + vHeads * headDim;
  const state = new DeltaNetState(1, vHeads, headDim, convKernel, channels);
  const weights = {
    qkv: new Float32Array(channels * hiddenSize).fill(0.05),
    out: new Float32Array(hiddenSize * vHeads * headDim).fill(0.05),
    conv: new Float32Array(channels * convKernel).fill(0.25),
    decay: new Float32Array(vHeads * hiddenSize).fill(0),
    write: new Float32Array(vHeads * hiddenSize).fill(0),
    norm: new Float32Array(0),
  };
  const out = deltaNetStep(
    new Float32Array(hiddenSize).fill(0.3),
    0,
    weights,
    state,
    0,
    { hiddenSize, vHeads, qkHeads, headDim, convKernel },
  );
  assert.equal(out.length, hiddenSize);
  assert.ok(out.every((value) => Number.isFinite(value)));
  assert.ok(state.state[0].some((value) => value !== 0));
  const before = Float32Array.from(state.state[0]);
  deltaNetStep(
    new Float32Array(hiddenSize).fill(0.3),
    1,
    weights,
    state,
    0,
    { hiddenSize, vHeads, qkHeads, headDim, convKernel },
  );
  assert.notDeepEqual(Array.from(state.state[0]), Array.from(before));
});
