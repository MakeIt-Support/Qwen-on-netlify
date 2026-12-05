import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyRope,
  dot,
  l2NormalizeInPlace,
  matvec,
  rmsNorm,
  silu,
  softmaxInPlace,
} from '../engine/tensor.ts';

const close = (a: number, b: number, epsilon = 1e-5) =>
  assert.ok(Math.abs(a - b) <= epsilon, `${a} != ${b}`);

test('matvec computes y = Wx for row-major weights', () => {
  const w = new Float32Array([1, 2, 3, 4, 5, 6]); // 2x3
  const x = new Float32Array([1, 1, 1]);
  const y = new Float32Array(2);
  matvec(y, w, x, 2, 3);
  assert.deepEqual(Array.from(y), [6, 15]);
});

test('rmsNorm normalizes and applies the learned scale', () => {
  const x = new Float32Array([1, 2, 3, 4]);
  const weight = new Float32Array([1, 1, 1, 1]);
  const out = new Float32Array(4);
  rmsNorm(out, x, weight, 0);
  const rms = Math.sqrt((1 + 4 + 9 + 16) / 4);
  close(out[0], 1 / rms);
  close(dot(out, out) / 4, 1);
});

test('softmax is normalized and order preserving', () => {
  const values = new Float32Array([1, 2, 3]);
  softmaxInPlace(values);
  close(values.reduce((a, b) => a + b, 0), 1);
  assert.ok(values[2] > values[1] && values[1] > values[0]);
});

test('RoPE is an isometry on the rotated subspace', () => {
  const before = new Float32Array([0.5, -1.25, 2, 0.75, 0.1, -0.3, 1.1, -0.9]);
  const after = new Float32Array(before);
  applyRope(after, 0, 8, 8, 37);
  close(dot(before, before), dot(after, after), 1e-4);
});

test('l2 normalization and SiLU', () => {
  const x = new Float32Array([3, 4]);
  l2NormalizeInPlace(x);
  close(x[0], 0.6);
  close(x[1], 0.8);
  close(silu(0), 0);
  close(silu(1), 1 / (1 + Math.exp(-1)));
});
