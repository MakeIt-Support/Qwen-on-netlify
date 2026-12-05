import test from 'node:test';
import assert from 'node:assert/strict';
import { applyRepetitionPenalty, sampleToken, type SamplingParams } from '../engine/sampling.ts';

const base: SamplingParams = {
  temperature: 1,
  topK: 5,
  topP: 1,
  minP: 0,
  repetitionPenalty: 1,
};

test('greedy sampling at low temperature picks the argmax', () => {
  const logits = new Float32Array([0.1, 5, 0.2, 0.3]);
  const choice = sampleToken(logits, { ...base, temperature: 0.01 }, () => 0.99);
  assert.equal(choice.token, 1);
});

test('top-k restricts candidates to the k highest logits', () => {
  const logits = new Float32Array([9, 8, 0.1, 0.2, 0.3]);
  for (const random of [0, 0.25, 0.5, 0.75, 0.999]) {
    const choice = sampleToken(logits, { ...base, topK: 2 }, () => random);
    assert.ok(choice.token === 0 || choice.token === 1);
  }
});

test('top-p keeps the smallest prefix above the probability threshold', () => {
  const logits = new Float32Array([5, 4, 0, 0, 0]);
  const choice = sampleToken(logits, { ...base, topK: 5, topP: 0.5 }, () => 0.99);
  assert.equal(choice.token, 0);
});

test('repetition penalty reduces positive repeated logits', () => {
  const logits = new Float32Array([2, 1, 0]);
  applyRepetitionPenalty(logits, [0], 2);
  assert.equal(logits[0], 1);
  applyRepetitionPenalty(logits, [2], 2); // zero is unchanged
  assert.equal(logits[2], 0);
});

test('sampling always returns a valid probability', () => {
  const logits = new Float32Array(64).map((_, index) => index * 0.1);
  const choice = sampleToken(logits, base, () => 0.42);
  assert.ok(choice.token >= 0 && choice.token < 64);
  assert.ok(choice.probability > 0 && choice.probability <= 1);
});
