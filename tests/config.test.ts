import test from 'node:test';
import assert from 'node:assert/strict';
import {
  accountModel,
  isReferenceArchitecture,
  minimumResidentBytes,
  parseConfig,
  REFERENCE_CONFIG,
  NETLIFY_LIMITS,
} from '../engine/config.ts';

test('reference config matches the published Qwen4-35B-A3B geometry', () => {
  assert.equal(REFERENCE_CONFIG.numHiddenLayers, 40);
  assert.equal(REFERENCE_CONFIG.numExperts, 256);
  assert.equal(REFERENCE_CONFIG.numExpertsPerTok, 8);
  assert.equal(REFERENCE_CONFIG.numSharedExperts, 1);
  assert.equal(REFERENCE_CONFIG.hiddenSize, 2048);
  assert.equal(REFERENCE_CONFIG.vocabSize, 248320);
  assert.equal(REFERENCE_CONFIG.ngramVocabSize, 10_000_000);
  assert.equal(REFERENCE_CONFIG.maxPositionEmbeddings, 1_048_576);
  assert.deepEqual(REFERENCE_CONFIG.linearAttentionPattern, [3, 1]);
  assert.equal(isReferenceArchitecture(REFERENCE_CONFIG), true);
});

test('parseConfig accepts a checkpoint config and reports missing fields', () => {
  const parsed = parseConfig({
    architectures: ['Qwen4MoeForConditionalGeneration'],
    model_type: 'qwen4_moe',
    hidden_size: 2048,
    num_hidden_layers: 40,
    vocab_size: 248320,
    num_experts: 256,
    num_experts_per_tok: 8,
    moe_intermediate_size: 512,
  });
  assert.equal(parsed.config.numExperts, 256);
  assert.ok(parsed.warnings.length > 0);
  assert.ok(isReferenceArchitecture(parsed.config));
});

test('a different MoE geometry is rejected', () => {
  const parsed = parseConfig({ num_experts: 128, num_experts_per_tok: 8, hidden_size: 4096 });
  assert.equal(isReferenceArchitecture(parsed.config), false);
});

test('routed expert parameter count is exactly 32,212,254,720', () => {
  const account = accountModel(REFERENCE_CONFIG, 'fp8');
  const routed = account.components.find((component) => component.id === 'routedExperts');
  assert.ok(routed);
  assert.equal(routed.parameters, 40 * 256 * 3 * 2048 * 512);
  assert.equal(routed.parameters, 32_212_254_720);
  assert.equal(routed.streamable, true);
});

test('N-gram table is 20.48B parameters', () => {
  const account = accountModel(REFERENCE_CONFIG, 'fp8');
  const ngram = account.components.find((component) => component.id === 'ngramTable');
  assert.ok(ngram);
  assert.equal(ngram.parameters, 10_000_000 * 2048);
  assert.equal(ngram.streamable, false);
});

test('BF16 structural estimate lands near the published 113.7 GB footprint', () => {
  const account = accountModel(REFERENCE_CONFIG, 'bf16');
  const publishedTotal = 72.7e9 + 41e9;
  const deviation = Math.abs(account.totalBytes - publishedTotal) / publishedTotal;
  assert.ok(
    deviation < 0.08,
    `structural estimate ${account.totalBytes} deviates ${(deviation * 100).toFixed(1)}% from published ${publishedTotal}`,
  );
});

test('resident floor exceeds the maximum Netlify function memory', () => {
  const resident = minimumResidentBytes(REFERENCE_CONFIG, 'fp8');
  assert.ok(resident > NETLIFY_LIMITS.maxFunctionMemoryBytes);
  assert.ok(resident > 20e9);
});
