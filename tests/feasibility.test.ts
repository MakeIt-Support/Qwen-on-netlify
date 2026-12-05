import test from 'node:test';
import assert from 'node:assert/strict';
import { NETLIFY_LIMITS, REFERENCE_CONFIG } from '../engine/config.ts';
import { evaluateFeasibility } from '../engine/host.ts';

const feasibility = evaluateFeasibility({
  config: REFERENCE_CONFIG,
  quantization: 'fp8',
  availableMemoryBytes: 512 * 1024 * 1024 * 1024,
});

test('Qwen4-35B-A3B is infeasible on Netlify Functions', () => {
  assert.equal(feasibility.verdict, 'infeasible');
  assert.ok(feasibility.blockers.length >= 3);
});

test('required footprint matches the published FP8 checkpoint', () => {
  assert.equal(feasibility.totalRequiredBytes, 60.2e9);
  assert.equal(feasibility.requiredNgramBytes, 20.5e9);
});

test('memory and bundle limits are reported as the blockers', () => {
  const codes = feasibility.blockers.map((blocker) => blocker.code);
  assert.ok(codes.includes('NETLIFY_MEMORY_LIMIT'));
  assert.ok(codes.includes('NETLIFY_BUNDLE_LIMIT'));
  assert.ok(codes.includes('NETLIFY_NO_GPU'));
  assert.ok(codes.includes('NETLIFY_EXECUTION_LIMIT'));
});

test('the resident floor exceeds the 4 GiB function ceiling', () => {
  assert.ok(feasibility.minimumResidentBytes > NETLIFY_LIMITS.maxFunctionMemoryBytes);
  assert.ok(feasibility.minimumResidentBytes / NETLIFY_LIMITS.maxFunctionMemoryBytes > 5);
});

test('available memory is clamped to the Netlify maximum', () => {
  assert.equal(feasibility.availableMemoryBytes, NETLIFY_LIMITS.maxFunctionMemoryBytes);
});

test('KV cache accounting reflects only the 10 sparse layers', () => {
  assert.equal(feasibility.kvCacheBytesPerToken, 10 * 2 * 2 * 256 * 4);
  assert.equal(feasibility.kvCacheBytesAtOneMillionTokens, 40_960 * 1_048_576);
});
