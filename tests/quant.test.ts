import test from 'node:test';
import assert from 'node:assert/strict';
import { bf16ToF32, decodeToF32, f16ToF32, FP8_E4M3_TABLE, FP8_E5M2_TABLE } from '../engine/quant.ts';

test('bfloat16 decodes the high half of float32', () => {
  assert.equal(bf16ToF32(0x3f80), 1);
  assert.equal(bf16ToF32(0x4000), 2);
  assert.equal(bf16ToF32(0xbf80), -1);
});

test('float16 special cases', () => {
  assert.equal(f16ToF32(0x3c00), 1);
  assert.equal(f16ToF32(0x4000), 2);
  assert.equal(f16ToF32(0x0000), 0);
  assert.ok(Number.isNaN(f16ToF32(0x7e00)));
});

test('E4M3 table matches OCP values', () => {
  assert.equal(FP8_E4M3_TABLE[0x00], 0);
  assert.equal(FP8_E4M3_TABLE[0x38], 1);
  assert.equal(FP8_E4M3_TABLE[0x3c], 1.5);
  assert.equal(FP8_E4M3_TABLE[0x40], 2);
  assert.equal(FP8_E4M3_TABLE[0x7e], 448);
  assert.ok(Number.isNaN(FP8_E4M3_TABLE[0x7f]));
  assert.ok(Number.isNaN(FP8_E4M3_TABLE[0xff]));
});

test('E5M2 keeps IEEE infinities', () => {
  assert.equal(FP8_E5M2_TABLE[0x3c], 1);
  assert.equal(FP8_E5M2_TABLE[0x7c], Infinity);
  assert.ok(Number.isNaN(FP8_E5M2_TABLE[0x7d]));
});

test('decodeToF32 handles packed F32, BF16 and FP8', () => {
  const f32 = new Uint8Array(new Float32Array([1.5, -2.25]).buffer);
  assert.deepEqual(Array.from(decodeToF32(f32, 'F32')), [1.5, -2.25]);

  const bf16 = new Uint8Array([0x80, 0x3f, 0x00, 0xc0]);
  assert.deepEqual(Array.from(decodeToF32(bf16, 'BF16')), [1, -2]);

  const fp8 = new Uint8Array([0x38, 0x40, 0xb8]);
  assert.deepEqual(Array.from(decodeToF32(fp8, 'F8_E4M3')), [1, 2, -1]);
});
