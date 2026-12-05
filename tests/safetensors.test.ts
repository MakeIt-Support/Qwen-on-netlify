import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { SafetensorsShard, sha256File } from '../engine/safetensors.ts';
import { decodeToF32 } from '../engine/quant.ts';

async function buildFixture(): Promise<{ dir: string; path: string; digest: string }> {
  const dir = await mkdtemp(join(tmpdir(), 'qwen4-safetensors-'));
  const header = {
    __metadata__: { format: 'pt' },
    a: { dtype: 'F32', shape: [2], data_offsets: [0, 8] },
    b: { dtype: 'BF16', shape: [2], data_offsets: [8, 12] },
  };
  let headerBytes = Buffer.from(JSON.stringify(header), 'utf8');
  const padding = (8 - (headerBytes.length % 8)) % 8;
  if (padding) headerBytes = Buffer.concat([headerBytes, Buffer.alloc(padding, 0x20)]);
  const length = Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(headerBytes.length));
  const a = Buffer.from(new Float32Array([1.5, -2]).buffer);
  const b = Buffer.from([0x80, 0x3f, 0x00, 0xc0]);
  const path = join(dir, 'model.safetensors');
  await writeFile(path, Buffer.concat([length, headerBytes, a, b]));
  return { dir, path, digest: await sha256File(path) };
}

test('safetensors header parsing exposes tensor metadata', async () => {
  const fixture = await buildFixture();
  try {
    const shard = await SafetensorsShard.open(fixture.path);
    assert.equal(shard.tensors.size, 2);
    const a = shard.tensors.get('a')!;
    assert.deepEqual(a.shape, [2]);
    assert.equal(a.dtype, 'F32');
    assert.equal(a.nbytes, 8);
    const raw = await shard.read(a.dataStart, a.nbytes);
    assert.deepEqual(Array.from(decodeToF32(raw, 'F32')), [1.5, -2]);
    const b = shard.tensors.get('b')!;
    const rawB = await shard.read(b.dataStart, b.nbytes);
    assert.deepEqual(Array.from(decodeToF32(rawB, 'BF16')), [1, -2]);
    await shard.close();
  } finally {
    await rm(fixture.dir, { recursive: true, force: true });
  }
});

test('sha256 is deterministic over binary data', async () => {
  const fixture = await buildFixture();
  try {
    const again = await sha256File(fixture.path);
    assert.equal(again, fixture.digest);
    assert.equal(again.length, 64);
  } finally {
    await rm(fixture.dir, { recursive: true, force: true });
  }
});

test('truncated safetensors files are rejected', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'qwen4-bad-'));
  try {
    const path = join(dir, 'bad.safetensors');
    await writeFile(path, Buffer.from([1, 2, 3]));
    await assert.rejects(() => SafetensorsShard.open(path), /truncated/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
