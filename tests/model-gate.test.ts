import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  DEFAULT_SAMPLING,
  ModelBlockedError,
  Qwen4Engine,
} from '../engine/model.ts';

test('the engine refuses inference without a verified checkpoint', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'qwen4-empty-'));
  try {
    const engine = await Qwen4Engine.probe({
      modelDir: directory,
      quantization: 'fp8',
      expertCacheBytes: 64 * 1024 * 1024,
      denseCacheBytes: 64 * 1024 * 1024,
      contextTokens: 256,
      maxFunctionMemoryBytes: 4 * 1024 * 1024 * 1024,
    });

    const status = engine.status();
    assert.equal(status.verified, false);
    assert.equal(status.modelName, null);
    assert.equal(status.state, 'blocked');
    const codes = status.blockers.map((blocker) => blocker.code);
    assert.ok(codes.includes('WEIGHTS_MISSING'));
    assert.ok(codes.includes('NETLIFY_MEMORY_LIMIT'));
    assert.equal(status.capabilitySummary.blocked >= 2, true);

    await assert.rejects(
      () =>
        engine.generate(
          [{ role: 'user', content: 'Hello' }],
          { maxTokens: 8, sampling: DEFAULT_SAMPLING },
        ),
      (error: unknown) => {
        assert.ok(error instanceof ModelBlockedError);
        assert.equal(error.blockers.some((blocker) => blocker.code === 'WEIGHTS_MISSING'), true);
        return true;
      },
    );
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
