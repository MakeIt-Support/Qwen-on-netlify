/**
 * Verifies a packaged model directory before it is used for inference.
 *
 *   npm run verify:model -- --model ./models/qwen4-35b-a3b
 *
 * Checks config exactness, shard sizes/checksums, index completeness, expert
 * tensor counts, tensor-map resolvability, the PLE spec, and the engine's own
 * readiness gate. Exits non-zero on integrity failures.
 */
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { getEngine } from '../engine/model.ts';
import { verifyShards } from '../engine/safetensors.ts';
import { formatBytes } from '../engine/host.ts';
import { isReferenceArchitecture, parseConfig } from '../engine/config.ts';

interface Manifest {
  model: string;
  quantization: string;
  tensorCount: number;
  totalBytes: number;
  architectureExact: boolean;
  shards: { file: string; bytes: number; sha256: string }[];
  unresolvedTensorMap: string[];
  pleSpec: string | null;
  expertTensors: { expectedExpertTensors: number; foundExpertTensors: number; missing: string[] };
  config: Record<string, unknown>;
}

const args = process.argv.slice(2);
let directory = './models/qwen4-35b-a3b';
let checksums = true;
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--model') directory = args[++i];
  else if (args[i] === '--skip-checksums') checksums = false;
  else if (args[i] === '--help') {
    console.log('Usage: verify-model.ts --model <dir> [--skip-checksums]');
    process.exit(0);
  }
}

const checks: { id: string; label: string; status: 'pass' | 'fail'; detail: string }[] = [];
const push = (id: string, label: string, ok: boolean, detail: string) =>
  checks.push({ id, label, status: ok ? 'pass' : 'fail', detail });

let manifest: Manifest;
try {
  manifest = JSON.parse(await readFile(`${directory}/manifest.json`, 'utf8')) as Manifest;
} catch (error) {
  console.error(`Cannot read ${directory}/manifest.json: ${(error as Error).message}`);
  console.error('Run `npm run package:model -- --source <snapshot> --out ' + directory + '` first.');
  process.exit(1);
}

push('model-id', 'Manifest model identity', manifest.model === 'Qwen4-35B-A3B', `manifest declares ${manifest.model}`);

const parsed = parseConfig(manifest.config);
push(
  'config',
  'Exact Qwen4-35B-A3B architecture',
  isReferenceArchitecture(parsed.config),
  `layers=${parsed.config.numHiddenLayers} experts=${parsed.config.numExperts} top=${parsed.config.numExpertsPerTok} hidden=${parsed.config.hiddenSize}`,
);

const configOnDisk = JSON.parse(await readFile(`${directory}/config.json`, 'utf8')) as Record<string, unknown>;
push(
  'config-on-disk',
  'config.json matches manifest',
  JSON.stringify(parseConfig(configOnDisk).config) === JSON.stringify(parsed.config),
  'compares normalized architecture fields',
);

let shardResult = { ok: true, checked: 0, failures: [] as string[] };
for (const shard of manifest.shards) {
  try {
    const info = await stat(`${directory}/${shard.file}`);
    if (info.size !== shard.bytes) {
      shardResult.ok = false;
      shardResult.failures.push(`${shard.file} size mismatch`);
    }
  } catch {
    shardResult.ok = false;
    shardResult.failures.push(`${shard.file} missing`);
  }
}
if (checksums) {
  shardResult = await verifyShards(directory, manifest.shards);
}
push(
  'shards',
  'Weight shard integrity',
  shardResult.ok,
  shardResult.ok
    ? `${shardResult.checked} shards verified${checksums ? ' with sha256' : ' (sizes only)'}, ${formatBytes(manifest.totalBytes)}`
    : shardResult.failures.slice(0, 4).join('; '),
);

push(
  'experts',
  'Expert tensor completeness',
  manifest.expertTensors.missing.length === 0,
  `${manifest.expertTensors.foundExpertTensors}/${manifest.expertTensors.expectedExpertTensors} expert tensors`,
);

const tensorMap = JSON.parse(await readFile(`${directory}/tensor-map.json`, 'utf8')) as {
  layers?: Record<string, Record<string, unknown>>;
};
const layerCount = Object.keys(tensorMap.layers ?? {}).length;
push(
  'tensor-map',
  'Tensor map completeness',
  manifest.unresolvedTensorMap.length === 0 && layerCount === parsed.config.numHiddenLayers,
  `${layerCount} layers mapped; ${manifest.unresolvedTensorMap.length} unresolved entries`,
);

push(
  'ple',
  'N-gram hash specification',
  manifest.pleSpec !== null,
  manifest.pleSpec ? 'ngram-hash.json present' : 'missing — engine will refuse to start',
);

const engine = await getEngine();
const status = engine.status();
push(
  'engine',
  'Engine readiness gate',
  status.verified,
  status.verified
    ? 'checkpoint verified and loaded'
    : `${status.blockers.length} blocker(s): ${status.blockers.map((b) => b.code).slice(0, 4).join(', ')}`,
);
push(
  'deployment',
  'Deployment fit',
  status.feasibility.verdict !== 'infeasible',
  `requires ${formatBytes(status.feasibility.totalRequiredBytes)} vs ${formatBytes(status.feasibility.bundleLimitBytes)} bundle cap`,
);

const failures = checks.filter((check) => check.status === 'fail');
const integrityFailures = failures.filter((check) =>
  ['model-id', 'config', 'config-on-disk', 'shards', 'experts'].includes(check.id),
);

await mkdir('reports', { recursive: true });
await writeFile(
  'reports/verify-model.json',
  JSON.stringify(
    {
      verifiedAt: new Date().toISOString(),
      directory,
      manifest: {
        model: manifest.model,
        quantization: manifest.quantization,
        tensorCount: manifest.tensorCount,
        totalBytes: manifest.totalBytes,
      },
      checks,
      engine: status,
      integrityOk: integrityFailures.length === 0,
    },
    null,
    2,
  ),
);

console.log('\nQwen4-35B-A3B — checkpoint verification');
console.log('='.repeat(64));
for (const check of checks) {
  console.log(`${check.status === 'pass' ? 'PASS' : 'FAIL'}  ${check.label}`);
  console.log(`      ${check.detail}`);
}
console.log('');
console.log(`Integrity: ${integrityFailures.length === 0 ? 'PASS' : 'FAIL'}`);
console.log(`Verified inference ready: ${status.verified ? 'yes' : 'no'}`);
console.log('Wrote reports/verify-model.json');

if (integrityFailures.length > 0) process.exit(1);
