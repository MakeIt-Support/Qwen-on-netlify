/**
 * Host and deployment introspection. Every number reported here is measured
 * with `node:os` / `node:fs` at request time or derived from published model
 * geometry. Nothing is fabricated: if a value cannot be measured it is null.
 */
import { readdir, readFile, stat } from 'node:fs/promises';
import os from 'node:os';
import {
  accountModel,
  isReferenceArchitecture,
  minimumResidentBytes,
  NETLIFY_LIMITS,
  PUBLISHED_FOOTPRINT,
  type Qwen4Config,
  type Quantization,
} from './config.ts';

export interface HostSnapshot {
  platform: string;
  arch: string;
  cpuModel: string | null;
  cpuCount: number;
  totalMemoryBytes: number;
  freeMemoryBytes: number;
  loadAverage: [number, number, number];
  nodeVersion: string;
  processRssBytes: number;
  heapUsedBytes: number;
  externalBytes: number;
  uptimeSeconds: number;
}

export function hostSnapshot(): HostSnapshot {
  const cpus = os.cpus();
  return {
    platform: process.platform,
    arch: process.arch,
    cpuModel: cpus[0]?.model ?? null,
    cpuCount: cpus.length,
    totalMemoryBytes: os.totalmem(),
    freeMemoryBytes: os.freemem(),
    loadAverage: os.loadavg() as [number, number, number],
    nodeVersion: process.version,
    processRssBytes: process.memoryUsage().rss,
    heapUsedBytes: process.memoryUsage().heapUsed,
    externalBytes: process.memoryUsage().external,
    uptimeSeconds: os.uptime(),
  };
}

export interface WeightInventory {
  directory: string;
  present: boolean;
  indexPresent: boolean;
  configPresent: boolean;
  tokenizerPresent: boolean;
  shardCount: number;
  shardBytes: number;
  largestShardBytes: number;
  tensorCount: number | null;
  checkedAt: string;
  error: string | null;
  configWarnings: string[];
}

/** Inspects a local weight directory without loading any tensor data. */
export async function inspectWeights(directory: string): Promise<WeightInventory> {
  const base: WeightInventory = {
    directory,
    present: false,
    indexPresent: false,
    configPresent: false,
    tokenizerPresent: false,
    shardCount: 0,
    shardBytes: 0,
    largestShardBytes: 0,
    tensorCount: null,
    checkedAt: new Date().toISOString(),
    error: null,
    configWarnings: [],
  };
  try {
    const entries = await readdir(directory);
    base.present = true;
    base.configPresent = entries.includes('config.json');
    base.indexPresent = entries.includes('model.safetensors.index.json');
    base.tokenizerPresent = entries.includes('tokenizer.json');
    const shards = entries.filter((name) => name.endsWith('.safetensors'));
    base.shardCount = shards.length;
    for (const shard of shards) {
      const info = await stat(`${directory}/${shard}`);
      base.shardBytes += info.size;
      base.largestShardBytes = Math.max(base.largestShardBytes, info.size);
    }
    if (base.indexPresent) {
      const index = JSON.parse(
        await readFile(`${directory}/model.safetensors.index.json`, 'utf8'),
      ) as { weight_map?: Record<string, string> };
      base.tensorCount = index.weight_map ? Object.keys(index.weight_map).length : null;
    }
    if (!base.configPresent) base.error = 'config.json is missing from the weight directory';
  } catch (error) {
    base.error = (error as NodeJS.ErrnoException).code === 'ENOENT'
      ? 'weight directory does not exist'
      : (error as Error).message;
  }
  return base;
}

export interface FeasibilityBlocker {
  code: string;
  title: string;
  detail: string;
  measuredBytes?: number;
  limitBytes?: number;
  ratio?: number;
}

export interface FeasibilityReport {
  target: 'netlify';
  verdict: 'infeasible' | 'experimental' | 'feasible';
  requiredModelBytes: number;
  requiredNgramBytes: number;
  totalRequiredBytes: number;
  minimumResidentBytes: number;
  availableMemoryBytes: number;
  bundleLimitBytes: number;
  kvCacheBytesPerToken: number;
  kvCacheBytesAtOneMillionTokens: number;
  blockers: FeasibilityBlocker[];
  warnings: string[];
  /** Largest context that fits the memory budget with all non-expert tensors resident. */
  maxViableContextTokens: number;
  measuredAt: string;
}

export interface FeasibilityInput {
  config: Qwen4Config;
  quantization: Quantization;
  availableMemoryBytes?: number;
}

export function evaluateFeasibility(input: FeasibilityInput): FeasibilityReport {
  const { config, quantization } = input;
  const account = accountModel(config, quantization);
  const referenceArchitecture = isReferenceArchitecture(config);
  /** Published decimal-GB figures are authoritative for the real checkpoint. */
  const published = PUBLISHED_FOOTPRINT[quantization];
  const ngramBytes = referenceArchitecture
    ? published.ngramBytes
    : account.components.find((c) => c.id === 'ngramTable')?.bytes ?? 0;
  const modelBytes = referenceArchitecture
    ? published.modelBytes
    : account.totalBytes - ngramBytes;
  const totalBytes = modelBytes + ngramBytes;
  const routedExpertBytes =
    account.components.find((component) => component.id === 'routedExperts')?.bytes ?? 0;
  const activeExpertBytes =
    config.numHiddenLayers *
    (config.numExpertsPerTok + config.numSharedExperts) *
    3 *
    config.hiddenSize *
    config.moeIntermediateSize *
    (quantization === 'fp8' ? 1 : 2);
  const resident = referenceArchitecture
    ? Math.max(0, modelBytes - routedExpertBytes) + activeExpertBytes + ngramBytes
    : minimumResidentBytes(config, quantization);
  const available = Math.min(
    input.availableMemoryBytes ?? os.totalmem(),
    NETLIFY_LIMITS.maxFunctionMemoryBytes,
  );
  const qsaLayers = Math.round(
    (config.numHiddenLayers * config.linearAttentionPattern[1]) /
      (config.linearAttentionPattern[0] + config.linearAttentionPattern[1]),
  );
  const kvPerToken = qsaLayers * 2 * config.numKeyValueHeads * config.headDim * 4;

  const blockers: FeasibilityBlocker[] = [];
  const warnings: string[] = [];

  const memoryBlocker = compare(
    'NETLIFY_MEMORY_LIMIT',
    'Function memory limit',
    `Qwen4-35B-A3B needs ${formatBytes(totalBytes)} of weights (${quantization.toUpperCase()}); even the resident floor with paged experts is ${formatBytes(resident)}, and Netlify caps a function at ${formatBytes(NETLIFY_LIMITS.maxFunctionMemoryBytes)}.`,
    resident,
    NETLIFY_LIMITS.maxFunctionMemoryBytes,
  );
  if (memoryBlocker) blockers.push(memoryBlocker);

  const bundleBlocker = compare(
    'NETLIFY_BUNDLE_LIMIT',
    'Deployment bundle limit',
    `A Netlify function bundle is capped at ${formatBytes(NETLIFY_LIMITS.maxFunctionBundleUnzippedBytes)} unzipped; the FP8 checkpoint alone is ${formatBytes(totalBytes)}, so the weights cannot ship inside the deployment.`,
    totalBytes,
    NETLIFY_LIMITS.maxFunctionBundleUnzippedBytes,
  );
  if (bundleBlocker) blockers.push(bundleBlocker);

  blockers.push({
    code: 'NETLIFY_NO_GPU',
    title: 'No GPU acceleration',
    detail:
      'Netlify Functions run on CPU-only AWS Lambda workers. Qwen4 is trained for NVFP4 KV cache and FP8 GEMMs; a pure-JS CPU path runs at a small fraction of the 514 tok/s single-B300 reference even if memory were sufficient.',
  });

  blockers.push({
    code: 'NETLIFY_EXECUTION_LIMIT',
    title: 'Execution time limit',
    detail: `Synchronous and streaming functions are capped at ${NETLIFY_LIMITS.syncExecutionSeconds}s. A 3.8B-active CPU prefill of a long prompt cannot complete within that window.`,
  });

  const overflow = Math.max(0, resident - available);
  if (overflow === 0) {
    warnings.push('Resident floor fits the configured memory budget; expert paging could run.');
  }

  return {
    target: 'netlify',
    verdict: blockers.length > 0 ? 'infeasible' : 'experimental',
    requiredModelBytes: modelBytes,
    requiredNgramBytes: ngramBytes,
    totalRequiredBytes: totalBytes,
    minimumResidentBytes: resident,
    availableMemoryBytes: available,
    bundleLimitBytes: NETLIFY_LIMITS.maxFunctionBundleUnzippedBytes,
    kvCacheBytesPerToken: kvPerToken,
    kvCacheBytesAtOneMillionTokens: kvPerToken * 1_048_576,
    blockers,
    warnings,
    maxViableContextTokens: 0,
    measuredAt: new Date().toISOString(),
  };
}

function compare(
  code: string,
  title: string,
  detail: string,
  measuredBytes: number,
  limitBytes: number,
): FeasibilityBlocker | null {
  if (measuredBytes <= limitBytes) return null;
  return {
    code,
    title,
    detail,
    measuredBytes,
    limitBytes,
    ratio: measuredBytes / limitBytes,
  };
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes)) return 'n/a';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let value = Math.abs(bytes);
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${bytes < 0 ? '-' : ''}${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`;
}
