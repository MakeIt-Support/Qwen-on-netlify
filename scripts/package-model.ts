/**
 * Model packaging and verification pipeline.
 *
 *   npm run package:model -- --source ./Qwen4-35B-A3B --out ./models/qwen4-35b-a3b
 *
 * Steps:
 *   1. Validate config.json against the published Qwen4-35B-A3B geometry.
 *   2. Verify the safetensors index and tensor completeness (all 40 layers,
 *      256 experts/layer, attention/DeltaNet tensors, embeddings, LM head).
 *   3. Optionally checksum every shard.
 *   4. Re-shard tensors into deployment-sized safetensors files and emit a new
 *      index (or copy the originals with --no-repack).
 *   5. Emit an explicit logical→physical tensor map for the engine.
 *   6. Emit manifest.json with sizes, checksums and the deployment verdict.
 *
 * The pipeline never downloads weights and never invents an N-gram hash spec.
 */
import { createHash } from 'node:crypto';
import { copyFile, mkdir, open, readFile, stat, writeFile } from 'node:fs/promises';
import {
  isReferenceArchitecture,
  NETLIFY_LIMITS,
  parseConfig,
  REFERENCE_CONFIG,
  type Qwen4Config,
  type Quantization,
} from '../engine/config.ts';
import { SafetensorsShard, verifyShards, type ShardManifestEntry } from '../engine/safetensors.ts';
import { evaluateFeasibility, formatBytes } from '../engine/host.ts';

interface Args {
  source: string;
  out: string;
  quantization: Quantization;
  chunkMb: number;
  repack: boolean;
  planOnly: boolean;
  checksums: boolean;
  force: boolean;
  pleSpec: string | null;
  requireDeployable: boolean;
}

function parseArgs(argv: string[]): Args {
  const args: Args = {
    source: process.env.QWEN4_SOURCE ?? './Qwen4-35B-A3B',
    out: './models/qwen4-35b-a3b',
    quantization: (process.env.QWEN4_QUANT as Quantization) ?? 'fp8',
    chunkMb: 128,
    repack: true,
    planOnly: false,
    checksums: true,
    force: false,
    pleSpec: null,
    requireDeployable: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    const value = () => {
      const next = argv[++i];
      if (!next) throw new Error(`${flag} requires a value`);
      return next;
    };
    switch (flag) {
      case '--source':
        args.source = value();
        break;
      case '--out':
        args.out = value();
        break;
      case '--quant':
        args.quantization = value() === 'bf16' ? 'bf16' : 'fp8';
        break;
      case '--chunk-mb':
        args.chunkMb = Math.max(16, Number(value()));
        break;
      case '--no-repack':
        args.repack = false;
        break;
      case '--plan-only':
        args.planOnly = true;
        break;
      case '--skip-checksums':
        args.checksums = false;
        break;
      case '--force':
        args.force = true;
        break;
      case '--ple-spec':
        args.pleSpec = value();
        break;
      case '--require-deployable':
        args.requireDeployable = true;
        break;
      case '--help':
        console.log(
          'Usage: package-model.ts --source <snapshot> --out <dir> [--quant fp8|bf16] [--chunk-mb 128] [--no-repack] [--plan-only] [--skip-checksums] [--ple-spec file] [--force] [--require-deployable]',
        );
        process.exit(0);
      default:
        throw new Error(`unknown flag ${flag}`);
    }
  }
  return args;
}

interface IndexFile {
  metadata?: { total_size?: number };
  weight_map: Record<string, string>;
}

interface TensorMapLayer {
  inputNorm?: string;
  postNorm?: string;
  router?: string;
  sharedGate?: string;
  sharedUp?: string;
  sharedDown?: string;
  residualMixDown?: string;
  residualMixUp?: string;
  residualWriteDown?: string;
  residualWriteUp?: string;
  qsa?: {
    q?: string;
    k?: string;
    v?: string;
    o?: string;
    qNorm?: string;
    kNorm?: string;
    indexerQ?: string;
    indexerK?: string;
  };
  delta?: {
    qkv?: string;
    out?: string;
    conv?: string;
    decay?: string;
    write?: string;
  };
}

interface TensorMap {
  embed?: string;
  lmHead?: string;
  finalNorm?: string;
  ple?: { table?: string; projection?: string; gate?: string };
  layers: Record<string, TensorMapLayer>;
}

function findName(names: string[], patterns: RegExp[]): string | null {
  for (const pattern of patterns) {
    const hit = names.find((name) => pattern.test(name));
    if (hit) return hit;
  }
  return null;
}

function buildTensorMap(names: string[], config: Qwen4Config): { map: TensorMap; unresolved: string[] } {
  const unresolved: string[] = [];
  const layer = (n: number, suffix: string) => [
    new RegExp(`^model\\.layers\\.${n}\\.${suffix}$`),
    new RegExp(`^model\\.language_model\\.layers\\.${n}\\.${suffix}$`),
  ];

  const map: TensorMap = {
    embed:
      findName(names, [
        /^model\.embed_tokens\.weight$/,
        /^model\.language_model\.embed_tokens\.weight$/,
      ]) ?? undefined,
    lmHead: findName(names, [/^lm_head\.weight$/, /^model\.language_model\.lm_head\.weight$/]) ?? undefined,
    finalNorm: findName(names, [/^model\.norm\.weight$/, /^model\.language_model\.norm\.weight$/]) ?? undefined,
    layers: {},
  };

  if (!map.embed) unresolved.push('embedding matrix');
  if (!map.lmHead) unresolved.push('lm_head');
  if (!map.finalNorm) unresolved.push('final norm');

  const pleTable = findName(names, [/(?:ngram|ple).*(?:table|embed).*\.weight$/i]);
  const pleProjection = findName(names, [/(?:ngram|ple).*proj.*\.weight$/i]);
  const pleGate = findName(names, [/(?:ngram|ple).*gate.*\.weight$/i]);
  if (pleTable && pleProjection && pleGate) {
    map.ple = { table: pleTable, projection: pleProjection, gate: pleGate };
  } else {
    unresolved.push('PLE table/projection/gate');
  }

  const block = config.linearAttentionPattern[0] + config.linearAttentionPattern[1];
  for (let n = 0; n < config.numHiddenLayers; n++) {
    const entry: TensorMapLayer = {
      inputNorm: findName(names, layer(n, 'input_layernorm\\.weight')) ?? undefined,
      postNorm: findName(names, layer(n, 'post_attention_layernorm\\.weight')) ?? undefined,
      router: findName(names, layer(n, 'mlp\\.gate\\.weight')) ?? undefined,
      sharedGate:
        findName(names, [
          ...layer(n, 'mlp\\.shared_expert\\.gate_proj\\.weight'),
          ...layer(n, 'mlp\\.shared_experts\\.gate_proj\\.weight'),
        ]) ?? undefined,
      sharedUp:
        findName(names, [
          ...layer(n, 'mlp\\.shared_expert\\.up_proj\\.weight'),
          ...layer(n, 'mlp\\.shared_experts\\.up_proj\\.weight'),
        ]) ?? undefined,
      sharedDown:
        findName(names, [
          ...layer(n, 'mlp\\.shared_expert\\.down_proj\\.weight'),
          ...layer(n, 'mlp\\.shared_experts\\.down_proj\\.weight'),
        ]) ?? undefined,
      residualMixDown: findName(names, layer(n, '(?:gated_residual|residual).*(?:mix|combine).*down.*weight')) ?? undefined,
      residualMixUp: findName(names, layer(n, '(?:gated_residual|residual).*(?:mix|combine).*up.*weight')) ?? undefined,
      residualWriteDown: findName(names, layer(n, '(?:gated_residual|residual).*write.*down.*weight')) ?? undefined,
      residualWriteUp: findName(names, layer(n, '(?:gated_residual|residual).*write.*up.*weight')) ?? undefined,
    };

    const isSparse = n % block >= config.linearAttentionPattern[0];
    if (isSparse) {
      entry.qsa = {
        q: findName(names, layer(n, 'self_attn\\.q_proj\\.weight')) ?? undefined,
        k: findName(names, layer(n, 'self_attn\\.k_proj\\.weight')) ?? undefined,
        v: findName(names, layer(n, 'self_attn\\.v_proj\\.weight')) ?? undefined,
        o: findName(names, layer(n, 'self_attn\\.o_proj\\.weight')) ?? undefined,
        qNorm: findName(names, layer(n, 'self_attn\\.q_norm\\.weight')) ?? undefined,
        kNorm: findName(names, layer(n, 'self_attn\\.k_norm\\.weight')) ?? undefined,
        indexerQ: findName(names, layer(n, '(?:indexer|index)\\..*q.*\\.weight')) ?? undefined,
        indexerK: findName(names, layer(n, '(?:indexer|index)\\..*k.*\\.weight')) ?? undefined,
      };
      for (const [key, value] of Object.entries(entry.qsa)) {
        if (!value) unresolved.push(`layer ${n} qsa.${key}`);
      }
    } else {
      entry.delta = {
        qkv: findName(names, layer(n, 'linear_attn\\.in_proj_qkv\\.weight')) ?? undefined,
        out: findName(names, layer(n, 'linear_attn\\.out_proj\\.weight')) ?? undefined,
        conv: findName(names, layer(n, 'linear_attn\\.conv1d\\.weight')) ?? undefined,
        decay: findName(names, layer(n, 'linear_attn\\.in_proj_a\\.weight')) ?? undefined,
        write: findName(names, layer(n, 'linear_attn\\.in_proj_b\\.weight')) ?? undefined,
      };
      for (const [key, value] of Object.entries(entry.delta)) {
        if (!value) unresolved.push(`layer ${n} delta.${key}`);
      }
    }
    for (const key of ['inputNorm', 'postNorm', 'router', 'sharedGate', 'sharedUp', 'sharedDown'] as const) {
      if (!entry[key]) unresolved.push(`layer ${n} ${key}`);
    }
    for (const key of ['residualMixDown', 'residualMixUp', 'residualWriteDown', 'residualWriteUp'] as const) {
      if (!entry[key]) unresolved.push(`layer ${n} ${key}`);
    }
    map.layers[String(n)] = entry;
  }

  return { map, unresolved };
}

function completeness(names: string[], config: Qwen4Config) {
  const expertPattern =
    /^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$/;
  const perLayer = new Map<number, Set<string>>();
  for (const name of names) {
    const match = expertPattern.exec(name);
    if (!match) continue;
    const layer = Number(match[1]);
    if (!perLayer.has(layer)) perLayer.set(layer, new Set());
    perLayer.get(layer)!.add(`${match[2]}:${match[3]}`);
  }
  const expectedPerLayer = config.numExperts * 3;
  const missing: string[] = [];
  for (let layer = 0; layer < config.numHiddenLayers; layer++) {
    const count = perLayer.get(layer)?.size ?? 0;
    if (count !== expectedPerLayer) {
      missing.push(`layer ${layer}: ${count}/${expectedPerLayer} expert tensors`);
    }
  }
  return {
    expectedExpertTensors: config.numHiddenLayers * expectedPerLayer,
    foundExpertTensors: [...perLayer.values()].reduce((sum, set) => sum + set.size, 0),
    missing,
  };
}

interface PlannedTensor {
  name: string;
  dtype: string;
  shape: number[];
  nbytes: number;
  sourceFile: string;
  sourceStart: number;
}

async function writeSafetensorsFile(
  path: string,
  tensors: PlannedTensor[],
  readers: Map<string, SafetensorsShard>,
): Promise<number> {
  const header: Record<string, unknown> = { __metadata__: { format: 'pt' } };
  let offset = 0;
  const layout: { tensor: PlannedTensor; start: number }[] = [];
  for (const tensor of tensors) {
    const aligned = Math.ceil(offset / 8) * 8;
    layout.push({ tensor, start: aligned });
    header[tensor.name] = {
      dtype: tensor.dtype,
      shape: tensor.shape,
      data_offsets: [aligned, aligned + tensor.nbytes],
    };
    offset = aligned + tensor.nbytes;
  }
  let headerJson = Buffer.from(JSON.stringify(header), 'utf8');
  const padding = (8 - (headerJson.length % 8)) % 8;
  if (padding > 0) headerJson = Buffer.concat([headerJson, Buffer.alloc(padding, 0x20)]);

  const handle = await open(path, 'w');
  try {
    const length = Buffer.alloc(8);
    length.writeBigUInt64LE(BigInt(headerJson.length));
    await handle.write(length);
    await handle.write(headerJson);
    let written = 0;
    for (const { tensor, start } of layout) {
      if (start > written) {
        await handle.write(Buffer.alloc(start - written));
        written = start;
      }
      const shard = readers.get(tensor.sourceFile)!;
      const bytes = await shard.read(tensor.sourceStart, tensor.nbytes);
      await handle.write(bytes);
      written += tensor.nbytes;
    }
  } finally {
    await handle.close();
  }
  return offset;
}

async function sha256File(path: string): Promise<string> {
  const handle = await open(path, 'r');
  const hash = createHash('sha256');
  const buffer = Buffer.allocUnsafe(8 * 1024 * 1024);
  try {
    while (true) {
      const { bytesRead } = await handle.read(buffer, 0, buffer.length, null);
      if (bytesRead === 0) break;
      hash.update(buffer.subarray(0, bytesRead));
    }
  } finally {
    await handle.close();
  }
  return hash.digest('hex');
}

const AUXILIARY_FILES = [
  'config.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'generation_config.json',
  'preprocessor_config.json',
  'video_preprocessor_config.json',
  'chat_template.jinja',
  'README-tokenizer.md',
  'ngram-hash.json',
];

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  console.log(`[package] source=${args.source} out=${args.out} quant=${args.quantization}`);

  const rawConfig = JSON.parse(await readFile(`${args.source}/config.json`, 'utf8')) as Record<string, unknown>;
  const parsed = parseConfig(rawConfig);
  const config = parsed.config;
  for (const warning of parsed.warnings) console.warn(`[package] warning: ${warning}`);
  if (!isReferenceArchitecture(config)) {
    throw new Error(
      'config.json does not match the published Qwen4-35B-A3B architecture. Refusing to package a substitute model.',
    );
  }

  const index = JSON.parse(
    await readFile(`${args.source}/model.safetensors.index.json`, 'utf8'),
  ) as IndexFile;
  const names = Object.keys(index.weight_map);
  if (names.length === 0) throw new Error('weight_map is empty');
  const sourceFiles = [...new Set(Object.values(index.weight_map))];
  console.log(`[package] ${names.length} tensors across ${sourceFiles.length} shards`);

  const sourceShards: ShardManifestEntry[] = [];
  for (const file of sourceFiles) {
    const info = await stat(`${args.source}/${file}`);
    sourceShards.push({ file, bytes: info.size, sha256: '' });
  }
  const sourceBytes = sourceShards.reduce((sum, shard) => sum + shard.bytes, 0);
  console.log(`[package] on-disk size ${formatBytes(sourceBytes)}`);

  if (args.checksums && !args.planOnly) {
    console.log('[package] verifying source checksums…');
    let done = 0;
    for (const shard of sourceShards) {
      shard.sha256 = await sha256File(`${args.source}/${shard.file}`);
      done++;
      if (done % 4 === 0 || done === sourceShards.length) {
        console.log(`[package] checksummed ${done}/${sourceShards.length}`);
      }
    }
    const verified = await verifyShards(args.source, sourceShards, 2);
    if (!verified.ok) throw new Error(`source checksum verification failed: ${verified.failures.join('; ')}`);
  }

  const completenessReport = completeness(names, config);
  const { map, unresolved } = buildTensorMap(names, config);
  if (completenessReport.missing.length > 0) {
    console.warn(`[package] expert tensor gaps: ${completenessReport.missing.slice(0, 6).join('; ')}`);
  }
  if (unresolved.length > 0) {
    console.warn(`[package] ${unresolved.length} tensor-map entries unresolved (engine will refuse until mapped)`);
  }

  const feasibility = evaluateFeasibility({ config, quantization: args.quantization });
  const sourcePle = args.pleSpec ?? (await stat(`${args.source}/ngram-hash.json`).then(() => `${args.source}/ngram-hash.json`).catch(() => null));
  let pleVerified = false;
  if (sourcePle) {
    try {
      const spec = JSON.parse(await readFile(sourcePle, 'utf8')) as { verifiedAgainstReference?: boolean };
      pleVerified = spec.verifiedAgainstReference === true;
    } catch {
      pleVerified = false;
    }
    if (!pleVerified) {
      console.warn('[package] ngram-hash.json is present but not marked verifiedAgainstReference; engine will refuse.');
    }
  }

  const report = {
    generatedAt: new Date().toISOString(),
    source: args.source,
    out: args.out,
    quantization: args.quantization,
    config,
    configWarnings: parsed.warnings,
    sourceBytes,
    tensorCount: names.length,
    expertTensors: completenessReport,
    unresolvedTensorMap: unresolved,
    pleSpec: pleVerified ? sourcePle : null,
    pleSpecVerified: pleVerified,
    feasibility,
    deployable: feasibility.verdict !== 'infeasible',
  };

  if (args.planOnly) {
    await mkdir('reports', { recursive: true });
    await writeFile('reports/package-plan.json', JSON.stringify(report, null, 2));
    console.log('\n[package] plan only — nothing written to the output directory.');
    printVerdict(feasibility, report.deployable);
    return;
  }

  await mkdir(args.out, { recursive: true });
  for (const file of AUXILIARY_FILES) {
    try {
      await copyFile(`${args.source}/${file}`, `${args.out}/${file}`);
    } catch {
      /* optional */
    }
  }
  if (args.pleSpec) {
    await copyFile(args.pleSpec, `${args.out}/ngram-hash.json`);
  }

  const finalShards: ShardManifestEntry[] = [];
  let outputIndex: IndexFile;

  if (args.repack) {
    const chunkBytes = Math.max(16, args.chunkMb) * 1024 * 1024;
    const readers = new Map<string, SafetensorsShard>();
    const plans: PlannedTensor[][] = [];
    let current: PlannedTensor[] = [];
    let currentBytes = 0;

    for (const file of sourceFiles) {
      const shard = await SafetensorsShard.open(`${args.source}/${file}`);
      readers.set(file, shard);
      for (const info of shard.tensors.values()) {
        if (current.length > 0 && currentBytes + info.nbytes > chunkBytes) {
          plans.push(current);
          current = [];
          currentBytes = 0;
        }
        current.push({
          name: info.name,
          dtype: info.safetensorsDtype,
          shape: info.shape,
          nbytes: info.nbytes,
          sourceFile: file,
          sourceStart: info.dataStart,
        });
        currentBytes += info.nbytes;
      }
    }
    if (current.length > 0) plans.push(current);

    const total = plans.length;
    const weightMap: Record<string, string> = {};
    let totalSize = 0;
    for (let i = 0; i < plans.length; i++) {
      const file = `model-${String(i + 1).padStart(5, '0')}-of-${String(total).padStart(5, '0')}.safetensors`;
      const bytes = await writeSafetensorsFile(`${args.out}/${file}`, plans[i], readers);
      totalSize += bytes;
      finalShards.push({ file, bytes, sha256: await sha256File(`${args.out}/${file}`) });
      for (const tensor of plans[i]) weightMap[tensor.name] = file;
      if ((i + 1) % 25 === 0 || i + 1 === total) {
        console.log(`[package] wrote ${i + 1}/${total} shards (${formatBytes(totalSize)})`);
      }
    }
    for (const reader of readers.values()) await reader.close();
    outputIndex = { metadata: { total_size: totalSize }, weight_map: weightMap };
  } else {
    for (const shard of sourceShards) {
      await copyFile(`${args.source}/${shard.file}`, `${args.out}/${shard.file}`);
      finalShards.push({
        file: shard.file,
        bytes: shard.bytes,
        sha256: shard.sha256 || (await sha256File(`${args.out}/${shard.file}`)),
      });
    }
    outputIndex = index;
  }

  await writeFile(`${args.out}/model.safetensors.index.json`, JSON.stringify(outputIndex, null, 2));
  await writeFile(`${args.out}/tensor-map.json`, JSON.stringify(map, null, 2));

  const manifest = {
    formatVersion: 1,
    engine: 'qwen4-native-inference',
    engineVersion: '0.1.0',
    model: 'Qwen4-35B-A3B',
    createdAt: new Date().toISOString(),
    quantization: args.quantization,
    source: { directory: args.source, bytes: sourceBytes },
    configSha256: await sha256File(`${args.out}/config.json`),
    tokenizerSha256: await sha256File(`${args.out}/tokenizer.json`).catch(() => null),
    config,
    architectureExact: isReferenceArchitecture(config),
    tensorCount: names.length,
    totalBytes: finalShards.reduce((sum, shard) => sum + shard.bytes, 0),
    shards: finalShards,
    tensorMap: 'tensor-map.json',
    pleSpec: pleVerified ? 'ngram-hash.json' : null,
    unresolvedTensorMap: unresolved,
    expertTensors: completenessReport,
    deployment: {
      target: 'netlify',
      verdict: feasibility.verdict,
      blockers: feasibility.blockers,
      limits: NETLIFY_LIMITS,
      requiredBytes: feasibility.totalRequiredBytes,
      residentFloorBytes: feasibility.minimumResidentBytes,
    },
  };
  await writeFile(`${args.out}/manifest.json`, JSON.stringify(manifest, null, 2));
  await mkdir('reports', { recursive: true });
  await writeFile('reports/package-model.json', JSON.stringify({ ...report, manifest }, null, 2));

  console.log(`\n[package] wrote ${finalShards.length} shards, tensor-map.json, manifest.json to ${args.out}`);
  printVerdict(feasibility, manifest.deployment.verdict !== 'infeasible');
  if (unresolved.length > 0 || !pleVerified) {
    console.log('[package] engine readiness: NOT READY');
    if (!pleVerified) {
      console.log('  - ngram-hash.json missing or not verified; provide --ple-spec <verified spec>.');
    }
    if (unresolved.length > 0) console.log(`  - ${unresolved.length} tensor-map entries unresolved.`);
  }
  if (args.requireDeployable && manifest.deployment.verdict === 'infeasible') {
    process.exitCode = 1;
  }
}

function printVerdict(feasibility: ReturnType<typeof evaluateFeasibility>, deployable: boolean): void {
  console.log('\n[package] deployment feasibility');
  for (const blocker of feasibility.blockers) {
    console.log(`  ✗ ${blocker.code}: ${blocker.title}`);
  }
  if (deployable) {
    console.log(`  ✓ fits within measured limits (${formatBytes(feasibility.totalRequiredBytes)})`);
  } else {
    console.log(
      `  NOT DEPLOYABLE: ${formatBytes(feasibility.totalRequiredBytes)} required vs ${formatBytes(feasibility.bundleLimitBytes)} bundle cap.`,
    );
  }
}

main().catch((error) => {
  console.error(`[package] failed: ${(error as Error).message}`);
  process.exitCode = 1;
});
