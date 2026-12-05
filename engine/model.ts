/**
 * Qwen4-35B-A3B runtime.
 *
 * The engine is intentionally pessimistic: it reports "ready" only when the
 * checkpoint config matches Qwen4-35B-A3B, every weight shard is present, the
 * tensor map and N-gram hash spec are verified, and the resident floor fits the
 * host memory budget. On Netlify it is therefore always blocked, and `/api/chat`
 * returns a structured refusal instead of inventing tokens.
 *
 * Weight strategy
 * ---------------
 * - Routed experts: paged through an LRU with a byte budget (`ExpertCache`).
 * - Dense tensors: paged through a second LRU (`TensorProvider`), never pinned
 *   wholesale.
 * - Embedding / LM head / N-gram: row reads only.
 * - KV cache: 10 QSA layers; DeltaNet layers keep fixed recurrent state only.
 */
import { readFile } from 'node:fs/promises';
import {
  accountModel,
  isReferenceArchitecture,
  minimumResidentBytes,
  NETLIFY_LIMITS,
  parseConfig,
  REFERENCE_CONFIG,
  type Qwen4Config,
  type Quantization,
} from './config.ts';
import { ModelRepository } from './safetensors.ts';
import {
  ByteLru,
  DeltaNetState,
  ExpertCache,
  QsaKvCache,
  TensorLoader,
  type Tensor,
} from './memory.ts';
import { deltaNetStep, qsaStep, type DeltaNetWeights, type QsaWeights } from './attention.ts';
import { mixStreams, moeForward, writeStreams } from './moe.ts';
import { addInPlace, matvec, rmsNormInPlace } from './tensor.ts';
import {
  applyRepetitionPenalty,
  DEFAULT_SAMPLING,
  sampleToken,
  type SamplingParams,
} from './sampling.ts';
import { QwenTokenizer, type ChatMessage, type TokenizerInfo } from './tokenizer.ts';
import {
  evaluateFeasibility,
  hostSnapshot,
  inspectWeights,
  type FeasibilityReport,
  type HostSnapshot,
  type WeightInventory,
} from './host.ts';
import { CAPABILITIES, capabilitySummary, type Capability } from './capabilities.ts';
import { loadPleSpec, pleContribution, type PleSpec } from './ple.ts';

export type BlockCode =
  | 'WEIGHTS_MISSING'
  | 'CONFIG_MISMATCH'
  | 'TOKENIZER_UNAVAILABLE'
  | 'TENSOR_MAP_UNVERIFIED'
  | 'PLE_HASH_UNVERIFIED'
  | 'NETLIFY_MEMORY_LIMIT'
  | 'NETLIFY_BUNDLE_LIMIT'
  | 'NETLIFY_NO_GPU'
  | 'NETLIFY_EXECUTION_LIMIT'
  | 'INSUFFICIENT_HOST_MEMORY'
  | 'UNKNOWN';

export interface Blocker {
  code: BlockCode | string;
  title: string;
  detail: string;
  measuredBytes?: number;
  limitBytes?: number;
}

export class ModelBlockedError extends Error {
  readonly code: BlockCode;
  readonly blockers: Blocker[];

  constructor(code: BlockCode, message: string, blockers: Blocker[] = []) {
    super(message);
    this.name = 'ModelBlockedError';
    this.code = code;
    this.blockers = blockers;
  }
}

export type EngineState = 'uninitialized' | 'probing' | 'ready' | 'blocked' | 'error';

export interface EngineOptions {
  modelDir: string;
  quantization: Quantization;
  expertCacheBytes: number;
  denseCacheBytes: number;
  contextTokens: number;
  maxFunctionMemoryBytes: number;
}

export function defaultEngineOptions(): EngineOptions {
  const quantization = (process.env.QWEN4_QUANT ?? 'fp8') === 'bf16' ? 'bf16' : 'fp8';
  const expertCacheMb = Number(process.env.QWEN4_EXPERT_CACHE_MB ?? 1024);
  const denseCacheMb = Number(process.env.QWEN4_DENSE_CACHE_MB ?? 512);
  return {
    modelDir: process.env.QWEN4_MODEL_DIR ?? new URL('../models/qwen4-35b-a3b', import.meta.url).pathname,
    quantization,
    expertCacheBytes: Math.max(64, expertCacheMb) * 1024 * 1024,
    denseCacheBytes: Math.max(64, denseCacheMb) * 1024 * 1024,
    contextTokens: Math.max(128, Number(process.env.QWEN4_CONTEXT_TOKENS ?? 4096)),
    maxFunctionMemoryBytes: NETLIFY_LIMITS.maxFunctionMemoryBytes,
  };
}

export interface GenerationStats {
  model: string;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  timeToFirstTokenMs: number;
  durationMs: number;
  tokensPerSecond: number;
  expertLoads: number;
  expertCacheBytes: number;
  kvCacheBytes: number;
  stopped: boolean;
  stopReason: 'length' | 'eos' | 'abort' | 'error';
  quantization: Quantization;
}

export interface GenerateOptions {
  maxTokens: number;
  sampling: SamplingParams;
  signal?: AbortSignal;
  onToken?: (token: {
    id: number;
    text: string;
    index: number;
  }) => void | Promise<void>;
}

export interface EngineStatusPayload {
  requestedModel: 'Qwen4-35B-A3B';
  /** Only set once the real checkpoint is verified and loadable. */
  modelName: string | null;
  verified: boolean;
  state: EngineState;
  quantization: Quantization | null;
  config: Qwen4Config | null;
  architectureMatch: boolean;
  weights: WeightInventory;
  feasibility: FeasibilityReport;
  tokenizer: TokenizerInfo | null;
  blockers: Blocker[];
  capabilities: Capability[];
  capabilitySummary: ReturnType<typeof capabilitySummary>;
  host: HostSnapshot;
  cache: {
    expert: ReturnType<ExpertCache['stats']>;
    denseBytes: number;
    denseBudgetBytes: number;
    ramBudgetBytes: number;
  } | null;
  kvCache: { bytesPerToken: number; allocatedBytes: number; layers: number } | null;
  loadLimit: {
    functionMemoryBytes: number;
    bundleBytes: number;
    syncSeconds: number;
  };
  totalParameters: number;
  measuredAt: string;
  lastError: string | null;
}

interface TensorMap {
  embed: string;
  lmHead: string;
  finalNorm: string;
  ple?: {
    table: string;
    projection: string;
    gate: string;
  };
  layers: Record<
    string,
    {
      inputNorm: string;
      postNorm: string;
      router: string;
      sharedGate: string;
      sharedUp: string;
      sharedDown: string;
      residualMixDown: string;
      residualMixUp: string;
      residualWriteDown: string;
      residualWriteUp: string;
      qsa?: {
        q: string;
        k: string;
        v: string;
        o: string;
        qNorm: string;
        kNorm: string;
        indexerQ: string;
        indexerK: string;
      };
      delta?: {
        qkv: string;
        out: string;
        conv: string;
        decay: string;
        write: string;
      };
    }
  >;
}

async function readJson<T>(path: string): Promise<T | null> {
  try {
    return JSON.parse(await readFile(path, 'utf8')) as T;
  } catch {
    return null;
  }
}

class TensorProvider {
  private readonly cache: ByteLru<Float32Array>;

  constructor(
    private readonly loader: TensorLoader,
    budgetBytes: number,
  ) {
    this.cache = new ByteLru<Float32Array>(budgetBytes);
  }

  get bytes(): number {
    return this.cache.bytes;
  }

  get budgetBytes(): number {
    return this.cache.budgetBytes;
  }

  async get(name: string): Promise<Float32Array> {
    const cached = this.cache.get(name);
    if (cached) return cached;
    const tensor = await this.loader.load(name);
    this.cache.set(name, tensor.data, tensor.data.byteLength);
    return tensor.data;
  }
}

export class Qwen4Engine {
  private readonly options: EngineOptions;
  private readonly host: HostSnapshot;
  private readonly weights: WeightInventory;
  private config: Qwen4Config;
  private feasibility: FeasibilityReport;
  private blockers: Blocker[] = [];
  private state: EngineState = 'uninitialized';
  private tokenizer: QwenTokenizer | null = null;
  private repository: ModelRepository | null = null;
  private loader: TensorLoader | null = null;
  private experts: ExpertCache | null = null;
  private provider: TensorProvider | null = null;
  private tensorMap: TensorMap | null = null;
  private pleSpec: PleSpec | null = null;
  private kvCache: QsaKvCache | null = null;
  private deltaState: DeltaNetState | null = null;
  private lastError: string | null = null;
  private architectureMatch = false;

  private constructor(
    options: EngineOptions,
    host: HostSnapshot,
    weights: WeightInventory,
    config: Qwen4Config,
    feasibility: FeasibilityReport,
  ) {
    this.options = options;
    this.host = host;
    this.weights = weights;
    this.config = config;
    this.feasibility = feasibility;
  }

  /** Probes the environment and the checkpoint. Never throws. */
  static async probe(options = defaultEngineOptions()): Promise<Qwen4Engine> {
    const host = hostSnapshot();
    const weights = await inspectWeights(options.modelDir).catch(async (error) => ({
      ...(await inspectWeights(options.modelDir)),
      error: (error as Error).message,
    }));

    let config = REFERENCE_CONFIG;
    if (weights.configPresent) {
      const raw = await readJson<Record<string, unknown>>(`${options.modelDir}/config.json`);
      if (raw) config = parseConfig(raw).config;
    }
    const feasibility = evaluateFeasibility({
      config,
      quantization: options.quantization,
      availableMemoryBytes: host.totalMemoryBytes,
    });
    const engine = new Qwen4Engine(options, host, weights, config, feasibility);
    await engine.initialize();
    return engine;
  }

  private async initialize(): Promise<void> {
    this.state = 'probing';
    try {
      const configCheck = isReferenceArchitecture(this.config);
      this.architectureMatch = configCheck;
      this.blockers = this.collectFeasibilityBlockers();

      if (!this.weights.present || !this.weights.indexPresent) {
        this.blockers.push({
          code: 'WEIGHTS_MISSING',
          title: 'Checkpoint not present',
          detail:
            `${this.options.modelDir} does not contain model.safetensors.index.json. ` +
            'Weights are never downloaded at runtime; run `npm run package:model` with an official ' +
            'Qwen/Qwen4-35B-A3B snapshot and inspect docs/FEASIBILITY.md.',
        });
      }

      if (!configCheck) {
        this.blockers.push({
          code: 'CONFIG_MISMATCH',
          title: 'Checkpoint is not Qwen4-35B-A3B',
          detail:
            'config.json geometry does not match the published Qwen4-35B-A3B architecture. ' +
            'The engine will not substitute a different model.',
        });
      }

      if (!this.weights.tokenizerPresent) {
        this.blockers.push({
          code: 'TOKENIZER_UNAVAILABLE',
          title: 'Tokenizer not present',
          detail: 'tokenizer.json from the official checkpoint is required for exact tokenization.',
        });
      }

      const mapPath = `${this.options.modelDir}/tensor-map.json`;
      this.tensorMap = await readJson<TensorMap>(mapPath);
      if (!this.tensorMap) {
        this.blockers.push({
          code: 'TENSOR_MAP_UNVERIFIED',
          title: 'Tensor map missing',
          detail:
            `Expected ${mapPath}. The packaging pipeline writes an explicit logical→physical tensor map ` +
            'after verifying the shard index; the engine refuses to guess checkpoint names.',
        });
      }

      this.pleSpec = await loadPleSpec(this.options.modelDir);
      if (!this.pleSpec) {
        this.blockers.push({
          code: 'PLE_HASH_UNVERIFIED',
          title: 'N-gram hash spec missing',
          detail:
            'Layer-2 PLE needs the verified bigram/trigram hash. Provide ngram-hash.json next to the ' +
            'weights; without it logits would be silently wrong.',
        });
      } else if (!this.pleSpec.verifiedAgainstReference) {
        this.blockers.push({
          code: 'PLE_HASH_UNVERIFIED',
          title: 'N-gram hash spec not verified',
          detail:
            'ngram-hash.json sets verifiedAgainstReference=false. Validate the bigram/trigram hash ' +
            'against a reference logit fixture before enabling inference.',
        });
      }

      const resident = minimumResidentBytes(this.config, this.options.quantization);
      const memoryBudget = Math.min(
        NETLIFY_LIMITS.maxFunctionMemoryBytes,
        this.options.expertCacheBytes + this.options.denseCacheBytes,
      );
      if (resident > this.host.totalMemoryBytes) {
        this.blockers.push({
          code: 'INSUFFICIENT_HOST_MEMORY',
          title: 'Host cannot hold the resident floor',
          detail: `At least ${formatGiB(resident)} is required before a single expert can be paged; this host has ${formatGiB(this.host.totalMemoryBytes)}.`,
          measuredBytes: resident,
          limitBytes: this.host.totalMemoryBytes,
        });
      }
      if (this.options.expertCacheBytes > this.host.freeMemoryBytes) {
        this.blockers.push({
          code: 'INSUFFICIENT_HOST_MEMORY',
          title: 'Expert cache exceeds free memory',
          detail: `Configured expert cache (${formatGiB(this.options.expertCacheBytes)}) exceeds currently free memory (${formatGiB(this.host.freeMemoryBytes)}).`,
          measuredBytes: this.options.expertCacheBytes,
          limitBytes: this.host.freeMemoryBytes,
        });
      }
      void memoryBudget;

      if (this.blockers.length > 0) {
        this.state = 'blocked';
        return;
      }

      this.repository = await ModelRepository.open(this.options.modelDir, this.options.quantization);
      this.loader = new TensorLoader(this.repository);
      this.tokenizer = await QwenTokenizer.fromFile(`${this.options.modelDir}/tokenizer.json`);
      this.eosId =
        this.tokenizer.idFor('<|im_end|>') ?? this.tokenizer.idFor('<|endoftext|>') ?? null;
      this.experts = new ExpertCache(this.loader, this.options.expertCacheBytes, {
        moeIntermediateSize: this.config.moeIntermediateSize,
        hiddenSize: this.config.hiddenSize,
      });
      this.provider = new TensorProvider(this.loader, this.options.denseCacheBytes);

      const qsaLayers = this.qsaLayerCount();
      this.kvCache = new QsaKvCache(
        qsaLayers,
        Math.min(this.options.contextTokens, this.config.maxPositionEmbeddings),
        this.config.numKeyValueHeads,
        this.config.headDim,
      );
      const deltaLayers = this.config.numHiddenLayers - qsaLayers;
      this.deltaState = new DeltaNetState(
        deltaLayers,
        this.config.linearNumVHeads,
        this.config.linearHeadDim,
        this.config.linearConvKernel,
        this.config.linearNumQKHeads * this.config.linearHeadDim +
          this.config.linearNumVHeads * this.config.linearHeadDim,
      );
      this.state = 'ready';
    } catch (error) {
      this.state = 'error';
      this.lastError = (error as Error).message;
    }
  }

  private collectFeasibilityBlockers(): Blocker[] {
    const blockers: Blocker[] = this.feasibility.blockers.map((blocker) => ({
      code: blocker.code,
      title: blocker.title,
      detail: blocker.detail,
      measuredBytes: blocker.measuredBytes,
      limitBytes: blocker.limitBytes,
    }));
    if (this.feasibility.verdict === 'infeasible' && blockers.length === 0) {
      blockers.push({
        code: 'NETLIFY_MEMORY_LIMIT',
        title: 'Deployment infeasible',
        detail: 'Feasibility evaluation failed without a specific blocker; see diagnostics.',
      });
    }
    return blockers;
  }

  private qsaLayerCount(): number {
    const [linear, sparse] = this.config.linearAttentionPattern;
    return Math.round((this.config.numHiddenLayers * sparse) / (linear + sparse));
  }

  get verified(): boolean {
    return this.state === 'ready' && this.blockers.length === 0;
  }

  status(): EngineStatusPayload {
    const account = accountModel(this.config, this.options.quantization);
    return {
      requestedModel: 'Qwen4-35B-A3B',
      modelName: this.verified ? 'Qwen4-35B-A3B' : null,
      verified: this.verified,
      state: this.state,
      quantization: this.options.quantization,
      config: this.config,
      architectureMatch: this.architectureMatch,
      weights: this.weights,
      feasibility: this.feasibility,
      tokenizer: this.tokenizer?.info ?? null,
      blockers: this.blockers,
      capabilities: CAPABILITIES,
      capabilitySummary: capabilitySummary(),
      host: this.host,
      cache: this.experts
        ? {
            expert: this.experts.stats(),
            denseBytes: this.provider?.bytes ?? 0,
            denseBudgetBytes: this.provider?.budgetBytes ?? 0,
            ramBudgetBytes: this.options.expertCacheBytes + this.options.denseCacheBytes,
          }
        : null,
      kvCache: this.kvCache
        ? {
            bytesPerToken: this.kvCache.bytesPerToken,
            allocatedBytes: this.kvCache.allocateBudgetBytes,
            layers: this.qsaLayerCount(),
          }
        : {
            bytesPerToken:
              this.qsaLayerCount() * 2 * this.config.numKeyValueHeads * this.config.headDim * 4,
            allocatedBytes: 0,
            layers: this.qsaLayerCount(),
          },
      loadLimit: {
        functionMemoryBytes: NETLIFY_LIMITS.maxFunctionMemoryBytes,
        bundleBytes: NETLIFY_LIMITS.maxFunctionBundleUnzippedBytes,
        syncSeconds: NETLIFY_LIMITS.syncExecutionSeconds,
      },
      totalParameters: account.totalParameters,
      measuredAt: new Date().toISOString(),
      lastError: this.lastError,
    };
  }

  private requireReady(): void {
    if (this.verified) return;
    const first = this.blockers[0];
    throw new ModelBlockedError(
      (first?.code as BlockCode | undefined) ?? 'UNKNOWN',
      first?.detail ?? 'Model is not loaded.',
      this.blockers,
    );
  }

  /** Prefill + decode, yielding token text through `onToken`. */
  async generate(
    messages: ChatMessage[],
    options: GenerateOptions,
  ): Promise<{ text: string; stats: GenerationStats }> {
    this.requireReady();
    const tokenizer = this.tokenizer!;
    const provider = this.provider!;
    const experts = this.experts!;
    const kv = this.kvCache!;
    const delta = this.deltaState!;
    const map = this.tensorMap!;
    const config = this.config;
    kv.reset();
    delta.reset();
    const started = performance.now();
    const promptIds = tokenizer.formatChat(messages);
    const maxTokens = Math.min(
      options.maxTokens,
      Math.max(1, config.maxPositionEmbeddings - promptIds.length),
    );

    let firstTokenAt = 0;
    let generated = '';
    const completion: number[] = [];
    let stopReason: GenerationStats['stopReason'] = 'length';
    const recent: number[] = [];

    const forwards: number[] = [...promptIds];
    let position = 0;
    let logits: Float32Array | null = null;

    // Prefill: one forward per prompt token (no batching in the reference path).
    for (let i = 0; i < forwards.length; i++) {
      logits = await this.forwardToken(forwards[i], position, provider, experts, map, kv, delta, forwards.slice(0, i));
      position++;
      if (options.signal?.aborted) {
        stopReason = 'abort';
        break;
      }
    }

    for (let index = 0; index < maxTokens; index++) {
      if (options.signal?.aborted) {
        stopReason = 'abort';
        break;
      }
      if (!logits) break;
      const adjusted = new Float32Array(logits);
      applyRepetitionPenalty(adjusted, recent, options.sampling.repetitionPenalty);
      const choice = sampleToken(adjusted, options.sampling);
      const text = tokenizer.decode([choice.token]);
      if (!firstTokenAt) firstTokenAt = performance.now();
      completion.push(choice.token);
      recent.push(choice.token);
      if (recent.length > 64) recent.shift();
      generated += text;
      await options.onToken?.({ id: choice.token, text, index });
      if (this.isEos(choice.token)) {
        stopReason = 'eos';
        break;
      }
      position++;
      logits = await this.forwardToken(
        choice.token,
        position - 1,
        provider,
        experts,
        map,
        kv,
        delta,
        [...forwards, ...completion],
      );
      if (position >= config.maxPositionEmbeddings) {
        stopReason = 'length';
        break;
      }
    }

    const finished = performance.now();
    const stats: GenerationStats = {
      model: 'Qwen4-35B-A3B',
      promptTokens: promptIds.length,
      completionTokens: completion.length,
      totalTokens: promptIds.length + completion.length,
      timeToFirstTokenMs: firstTokenAt ? firstTokenAt - started : 0,
      durationMs: finished - started,
      tokensPerSecond:
        completion.length > 0 ? (completion.length / (finished - started)) * 1000 : 0,
      expertLoads: experts.stats().loads,
      expertCacheBytes: experts.stats().cachedBytes,
      kvCacheBytes: kv.bytes,
      stopped: stopReason === 'abort',
      stopReason,
      quantization: this.options.quantization,
    };
    return { text: generated, stats };
  }

  private isEos(token: number): boolean {
    return this.eosId !== null && token === this.eosId;
  }

  private eosId: number | null = null;

  private async forwardToken(
    tokenId: number,
    position: number,
    provider: TensorProvider,
    experts: ExpertCache,
    map: TensorMap,
    kv: QsaKvCache,
    delta: DeltaNetState,
    context: number[],
  ): Promise<Float32Array> {
    const config = this.config;
    const hiddenSize = config.hiddenSize;
    const embedding = await this.loader!.loadRows(map.embed, tokenId, 1);
    const streams = Array.from({ length: config.residualStreams }, () =>
      new Float32Array(hiddenSize),
    );
    streams[0].set(embedding.data.subarray(0, hiddenSize));

    const qsaLayerCount = this.qsaLayerCount();
    let qsaIndex = 0;
    let deltaIndex = 0;
    const [linearEvery, sparseEvery] = config.linearAttentionPattern;
    const block = linearEvery + sparseEvery;

    for (let layer = 0; layer < config.numHiddenLayers; layer++) {
      const layerMap = map.layers[String(layer)];
      if (!layerMap) throw new Error(`tensor-map.json has no entry for layer ${layer}`);
      const isSparse = layer % block >= linearEvery;

      // PLE is injected into the residual stream at its configured layer (2).
      if (layer === config.ngramLayer && map.ple && this.pleSpec) {
        const previous = context.slice(-2);
        if (previous.length > 0) {
          const contribution = await pleContribution(
            this.loader!,
            this.pleSpec,
            previous as [number] | [number, number],
            hiddenSize,
          );
          addInPlace(streams[0], contribution);
        }
      }

      const mixDown = await provider.get(layerMap.residualMixDown);
      const mixUp = await provider.get(layerMap.residualMixUp);
      const hidden = mixStreams(
        streams,
        mixDown,
        mixUp,
        hiddenSize,
        config.residualRank,
      );
      const inputNorm = await provider.get(layerMap.inputNorm);
      rmsNormInPlace(hidden, inputNorm, config.rmsNormEps);

      let attentionOut: Float32Array;
      if (isSparse) {
        const qsa = layerMap.qsa;
        if (!qsa) throw new Error(`Layer ${layer} is sparse but has no qsa tensors in the map`);
        const weights: QsaWeights = {
          q: await provider.get(qsa.q),
          k: await provider.get(qsa.k),
          v: await provider.get(qsa.v),
          o: await provider.get(qsa.o),
          qNorm: await provider.get(qsa.qNorm),
          kNorm: await provider.get(qsa.kNorm),
          indexerQ: await provider.get(qsa.indexerQ),
          indexerK: await provider.get(qsa.indexerK),
          indexerProj: new Float32Array(0),
        };
        attentionOut = qsaStep({
          hidden,
          position,
          weights,
          cache: kv,
          layerIndex: qsaIndex++,
          geometry: {
            hiddenSize,
            heads: config.numAttentionHeads,
            kvHeads: config.numKeyValueHeads,
            headDim: config.headDim,
            ropeDim: config.ropeDim,
            blockSize: config.sparseBlockSize,
            topBlocks: config.sparseTopBlocks,
            indexerHeads: config.indexerHeads,
            indexerHeadDim: config.indexerHeadDim,
          },
        });
      } else {
        const linear = layerMap.delta;
        if (!linear) throw new Error(`Layer ${layer} is linear but has no delta tensors in the map`);
        const weights: DeltaNetWeights = {
          qkv: await provider.get(linear.qkv),
          out: await provider.get(linear.out),
          conv: await provider.get(linear.conv),
          decay: await provider.get(linear.decay),
          write: await provider.get(linear.write),
          norm: new Float32Array(0),
        };
        attentionOut = deltaNetStep(hidden, position, weights, delta, deltaIndex++, {
          hiddenSize,
          vHeads: config.linearNumVHeads,
          qkHeads: config.linearNumQKHeads,
          headDim: config.linearHeadDim,
          convKernel: config.linearConvKernel,
        });
      }

      const writeDown = await provider.get(layerMap.residualWriteDown);
      const writeUp = await provider.get(layerMap.residualWriteUp);
      writeStreams(streams, attentionOut, writeDown, writeUp, hiddenSize, config.residualRank, 1);

      const hidden2 = mixStreams(streams, mixDown, mixUp, hiddenSize, config.residualRank);
      const postNorm = await provider.get(layerMap.postNorm);
      rmsNormInPlace(hidden2, postNorm, config.rmsNormEps);

      const moe = await moeForward(
        hidden2,
        await provider.get(layerMap.router),
        await provider.get(layerMap.sharedGate),
        await provider.get(layerMap.sharedUp),
        await provider.get(layerMap.sharedDown),
        experts,
        layer,
        {
          hiddenSize,
          numExperts: config.numExperts,
          topK: config.numExpertsPerTok,
          intermediateSize: config.moeIntermediateSize,
        },
      );
      writeStreams(streams, moe.output, writeDown, writeUp, hiddenSize, config.residualRank, 1);
    }

    const finalDown = await provider.get(map.layers[String(config.numHiddenLayers - 1)].residualMixDown);
    const finalUp = await provider.get(map.layers[String(config.numHiddenLayers - 1)].residualMixUp);
    const finalHidden = mixStreams(streams, finalDown, finalUp, hiddenSize, config.residualRank);
    rmsNormInPlace(finalHidden, await provider.get(map.finalNorm), config.rmsNormEps);
    return this.computeLogits(finalHidden, map);
  }

  /** Chunked LM head: never materialises the full 508 MB matrix. */
  private async computeLogits(hidden: Float32Array, map: TensorMap): Promise<Float32Array> {
    const config = this.config;
    const logits = new Float32Array(config.vocabSize);
    const chunkRows = 8192;
    for (let start = 0; start < config.vocabSize; start += chunkRows) {
      const count = Math.min(chunkRows, config.vocabSize - start);
      const rows = await this.loader!.loadRows(map.lmHead, start, count);
      for (let row = 0; row < count; row++) {
        const offset = row * config.hiddenSize;
        let sum = 0;
        for (let i = 0; i < config.hiddenSize; i++) {
          sum += rows.data[offset + i] * hidden[i];
        }
        logits[start + row] = sum;
      }
    }
    return logits;
  }

  async close(): Promise<void> {
    await this.repository?.close();
  }
}

function formatGiB(bytes: number): string {
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

let enginePromise: Promise<Qwen4Engine> | null = null;

/** Process-wide singleton; the probe is cheap when weights are absent. */
export function getEngine(): Promise<Qwen4Engine> {
  if (!enginePromise) enginePromise = Qwen4Engine.probe();
  return enginePromise;
}

export { DEFAULT_SAMPLING };
export type { SamplingParams, ChatMessage, Qwen4Config, Quantization, Tensor };
