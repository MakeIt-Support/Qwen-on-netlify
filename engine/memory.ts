/**
 * Memory management: positional tensor access, lazy row reads, and the
 * byte-budgeted caches that make expert paging possible.
 *
 * Design notes
 * ------------
 * The routed experts are 32.2B parameters (about 32 GB at FP8). No host in this
 * experiment can hold them, so they are never loaded as a whole: an expert's
 * three matrices are fetched on demand, decoded to Float32, kept in an LRU
 * cache and evicted when the configured budget is exceeded. Everything else is
 * either pinned (small) or read row-wise (the embedding and N-gram tables).
 */
import type { ModelRepository } from './safetensors.ts';
import { decodeToF32 } from './quant.ts';

export interface Tensor {
  name: string;
  data: Float32Array;
  shape: number[];
  dtype: string;
}

export interface LoaderStats {
  tensorReads: number;
  bytesRead: number;
  decodeMs: number;
}

/** Loads whole tensors or row slices, with accurate byte accounting. */
export class TensorLoader {
  readonly stats: LoaderStats = { tensorReads: 0, bytesRead: 0, decodeMs: 0 };

  constructor(readonly repository: ModelRepository) {}

  async load(name: string): Promise<Tensor> {
    const started = performance.now();
    const { info, bytes } = await this.repository.readRaw(name);
    const data = decodeToF32(bytes, info.dtype);
    this.stats.tensorReads++;
    this.stats.bytesRead += bytes.byteLength;
    this.stats.decodeMs += performance.now() - started;
    return { name, data, shape: info.shape, dtype: info.safetensorsDtype };
  }

  async shape(name: string): Promise<number[] | undefined> {
    const info = await this.repository.tensorInfo(name);
    return info?.shape;
  }

  /**
   * Reads `count` rows starting at `start` without materialising the full
   * tensor. Used for the 248k-row embedding matrix and the 10M-row N-gram
   * table, where loading the whole tensor would dwarf the memory budget.
   */
  async loadRows(name: string, start: number, count: number): Promise<Tensor> {
    const info = await this.repository.tensorInfo(name);
    if (!info) throw new Error(`Tensor "${name}" is not present in the checkpoint index`);
    const [rows, cols] = info.shape;
    if (info.shape.length !== 2) throw new Error(`Tensor "${name}" is not 2-D`);
    if (start < 0 || count <= 0 || start + count > rows) {
      throw new Error(`Row range ${start}..${start + count} outside tensor "${name}" (${rows} rows)`);
    }
    const rowBytes = info.nbytes / rows;
    const shardFile = this.repository.weightMap.get(name)!;
    const shard = await this.repository.shard(shardFile);
    const bytes = await shard.read(info.dataStart + start * rowBytes, count * rowBytes);
    const data = decodeToF32(bytes, info.dtype);
    this.stats.tensorReads++;
    this.stats.bytesRead += bytes.byteLength;
    return { name, data, shape: [count, cols], dtype: info.safetensorsDtype };
  }
}

interface Entry<T> {
  value: T;
  bytes: number;
}

/** Insertion-ordered LRU with a hard byte budget. */
export class ByteLru<T> {
  private readonly map = new Map<string, Entry<T>>();
  private usedBytes = 0;
  hits = 0;
  misses = 0;
  evictions = 0;

  constructor(public budgetBytes: number) {}

  get size(): number {
    return this.map.size;
  }

  get bytes(): number {
    return this.usedBytes;
  }

  get(key: string): T | undefined {
    const entry = this.map.get(key);
    if (!entry) {
      this.misses++;
      return undefined;
    }
    this.hits++;
    this.map.delete(key);
    this.map.set(key, entry);
    return entry.value;
  }

  peek(key: string): T | undefined {
    return this.map.get(key)?.value;
  }

  set(key: string, value: T, bytes: number): void {
    const existing = this.map.get(key);
    if (existing) {
      this.usedBytes -= existing.bytes;
      this.map.delete(key);
    }
    this.map.set(key, { value, bytes });
    this.usedBytes += bytes;
    this.evictToBudget();
  }

  evictToBudget(): string[] {
    const evicted: string[] = [];
    for (const [key, entry] of this.map) {
      if (this.usedBytes <= this.budgetBytes) break;
      this.map.delete(key);
      this.usedBytes -= entry.bytes;
      this.evictions++;
      evicted.push(key);
    }
    return evicted;
  }

  setBudget(bytes: number): void {
    this.budgetBytes = Math.max(0, bytes);
    this.evictToBudget();
  }

  clear(): void {
    this.map.clear();
    this.usedBytes = 0;
  }

  keys(): string[] {
    return [...this.map.keys()];
  }
}

export interface ExpertWeights {
  layer: number;
  expert: number;
  gate: Float32Array;
  up: Float32Array;
  down: Float32Array;
  bytes: number;
}

export interface ExpertCacheStats {
  entries: number;
  cachedBytes: number;
  budgetBytes: number;
  hits: number;
  misses: number;
  loads: number;
  loadErrors: number;
  evictions: number;
  averageLoadMs: number;
}

/**
 * Candidate tensor names for one expert. The canonical Qwen MoE layout is used
 * first; alternates cover the naming variants used by the Qwen4 reference code.
 */
function expertTensorCandidates(layer: number, expert: number, matrix: string): string[] {
  const base = `model.layers.${layer}.mlp.experts.${expert}.${matrix}.weight`;
  return [
    base,
    `model.language_model.layers.${layer}.mlp.experts.${expert}.${matrix}.weight`,
  ];
}

export class ExpertCache {
  private readonly cache: ByteLru<ExpertWeights>;
  private readonly inFlight = new Map<string, Promise<ExpertWeights>>();
  private hits = 0;
  private misses = 0;
  private loads = 0;
  private loadErrors = 0;
  private totalLoadMs = 0;

  constructor(
    private readonly loader: TensorLoader,
    budgetBytes: number,
    private readonly config: { moeIntermediateSize: number; hiddenSize: number },
  ) {
    this.cache = new ByteLru<ExpertWeights>(budgetBytes);
  }

  get bytesPerExpert(): number {
    return 3 * this.config.moeIntermediateSize * this.config.hiddenSize * 4;
  }

  stats(): ExpertCacheStats {
    return {
      entries: this.cache.size,
      cachedBytes: this.cache.bytes,
      budgetBytes: this.cache.budgetBytes,
      hits: this.hits,
      misses: this.misses,
      loads: this.loads,
      loadErrors: this.loadErrors,
      evictions: this.cache.evictions,
      averageLoadMs: this.loads > 0 ? this.totalLoadMs / this.loads : 0,
    };
  }

  setBudget(bytes: number): void {
    this.cache.setBudget(bytes);
  }

  clear(): void {
    this.cache.clear();
  }

  async get(layer: number, expert: number): Promise<ExpertWeights> {
    const key = `${layer}:${expert}`;
    const cached = this.cache.get(key);
    if (cached) {
      this.hits++;
      return cached;
    }
    this.misses++;
    const pending = this.inFlight.get(key);
    if (pending) return pending;

    const promise = this.loadExpert(layer, expert)
      .then((weights) => {
        this.cache.set(key, weights, weights.bytes);
        return weights;
      })
      .finally(() => this.inFlight.delete(key));
    this.inFlight.set(key, promise);
    return promise;
  }

  private async loadExpert(layer: number, expert: number): Promise<ExpertWeights> {
    const started = performance.now();
    const matrices = ['gate_proj', 'up_proj', 'down_proj'] as const;
    const resolved = await Promise.all(
      matrices.map(async (matrix) => {
        const candidates = expertTensorCandidates(layer, expert, matrix);
        for (const name of candidates) {
          if (await this.loader.shape(name)) return name;
        }
        throw new Error(`Expert tensor for layer ${layer} expert ${expert} (${matrix}) not found`);
      }),
    );
    try {
      const [gate, up, down] = await Promise.all(resolved.map((name) => this.loader.load(name)));
      const weights: ExpertWeights = {
        layer,
        expert,
        gate: gate.data,
        up: up.data,
        down: down.data,
        bytes: gate.data.byteLength + up.data.byteLength + down.data.byteLength,
      };
      this.loads++;
      this.totalLoadMs += performance.now() - started;
      return weights;
    } catch (error) {
      this.loadErrors++;
      throw error;
    }
  }
}

/** KV cache for the 10 Qwen Sparse Attention layers only. */
export class QsaKvCache {
  private keys: Float32Array[] = [];
  private values: Float32Array[] = [];
  private readonly perTokenBytes: number;
  private tokenCount = 0;

  constructor(
    private readonly layers: number,
    private readonly maxTokens: number,
    private readonly kvHeads: number,
    private readonly headDim: number,
  ) {
    this.perTokenBytes = this.layers * 2 * this.kvHeads * this.headDim * 4;
  }

  get bytes(): number {
    return this.allocateBudgetBytes;
  }

  get allocateBudgetBytes(): number {
    return this.layers * 2 * this.maxTokens * this.kvHeads * this.headDim * 4;
  }

  get bytesPerToken(): number {
    return this.perTokenBytes;
  }

  get length(): number {
    return this.tokenCount;
  }

  ensureAllocated(): void {
    if (this.keys.length === 0) {
      const size = this.maxTokens * this.kvHeads * this.headDim;
      for (let layer = 0; layer < this.layers; layer++) {
        this.keys.push(new Float32Array(size));
        this.values.push(new Float32Array(size));
      }
    }
  }

  write(
    layerIndex: number,
    position: number,
    key: Float32Array,
    value: Float32Array,
  ): void {
    if (position >= this.maxTokens) throw new Error('KV cache capacity exceeded');
    this.ensureAllocated();
    const stride = this.kvHeads * this.headDim;
    const offset = position * stride;
    this.keys[layerIndex].set(key, offset);
    this.values[layerIndex].set(value, offset);
    this.tokenCount = Math.max(this.tokenCount, position + 1);
  }

  key(layerIndex: number, position: number): Float32Array {
    const stride = this.kvHeads * this.headDim;
    return this.keys[layerIndex].subarray(position * stride, (position + 1) * stride);
  }

  value(layerIndex: number, position: number): Float32Array {
    const stride = this.kvHeads * this.headDim;
    return this.values[layerIndex].subarray(position * stride, (position + 1) * stride);
  }

  reset(): void {
    this.tokenCount = 0;
    for (const buffer of this.keys) buffer.fill(0);
    for (const buffer of this.values) buffer.fill(0);
  }
}

/** Recurrent state for the 30 Gated DeltaNet layers (fixed size, no KV growth). */
export class DeltaNetState {
  readonly state: Float32Array[] = [];
  readonly convolutionHistory: Float32Array[] = [];
  position = 0;
  readonly bytes: number;

  constructor(
    private readonly layers: number,
    private readonly vHeads: number,
    private readonly headDim: number,
    private readonly convKernel: number,
    private readonly convChannels: number,
  ) {
    for (let layer = 0; layer < layers; layer++) {
      this.state.push(new Float32Array(vHeads * headDim * headDim));
      this.convolutionHistory.push(new Float32Array(convKernel * convChannels));
    }
    this.bytes =
      layers * (vHeads * headDim * headDim + convKernel * convChannels) * 4;
  }

  reset(): void {
    this.position = 0;
    for (const buffer of this.state) buffer.fill(0);
    for (const buffer of this.convolutionHistory) buffer.fill(0);
  }
}
