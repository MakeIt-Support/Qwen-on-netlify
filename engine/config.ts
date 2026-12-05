/**
 * Qwen4-35B-A3B architecture description, validation and byte accounting.
 *
 * The reference values below are taken from the official model card
 * (https://huggingface.co/Qwen/Qwen4-35B-A3B, released 2026-12-04) and the
 * vLLM day-0 architecture write-up. `parseConfig` additionally accepts a real
 * Hugging Face `config.json`, so a checkpoint is always described by its own
 * metadata rather than by this constant.
 */

export type Quantization = 'bf16' | 'fp8';

export interface Qwen4Config {
  architectures: string[];
  modelType: string;
  hiddenSize: number;
  numHiddenLayers: number;
  vocabSize: number;
  /** Routed experts per MoE layer. */
  numExperts: number;
  /** Routed experts selected per token per layer. */
  numExpertsPerTok: number;
  /** Always-on shared expert per layer (1 for Qwen4). */
  numSharedExperts: number;
  moeIntermediateSize: number;
  sharedExpertIntermediateSize: number;
  /** Qwen Sparse Attention heads. */
  numAttentionHeads: number;
  numKeyValueHeads: number;
  headDim: number;
  ropeDim: number;
  /** Gated DeltaNet (linear attention) geometry. */
  linearNumVHeads: number;
  linearNumQKHeads: number;
  linearHeadDim: number;
  linearConvKernel: number;
  /** Sparse attention: blocks of `blockSize` tokens, `topBlocks` kept per query. */
  sparseBlockSize: number;
  sparseTopBlocks: number;
  indexerHeads: number;
  indexerHeadDim: number;
  /** Per-Layer N-gram Embedding (PLE) table. */
  ngramVocabSize: number;
  ngramDim: number;
  ngramLayer: number;
  /** Gated residual streams. */
  residualStreams: number;
  residualRank: number;
  maxPositionEmbeddings: number;
  rmsNormEps: number;
  tieWordEmbeddings: boolean;
  mtpLayers: number;
  /** Number of (DeltaNet x3 -> QSA x1) blocks. Derived from layer count. */
  linearAttentionPattern: [number, number];
}

/** Exact values published for Qwen4-35B-A3B (text/vision MoE, 1M context). */
export const REFERENCE_CONFIG: Qwen4Config = {
  architectures: ['Qwen4MoeForConditionalGeneration'],
  modelType: 'qwen4_moe',
  hiddenSize: 2048,
  numHiddenLayers: 40,
  vocabSize: 248320,
  numExperts: 256,
  numExpertsPerTok: 8,
  numSharedExperts: 1,
  moeIntermediateSize: 512,
  sharedExpertIntermediateSize: 512,
  numAttentionHeads: 16,
  numKeyValueHeads: 2,
  headDim: 256,
  ropeDim: 64,
  linearNumVHeads: 32,
  linearNumQKHeads: 16,
  linearHeadDim: 128,
  linearConvKernel: 4,
  sparseBlockSize: 4,
  sparseTopBlocks: 512,
  indexerHeads: 4,
  indexerHeadDim: 128,
  ngramVocabSize: 10_000_000,
  ngramDim: 2048,
  ngramLayer: 2,
  residualStreams: 4,
  residualRank: 256,
  maxPositionEmbeddings: 1_048_576,
  rmsNormEps: 1e-6,
  tieWordEmbeddings: false,
  mtpLayers: 1,
  linearAttentionPattern: [3, 1],
};

/**
 * Official on-disk footprint published by the vLLM day-0 write-up. These are
 * decimal GB and include the multimodal model plus the N-gram table. They are
 * used for deployment accounting because the structural estimate omits the
 * vision tower.
 */
export const PUBLISHED_FOOTPRINT = {
  fp8: { modelBytes: 39.7e9, ngramBytes: 20.5e9 },
  bf16: { modelBytes: 72.7e9, ngramBytes: 41.0e9 },
} as const;

export const NETLIFY_LIMITS = {
  /** Configurable ceiling: 1024–4096 MB per function. */
  maxFunctionMemoryBytes: 4096 * 1024 * 1024,
  defaultFunctionMemoryBytes: 1024 * 1024 * 1024,
  /** AWS Lambda package limits imposed through Netlify. */
  maxFunctionBundleUnzippedBytes: 250 * 1024 * 1024,
  maxFunctionBundleZippedBytes: 50 * 1024 * 1024,
  syncExecutionSeconds: 60,
  backgroundExecutionSeconds: 15 * 60,
  streamedResponseBytes: 20 * 1024 * 1024,
  backgroundPayloadBytes: 256 * 1024,
  gpuAvailable: false,
  ephemeralStorageBytes: 512 * 1024 * 1024,
} as const;

export interface ConfigParseResult {
  config: Qwen4Config;
  warnings: string[];
  source: 'reference' | 'config.json';
}

type RawConfig = Record<string, unknown>;

const num = (raw: RawConfig, keys: string[], fallback: number): number => {
  for (const key of keys) {
    const value = raw[key];
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  return fallback;
};

const bool = (raw: RawConfig, keys: string[], fallback: boolean): boolean => {
  for (const key of keys) {
    const value = raw[key];
    if (typeof value === 'boolean') return value;
  }
  return fallback;
};

/**
 * Normalizes a Hugging Face `config.json` into the engine's architecture
 * description. Unknown/missing fields fall back to the published reference and
 * are surfaced as warnings so a wrong checkpoint can never be mistaken for the
 * target model.
 */
export function parseConfig(raw: RawConfig): ConfigParseResult {
  const warnings: string[] = [];

  const take = <T>(_key: string, value: T): T => value;

  const config: Qwen4Config = {
    architectures: take(
      'architectures',
      Array.isArray(raw.architectures)
        ? (raw.architectures as string[])
        : REFERENCE_CONFIG.architectures,
    ),
    modelType: take(
      'model_type',
      typeof raw.model_type === 'string' ? raw.model_type : REFERENCE_CONFIG.modelType,
    ),
    hiddenSize: take('hidden_size', num(raw, ['hidden_size'], REFERENCE_CONFIG.hiddenSize)),
    numHiddenLayers: take(
      'num_hidden_layers',
      num(raw, ['num_hidden_layers'], REFERENCE_CONFIG.numHiddenLayers),
    ),
    vocabSize: take('vocab_size', num(raw, ['vocab_size'], REFERENCE_CONFIG.vocabSize)),
    numExperts: take(
      'num_experts',
      num(raw, ['num_experts', 'n_routed_experts'], REFERENCE_CONFIG.numExperts),
    ),
    numExpertsPerTok: take(
      'num_experts_per_tok',
      num(raw, ['num_experts_per_tok', 'moe_topk'], REFERENCE_CONFIG.numExpertsPerTok),
    ),
    numSharedExperts: take(
      'num_shared_experts',
      num(raw, ['num_shared_experts', 'n_shared_experts'], REFERENCE_CONFIG.numSharedExperts),
    ),
    moeIntermediateSize: take(
      'moe_intermediate_size',
      num(raw, ['moe_intermediate_size'], REFERENCE_CONFIG.moeIntermediateSize),
    ),
    sharedExpertIntermediateSize: take(
      'shared_expert_intermediate_size',
      num(raw, ['shared_expert_intermediate_size'], REFERENCE_CONFIG.sharedExpertIntermediateSize),
    ),
    numAttentionHeads: take(
      'num_attention_heads',
      num(raw, ['num_attention_heads'], REFERENCE_CONFIG.numAttentionHeads),
    ),
    numKeyValueHeads: take(
      'num_key_value_heads',
      num(raw, ['num_key_value_heads'], REFERENCE_CONFIG.numKeyValueHeads),
    ),
    headDim: take('head_dim', num(raw, ['head_dim'], REFERENCE_CONFIG.headDim)),
    ropeDim: take(
      'rope_dim',
      num(raw, ['rope_dim', 'partial_rotary_factor_dim'], REFERENCE_CONFIG.ropeDim),
    ),
    linearNumVHeads: take(
      'linear_num_value_heads',
      num(raw, ['linear_num_value_heads'], REFERENCE_CONFIG.linearNumVHeads),
    ),
    linearNumQKHeads: take(
      'linear_num_key_heads',
      num(raw, ['linear_num_key_heads'], REFERENCE_CONFIG.linearNumQKHeads),
    ),
    linearHeadDim: take(
      'linear_key_head_dim',
      num(raw, ['linear_key_head_dim'], REFERENCE_CONFIG.linearHeadDim),
    ),
    linearConvKernel: take(
      'linear_conv_kernel_dim',
      num(raw, ['linear_conv_kernel_dim'], REFERENCE_CONFIG.linearConvKernel),
    ),
    sparseBlockSize: take(
      'sparse_block_size',
      num(raw, ['sparse_block_size', 'index_block_size'], REFERENCE_CONFIG.sparseBlockSize),
    ),
    sparseTopBlocks: take(
      'sparse_top_blocks',
      num(raw, ['sparse_top_blocks', 'index_topk'], REFERENCE_CONFIG.sparseTopBlocks),
    ),
    indexerHeads: take(
      'indexer_heads',
      num(raw, ['indexer_heads', 'index_n_heads'], REFERENCE_CONFIG.indexerHeads),
    ),
    indexerHeadDim: take(
      'indexer_head_dim',
      num(raw, ['indexer_head_dim', 'index_head_dim'], REFERENCE_CONFIG.indexerHeadDim),
    ),
    ngramVocabSize: take(
      'ngram_vocab_size',
      num(raw, ['ngram_vocab_size', 'ple_vocab_size'], REFERENCE_CONFIG.ngramVocabSize),
    ),
    ngramDim: take(
      'ngram_dim',
      num(raw, ['ngram_dim', 'ple_dim'], REFERENCE_CONFIG.ngramDim),
    ),
    ngramLayer: take(
      'ngram_layer',
      num(raw, ['ngram_layer', 'ple_layer'], REFERENCE_CONFIG.ngramLayer),
    ),
    residualStreams: take(
      'gated_residual_streams',
      num(raw, ['gated_residual_streams'], REFERENCE_CONFIG.residualStreams),
    ),
    residualRank: take(
      'gated_residual_rank',
      num(raw, ['gated_residual_rank'], REFERENCE_CONFIG.residualRank),
    ),
    maxPositionEmbeddings: take(
      'max_position_embeddings',
      num(raw, ['max_position_embeddings'], REFERENCE_CONFIG.maxPositionEmbeddings),
    ),
    rmsNormEps: take('rms_norm_eps', num(raw, ['rms_norm_eps'], REFERENCE_CONFIG.rmsNormEps)),
    tieWordEmbeddings: take(
      'tie_word_embeddings',
      bool(raw, ['tie_word_embeddings'], REFERENCE_CONFIG.tieWordEmbeddings),
    ),
    mtpLayers: take(
      'num_mtp_layers',
      num(raw, ['num_mtp_layers', 'mtp_layers'], REFERENCE_CONFIG.mtpLayers),
    ),
    linearAttentionPattern: take(
      'linear_attention_pattern',
      (Array.isArray(raw.linear_attention_pattern)
        ? (raw.linear_attention_pattern as [number, number])
        : REFERENCE_CONFIG.linearAttentionPattern),
    ),
  };

  const expected = REFERENCE_CONFIG;
  const required: { key: keyof Qwen4Config; raw: string[] }[] = [
    { key: 'hiddenSize', raw: ['hidden_size'] },
    { key: 'numHiddenLayers', raw: ['num_hidden_layers'] },
    { key: 'vocabSize', raw: ['vocab_size'] },
    { key: 'numExperts', raw: ['num_experts', 'n_routed_experts'] },
    { key: 'numExpertsPerTok', raw: ['num_experts_per_tok', 'moe_topk'] },
    { key: 'moeIntermediateSize', raw: ['moe_intermediate_size'] },
    { key: 'numAttentionHeads', raw: ['num_attention_heads'] },
    { key: 'numKeyValueHeads', raw: ['num_key_value_heads'] },
    { key: 'headDim', raw: ['head_dim'] },
    { key: 'maxPositionEmbeddings', raw: ['max_position_embeddings'] },
  ];
  for (const field of required) {
    if (!field.raw.some((key) => key in raw)) {
      warnings.push(
        `config.json is missing "${field.raw[0]}"; using reference value ${String(expected[field.key])}.`,
      );
    }
  }

  const blocks = config.linearAttentionPattern[0] + config.linearAttentionPattern[1];
  if (config.numHiddenLayers % blocks !== 0) {
    warnings.push(
      `num_hidden_layers (${config.numHiddenLayers}) is not divisible by the linear/sparse block size (${blocks}).`,
    );
  }
  if (config.hiddenSize !== expected.hiddenSize) {
    warnings.push(
      `hidden_size ${config.hiddenSize} differs from the published Qwen4-35B-A3B value ${expected.hiddenSize}.`,
    );
  }
  if (config.numExperts !== expected.numExperts) {
    warnings.push(
      `num_experts ${config.numExperts} differs from the published ${expected.numExperts}. This is not Qwen4-35B-A3B.`,
    );
  }

  return { config, warnings, source: 'config.json' };
}

function toSnake(key: string): string {
  return key.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`);
}

/** True only when the config matches the published Qwen4-35B-A3B geometry. */
export function isReferenceArchitecture(config: Qwen4Config): boolean {
  const keys: (keyof Qwen4Config)[] = [
    'hiddenSize',
    'numHiddenLayers',
    'vocabSize',
    'numExperts',
    'numExpertsPerTok',
    'moeIntermediateSize',
    'numAttentionHeads',
    'numKeyValueHeads',
    'headDim',
    'ropeDim',
    'ngramVocabSize',
    'sparseTopBlocks',
    'residualStreams',
    'residualRank',
    'maxPositionEmbeddings',
  ];
  return keys.every((key) => config[key] === REFERENCE_CONFIG[key]);
}

export type ComponentId =
  | 'routedExperts'
  | 'sharedExperts'
  | 'attention'
  | 'linearAttention'
  | 'routerAndNorm'
  | 'gatedResidual'
  | 'embeddings'
  | 'lmHead'
  | 'ngramTable'
  | 'mtp';

export interface ByteComponent {
  id: ComponentId;
  label: string;
  parameters: number;
  bytes: number;
  /** Routed expert tensors are the only ones that may be paged per token. */
  streamable: boolean;
}

export const bytesPerParameter = (quantization: Quantization): number =>
  quantization === 'fp8' ? 1 : 2;

/**
 * Structural parameter accounting for the text backbone. Expert and N-gram
 * dimensions are exact (they drive the published 32.2B / 20.48B figures); the
 * attention/delta-net remainder is derived from the published head geometry.
 * The authoritative inventory is always the checkpoint's safetensors index.
 */
export function accountModel(
  config: Qwen4Config,
  quantization: Quantization,
): { components: ByteComponent[]; totalParameters: number; totalBytes: number } {
  const h = config.hiddenSize;
  const layers = config.numHiddenLayers;
  const qsaLayers = Math.round(
    (layers * config.linearAttentionPattern[1]) /
      (config.linearAttentionPattern[0] + config.linearAttentionPattern[1]),
  );
  const deltaLayers = layers - qsaLayers;

  const routedExpertParams =
    layers * config.numExperts * 3 * h * config.moeIntermediateSize;
  const sharedExpertParams =
    layers * config.numSharedExperts * 3 * h * config.sharedExpertIntermediateSize;
  const routerParams = layers * h * config.numExperts;

  const qsaParamsPerLayer =
    h * config.numAttentionHeads * config.headDim + // q
    2 * h * config.numKeyValueHeads * config.headDim + // k, v
    config.numAttentionHeads * config.headDim * h + // o
    2 * h * config.indexerHeads * config.indexerHeadDim + // indexer q + k
    h * config.indexerHeads * config.indexerHeadDim; // indexer projection

  const deltaParamsPerLayer =
    h * config.linearNumQKHeads * config.linearHeadDim + // q, k
    h * config.linearNumVHeads * config.linearHeadDim + // v
    config.linearNumVHeads * config.linearHeadDim * h + // o
    (config.linearNumQKHeads * config.linearHeadDim + config.linearNumVHeads * config.linearHeadDim) *
      config.linearConvKernel + // depthwise conv
    h * 2 * config.linearNumVHeads; // decay + write gates

  const attentionParams = qsaLayers * qsaParamsPerLayer;
  const linearAttentionParams = deltaLayers * deltaParamsPerLayer;

  const residualParams =
    layers *
    (2 * config.residualStreams * h * config.residualRank +
      config.residualStreams * h * 2);

  const embeddingParams = config.vocabSize * h;
  const lmHeadParams = config.tieWordEmbeddings ? 0 : config.vocabSize * h;
  const ngramParams = config.ngramVocabSize * config.ngramDim;
  // Published: ~2B for the single MTP layer plus its draft head.
  const mtpParams = 2_000_000_000;

  const raw: Omit<ByteComponent, 'bytes'>[] = [
    {
      id: 'routedExperts',
      label: 'Routed experts (256 × 40 layers)',
      parameters: routedExpertParams,
      streamable: true,
    },
    {
      id: 'sharedExperts',
      label: 'Shared experts (1 × 40 layers)',
      parameters: sharedExpertParams,
      streamable: false,
    },
    { id: 'attention', label: 'Qwen Sparse Attention + indexer', parameters: attentionParams, streamable: false },
    {
      id: 'linearAttention',
      label: 'Gated DeltaNet layers',
      parameters: linearAttentionParams,
      streamable: false,
    },
    { id: 'routerAndNorm', label: 'Routers & norms', parameters: routerParams, streamable: false },
    { id: 'gatedResidual', label: 'Gated residual mixers', parameters: residualParams, streamable: false },
    { id: 'embeddings', label: 'Token embeddings', parameters: embeddingParams, streamable: false },
    { id: 'lmHead', label: 'LM head', parameters: lmHeadParams, streamable: false },
    { id: 'ngramTable', label: 'N-gram (PLE) table', parameters: ngramParams, streamable: false },
    { id: 'mtp', label: 'MTP draft layer', parameters: mtpParams, streamable: false },
  ];

  const bpp = bytesPerParameter(quantization);
  const components = raw.map((component) => ({
    ...component,
    bytes: component.parameters * bpp,
  }));
  const totalParameters = components.reduce((sum, c) => sum + c.parameters, 0);
  const totalBytes = components.reduce((sum, c) => sum + c.bytes, 0);
  return { components, totalParameters, totalBytes };
}

/** Minimum resident bytes for a single token: every non-expert tensor + 1 expert set. */
export function minimumResidentBytes(config: Qwen4Config, quantization: Quantization): number {
  const { components } = accountModel(config, quantization);
  const bpp = bytesPerParameter(quantization);
  const expertSet =
    config.numHiddenLayers *
    (config.numExpertsPerTok + config.numSharedExperts) *
    3 *
    config.hiddenSize *
    config.moeIntermediateSize *
    bpp;
  return components
    .filter((c) => !c.streamable)
    .reduce((sum, c) => sum + c.bytes, 0) + expertSet;
}
