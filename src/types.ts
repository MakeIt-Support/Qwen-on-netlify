export type Role = 'system' | 'user' | 'assistant';

export interface ChatMessage {
  role: Role;
  content: string;
}

export interface SamplingSettings {
  temperature: number;
  topP: number;
  topK: number;
  maxTokens: number;
  repetitionPenalty: number;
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
  stopReason: string;
  quantization: string;
}

export interface Blocker {
  code: string;
  title: string;
  detail: string;
  measuredBytes?: number;
  limitBytes?: number;
  ratio?: number;
}

export interface Capability {
  id: string;
  label: string;
  status: 'implemented' | 'implemented-unverified' | 'blocked';
  detail: string;
}

export interface Feasibility {
  verdict: 'infeasible' | 'experimental' | 'feasible';
  requiredModelBytes: number;
  requiredNgramBytes: number;
  totalRequiredBytes: number;
  minimumResidentBytes: number;
  availableMemoryBytes: number;
  bundleLimitBytes: number;
  kvCacheBytesPerToken: number;
  kvCacheBytesAtOneMillionTokens: number;
  blockers: Blocker[];
  warnings: string[];
  maxViableContextTokens: number;
  measuredAt: string;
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
  error: string | null;
}

export interface HostSnapshot {
  platform: string;
  arch: string;
  cpuModel: string | null;
  cpuCount: number;
  totalMemoryBytes: number;
  freeMemoryBytes: number;
  loadAverage: number[];
  nodeVersion: string;
  processRssBytes: number;
  heapUsedBytes: number;
  externalBytes: number;
  uptimeSeconds: number;
}

export interface EngineStatus {
  requestedModel: string;
  modelName: string | null;
  verified: boolean;
  state: string;
  quantization: 'fp8' | 'bf16' | null;
  architectureMatch: boolean;
  config: {
    numHiddenLayers: number;
    numExperts: number;
    numExpertsPerTok: number;
    hiddenSize: number;
    numAttentionHeads: number;
    numKeyValueHeads: number;
    headDim: number;
    [key: string]: unknown;
  } | null;
  weights: WeightInventory;
  feasibility: Feasibility;
  tokenizer: {
    vocabSize: number;
    mergeCount: number;
    specialTokens: string[];
    hasChatControlTokens: boolean;
  } | null;
  blockers: Blocker[];
  capabilities: Capability[];
  capabilitySummary: { implemented: number; unverified: number; blocked: number };
  host: HostSnapshot;
  cache: {
    expert: {
      entries: number;
      cachedBytes: number;
      budgetBytes: number;
      hits: number;
      misses: number;
      loads: number;
      loadErrors: number;
      evictions: number;
      averageLoadMs: number;
    };
    denseBytes: number;
    denseBudgetBytes: number;
    ramBudgetBytes: number;
  } | null;
  kvCache: { bytesPerToken: number; allocatedBytes: number; layers: number } | null;
  loadLimit: { functionMemoryBytes: number; bundleBytes: number; syncSeconds: number };
  measuredAt: string;
  lastError: string | null;
  verdict: 'ready' | 'blocked';
}

export interface AccountComponent {
  id: string;
  label: string;
  parameters: number;
  bytes: number;
  streamable: boolean;
}

export interface DiagnosticsPayload {
  status: EngineStatus;
  account: {
    components: AccountComponent[];
    totalParameters: number;
    totalBytes: number;
  };
  netlify: {
    maxFunctionMemoryBytes: number;
    defaultFunctionMemoryBytes: number;
    maxFunctionBundleUnzippedBytes: number;
    maxFunctionBundleZippedBytes: number;
    syncExecutionSeconds: number;
    backgroundExecutionSeconds: number;
    gpuAvailable: boolean;
  };
  host: HostSnapshot;
  checks: {
    id: string;
    label: string;
    status: 'pass' | 'fail' | 'skipped';
    detail: string;
  }[];
  pid: number;
  node: string;
}

export interface ChatErrorPayload {
  error: string;
  message: string;
  requestedModel?: string;
  verified?: boolean;
  blockers?: Blocker[];
  feasibility?: Feasibility;
}

export type MessageState = 'streaming' | 'complete' | 'error' | 'stopped';

export interface UiMessage {
  id: string;
  role: Role | 'error';
  content: string;
  createdAt: number;
  state: MessageState;
  stats?: GenerationStats;
  error?: ChatErrorPayload;
  model?: string | null;
  durationMs?: number;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: UiMessage[];
}
