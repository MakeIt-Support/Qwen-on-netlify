/**
 * Honest implementation status for every part of the engine.
 *
 * "implemented" means the kernel exists and is covered by the conformance suite
 * against a deterministic synthetic checkpoint. Nothing here claims to have run
 * the real 35B weights: that requires a host with ~64 GB of RAM, which Netlify
 * Functions do not provide.
 */

export type CapabilityStatus = 'implemented' | 'implemented-unverified' | 'blocked';

export interface Capability {
  id: string;
  label: string;
  status: CapabilityStatus;
  detail: string;
}

export const CAPABILITIES: Capability[] = [
  {
    id: 'config',
    label: 'Architecture validation',
    status: 'implemented',
    detail: 'Parses HF config.json, checks Qwen4 geometry, rejects non-matching checkpoints.',
  },
  {
    id: 'safetensors',
    label: 'Safetensors + shards',
    status: 'implemented',
    detail: 'Header validation, bounds checks, sha256 shard verification, positional reads.',
  },
  {
    id: 'quant',
    label: 'BF16 / FP8 decode',
    status: 'implemented',
    detail: 'BF16, FP16 and OCP E4M3/E5M2 decode with a conformance test.',
  },
  {
    id: 'moe',
    label: 'MoE routing + experts',
    status: 'implemented',
    detail: 'Softmax router, top-8 selection, renormalised weights, shared expert, SwiGLU.',
  },
  {
    id: 'expert-cache',
    label: 'Selective expert paging',
    status: 'implemented',
    detail: 'LRU expert cache with byte budget, pinned shared tensors, dynamic unload.',
  },
  {
    id: 'qsa',
    label: 'Qwen Sparse Attention',
    status: 'implemented-unverified',
    detail:
      'Indexer block scoring, top-512 block selection, GQA + partial RoPE, KV cache. Numerics not verified against reference weights.',
  },
  {
    id: 'deltanet',
    label: 'Gated DeltaNet',
    status: 'implemented-unverified',
    detail:
      'Short convolution, decay/write gates and the delta-rule state recurrence. Numerics not verified against reference weights.',
  },
  {
    id: 'gated-residual',
    label: 'Gated residual streams',
    status: 'implemented-unverified',
    detail: '4-stream rank-256 mixing around attention and MoE sublayers.',
  },
  {
    id: 'ple',
    label: 'N-gram (PLE) lookup',
    status: 'blocked',
    detail:
      'The 10M-row table and its gated projection are supported, but the reference bigram/trigram hash is not published in the model card. The loader fails closed without a verified hash spec.',
  },
  {
    id: 'tokenizer',
    label: 'Qwen4 tokenizer',
    status: 'implemented',
    detail: 'Byte-level BPE from tokenizer.json, special-token segmentation, decode with byte fallback.',
  },
  {
    id: 'sampling',
    label: 'Sampling + generation',
    status: 'implemented',
    detail: 'Temperature, top-k, top-p, min-p, repetition penalty, streaming token callback.',
  },
  {
    id: 'full-forward',
    label: 'Full 35B forward pass',
    status: 'blocked',
    detail:
      'Blocked by Netlify: 60.2 GB FP8 weights vs 4 GB max function memory and a 250 MB unzipped bundle cap.',
  },
];

export function capabilitySummary(): { implemented: number; unverified: number; blocked: number } {
  return CAPABILITIES.reduce(
    (acc, capability) => {
      if (capability.status === 'implemented') acc.implemented++;
      else if (capability.status === 'implemented-unverified') acc.unverified++;
      else acc.blocked++;
      return acc;
    },
    { implemented: 0, unverified: 0, blocked: 0 },
  );
}
