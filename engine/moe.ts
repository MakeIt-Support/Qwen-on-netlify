/**
 * Mixture-of-Experts: router, routed SwiGLU experts and the always-on shared
 * expert. Routing is computed in Float32 and follows the published Qwen4
 * geometry: 256 experts, top-8 routed, 1 shared, intermediate dimension 512,
 * probabilities renormalised over the selected experts.
 */
import { matvec, sigmoid, silu, softmaxInPlace } from './tensor.ts';
import type { ExpertCache, ExpertWeights } from './memory.ts';

export interface RouterOutput {
  indices: Int32Array;
  weights: Float32Array;
  probabilities: Float32Array;
}

/** Top-k routing over a softmax distribution; Qwen renormalises over top-k. */
export function route(
  logits: Float32Array,
  numExperts: number,
  topK: number,
  normalize = true,
): RouterOutput {
  const probabilities = new Float32Array(logits);
  softmaxInPlace(probabilities, numExperts);

  const indices = new Int32Array(topK);
  const selected = new Float32Array(topK).fill(-Infinity);
  for (let expert = 0; expert < numExperts; expert++) {
    const score = probabilities[expert];
    let slot = -1;
    for (let i = 0; i < topK; i++) {
      if (score > selected[i]) {
        slot = i;
        break;
      }
    }
    if (slot === -1) continue;
    for (let i = topK - 1; i > slot; i--) {
      selected[i] = selected[i - 1];
      indices[i] = indices[i - 1];
    }
    selected[slot] = score;
    indices[slot] = expert;
  }

  const weights = new Float32Array(selected);
  if (normalize) {
    let sum = 0;
    for (let i = 0; i < topK; i++) sum += weights[i];
    if (sum > 0) for (let i = 0; i < topK; i++) weights[i] /= sum;
  }
  return { indices, weights, probabilities };
}

/** One SwiGLU expert applied to a hidden vector. */
export function applyExpert(
  expert: ExpertWeights,
  hidden: Float32Array,
  hiddenSize: number,
  intermediateSize: number,
  out: Float32Array,
): void {
  const gate = new Float32Array(intermediateSize);
  const up = new Float32Array(intermediateSize);
  matvec(gate, expert.gate, hidden, intermediateSize, hiddenSize);
  matvec(up, expert.up, hidden, intermediateSize, hiddenSize);
  for (let i = 0; i < intermediateSize; i++) gate[i] = silu(gate[i]) * up[i];
  matvec(out, expert.down, gate, hiddenSize, intermediateSize);
}

export interface ExpertForwardResult {
  output: Float32Array;
  routedExperts: number[];
  expertWeights: number[];
}

/**
 * Full MoE sublayer. `shared` tensors are passed explicitly because they are
 * pinned by the model (loaded once from the checkpoint).
 */
export async function moeForward(
  hidden: Float32Array,
  routerWeight: Float32Array,
  sharedGate: Float32Array,
  sharedUp: Float32Array,
  sharedDown: Float32Array,
  cache: ExpertCache,
  layer: number,
  geometry: { hiddenSize: number; numExperts: number; topK: number; intermediateSize: number },
): Promise<ExpertForwardResult> {
  const { hiddenSize, numExperts, topK, intermediateSize } = geometry;
  const logits = new Float32Array(numExperts);
  matvec(logits, routerWeight, hidden, numExperts, hiddenSize);
  const routed = route(logits, numExperts, topK, true);

  const output = new Float32Array(hiddenSize);
  const experts = await Promise.all(
    Array.from(routed.indices, (expert) => cache.get(layer, expert)),
  );
  const scratch = new Float32Array(hiddenSize);
  for (let i = 0; i < experts.length; i++) {
    scratch.fill(0);
    applyExpert(experts[i], hidden, hiddenSize, intermediateSize, scratch);
    const weight = routed.weights[i];
    for (let j = 0; j < hiddenSize; j++) output[j] += scratch[j] * weight;
  }

  // Shared expert: always active, same SwiGLU geometry.
  const gate = new Float32Array(intermediateSize);
  const up = new Float32Array(intermediateSize);
  matvec(gate, sharedGate, hidden, intermediateSize, hiddenSize);
  matvec(up, sharedUp, hidden, intermediateSize, hiddenSize);
  for (let i = 0; i < intermediateSize; i++) gate[i] = silu(gate[i]) * up[i];
  const shared = new Float32Array(hiddenSize);
  matvec(shared, sharedDown, gate, hiddenSize, intermediateSize);
  for (let j = 0; j < hiddenSize; j++) output[j] += shared[j];

  return {
    output,
    routedExperts: [...routed.indices],
    expertWeights: [...routed.weights],
  };
}

/** Gated residual mixing across the four streams (rank-256 bottleneck). */
export function mixStreams(
  streams: Float32Array[],
  down: Float32Array,
  up: Float32Array,
  hiddenSize: number,
  rank: number,
): Float32Array {
  const concatenated = new Float32Array(streams.length * hiddenSize);
  for (let s = 0; s < streams.length; s++) concatenated.set(streams[s], s * hiddenSize);
  const bottleneck = new Float32Array(rank);
  matvec(bottleneck, down, concatenated, rank, concatenated.length);
  for (let i = 0; i < rank; i++) bottleneck[i] = silu(bottleneck[i]);
  const gates = new Float32Array(streams.length);
  matvec(gates, up, bottleneck, streams.length, rank);
  softmaxInPlace(gates, streams.length);

  const mixed = new Float32Array(hiddenSize);
  for (let s = 0; s < streams.length; s++) {
    for (let i = 0; i < hiddenSize; i++) mixed[i] += streams[s][i] * gates[s];
  }
  return mixed;
}

/** Write a sublayer output back into the residual streams with learned gates. */
export function writeStreams(
  streams: Float32Array[],
  output: Float32Array,
  down: Float32Array,
  up: Float32Array,
  hiddenSize: number,
  rank: number,
  gain: number,
): void {
  const bottleneck = new Float32Array(rank);
  matvec(bottleneck, down, output, rank, hiddenSize);
  for (let i = 0; i < rank; i++) bottleneck[i] = sigmoid(bottleneck[i]);
  const gates = new Float32Array(streams.length);
  matvec(gates, up, bottleneck, streams.length, rank);
  for (let s = 0; s < streams.length; s++) {
    const scale = Math.tanh(gates[s]) * gain;
    for (let i = 0; i < hiddenSize; i++) streams[s][i] += output[i] * scale;
  }
}
