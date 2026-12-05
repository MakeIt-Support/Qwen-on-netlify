/**
 * Attention kernels of the Qwen4 hybrid stack.
 *
 * - 30 Gated DeltaNet layers: short depthwise convolution, decay/write gates,
 *   delta-rule recurrent state. Only the state is kept, so context length does
 *   not grow memory.
 * - 10 Qwen Sparse Attention layers: an indexer scores 4-token blocks and each
 *   query attends to the top 512 blocks plus the current partial block, with
 *   GQA (16 query / 2 KV heads, head_dim 256) and partial RoPE over 64 dims.
 */
import {
  applyRope,
  dot,
  l2NormalizeInPlace,
  matvec,
  sigmoid,
  softmaxInPlace,
} from './tensor.ts';
import { QsaKvCache, DeltaNetState } from './memory.ts';

export interface QsaWeights {
  q: Float32Array;
  k: Float32Array;
  v: Float32Array;
  o: Float32Array;
  qNorm: Float32Array;
  kNorm: Float32Array;
  indexerQ: Float32Array;
  indexerK: Float32Array;
  indexerProj: Float32Array;
}

/**
 * Selects the causal token positions a query may attend to.
 * Returns indices in ascending order, always including the current block.
 */
export function selectSparseBlocks(
  scoresByBlock: Float32Array,
  currentBlock: number,
  topBlocks: number,
): number[] {
  const available = currentBlock + 1;
  const keep = Math.min(topBlocks, available);
  const ranking = Array.from({ length: available }, (_, block) => block);
  ranking.sort((a, b) => {
    const delta = scoresByBlock[b] - scoresByBlock[a];
    return delta !== 0 ? delta : a - b;
  });
  const chosen = ranking.slice(0, keep);
  chosen.sort((a, b) => a - b);
  return chosen;
}

export interface QsaStepInput {
  hidden: Float32Array;
  position: number;
  weights: QsaWeights;
  cache: QsaKvCache;
  layerIndex: number;
  geometry: {
    hiddenSize: number;
    heads: number;
    kvHeads: number;
    headDim: number;
    ropeDim: number;
    blockSize: number;
    topBlocks: number;
    indexerHeads: number;
    indexerHeadDim: number;
  };
}

/** One decode step through a Qwen Sparse Attention layer. */
export function qsaStep(input: QsaStepInput): Float32Array {
  const { hidden, position, weights, cache, layerIndex, geometry } = input;
  const { hiddenSize, heads, kvHeads, headDim, ropeDim, blockSize, topBlocks } = geometry;

  const q = new Float32Array(heads * headDim);
  const k = new Float32Array(kvHeads * headDim);
  const v = new Float32Array(kvHeads * headDim);
  matvec(q, weights.q, hidden, heads * headDim, hiddenSize);
  matvec(k, weights.k, hidden, kvHeads * headDim, hiddenSize);
  matvec(v, weights.v, hidden, kvHeads * headDim, hiddenSize);

  for (let h = 0; h < heads; h++) {
    applyRope(q, h * headDim, headDim, ropeDim, position);
    const norm = weights.qNorm;
    if (norm) {
      // Per-head RMSNorm over the head vector.
      let sum = 0;
      for (let d = 0; d < headDim; d++) sum += q[h * headDim + d] ** 2;
      const scale = 1 / Math.sqrt(sum / headDim + 1e-6);
      for (let d = 0; d < headDim; d++) q[h * headDim + d] *= scale! * norm[d];
    }
  }
  for (let h = 0; h < kvHeads; h++) {
    applyRope(k, h * headDim, headDim, ropeDim, position);
    const norm = weights.kNorm;
    if (norm) {
      let sum = 0;
      for (let d = 0; d < headDim; d++) sum += k[h * headDim + d] ** 2;
      const scale = 1 / Math.sqrt(sum / headDim + 1e-6);
      for (let d = 0; d < headDim; d++) k[h * headDim + d] *= scale! * norm[d];
    }
    l2NormalizeInPlace(v.subarray(h * headDim, (h + 1) * headDim));
  }

  cache.write(layerIndex, position, k, v);

  // Indexer: project to 4 query heads / 1 shared key head, score 4-token blocks.
  const indexerDim = geometry.indexerHeads * geometry.indexerHeadDim;
  const indexerQ = new Float32Array(indexerDim);
  const indexerK = new Float32Array(geometry.indexerHeadDim);
  matvec(indexerQ, weights.indexerQ, hidden, indexerDim, hiddenSize);
  matvec(indexerK, weights.indexerK, hidden, geometry.indexerHeadDim, hiddenSize);

  const currentBlock = Math.floor(position / blockSize);
  const scoresByBlock = new Float32Array(currentBlock + 1);
  for (let block = 0; block <= currentBlock; block++) {
    const first = block * blockSize;
    const last = Math.min(first + blockSize, position + 1);
    let best = -Infinity;
    for (let t = first; t < last; t++) {
      const key = cache.key(layerIndex, t);
      let score = 0;
      for (let h = 0; h < geometry.indexerHeads; h++) {
        let headScore = 0;
        for (let d = 0; d < geometry.indexerHeadDim; d++) {
          headScore += indexerQ[h * geometry.indexerHeadDim + d] * key[d];
        }
        score += headScore;
      }
      score /= Math.sqrt(geometry.indexerHeadDim) * geometry.indexerHeads;
      if (score > best) best = score;
    }
    scoresByBlock[block] = best;
  }
  const blocks = selectSparseBlocks(scoresByBlock, currentBlock, topBlocks);
  const positions: number[] = [];
  for (const block of blocks) {
    const first = block * blockSize;
    const last = Math.min(first + blockSize, position + 1);
    for (let t = first; t < last; t++) positions.push(t);
  }

  // GQA: query head h reads KV head h % kvHeads.
  const output = new Float32Array(heads * headDim);
  const scores = new Float32Array(positions.length);
  for (let h = 0; h < heads; h++) {
    const kvHead = h % kvHeads;
    const queryOffset = h * headDim;
    for (let i = 0; i < positions.length; i++) {
      const key = cache.key(layerIndex, positions[i]).subarray(
        kvHead * headDim,
        (kvHead + 1) * headDim,
      );
      scores[i] = dot(q.subarray(queryOffset, queryOffset + headDim), key) / Math.sqrt(headDim);
    }
    softmaxInPlace(scores, scores.length);
    const headOut = output.subarray(queryOffset, queryOffset + headDim);
    for (let i = 0; i < positions.length; i++) {
      const value = cache.value(layerIndex, positions[i]).subarray(
        kvHead * headDim,
        (kvHead + 1) * headDim,
      );
      const weight = scores[i];
      for (let d = 0; d < headDim; d++) headOut[d] += value[d] * weight;
    }
  }

  const projected = new Float32Array(hiddenSize);
  matvec(projected, weights.o, output, hiddenSize, heads * headDim);
  return projected;
}

export interface DeltaNetWeights {
  qkv: Float32Array;
  out: Float32Array;
  conv: Float32Array;
  decay: Float32Array;
  write: Float32Array;
  norm: Float32Array;
}

/**
 * One token through a Gated DeltaNet layer.
 *
 *   q,k (16 heads × 128), v (32 heads × 128)
 *   S_t = S_{t-1} · α_t
 *   S_t += k_t ⊗ (β_t · (v_t − S_{t-1}ᵀ k_t))
 *   o_t = S_tᵀ q_t
 */
export function deltaNetStep(
  hidden: Float32Array,
  position: number,
  weights: DeltaNetWeights,
  state: DeltaNetState,
  layerIndex: number,
  geometry: {
    hiddenSize: number;
    vHeads: number;
    qkHeads: number;
    headDim: number;
    convKernel: number;
  },
): Float32Array {
  const { hiddenSize, vHeads, qkHeads, headDim, convKernel } = geometry;
  const qkDim = qkHeads * headDim;
  const vDim = vHeads * headDim;
  const projection = new Float32Array(2 * qkDim + vDim);
  matvec(projection, weights.qkv, hidden, projection.length, hiddenSize);

  // Depthwise short convolution over the concatenated q/k/v channels.
  const history = state.convolutionHistory[layerIndex];
  const channels = projection.length;
  for (let c = 0; c < channels; c++) {
    for (let k = convKernel - 1; k > 0; k--) {
      history[k * channels + c] = history[(k - 1) * channels + c];
    }
    history[c] = projection[c];
  }
  const convolved = new Float32Array(channels);
  for (let c = 0; c < channels; c++) {
    let sum = 0;
    for (let k = 0; k < convKernel; k++) sum += history[k * channels + c] * weights.conv[c * convKernel + k];
    convolved[c] = sum;
  }

  const q = convolved.subarray(0, qkDim);
  const k = convolved.subarray(qkDim, 2 * qkDim);
  const v = convolved.subarray(2 * qkDim);
  for (let h = 0; h < qkHeads; h++) {
    applyRope(q, h * headDim, headDim, headDim, position);
    applyRope(k, h * headDim, headDim, headDim, position);
  }
  l2NormalizeInPlace(q);
  l2NormalizeInPlace(k);

  // Gates are sigmoid-activated for stability (values in (0,1)).
  const decay = new Float32Array(vHeads);
  const write = new Float32Array(vHeads);
  matvec(decay, weights.decay, hidden, vHeads, hiddenSize);
  matvec(write, weights.write, hidden, vHeads, hiddenSize);

  const out = new Float32Array(vDim);
  const stateBuffer = state.state[layerIndex];
  const kHeadDim = qkHeads === vHeads ? 1 : vHeads / qkHeads;
  for (let head = 0; head < vHeads; head++) {
    const alpha = sigmoid(decay[head]);
    const beta = sigmoid(write[head]);
    const qkHead = Math.floor(head / kHeadDim);
    const qv = q.subarray(qkHead * headDim, (qkHead + 1) * headDim);
    const kv = k.subarray(qkHead * headDim, (qkHead + 1) * headDim);
    const vv = v.subarray(head * headDim, (head + 1) * headDim);
    const S = stateBuffer.subarray(head * headDim * headDim, (head + 1) * headDim * headDim);
    const kvRead = new Float32Array(headDim);
    for (let row = 0; row < headDim; row++) {
      let sum = 0;
      for (let col = 0; col < headDim; col++) {
        sum += S[row * headDim + col] * kv[col];
      }
      kvRead[row] = sum;
    }
    for (let i = 0; i < headDim * headDim; i++) S[i] *= alpha;
    for (let row = 0; row < headDim; row++) {
      const delta = (vv[row] - kvRead[row]) * beta;
      for (let col = 0; col < headDim; col++) S[row * headDim + col] += kv[col] * delta;
    }
    const headOut = out.subarray(head * headDim, (head + 1) * headDim);
    for (let row = 0; row < headDim; row++) {
      let sum = 0;
      for (let col = 0; col < headDim; col++) {
        sum += S[row * headDim + col] * qv[col];
      }
      headOut[row] = sum;
    }
  }

  const projected = new Float32Array(hiddenSize);
  matvec(projected, weights.out, out, hiddenSize, vDim);
  return projected;
}
