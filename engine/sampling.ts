/**
 * Sampling: temperature, top-k, top-p, min-p and repetition penalty.
 * Implemented as a pure function so the diagnostic suite can verify the
 * distribution-level behaviour deterministically.
 */
export interface SamplingParams {
  temperature: number;
  topK: number;
  topP: number;
  minP: number;
  repetitionPenalty: number;
}

export const DEFAULT_SAMPLING: SamplingParams = {
  temperature: 0.7,
  topK: 20,
  topP: 0.8,
  minP: 0,
  repetitionPenalty: 1.5,
};

/** Applies a repetition penalty to the logits of previously generated tokens. */
export function applyRepetitionPenalty(
  logits: Float32Array,
  recentTokens: number[],
  penalty: number,
): void {
  if (penalty === 1) return;
  for (const token of recentTokens) {
    if (token < 0 || token >= logits.length) continue;
    const value = logits[token];
    logits[token] = value > 0 ? value / penalty : value * penalty;
  }
}

export interface TokenChoice {
  token: number;
  probability: number;
}

/**
 * Turns raw logits into one token index. `random` is injectable so tests are
 * reproducible; production passes Math.random.
 */
export function sampleToken(
  logits: Float32Array,
  params: SamplingParams,
  random: () => number = Math.random,
): TokenChoice {
  const temperature = Math.max(1e-4, params.temperature);
  const scaled = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    scaled[i] = logits[i] / temperature;
    if (scaled[i] > max) max = scaled[i];
  }

  // Softmax in-place over the scaled logits.
  let sum = 0;
  for (let i = 0; i < scaled.length; i++) {
    scaled[i] = Math.exp(scaled[i] - max);
    sum += scaled[i];
  }
  if (sum > 0) for (let i = 0; i < scaled.length; i++) scaled[i] /= sum;

  // Rank candidates by probability.
  const order = Array.from({ length: scaled.length }, (_, i) => i);
  order.sort((a, b) => scaled[b] - scaled[a]);

  const topK = params.topK > 0 ? Math.min(params.topK, order.length) : order.length;
  const ranked: number[] = [];
  let cumulative = 0;
  const minProbability = params.minP > 0 ? scaled[order[0]] * params.minP : 0;
  for (let i = 0; i < topK; i++) {
    const token = order[i];
    const probability = scaled[token];
    if (probability < minProbability) continue;
    if (params.topP < 1 && cumulative + probability > params.topP && ranked.length > 0) break;
    ranked.push(token);
    cumulative += probability;
  }
  if (ranked.length === 0) ranked.push(order[0]);

  // Renormalise the retained set and draw.
  let retainedSum = 0;
  for (const token of ranked) retainedSum += scaled[token];
  let target = random() * retainedSum;
  let chosen = ranked[ranked.length - 1];
  for (const token of ranked) {
    target -= scaled[token];
    if (target <= 0) {
      chosen = token;
      break;
    }
  }
  return { token: chosen, probability: scaled[chosen] / (retainedSum || 1) };
}
