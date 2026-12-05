/**
 * Per-Layer N-gram Embedding (PLE) lookup used at layer 2.
 *
 * The checkpoint ships a 10,000,000 × 2048 table (20.5 GB at FP8). Each token
 * reads a handful of hashed bigram/trigram rows, which is why the table is
 * described as "host memory" in the reference serving stack. We read only the
 * required rows through `TensorLoader.loadRows`.
 *
 * The reference hash function is not published in the model card, so the engine
 * requires an explicit `ngram-hash.json` next to the weights. Without it the
 * model refuses to start rather than silently producing wrong logits.
 */
import { readFile } from 'node:fs/promises';
import { sigmoid } from './tensor.ts';
import type { TensorLoader } from './memory.ts';

export interface PleSpec {
  algorithm: 'fnv1a32';
  bigramSalt: number;
  trigramSalt: number;
  tableTensor: string;
  projectionTensor: string;
  gateTensor: string;
  /** Verified against a reference logit fixture, required for readiness. */
  verifiedAgainstReference: boolean;
}

export async function loadPleSpec(directory: string): Promise<PleSpec | null> {
  try {
    const raw = JSON.parse(await readFile(`${directory}/ngram-hash.json`, 'utf8')) as PleSpec;
    if (raw.algorithm !== 'fnv1a32') return null;
    if (!Number.isFinite(raw.bigramSalt) || !Number.isFinite(raw.trigramSalt)) return null;
    return raw;
  } catch {
    return null;
  }
}

export function fnv1a32(text: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/** Applies PLE to a residual vector using the previous two token ids. */
export async function pleContribution(
  loader: TensorLoader,
  spec: PleSpec,
  previous: [number, number] | [number],
  hiddenSize: number,
): Promise<Float32Array> {
  const rows = await loader.shape(spec.tableTensor);
  if (!rows || rows.length !== 2) {
    throw new Error(`PLE table ${spec.tableTensor} is missing or not 2-D`);
  }
  const [rowCount, dim] = rows;
  const hashes: number[] = [
    fnv1a32(`${spec.bigramSalt}:${previous[previous.length - 1]}`) % rowCount,
  ];
  if (previous.length === 2) {
    hashes.push(
      fnv1a32(`${spec.trigramSalt}:${previous[0]}:${previous[1]}`) % rowCount,
    );
  }

  const combined = new Float32Array(dim);
  for (const row of hashes) {
    const tensor = await loader.loadRows(spec.tableTensor, row, 1);
    for (let i = 0; i < dim; i++) combined[i] += tensor.data[i] / hashes.length;
  }

  const projection = await loader.load(spec.projectionTensor);
  const gate = await loader.load(spec.gateTensor);
  const projected = new Float32Array(hiddenSize);
  for (let out = 0; out < hiddenSize; out++) {
    let sum = 0;
    for (let i = 0; i < dim; i++) sum += projection.data[out * dim + i] * combined[i];
    projected[out] = sum * sigmoid(gate.data[out] ?? 1);
  }
  return projected;
}
