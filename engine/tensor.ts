/**
 * Minimal dense linear-algebra kernels used by the Qwen4 forward pass.
 *
 * Everything operates on flat Float32Array ranges with explicit row strides so
 * a tensor read from a shard can be used without copying. These are reference
 * kernels: correctness over throughput. A production CPU runtime would replace
 * `matvec` with blocked, vectorized (AVX2/AVX-512) or WASM SIMD code.
 */

export function zeros(n: number): Float32Array {
  return new Float32Array(n);
}

export function rmsNorm(
  out: Float32Array,
  x: Float32Array,
  weight: Float32Array,
  eps: number,
): void {
  let sumSquares = 0;
  for (let i = 0; i < x.length; i++) sumSquares += x[i] * x[i];
  const scale = 1 / Math.sqrt(sumSquares / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * scale * weight[i];
}

export function rmsNormInPlace(x: Float32Array, weight: Float32Array, eps: number): void {
  let sumSquares = 0;
  for (let i = 0; i < x.length; i++) sumSquares += x[i] * x[i];
  const scale = 1 / Math.sqrt(sumSquares / x.length + eps);
  for (let i = 0; i < x.length; i++) x[i] = x[i] * scale * weight[i];
}

/** y = W x, with W row-major [rows, cols]. */
export function matvec(
  out: Float32Array,
  matrix: Float32Array,
  x: Float32Array,
  rows: number,
  cols: number,
): void {
  for (let r = 0; r < rows; r++) {
    const offset = r * cols;
    let sum = 0;
    for (let c = 0; c < cols; c++) sum += matrix[offset + c] * x[c];
    out[r] = sum;
  }
}

export function dot(a: Float32Array, b: Float32Array, length = a.length): number {
  let sum = 0;
  for (let i = 0; i < length; i++) sum += a[i] * b[i];
  return sum;
}

export function softmaxInPlace(values: Float32Array, length = values.length): void {
  let max = -Infinity;
  for (let i = 0; i < length; i++) if (values[i] > max) max = values[i];
  let sum = 0;
  for (let i = 0; i < length; i++) {
    const e = Math.exp(values[i] - max);
    values[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let i = 0; i < length; i++) values[i] *= inv;
}

export function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

export function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/** SwiGLU: silu(gate(x)) * up(x), writing `intermediate` values. */
export function swigluInPlace(gate: Float32Array, up: Float32Array): void {
  for (let i = 0; i < gate.length; i++) gate[i] = silu(gate[i]) * up[i];
}

export function addInPlace(target: Float32Array, source: Float32Array, scale = 1): void {
  for (let i = 0; i < target.length; i++) target[i] += source[i] * scale;
}

export function l2NormalizeInPlace(x: Float32Array): void {
  let sumSquares = 0;
  for (let i = 0; i < x.length; i++) sumSquares += x[i] * x[i];
  const scale = 1 / (Math.sqrt(sumSquares) + 1e-6);
  for (let i = 0; i < x.length; i++) x[i] *= scale;
}

/** Rotary position embedding over the first `ropeDim` channels of each head. */
export function applyRope(
  vector: Float32Array,
  headOffset: number,
  headDim: number,
  ropeDim: number,
  position: number,
  theta = 1_000_000,
): void {
  const half = ropeDim / 2;
  for (let i = 0; i < half; i++) {
    const frequency = Math.pow(theta, (-2 * i) / ropeDim);
    const angle = position * frequency;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const a = headOffset + i;
    const b = a + half;
    const x = vector[a];
    const y = vector[b];
    vector[a] = x * cos - y * sin;
    vector[b] = x * sin + y * cos;
  }
  void headDim;
}
