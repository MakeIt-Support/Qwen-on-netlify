/**
 * Weight decoding for the dtype mix found in Qwen4 checkpoints.
 *
 * The FP8 checkpoint stores routed experts and most projections as
 * `float8_e4m3fn`; embeddings and some norms stay BF16. The BF16 checkpoint is
 * entirely BF16. Both are decoded into Float32 on access: the engine trades
 * bandwidth for exactness, because CPU inference on Netlify is memory-bound and
 * has no vectorized FP8 path.
 */

export type TensorDtype =
  | 'F32'
  | 'F16'
  | 'BF16'
  | 'F8_E4M3'
  | 'F8_E5M2'
  | 'I64'
  | 'I32'
  | 'U8';

export const DTYPE_BYTES: Record<TensorDtype, number> = {
  F32: 4,
  F16: 2,
  BF16: 2,
  F8_E4M3: 1,
  F8_E5M2: 1,
  I64: 8,
  I32: 4,
  U8: 1,
};

export function dtypeFromSafetensors(name: string): TensorDtype {
  switch (name) {
    case 'F32':
      return 'F32';
    case 'F16':
      return 'F16';
    case 'BF16':
      return 'BF16';
    case 'F8_E4M3':
      return 'F8_E4M3';
    case 'F8_E5M2':
      return 'F8_E5M2';
    case 'I64':
      return 'I64';
    case 'I32':
      return 'I32';
    case 'U8':
    case 'BOOL':
      return 'U8';
    default:
      throw new Error(`Unsupported safetensors dtype "${name}"`);
  }
}

/** IEEE-754 binary16 decode (no lookup table: 2^15 values would double the cost). */
export function f16ToF32(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

/** bfloat16 decode: the high 16 bits of a float32. */
export function bf16ToF32(bits: number): number {
  const buffer = new ArrayBuffer(4);
  const view = new DataView(buffer);
  view.setUint32(0, (bits & 0xffff) << 16, true);
  return view.getFloat32(0, true);
}

// ---------------------------------------------------------------------------
// OCP FP8 (E4M3 FN and E5M2). We build 256-entry tables once; indexing a table
// is far cheaper than unpacking bits per element.
// ---------------------------------------------------------------------------

function buildFp8Table(expBits: number, mantissaBits: number, hasInfinity: boolean): Float32Array {
  const table = new Float32Array(256);
  const bias = (1 << (expBits - 1)) - 1;
  const maxExp = (1 << expBits) - 1;
  for (let byte = 0; byte < 256; byte++) {
    const sign = byte & 0x80 ? -1 : 1;
    const exponent = (byte >> mantissaBits) & maxExp;
    const mantissa = byte & ((1 << mantissaBits) - 1);
    let value: number;
    if (hasInfinity && exponent === maxExp) {
      value = mantissa === 0 ? Infinity : NaN;
    } else if (exponent === 0) {
      value = (mantissa / (1 << mantissaBits)) * Math.pow(2, 1 - bias);
    } else {
      value = (1 + mantissa / (1 << mantissaBits)) * Math.pow(2, exponent - bias);
    }
    table[byte] = sign * value;
  }
  return table;
}

/** float8_e4m3fn: bias 7, NaN at 0x7f/0xff, no infinities. */
export const FP8_E4M3_TABLE = buildFp8Table(4, 3, false);
/** float8_e5m2: bias 15, IEEE-style infinities and NaN. */
export const FP8_E5M2_TABLE = buildFp8Table(5, 2, true);

// E4M3 has no infinity encoding; 0x7f/0xff are NaN and must be forced.
FP8_E4M3_TABLE[0x7f] = NaN;
FP8_E4M3_TABLE[0xff] = NaN;

/** Quantize a float to the nearest E4M3 value (used by the FP8 conformance test). */
export function f32ToFp8E4M3(value: number): number {
  if (Number.isNaN(value)) return 0x7f;
  const sign = value < 0 ? 0x80 : 0;
  const magnitude = Math.abs(value);
  const max = 448;
  if (magnitude === 0) return sign;
  if (magnitude >= max) return sign | 0x7e;
  let best = 0;
  let bestDistance = Infinity;
  for (let byte = 0; byte < 0x7f; byte++) {
    const candidate = FP8_E4M3_TABLE[byte];
    const distance = Math.abs(candidate - magnitude);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = byte;
    }
  }
  return sign | best;
}

/** Decode raw safetensors bytes into Float32 values. */
export function decodeToF32(bytes: Uint8Array, dtype: TensorDtype): Float32Array {
  const count = Math.floor(bytes.byteLength / DTYPE_BYTES[dtype]);
  const out = new Float32Array(count);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  switch (dtype) {
    case 'F32':
      for (let i = 0; i < count; i++) out[i] = view.getFloat32(i * 4, true);
      return out;
    case 'F16':
      for (let i = 0; i < count; i++) out[i] = f16ToF32(view.getUint16(i * 2, true));
      return out;
    case 'BF16':
      for (let i = 0; i < count; i++) out[i] = bf16ToF32(view.getUint16(i * 2, true));
      return out;
    case 'F8_E4M3':
      for (let i = 0; i < count; i++) out[i] = FP8_E4M3_TABLE[bytes[i]];
      return out;
    case 'F8_E5M2':
      for (let i = 0; i < count; i++) out[i] = FP8_E5M2_TABLE[bytes[i]];
      return out;
    case 'I64':
      for (let i = 0; i < count; i++) out[i] = Number(view.getBigInt64(i * 8, true));
      return out;
    case 'I32':
      for (let i = 0; i < count; i++) out[i] = view.getInt32(i * 4, true);
      return out;
    case 'U8':
      for (let i = 0; i < count; i++) out[i] = bytes[i];
      return out;
    default:
      throw new Error(`Cannot decode dtype ${dtype}`);
  }
}
