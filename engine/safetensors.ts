/**
 * Safetensors reader with positional (zero-copy) access.
 *
 * Node has no public mmap API, so this module issues pread-style reads into
 * caller-owned buffers. That gives the same access pattern as a memory map
 * (only touched pages are read) without a native addon. A Bun/Deno host can
 * swap `readAt` for `Bun.mmap` because the rest of the engine only depends on
 * the `TensorSource` interface.
 */
import { createHash } from 'node:crypto';
import { open, readFile, stat, type FileHandle } from 'node:fs/promises';
import { dtypeFromSafetensors, DTYPE_BYTES, type TensorDtype } from './quant.ts';

export interface TensorInfo {
  name: string;
  dtype: TensorDtype;
  safetensorsDtype: string;
  shape: number[];
  dataStart: number;
  dataEnd: number;
  nbytes: number;
  shard: string;
}

export interface TensorSource {
  readonly path: string;
  readonly size: number;
  read(offset: number, length: number): Promise<Uint8Array>;
  close(): Promise<void>;
}

interface SafetensorsHeader {
  __metadata__?: Record<string, string>;
  [key: string]: unknown;
}

const HEADER_LENGTH_BYTES = 8;

export class SafetensorsShard implements TensorSource {
  readonly tensors = new Map<string, TensorInfo>();
  private constructor(
    readonly path: string,
    readonly size: number,
    private readonly handle: FileHandle,
    private readonly metadata: Record<string, string>,
  ) {}

  static async open(path: string): Promise<SafetensorsShard> {
    const handle = await open(path, 'r');
    try {
      const { size } = await handle.stat();
      if (size < HEADER_LENGTH_BYTES) throw new Error(`${path}: truncated safetensors header`);
      const lengthBuffer = Buffer.alloc(HEADER_LENGTH_BYTES);
      await handle.read(lengthBuffer, 0, HEADER_LENGTH_BYTES, 0);
      const headerLength = Number(lengthBuffer.readBigUInt64LE(0));
      if (!Number.isSafeInteger(headerLength) || headerLength <= 0) {
        throw new Error(`${path}: invalid safetensors header length`);
      }
      const dataStart = HEADER_LENGTH_BYTES + headerLength;
      if (dataStart > size) throw new Error(`${path}: header extends past end of file`);

      const headerBytes = Buffer.alloc(headerLength);
      await handle.read(headerBytes, 0, headerLength, HEADER_LENGTH_BYTES);
      const header = JSON.parse(headerBytes.toString('utf8')) as SafetensorsHeader;
      const metadata = (header.__metadata__ as Record<string, string>) ?? {};
      const shard = new SafetensorsShard(path, size, handle, metadata);

      for (const [name, value] of Object.entries(header)) {
        if (name === '__metadata__') continue;
        const entry = value as {
          dtype: string;
          shape: number[];
          data_offsets: [number, number];
        };
        if (!entry || !Array.isArray(entry.shape) || !Array.isArray(entry.data_offsets)) {
          throw new Error(`${path}: malformed tensor entry ${name}`);
        }
        const [begin, end] = entry.data_offsets;
        const dtype = dtypeFromSafetensors(entry.dtype);
        const expected = entry.shape.reduce((a, b) => a * b, 1) * DTYPE_BYTES[dtype];
        if (end - begin !== expected) {
          throw new Error(
            `${path}: tensor ${name} claims ${end - begin} bytes but shape/dtype require ${expected}`,
          );
        }
        if (end > size - dataStart) throw new Error(`${path}: tensor ${name} exceeds file bounds`);
        shard.tensors.set(name, {
          name,
          dtype,
          safetensorsDtype: entry.dtype,
          shape: entry.shape,
          dataStart: dataStart + begin,
          dataEnd: dataStart + end,
          nbytes: end - begin,
          shard: path,
        });
      }
      return shard;
    } catch (error) {
      await handle.close();
      throw error;
    }
  }

  async read(offset: number, length: number): Promise<Uint8Array> {
    const buffer = Buffer.allocUnsafe(length);
    let read = 0;
    while (read < length) {
      const { bytesRead } = await this.handle.read(buffer, read, length - read, offset + read);
      if (bytesRead === 0) throw new Error(`${this.path}: unexpected EOF at ${offset + read}`);
      read += bytesRead;
    }
    return buffer;
  }

  async close(): Promise<void> {
    await this.handle.close();
  }
}

export interface ShardManifestEntry {
  file: string;
  bytes: number;
  sha256: string;
}

export async function sha256File(path: string): Promise<string> {
  const data = await readFile(path);
  return createHash('sha256').update(data).digest('hex');
}

/** Verify the byte length and digest of every shard listed in a manifest. */
export async function verifyShards(
  dir: string,
  shards: ShardManifestEntry[],
  concurrency = 2,
): Promise<{ ok: boolean; checked: number; failures: string[] }> {
  const failures: string[] = [];
  let cursor = 0;
  const workers = Array.from({ length: Math.max(1, concurrency) }, async () => {
    while (cursor < shards.length) {
      const index = cursor++;
      const shard = shards[index];
      const path = `${dir}/${shard.file}`;
      try {
        const info = await stat(path);
        if (info.size !== shard.bytes) {
          failures.push(`${shard.file}: size ${info.size} != manifest ${shard.bytes}`);
          continue;
        }
        const digest = await sha256File(path);
        if (digest !== shard.sha256) {
          failures.push(`${shard.file}: sha256 mismatch (manifest ${shard.sha256.slice(0, 12)}…)`);
        }
      } catch (error) {
        failures.push(`${shard.file}: ${(error as Error).message}`);
      }
    }
  });
  await Promise.all(workers);
  return { ok: failures.length === 0, checked: shards.length, failures };
}

/**
 * Maps tensor names to shards using the Hugging Face `model.safetensors.index.json`
 * layout, opening shards lazily.
 */
export class ModelRepository {
  private readonly shards = new Map<string, Promise<SafetensorsShard>>();

  constructor(
    readonly directory: string,
    readonly weightMap: Map<string, string>,
    readonly quantization: 'bf16' | 'fp8',
  ) {}

  static async open(
    directory: string,
    quantization: 'bf16' | 'fp8' = 'bf16',
  ): Promise<ModelRepository> {
    const indexPath = `${directory}/model.safetensors.index.json`;
    const raw = JSON.parse(await readFile(indexPath, 'utf8')) as {
      weight_map: Record<string, string>;
      metadata?: { total_size?: number };
    };
    if (!raw.weight_map || typeof raw.weight_map !== 'object') {
      throw new Error(`${indexPath} has no weight_map`);
    }
    return new ModelRepository(directory, new Map(Object.entries(raw.weight_map)), quantization);
  }

  async shard(file: string): Promise<SafetensorsShard> {
    let pending = this.shards.get(file);
    if (!pending) {
      pending = SafetensorsShard.open(`${this.directory}/${file}`);
      this.shards.set(file, pending);
    }
    return pending;
  }

  tensorInfo(name: string): Promise<TensorInfo | undefined> {
    const file = this.weightMap.get(name);
    if (!file) return Promise.resolve(undefined);
    return this.shard(file).then((shard) => shard.tensors.get(name));
  }

  async readRaw(name: string): Promise<{ info: TensorInfo; bytes: Uint8Array }> {
    const file = this.weightMap.get(name);
    if (!file) throw new Error(`Tensor "${name}" is not present in the checkpoint index`);
    const shard = await this.shard(file);
    const info = shard.tensors.get(name);
    if (!info) throw new Error(`Tensor "${name}" is missing from shard ${file}`);
    return { info, bytes: await shard.read(info.dataStart, info.nbytes) };
  }

  async names(): Promise<string[]> {
    return [...this.weightMap.keys()];
  }

  async close(): Promise<void> {
    const opened = await Promise.allSettled(this.shards.values());
    await Promise.all(
      opened.map((result) => (result.status === 'fulfilled' ? result.value.close() : undefined)),
    );
    this.shards.clear();
  }
}
