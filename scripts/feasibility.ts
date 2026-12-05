/**
 * Deployment feasibility report for running Qwen4-35B-A3B on Netlify.
 *
 *   npm run feasibility
 *
 * Writes reports/feasibility.json and reports/feasibility.md. No weights are
 * needed: the numbers come from the published architecture and Netlify's
 * documented limits.
 */
import { mkdir, writeFile } from 'node:fs/promises';
import {
  accountModel,
  isReferenceArchitecture,
  NETLIFY_LIMITS,
  PUBLISHED_FOOTPRINT,
  REFERENCE_CONFIG,
} from '../engine/config.ts';
import { evaluateFeasibility, formatBytes, hostSnapshot } from '../engine/host.ts';

const quantizations = ['fp8', 'bf16'] as const;

const host = hostSnapshot();
const rows = quantizations.map((quantization) => {
  const account = accountModel(REFERENCE_CONFIG, quantization);
  const feasibility = evaluateFeasibility({
    config: REFERENCE_CONFIG,
    quantization,
    availableMemoryBytes: host.totalMemoryBytes,
  });
  return { quantization, account, feasibility, published: PUBLISHED_FOOTPRINT[quantization] };
});

const primary = rows[0].feasibility;

const md = `# Deployment feasibility — Qwen4-35B-A3B on Netlify Functions

Generated ${new Date().toISOString()} by \`npm run feasibility\`.

## Verdict

**${primary.verdict.toUpperCase()}.** The complete checkpoint cannot execute inside a Netlify
Function. This is a hard platform limit, not an implementation gap. The engine therefore refuses
inference instead of substituting a model or calling an external provider.

## Reference checkpoint

| Property | Value |
| --- | --- |
| Model | Qwen4-35B-A3B (released 2026-12-04, Apache-2.0) |
| Architecture | 40 layers = 10 × (3 Gated DeltaNet + 1 Qwen Sparse Attention) |
| Experts | 256 routed, top-8 + 1 shared, intermediate 512 |
| Hidden size | 2048 |
| Vocabulary | 248,320 |
| N-gram (PLE) | 10,000,000 × 2048 at layer 2 |
| Native context | 1,048,576 tokens |
| Official checkpoint size (decimal GB) | FP8: 39.7 GB + 20.5 GB table = **60.2 GB** · BF16: 72.7 GB + 41.0 GB table = **113.7 GB** |

*Sizes reported through the formatBytes helper below use IEC binary units (GiB/MiB), so 60.2 GB appears as 56.1 GiB.*

## Netlify limits (documented, non-configurable except memory)

| Limit | Value |
| --- | --- |
| Function memory | 1,024 MB default, 4,096 MB maximum (credit-based plans) |
| Function bundle | 250 MB unzipped / ~50 MB zipped |
| Synchronous execution | 60 s |
| Background execution | 15 min (no streaming) |
| Streamed response | 20 MB |
| GPU | none — CPU-only AWS Lambda workers |

## Measured comparison

| Quantity | FP8 | BF16 |
| --- | --- | --- |
${quantizations
  .map((quantization) => {
    const row = rows.find((candidate) => candidate.quantization === quantization)!;
    return `| Total weights | ${formatBytes(row.feasibility.totalRequiredBytes)} | ${formatBytes(row.feasibility.totalRequiredBytes)} |`;
  })
  .join('\n')}
| Resident floor with paged experts | ${formatBytes(rows[0].feasibility.minimumResidentBytes)} | ${formatBytes(rows[1].feasibility.minimumResidentBytes)} |
| Netlify function memory | ${formatBytes(NETLIFY_LIMITS.maxFunctionMemoryBytes)} | ${formatBytes(NETLIFY_LIMITS.maxFunctionMemoryBytes)} |
| Overrun | ${(rows[0].feasibility.minimumResidentBytes / NETLIFY_LIMITS.maxFunctionMemoryBytes).toFixed(1)}× | ${(rows[1].feasibility.minimumResidentBytes / NETLIFY_LIMITS.maxFunctionMemoryBytes).toFixed(1)}× |
| Deployment bundle cap | ${formatBytes(NETLIFY_LIMITS.maxFunctionBundleUnzippedBytes)} | ${formatBytes(NETLIFY_LIMITS.maxFunctionBundleUnzippedBytes)} |
| Bundle overrun | ${(rows[0].feasibility.totalRequiredBytes / NETLIFY_LIMITS.maxFunctionBundleUnzippedBytes).toFixed(0)}× | ${(rows[1].feasibility.totalRequiredBytes / NETLIFY_LIMITS.maxFunctionBundleUnzippedBytes).toFixed(0)}× |

KV cache: ${formatBytes(primary.kvCacheBytesPerToken)} per token at FP32; ${formatBytes(primary.kvCacheBytesAtOneMillionTokens)} for a full 1M-token context. Only the 10 QSA layers grow a cache; the 30 DeltaNet layers keep a fixed recurrent state.

## Blocking constraints

${primary.blockers
  .map((blocker, index) => `${index + 1}. **${blocker.title}** \`${blocker.code}\` — ${blocker.detail}`)
  .join('\n')}

## Why selective expert loading cannot rescue this

Loading only the routed experts (top-8 + shared) reduces *compute*, not the storage problem:

- All 256 experts must remain addressable across all 40 layers: ${formatBytes(
  accountModel(REFERENCE_CONFIG, 'fp8').components.find((c) => c.id === 'routedExperts')!.bytes,
)} of routed-expert weights.
- The N-gram table alone is ${formatBytes(PUBLISHED_FOOTPRINT.fp8.ngramBytes)} and is not an expert.
- The remaining dense tensors (attention, DeltaNet, embeddings, LM head) are ${formatBytes(
  primary.minimumResidentBytes - PUBLISHED_FOOTPRINT.fp8.ngramBytes -
    accountModel(REFERENCE_CONFIG, 'fp8').components.find((c) => c.id === 'routedExperts')!.bytes,
)} at FP8.
- Even the theoretical floor with *zero* dense weights and one expert set resident exceeds 4 GB.

There is no persistent disk, no GPU, and no runtime download path permitted by the experiment, so
paging from object storage inside the function is not possible either.

## What the project does instead

1. Implements the full engine (see \`docs/ARCHITECTURE.md\`) with MoE routing, selective expert
   caching, weight sharding, lazy row reads, KV/state budgeting and streaming generation.
2. Ships a packaging/verification pipeline (\`npm run package:model\`, \`npm run verify:model\`).
3. Refuses inference on Netlify with an exact, measured explanation (HTTP 503, zero generated
   tokens, no fallback provider).
4. Can run genuine inference on a workstation with the official checkpoint and ≥64 GB RAM
   (\`node --import tsx scripts/diagnose.ts\` / local server).

## Deployment verdict

${primary.verdict === 'infeasible' ? '**Not deployable as a working inference service on Netlify.** The deployed site is a functional experiment console and feasibility report, not a Qwen4 inference API.' : 'Feasible under the measured budget.'}
`;

await mkdir('reports', { recursive: true });
await writeFile(
  'reports/feasibility.json',
  JSON.stringify(
    {
      generatedAt: new Date().toISOString(),
      host,
      referenceConfig: REFERENCE_CONFIG,
      referenceArchitecture: isReferenceArchitecture(REFERENCE_CONFIG),
      netlify: NETLIFY_LIMITS,
      quantizations: rows.map((row) => ({
        quantization: row.quantization,
        published: row.published,
        account: row.account,
        feasibility: row.feasibility,
      })),
    },
    null,
    2,
  ),
);
await writeFile('reports/feasibility.md', md);

console.log(md);
console.log(`\nWrote reports/feasibility.json and reports/feasibility.md`);
