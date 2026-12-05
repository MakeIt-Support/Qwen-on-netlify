# Deployment feasibility — Qwen4-35B-A3B on Netlify Functions

Generated 2026-12-05T16:42:37.177Z by `npm run feasibility`.

## Verdict

**INFEASIBLE.** The complete checkpoint cannot execute inside a Netlify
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
| Total weights | 56.1 GiB | 56.1 GiB |
| Total weights | 106 GiB | 106 GiB |
| Resident floor with paged experts | 27.1 GiB | 48.0 GiB |
| Netlify function memory | 4.0 GiB | 4.0 GiB |
| Overrun | 6.8× | 12.0× |
| Deployment bundle cap | 250 MiB | 250 MiB |
| Bundle overrun | 230× | 434× |

KV cache: 40.0 KiB per token at FP32; 40.0 GiB for a full 1M-token context. Only the 10 QSA layers grow a cache; the 30 DeltaNet layers keep a fixed recurrent state.

## Blocking constraints

1. **Function memory limit** `NETLIFY_MEMORY_LIMIT` — Qwen4-35B-A3B needs 56.1 GiB of weights (FP8); even the resident floor with paged experts is 27.1 GiB, and Netlify caps a function at 4.0 GiB.
2. **Deployment bundle limit** `NETLIFY_BUNDLE_LIMIT` — A Netlify function bundle is capped at 250 MiB unzipped; the FP8 checkpoint alone is 56.1 GiB, so the weights cannot ship inside the deployment.
3. **No GPU acceleration** `NETLIFY_NO_GPU` — Netlify Functions run on CPU-only AWS Lambda workers. Qwen4 is trained for NVFP4 KV cache and FP8 GEMMs; a pure-JS CPU path runs at a small fraction of the 514 tok/s single-B300 reference even if memory were sufficient.
4. **Execution time limit** `NETLIFY_EXECUTION_LIMIT` — Synchronous and streaming functions are capped at 60s. A 3.8B-active CPU prefill of a long prompt cannot complete within that window.

## Why selective expert loading cannot rescue this

Loading only the routed experts (top-8 + shared) reduces *compute*, not the storage problem:

- All 256 experts must remain addressable across all 40 layers: 30.0 GiB of routed-expert weights.
- The N-gram table alone is 19.1 GiB and is not an expert.
- The remaining dense tensors (attention, DeltaNet, embeddings, LM head) are -22.0 GiB at FP8.
- Even the theoretical floor with *zero* dense weights and one expert set resident exceeds 4 GB.

There is no persistent disk, no GPU, and no runtime download path permitted by the experiment, so
paging from object storage inside the function is not possible either.

## What the project does instead

1. Implements the full engine (see `docs/ARCHITECTURE.md`) with MoE routing, selective expert
   caching, weight sharding, lazy row reads, KV/state budgeting and streaming generation.
2. Ships a packaging/verification pipeline (`npm run package:model`, `npm run verify:model`).
3. Refuses inference on Netlify with an exact, measured explanation (HTTP 503, zero generated
   tokens, no fallback provider).
4. Can run genuine inference on a workstation with the official checkpoint and ≥64 GB RAM
   (`node --import tsx scripts/diagnose.ts` / local server).

## Deployment verdict

**Not deployable as a working inference service on Netlify.** The deployed site is a functional experiment console and feasibility report, not a Qwen4 inference API.
