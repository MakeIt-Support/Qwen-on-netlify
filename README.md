# Qwen4-35B-A3B — Netlify Native Inference Experiment

An attempt to run the **actual Qwen4-35B-A3B** model entirely inside Netlify Functions: no inference
provider, no external GPU, no external model storage, no runtime weight downloads, no substitute
model, and no simulated responses.

## Verdict (measured, not assumed)

**The complete model cannot execute on Netlify. The deployment is a working experiment console,
diagnostics lab and feasibility report — not a Qwen4 inference API.**

| Constraint | Measurement |
| --- | --- |
| Official FP8 checkpoint | **60.2 GB** (39.7 GB model + 20.5 GB N-gram table) |
| BF16 checkpoint | **113.7 GB** (72.7 GB + 41.0 GB table) |
| Resident floor with all non-expert tensors + one active expert set | **29.12 GB** (27.1 GiB) |
| Netlify function memory | 1 GiB default, **4 GiB maximum** (credit-based plans) |
| Netlify function bundle | **250 MiB unzipped** / ~50 MiB zipped |
| Netlify execution limit | 60 s synchronous/streaming; 15 min background (no streaming) |
| GPU | none — CPU-only AWS Lambda workers |
| Memory overrun | **6.8×** the 4 GiB ceiling |
| Bundle overrun | **229×** the 250 MiB cap |

Why paging experts does not rescue it: top-8 routing reduces *compute*, not storage. The 256 experts
across 40 layers are 32.2B parameters (32.2 GB at FP8), the N-gram table is another 20.5 GB, and the
dense attention/DeltaNet/embedding/LM-head tensors must also be resident. The engine's own
accounting is in `reports/feasibility.json` and `docs/FEASIBILITY.md`.

There is no persistent disk, no GPU, and no permitted runtime download path, so the weights cannot be
paged from object storage inside a function either.

## What is implemented

A complete, testable engine — not a mock of one:

- **MoE**: softmax router, top-8 of 256, renormalised weights, shared expert, SwiGLU experts.
- **Selective expert loading**: per-expert on-demand reads, LRU byte budget, in-flight de-duplication,
  dynamic eviction, accurate load/eviction statistics.
- **Weight sharding + positional reads**: safetensors headers, bounds validation, sha256 shard
  verification, row-level reads for the 248k embedding and 10M-row N-gram tables (no whole-tensor
  allocation), old-shard repacking pipeline.
- **Qwen Sparse Attention**: indexer block scoring, top-512 4-token blocks, GQA 16Q/2KV head_dim 256,
  partial RoPE (64 dims), KV cache for the 10 sparse layers only.
- **Gated DeltaNet**: short convolution, decay/write gates, delta-rule recurrent state for the 30
  linear layers — fixed-size state, so context does not grow memory.
- **Gated residual**: 4 streams, rank-256 mixing around attention and MoE.
- **Quantization**: BF16, FP16, FP8 E4M3/E5M2 decode with conformance tests; FP8 and BF16 in the
  packaging planner.
- **Sampling**: temperature, top-k, top-p, min-p, repetition penalty.
- **Tokenizer**: real byte-level BPE from `tokenizer.json`, special-token segmentation, ChatML
  formatting that fails closed without the control tokens.
- **Memory-aware scheduling**: hard readiness gate requiring config match, all shards, tensor map,
  N-gram hash spec, and a resident floor that fits the host.

### Honest capability status

| Area | Status |
| --- | --- |
| Config validation, safetensors, quant decode, MoE routing, expert cache, sampling, tokenizer | Implemented + tested |
| Qwen Sparse Attention, Gated DeltaNet, gated residual numerics | Implemented, **not verified against reference weights** |
| N-gram (PLE) hash | Implemented, **blocked**: the reference bigram/trigram hash is not published; the engine fails closed without a verified spec |
| Full 35B forward pass on Netlify | **Blocked** by memory/bundle/GPU/execution limits |

## Quick start

```bash
npm ci
npm run build          # typecheck + Vite production build
npm test               # 47 conformance/diagnostic tests
npm run feasibility    # writes reports/feasibility.{json,md}
npm run preview        # serves dist + the real Netlify functions on :3000
```

Open `http://localhost:3000`. The UI shows the measured constraints and reports `MODEL_NOT_LOADED`
for every prompt. It never fabricates an answer.

```bash
npm run diagnose       # live engine status and blockers
npm run package:model -- --source ./Qwen4-35B-A3B --out ./models/qwen4-35b-a3b --plan-only
npm run verify:model -- --model ./models/qwen4-35b-a3b
```

## What the chat endpoint does

- `GET /api/status` — engine state, blockers, memory/bundle budget, capability matrix, host facts.
- `GET /api/diagnostics` — full accounting, deployment checks, live host snapshot.
- `POST /api/chat` — returns **HTTP 503** with a structured `MODEL_NOT_LOADED` refusal while no
  verified checkpoint is resident. When (and only when) `status.verified === true`, it streams SSE
  tokens from the local forward pass with token statistics, and supports abort via the request signal.

## Genuine inference, off Netlify

The same engine can run on a workstation that actually satisfies the requirements:

1. Obtain the official checkpoint from `Qwen/Qwen4-35B-A3B` (Hugging Face) — never at runtime.
2. Package it: `npm run package:model -- --source <snapshot> --out ./models/qwen4-35b-a3b`
   (requires ≥64 GB RAM and disk for a temporary duplicate during repacking).
3. Supply the verified `ngram-hash.json` (see `docs/MODEL-PACKAGING.md`). Without it the engine
   refuses to start.
4. Resolve any entries listed in `manifest.unresolvedTensorMap` in `tensor-map.json`.
5. Run `npm run verify:model`, then `npm run preview` with `QWEN4_MODEL_DIR` pointing at the package.

Only at that point does the UI display **Qwen4-35B-A3B** as loaded, and only then can a response be
attributed to the model.

## Deploying the experiment to Netlify

See `docs/DEPLOYMENT.md`. The site builds with `npm run build`, publishes `dist`, and deploys
`netlify/functions/*.mts`. No secrets, paid inference, or external services are required. The
deployed site is intentionally honest: every chat request is refused with measured limits.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — engine design, math, memory model.
- [`docs/FEASIBILITY.md`](docs/FEASIBILITY.md) — generated deployment feasibility report.
- [`docs/MODEL-PACKAGING.md`](docs/MODEL-PACKAGING.md) — checkpoint pipeline and manifest schema.
- [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) — Netlify configuration and operations.
- [`docs/VALIDATION.md`](docs/VALIDATION.md) — exactly what was and was not verified.

## Project layout

```
engine/            inference runtime (config, safetensors, quant, MoE, attention, memory, model)
netlify/functions/ status, diagnostics, streaming chat (Netlify Functions API)
scripts/           packaging, verification, feasibility, diagnostics CLIs
tests/             47 node:test conformance/diagnostic tests
src/               React chat UI + diagnostics rail
server/dev.mts     local adapter mounting the real function handlers
docs/              architecture, deployment, packaging, validation, feasibility
```

## License and model terms

Project code is provided for research. Qwen4-35B-A3B weights are Apache-2.0 and remain subject to
the Qwen model terms; they are **not** included in this repository.
