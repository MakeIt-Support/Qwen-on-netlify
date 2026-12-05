# Validation record

Generated from commands run in this workspace on 2026-12-05. Nothing below claims more than it
measured. **No Qwen4 weights were present, and no model-generated token was produced.**

## Environment

| Item | Value |
| --- | --- |
| OS / arch | Linux x64 |
| Node | v24.22.1 (Netlify build target is Node 22) |
| Dependencies | installed from `package-lock.json` (`npm install`) |

## Commands and results

| Check | Command | Result |
| --- | --- | --- |
| TypeScript (strict) | `npx tsc -p tsconfig.app.json --noEmit` | **pass**, no diagnostics |
| Conformance suite | `npm test` | **47 passed, 0 failed** (~1.2 s) |
| Production build | `npm run build` | **pass** — `dist/index.html` 0.97 kB, CSS 29.94 kB, JS 604.96 kB |
| Netlify function bundling | `npx esbuild netlify/functions/chat.mts --bundle --platform=node --format=esm` | **pass** — engine + handler bundle with no weights (see below) |
| Feasibility report | `npm run feasibility` | **pass** — writes `reports/feasibility.{json,md}`, verdict `infeasible` |
| Status endpoint | `GET /api/status` via `npm run preview` | **200** — `state:"blocked"`, `verified:false`, `modelName:null`, 9 blockers |
| Chat endpoint | `POST /api/chat` with a user message | **503** `MODEL_NOT_LOADED`, zero tokens |
| Diagnostics endpoint | `GET /api/diagnostics` | **200** — 6 checks: 1 pass, 3 fail (platform), 2 skipped |
| Packaging planner | `npm run package:model -- --plan-only --skip-checksums` on a **synthetic** index | **pass** — 31,173 tensors, 100 % expert completeness, 181 deliberately unresolved map entries, `NOT DEPLOYABLE` |

### Measured values

| Quantity | Measured |
| --- | --- |
| Official FP8 footprint used for accounting | 60,200,000,000 B = 56.1 GiB |
| Resident floor (dense + N-gram + one expert set) | 29,120,207,360 B = 27.1 GiB |
| Netlify function cap | 4,294,967,296 B = 4.0 GiB |
| Memory overrun | **6.78×** |
| Bundle overrun | **229.6×** (250 MiB cap) |
| KV cache per token (10 QSA layers, FP32) | 40,960 B |
| KV cache at 1M tokens | 42.9 GB |
| Structural parameter count | 56,878,617,600 |
| Routed experts | 32,212,254,720 parameters |
| N-gram table | 20,480,000,000 parameters |

## Test coverage (47 tests)

| File | What it proves |
| --- | --- |
| `tests/config.test.ts` | Published geometry, parsing + warnings, rejection of other MoE configs, exact expert/N-gram parameter counts, BF16 estimate within 8 % of the published 113.7 GB, resident floor > Netlify cap |
| `tests/quant.test.ts` | BF16/FP16 decoding, OCP E4M3/E5M2 tables, packed tensor decode |
| `tests/tensor.test.ts` | Matvec, RMSNorm, softmax, RoPE isometry, L2 norm, SiLU |
| `tests/moe.test.ts` | Top-k routing and normalization, expert SwiGLU, gated residual convexity, LRU eviction, KV/DeltaNet state accounting |
| `tests/attention.test.ts` | Sparse block selection (causal, top-ranked), QSA step shape/finiteness/KV growth, DeltaNet state update |
| `tests/safetensors.test.ts` | Header parsing, tensor reads/decode, sha256, truncated-file rejection |
| `tests/sampling.test.ts` | Greedy, top-k restriction, top-p prefix, repetition penalty, probability validity |
| `tests/tokenizer.test.ts` | BPE merges, decode round-trip, special-token segmentation, ChatML control tokens, fail-closed without them |
| `tests/feasibility.test.ts` | Infeasible verdict, 60.2 GB footprint, blocker set, >5× memory overrun, KV accounting |
| `tests/model-gate.test.ts` | Engine refuses to become ready without weights, reports `WEIGHTS_MISSING`, and `generate()` throws before any tensor access |

The packaging planner run used a **synthetic index with no tensor data** solely to exercise the
validator. It is not evidence about the real checkpoint, and no synthetic file was placed in
`models/` or the deployment.

## Requirement-by-requirement status

| # | Requirement | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Verify exact model configuration | **PASS** | `isReferenceArchitecture` + config tests; deployed status reports `architectureMatch:true` |
| 2 | Verify every required weight shard | **NOT RUN** | No official checkpoint in this workspace. Shard checksum verification and expert-completeness counting are implemented and exercised on synthetic data only |
| 3 | Verify the actual model-loading implementation | **PARTIAL** | Loader, paging, routing and gate are tested structurally; a real checkpoint load cannot be executed here (no 60 GB checkpoint, no ≥64 GB host) |
| 4 | Verify memory requirements | **PASS** | Exact expert/N-gram counts, published FP8/BF16 footprints, resident-floor derivation, 6.78× overrun |
| 5 | Verify Netlify deployment compatibility | **PASS (negative)** | Build succeeds, functions bundle, documented limits compared; verdict `infeasible` |
| 6 | Attempt genuine inference | **NOT POSSIBLE** | `/api/chat` refused with HTTP 503 before sampling. Zero tokens. No external or substitute model exists in the codebase |
| 7 | Confirm the response originates from Qwen4-35B-A3B | **NOT APPLICABLE** | No response was generated |

## Explicit non-claims

- The UI never displays Qwen4-35B-A3B as loaded on this deployment (`modelName: null`).
- No simulated assistant text, canned completions, proxy API, or smaller model is present.
- No weights were downloaded or written during validation.
- Qwen Sparse Attention / DeltaNet / PLE numerics are **not** verified against reference outputs;
  the capability matrix marks them `implemented-unverified` or `blocked`.

## Reproducing a genuine-inference validation

On a machine with ≥64 GB RAM and the official checkpoint:

```bash
npm ci
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./Qwen4-35B-A3B-FP8
# provide a verified ngram-hash.json (see docs/MODEL-PACKAGING.md)
npm run package:model -- --source ./Qwen4-35B-A3B-FP8 --out ./models/qwen4-35b-a3b --ple-spec ./ngram-hash.json
npm run verify:model -- --model ./models/qwen4-35b-a3b
QWEN4_MODEL_DIR=./models/qwen4-35b-a3b npm run preview
```

Then `GET /api/status` must show `verified:true` and `modelName:"Qwen4-35B-A3B"` before any response
can be attributed to the model. Compare layer outputs against a reference implementation before
trusting generation, because the PLE hash and residual-mixer mapping still require verification.
