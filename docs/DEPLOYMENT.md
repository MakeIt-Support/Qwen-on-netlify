# Deployment

## Requirements

- Node.js 22 (Netlify sets `NODE_VERSION = "22"`)
- npm with the committed `package-lock.json`
- No API keys, no paid inference service, no external database

## Build

```bash
npm ci
npm run build
```

`npm run build` runs a strict TypeScript check plus the Vite production build into `dist/`.

`netlify.toml`:

```toml
[build]
  command = "npm run build"
  publish = "dist"
  functions = "netlify/functions"

[build.environment]
  NODE_VERSION = "22"

[functions]
  node_bundler = "esbuild"
  included_files = []
```

`included_files = []` is intentional: no weights, caches or reports are bundled.

## Deploy

```bash
npx netlify deploy --build --prod
```

or connect the repository in the Netlify UI (build command and publish directory come from
`netlify.toml`). No environment variables are required for the experiment console.

### Function configuration

| Function | Route |
| --- | --- |
| `status.mts` | `GET /api/status` |
| `diagnostics.mts` | `GET /api/diagnostics` |
| `chat.mts` | `POST /api/chat` |

All three functions use Netlify's default 1,024 MB allocation. Leave `memory` and `vcpu` unset:
Netlify rejects explicit resource settings on the Free plan, even when they match the default.
Custom allocations require a credit-based Pro or Enterprise plan, and the model still does not fit
at the 4,096 MB maximum.

The functions use the Web-standard handler signature (`Request → Response`). `chat.mts` streams SSE
when (and only when) a verified checkpoint is loaded. Netlify's synchronous/streaming cap is 60 s.

## Environment variables (only for a host that has the checkpoint)

| Variable | Default | Meaning |
| --- | --- | --- |
| `QWEN4_MODEL_DIR` | `<repo>/models/qwen4-35b-a3b` | Packaged checkpoint directory |
| `QWEN4_QUANT` | `fp8` | `fp8` or `bf16` accounting |
| `QWEN4_EXPERT_CACHE_MB` | `1024` | Expert LRU byte budget |
| `QWEN4_DENSE_CACHE_MB` | `512` | Dense-tensor LRU byte budget |
| `QWEN4_CONTEXT_TOKENS` | `4096` | KV cache capacity per request |

On Netlify these are unnecessary: the weights are absent and the engine reports `WEIGHTS_MISSING`
plus the platform blockers.

## Expected deployed behaviour

1. `GET /api/status` → 200 with `"state":"blocked"`, `"verified":false`, `"modelName":null`,
   and blockers such as `NETLIFY_MEMORY_LIMIT`, `NETLIFY_BUNDLE_LIMIT`, `NETLIFY_NO_GPU`,
   `NETLIFY_EXECUTION_LIMIT`, `WEIGHTS_MISSING`.
2. `POST /api/chat` → **503** with `error: "MODEL_NOT_LOADED"`, a measured feasibility payload and
   **zero generated tokens**. The UI renders this as a refusal card, not an assistant message.
3. `GET /api/diagnostics` → full checks; "Genuine inference" and "Response provenance" are `skipped`.

This is the correct outcome, not a degraded demo. The project must not fall back to an external
provider or another model.

## Local preview

```bash
npm run build
npm run preview     # http://localhost:3000, binds 0.0.0.0
```

`server/dev.mts` mounts the exact function handlers and serves `dist/`, so local behaviour matches
Netlify apart from the platform's execution time and memory limits.

## Cold start and limits

- The probe reads only config/tokenizer/index metadata; with no weights it completes in milliseconds.
- No weight download, no network call, no external inference is performed at runtime.
- Request payloads: 6 MB buffered, 20 MB streamed. Chat bodies are validated and capped
  (32,000 chars per message, up to 1,024 generated tokens).
- Background Functions cannot stream; the design therefore uses a synchronous streaming function.

## When real inference becomes possible

A host must provide the packaged checkpoint, ≥64 GB RAM (FP8; ≥128 GB for BF16), persistent local
disk, and execution long enough for prefill + decode. Netlify Functions provide none of these.
Do not "fix" deployment by pointing at an inference API: that violates the experiment and the
codebase does not implement such a path.
