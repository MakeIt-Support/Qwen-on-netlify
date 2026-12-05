# Model packaging

The pipeline accepts officially obtained weights, verifies them, re-shards them, writes an explicit
tensor map and produces a manifest with sizes and checksums. It never downloads weights and never
fabricates an N-gram hash.

## 1. Obtain the official checkpoint (offline, once)

```bash
# FP8 checkpoint (39.7 GB model + 20.5 GB N-gram table)
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./Qwen4-35B-A3B-FP8
# or BF16
huggingface-cli download Qwen/Qwen4-35B-A3B --local-dir ./Qwen4-35B-A3B
```

This is an operator step on a machine with ~150 GB of free disk. It is **not** performed by the
deployed application, which has no download path.

Minimum expected files:

```
config.json
model.safetensors.index.json
model-0000x-of-000yy.safetensors
tokenizer.json
tokenizer_config.json
generation_config.json
```

## 2. Plan first

```bash
npm run package:model -- \
  --source ./Qwen4-35B-A3B-FP8 \
  --out ./models/qwen4-35b-a3b \
  --quant fp8 \
  --plan-only
```

Writes `reports/package-plan.json`. The plan validates config geometry, the index, expert tensor
counts, tensor-name resolution, and the deployment verdict — without copying 60 GB.

## 3. Package

```bash
npm run package:model -- \
  --source ./Qwen4-35B-A3B-FP8 \
  --out ./models/qwen4-35b-a3b \
  --quant fp8 \
  --chunk-mb 128 \
  --ple-spec ./ngram-hash.json
```

Flags:

| Flag | Meaning |
| --- | --- |
| `--chunk-mb <n>` | Target size of repacked safetensors shards (default 128) |
| `--no-repack` | Copy original shards and index instead of re-sharding |
| `--skip-checksums` | Skip sha256 of source and output shards (faster, not recommended) |
| `--plan-only` | Validate and report only |
| `--ple-spec <file>` | Verified N-gram hash spec to copy as `ngram-hash.json` |
| `--force` | Allow writing into an existing output directory |
| `--require-deployable` | Exit non-zero when the deployment verdict is infeasible |

Output:

```
models/qwen4-35b-a3b/
  config.json
  tokenizer.json
  model.safetensors.index.json   (rewritten for the new shards)
  model-00001-of-00470.safetensors
  ...
  tensor-map.json
  manifest.json
  ngram-hash.json                (only if a verified spec was supplied)
```

Disk use during repacking is roughly 2× the checkpoint: the source stays intact while the output is
written. With `--no-repack` it is 1× plus the original index.

## 4. Manifest schema (abridged)

```json
{
  "formatVersion": 1,
  "engine": "qwen4-native-inference",
  "engineVersion": "0.1.0",
  "model": "Qwen4-35B-A3B",
  "quantization": "fp8",
  "architectureExact": true,
  "configSha256": "…",
  "tokenizerSha256": "…",
  "tensorCount": 31412,
  "totalBytes": 60200000000,
  "shards": [{ "file": "model-00001-of-00470.safetensors", "bytes": 134217728, "sha256": "…" }],
  "tensorMap": "tensor-map.json",
  "pleSpec": "ngram-hash.json",
  "unresolvedTensorMap": [],
  "expertTensors": {
    "expectedExpertTensors": 30720,
    "foundExpertTensors": 30720,
    "missing": []
  },
  "deployment": {
    "target": "netlify",
    "verdict": "infeasible",
    "blockers": ["…"],
    "requiredBytes": 60200000000,
    "residentFloorBytes": 29120207360
  }
}
```

The manifest is descriptive, not aspirational: the deployment verdict records the same measurement the
runtime reports.

## 5. Tensor map

`tensor-map.json` maps logical engine slots to physical checkpoint tensors:

```json
{
  "embed": "model.embed_tokens.weight",
  "lmHead": "lm_head.weight",
  "finalNorm": "model.norm.weight",
  "ple": { "table": "…", "projection": "…", "gate": "…" },
  "layers": {
    "0": {
      "inputNorm": "model.layers.0.input_layernorm.weight",
      "postNorm": "model.layers.0.post_attention_layernorm.weight",
      "router": "model.layers.0.mlp.gate.weight",
      "sharedGate": "model.layers.0.mlp.shared_expert.gate_proj.weight",
      "sharedUp": "model.layers.0.mlp.shared_expert.up_proj.weight",
      "sharedDown": "model.layers.0.mlp.shared_expert.down_proj.weight",
      "residualMixDown": "…",
      "residualMixUp": "…",
      "residualWriteDown": "…",
      "residualWriteUp": "…",
      "delta": {
        "qkv": "model.layers.0.linear_attn.in_proj_qkv.weight",
        "out": "model.layers.0.linear_attn.out_proj.weight",
        "conv": "model.layers.0.linear_attn.conv1d.weight",
        "decay": "model.layers.0.linear_attn.in_proj_a.weight",
        "write": "model.layers.0.linear_attn.in_proj_b.weight"
      }
    },
    "3": {
      "qsa": {
        "q": "model.layers.3.self_attn.q_proj.weight",
        "k": "model.layers.3.self_attn.k_proj.weight",
        "v": "model.layers.3.self_attn.v_proj.weight",
        "o": "model.layers.3.self_attn.o_proj.weight",
        "qNorm": "…",
        "kNorm": "…",
        "indexerQ": "…",
        "indexerK": "…"
      }
    }
  }
}
```

See `docs/examples/tensor-map.example.json`. The generator resolves names by pattern; every entry it
cannot resolve is listed in `manifest.unresolvedTensorMap` and must be filled in by inspecting the
checkpoint index. The engine fails closed while the map is missing or a required slot is absent.

## 6. N-gram hash spec

PLE needs the exact bigram/trigram hash used in training. It is not published in the model card, so the
pipeline will not invent one. Format (`docs/examples/ngram-hash.example.json`):

```json
{
  "algorithm": "fnv1a32",
  "bigramSalt": 0,
  "trigramSalt": 0,
  "tableTensor": "model.ngram_embedding.weight",
  "projectionTensor": "model.ngram_projection.weight",
  "gateTensor": "model.ngram_gate.weight",
  "verifiedAgainstReference": true
}
```

`verifiedAgainstReference` must be `true` only after comparing the engine's layer-2 output against a
fixture produced by the reference implementation on the same prompt. A file with `false` is accepted
by the packager but produces a `PLE_HASH_UNVERIFIED` blocker at runtime.

## 7. Verify

```bash
npm run verify:model -- --model ./models/qwen4-35b-a3b
```

Checks: manifest identity, normalized config equality, config on disk, shard sizes and sha256,
expert tensor completeness, tensor-map layer count and unresolved entries, PLE spec, and the engine
readiness gate. Writes `reports/verify-model.json`; exits non-zero on integrity failures.

Deployment fit is reported separately and is expected to be `fail`: 60.2 GB of weights do not fit a
250 MiB bundle or a 4 GiB function.
