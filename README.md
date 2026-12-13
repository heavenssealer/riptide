# Riptide

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20(M1%2FM2%2FM3%2B)-black.svg)](#requirements)
[![macOS](https://img.shields.io/badge/macOS-26.4%2B-blue.svg)](#requirements)

**High-throughput local LLM inference engine for Apple Silicon — specialized for Apple7/Apple8 GPUs (M1/M2) + Apple Neural Engine hybrid execution.**

Riptide is a performance-focused fork of [Inco's Splash](https://github.com/incoai/splash) built on top of [paperniuk/splash `1.7.7-m1.1`](https://github.com/paperniuk/splash/tree/1.7.7-m1.1). It combines **lossless custom Metal 4.0 kernels**, **3-step pipelined GPU + ANE hybrid prefill (`ops::AneMixer`)**, **DFlash2 speculative decoding + SAM suffix lookup**, and **OpenAI / Anthropic-compatible serving** to push Apple M1 Max / M2 Max hardware close to its physical memory-bandwidth and compute limits with zero accuracy loss.

> **Upstream attribution:** Riptide builds directly on [Inco's Splash](https://github.com/incoai/splash) and the Apple7/8 community port [paperniuk/splash](https://github.com/paperniuk/splash) (baseline commit `2d651b943d362cbc868f6cc78fc65b82a49945f5`, Apache-2.0). See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

---

## Highlights (`v3.1-q80-opt`)

- **100% lossless Apple7 Metal decode kernels (`Q4_K_M`, `Q6_K`, `Q8_0`):**
  - Zero-TGEM factored FP16-subnormal MMA (`kitani_mma_q4k`, `kitani_mma_q6k`) and dedicated single-format down projections (`kitani_down_q4k_m8`, `kitani_down_q6k_m8`).
  - 2-row factored subnormal column kernels (`kitani_dot_q4k_pair2`, `kitani_dot_q4k_2`, `kitani_dot_q6k_2`) eliminating padded 8-row MMA overhead on small MoE tiles (**−16.1% MoE latency**).
  - Additive Apple7 **`Q8_0`** Kitani MoE, fused `HyperLow + Table16F`, and `NF=4` LM head (**−3.10 ms/cycle**, **+11.9%** on Q8_0).
  - Fused `hyper_connection_low_table16f` into Q4_K/Q6_K/Q8_0 down projections (**−81 GPU dispatches/cycle**).
  - 32-col/simdgroup (`NF=4`) LM head kernels, shared-expert-first tile scheduling, SGF draft attention, `float4` hyper-connection/GDN decode, and sparse attention masked-block skipping (`sparse_attention_sgf.h`).
- **3-step pipelined GPU + ANE hybrid prefill (`ops::AneMixer`):**
  - Offloads **100%** of `mixer.inputProjection` and `mixer.outputProjection` across all layers to the Apple Neural Engine in scaled FP16 (`640 + 640 + 768 = 2048`-row ring, 5 independent `MTLSharedEvent` channels, ~212 MiB footprint, automatic GPU fallback).
  - Delivers **+26% to +32% faster cold prefill** (2K–8K) and **+14.4%** at 71.5K tokens while matching GPU top-1 predictions (`36/36` exact on `teacher-logits`).
- **Full serving stack:**
  - OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`) and Anthropic (`/v1/messages`) APIs with streaming, tool calls, JSON Schema output, reasoning effort controls, vision (images/PDFs), persistent disk prefix cache, and automatic memory release.
- **Opt-in experimental controls:**
  - Anchor-Exact MoE-Spec (`SPLASH_MOE_SPEC_BUDGET`, default `0` = exact).

---

## Verified Benchmarks (Apple M1 Max, 32-core GPU, 16-core ANE, 64 GB / 400 GB/s)

Measured on `MacBookPro18,4` (macOS 26.4 / 27.0) with **`Qwen4-35B-A3B`** (`RadixArk/Qwen4-35B-A3B-Dflash2` draft, `int8` KV & cached states, vision enabled, ANE mixer active):

### Decode Throughput

| Quantization | Context | Peak RAM | Plain Decode (no draft) | Drafted Decode (DFlash2) | Avg Acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Official `Q4_K_M`** | `128K` | `~24 GB` | **`52.5 tok/s`** (`18.21 ms` GPU) | **`102.1–116.1 tok/s`** *(peak `124.6`)* | `3.85–4.45 tok/cyc` |
| **Official `Q8_0`** | `32K` | `~39 GB` | — | **`103.9 tok/s`** *(peak `112.3`)* | `4.12 tok/cyc` |

- **vs. `llama.cpp` (same M1 Max, 4-task live suite):** Riptide v3 averages **`85.2 tok/s`** vs. `47.2 tok/s` for `llama.cpp` DFlash2/MTP (**`1.81×`** faster).
- **Published `llm-bench.io` run (`Q8_0`, 32K):** `88.9 tok/s` aggregate (`117.8 tok/s` Code Generation, `100.4 tok/s` Agent Workflow, `82.6 tok/s` Research & Analysis).
- **Multi-usage 16-task automated suite (`Q4_K_M`, 7 domains):** **16/16 pass (98.8% score)**, **`112.4 tok/s` avg** (`149.5 tok/s` code, `170.8 tok/s` structured JSON).

### Hybrid GPU + ANE Prefill & Prefix Cache (`Q4_K_M`)

| Prompt Length | Cold Prefill (ANE+GPU) | Cold TTFT | Warm Cache TTFT | Warm Speedup |
| ---: | ---: | ---: | ---: | ---: |
| `614 tok` | `906 tok/s` | `0.68 s` | — | — |
| `2,074 tok` | **`1,171 tok/s`** | `1.77 s` | `133.8 ms` | `13.2×` |
| `8,011 tok` | **`974 tok/s`** | `8.23 s` | **`87.5 ms`** | **`94.1×`** |
| `30,902 tok` | **`886 tok/s`** | `34.89 s` | **`143.0 ms`** | **`244.0×`** |
| `71,530 tok` | **`681 tok/s`** | `105.0 s` | — | — |

### Engine Optimization Progression (`decode-profile`, B=1, 2K ctx, `Q4_K_M`)

| Milestone Tag | Fused GPU Cycle | MoE Experts (40×) | Dispatches / Cycle |
| --- | ---: | ---: | ---: |
| `pre-decode-opt` (v1 + ANE mixer) | `36.32 ms` | `12.70 ms` | `1,109` |
| `v2-decode-opt` | `34.17 ms` | `12.70 ms` | `1,109` |
| `v3-decode-opt` | **`32.98 ms`** *(−9.2%)* | **`10.65 ms`** *(−16.1%)* | **`1,028`** *(−81)* |
| `v3.1-q80-opt` | + additive `Q8_0` MoE / HyperLow / NF=4 (`−3.10 ms/cycle`, `+11.9%` on `Q8_0`) | | |

---

## Requirements

- **Hardware:** Apple Silicon Mac (M1 / M2 / M3 / M4 / M5; Apple7/8 tuned by default).
- **OS:** macOS **26.4** or later (`MACOS_MIN_VERSION := 26.4`).
- **Toolchain:** Xcode Command Line Tools / Xcode with Metal 4.0 compiler (`xcrun -sdk macosx clang++`, `metal`, `metallib`).
- **Python:** Python 3.12, 3.13, or 3.14 (for the HTTP server, installer, and test scripts).

---

## Building from Source

```bash
# Build native engine binary (build/splash) and Metal libraries (build/splash.metallib, build/host-step.metallib)
make -j$(sysctl -n hw.ncpu)

# Clean all build artifacts
make clean
```

To also bootstrap the local `.venv` for the Python server and model installer:

```bash
make install-environment
```

---

## Serving Models

### Serve a Hub model

```bash
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
```

### Serve local GGUF / MLX files (offline)

```bash
./splash serve \
  --model local/qwen4-q4km \
  --model-dir /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  --draft-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --host 127.0.0.1 --port 18190 \
  --max-context 131072 \
  --kv-format int8 --cached-states int8 \
  --weights original --verify-rows auto \
  --persistent-cache --max-cache-disk 16G
```

### Supported Model Families

`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Qwen3.8-Flash-Next`, `Ornith-1.5-122B`, `Flint`, `Inkling-2-Mini`, and `Ternary-Bonsai-2/2.5` (GGUF 1–8 bit including UD mixed-precision & NVFP4, plus MLX 2–8 bit / MXFP4 / MXFP8 / NVFP4). See [docs/models.md](docs/models.md) for details.

### Runtime Environment Controls

| Variable | Default | Purpose |
| --- | --- | --- |
| `SPLASH_DISABLE_ANE_MIXER` | `0` | Set to `1` to disable the 3-step ANE mixer prefill offload and stay GPU-only. |
| `SPLASH_ANE_MIXER_NO_OUT` | `0` | Set to `1` to offload only mixer input projections to ANE (keep output projections on GPU). |
| `SPLASH_M1_KITANI_OPT` | `1` (auto on Apple7) | Toggle Apple7 direct-read Kitani MoE kernels. |
| `SPLASH_M1_PAIR_Q4K` | `1` (auto on Apple7) | Toggle fused gate/up pair Q4_K expert shaders. |
| `SPLASH_M1_SHUFFLE_Q4K` | `1` (auto on Apple7) | Toggle SIMD-shuffled Q4_K expert shaders. |
| `SPLASH_Q80_MOE` | `1` (auto on Apple7) | Toggle Apple7 Q8_0 Kitani MoE kernels. |
| `SPLASH_Q80_LT16F` | `1` (auto on Apple7) | Toggle fused `HyperLow + Table16F` Q8_0 down projection. |
| `SPLASH_Q80_NF4` | `1` (auto on Apple7) | Toggle 32-col/sg (`NF=4`) Q8_0 LM head kernel. |
| `SPLASH_MOE_SPEC_BUDGET` | `0` *(exact)* | Opt-in Anchor-Exact MoE-Spec budget (`0` = 100% exact routing). |

---

## Testing, Verification & Benchmarking

```bash
# Full validation gate (source checks, CPU/Metal tests, sanitizers, Python, app)
make check

# Core test suites
make test-engine-cpu
make test-engine-metal
make test-python

# Key native microbenchmarks & parity oracles
make -j$(sysctl -n hw.ncpu) \
  build/engine-tests/decode-profile \
  build/engine-tests/teacher-logits \
  build/engine-tests/gguf-moe-benchmark \
  build/engine-tests/gguf-projection-benchmark

# Example: verify Kitani MoE kernel numerical parity
build/engine-tests/gguf-moe-benchmark build/splash.metallib kitani-check 35b 4 q4k q6k q4k

# Example: profile decode cycle latency (plain vs. drafted + per-kernel attribution)
build/engine-tests/decode-profile --model <prepared-model-dir> --plain 1
build/engine-tests/decode-profile --model <prepared-model-dir> --attribute on
```

---

## Repository Layout

```text
riptide/
├── runtime/
│   ├── metal/
│   │   ├── abi/                  # Host <-> Metal shader ABI structs
│   │   └── kernels/
│   │       ├── common/           # Shared Metal templates (GGUF MMA, SGF attention, quant formats)
│   │       ├── decode/           # Decode kernels (SG matrix, GDN, draft, sampling)
│   │       ├── prefill/          # Prefill kernels (ANE mixer/FFN pack/unpack, GDN, INT8)
│   │       └── shared/           # Shared kernels (MoE, hyper-connection, block indexer, vision)
│   ├── ane/                      # Private Apple Neural Engine program & MTLSharedEvent handoff
│   ├── ops/                      # C++ operator dispatch & kernel selection (MoE, LinearGguf, AneMixer, ...)
│   ├── model/                    # Model targets (Qwen4Exp, Qwen3.8, Inkling2, Flint, DFlashDraft, Runtime)
│   └── engine/                   # Scheduler, KV pool, prefix/SSD cache, memory governor, IPC protocol
├── server/                       # Python OpenAI & Anthropic HTTP server
├── install/                      # Model preparation & Hub download pipeline
├── dev/
│   ├── benchmarks/               # decode-profile, teacher-logits, gguf-moe/projection benchmarks
│   ├── tests/                    # C++/ObjC++/Metal unit & oracle tests + Python server tests
│   └── tools/                    # Build config/identity tools & kitani_metal_source.py codegen
├── app/                          # macOS desktop wrapper
├── docs/                         # Detailed internals, API, server, model, and validation docs
├── KITANI-M1.md                  # Technical notes on the Apple7 Kitani Q4_K shader design
├── AGENTS.md                     # Engineering invariants & playbook for AI coding agents
└── Makefile                      # Native C++20 + Metal 4.0 build system
```

---

## Documentation

- [AGENTS.md](AGENTS.md) — Engineering invariants, Apple7 optimization playbook, and verification workflow.
- [KITANI-M1.md](KITANI-M1.md) — Original Apple7 Kitani Q4_K shader architecture notes.
- [docs/README.md](docs/README.md) — Upstream Splash documentation index ([internals](docs/internals.md), [API](docs/api.md), [server](docs/server.md), [models](docs/models.md), [quants](docs/quants.md), [validation](docs/validate.md)).

---

## License

Licensed under the [Apache License 2.0](LICENSE). GGUF kernels include MIT-licensed material derived from `llama.cpp`; see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights retain their respective licenses.
