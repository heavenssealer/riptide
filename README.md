# Riptide

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon%20(M1%2FM2%2FM3%2B)-black.svg)](#requirements)
[![macOS](https://img.shields.io/badge/macOS-26.4%2B-blue.svg)](#requirements)
[![Base](https://img.shields.io/badge/upstream-Splash%201.9.1--m1-58A6FF.svg)](THIRD_PARTY_NOTICES)

**High-throughput, 100% lossless local LLM inference engine for Apple Silicon — specialized for Apple7/Apple8 GPUs (M1/M2) with hybrid GPU + Apple Neural Engine execution.**

Riptide builds on [Inco's Splash `1.9.1`](https://github.com/incoai/splash) and the Apple7/8 community port [paperniuk/splash `1.9.1-m1`](https://github.com/paperniuk/splash). It combines **zero-TGEM Apple7 Metal 4.0 decode kernels**, **hybrid GPU + ANE prefill (`ops::AneMixer` & `ops::AneFfn`)**, **speculative decoding (DFlash2, Meta QAT INT4 draft, native `blk.40` MTP, and SAM suffix lookup)**, and a full **OpenAI / Anthropic-compatible HTTP server** — verified with zero accuracy regression across unit suites, `teacher-logits`, and over **1,000,000 tokens** of uncapped adversarial evaluation.

> **Upstream attribution:** Riptide is an Apache-2.0 derivative of [incoai/splash `1.9.1`](https://github.com/incoai/splash) and [paperniuk/splash `1.9.1-m1`](https://github.com/paperniuk/splash). See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

---

## Highlights (`Splash 1.9.1` + Apple7 M1 Max Edition)

- **Muse-Glimmer-1.5-30B (Dense INT4 `Q4_K` + Meta QAT INT4 Draft + ANE FFN):**
  - Zero-TGEM `q4ku` / `af4g64` `NF=4` decode kernels (`L=1..4`), zero-spill span streaming for fused residual+RMS & Table16 norms, and calibrated Apple7 ANE FFN prefill give-way.
  - **`74.8 ms/cycle`** fused GPU decode (**−15.6%** vs `88.6 ms` baseline), **`88–92 tok/s`** peak code decode (matching Mac Studio M5 Max Splash target), and **`176.7 tok/s`** cold prefill (**2.01×** vs `llama.cpp 1.2.0`).
  - **#1 overall intelligence** on the uncapped Hard Gauntlet v4: **`87.5 / 100`** (**7/8 perfect tasks**, up to `107K` context) in only **`20.5 GB` RAM**.
- **Qwen4-35B-A3B (`Q4_K_M` & `Q8_0` + DFlash2 + `blk.40` MTP + ANE Mixer):**
  - Vectorized `float4`/`bfloat4` hyper-norm streaming, fused `HyperLowTable16F` (`_lt16f`) extended to `L=1..4` (**−81 dispatches/cycle** at `B2..B4`), `gguf_float_few_` for small-row routers/QSA indexers, wide-grid `NF=4` gating (`>= 32768` cols), and Apple7 `precise::sincos` RoPE/QSA trigonometry (`4K..1M` tokens).
  - **`31.79 ms`** B1 fused GPU cycle (**−7.1%**, `79.7 tok/s` `decode-profile`), scaling to **`112.5 tok/s`** aggregate at `B=4` (`78.54 ms`), **`947.8 tok/s`** 256-row prefill, and **`1,171 tok/s`** 2K hybrid GPU+ANE cold prefill.
  - Uncapped Hard Gauntlet v4: **`85.3 / 100`** (**5/8 perfect**) at **`74.73 tok/s` sustained** across **`385,418` tokens** (peak **`104.4 tok/s`**).
  - Fixed native **`blk.40` MTP draft** (`Qwen4MtpDraft`): **6/6 prompts PASS** (`1.74–1.82 ms` steady GPU, up to `100%` acceptance on code).
- **Zero-regression verification:**
  - `engine` **583/583 PASS** · `kernel-selection` **8417/8417 PASS** · `qwen4-kernels` **PASS (0 failures, 4K–1M QSA/PLE/HyperConn)** · `muse-glimmer-target` (`MTL_SHADER_VALIDATION=1` + `bitwise`) **PASS** · `teacher-logits` **`top1_agree = 1.0000`** (`KL = 8.6e-5`).

---

## Verified Benchmarks (Apple M1 Max, 32-core GPU, 16-core ANE, 64 GB / 400 GB/s)

Measured on `MacBookPro18,4` (macOS 26.4 / 27.x). All raw machine-verifiable JSON traces are versioned in [`benchmarks/`](benchmarks/README.md).

### 1. Muse-Glimmer-1.5-30B — Riptide vs `llama.cpp 1.2.0`

![Muse-Glimmer-1.5-30B Benchmarks on Apple M1 Max](docs/assets/muse_glimmer_m1max_benchmarks.png)

| Workload / Metric | `llama.cpp 1.2.0` | **Riptide `main` (Apple7 + INT4 Draft + ANE)** | Speedup / Gain |
| --- | ---: | ---: | ---: |
| **Plain decode (no draft)** | `9.1 tok/s` | — | — |
| **Peak Code Decode (DFlash-2 / INT4 draft)** | `24.9 tok/s` | **`88–92 tok/s`** *(2.29×–3.6×)* | Matches M5 Max `90 tok/s` target |
| **Hard Gauntlet `medium` (32K ctx, agg)** | `16.65 tok/s` (`76.0/100`) | **`32.74 tok/s`** (`85.0/100`) | **`1.97×`** faster, `+9.0` pts |
| **Hard Gauntlet `xhigh` uncapped (107K ctx, agg)** | — | **`25.47 tok/s`** (**`87.5/100`**, **7/8 perfect**) | **288,056 tok**, `0` timeouts |
| **Cold Prefill (ANE FFN active)** | `88.0 tok/s` | **`176.7 tok/s`** | **`2.01×`** faster |
| **Fused GPU Cycle (`decode-profile`, B=1)** | — | **`74.8 ms`** *(vs `88.6 ms` 1.9.0 base)* | **`−15.6%`** GPU latency |
| **Numerical Parity (`teacher-logits` / target)** | Reference | **`top1_agree = 1.0000` (26/26)**, `KL 3.5e-5..1.28e-4` | **Lossless** |

---

### 2. Qwen4-35B-A3B (`Q4_K_M`) — Multi-Lane Decode, Prefill & Uncapped Scaling

![Qwen4-35B-A3B Benchmarks on Apple M1 Max](docs/assets/qwen4_m1max_benchmarks.png)

| Lanes (`decode-profile`, `int8` KV, `fp32` state) | Before (`6a3070d7`) | **Riptide `main` (`a2009acb`)** | Delta | Aggregate Throughput |
| --- | ---: | ---: | ---: | ---: |
| **B=1** (single lane) | `34.21 ms` | **`31.79 ms`** | **`−7.1%`** | **`79.7 tok/s`** *(live peak `104.4 tok/s`)* |
| **B=2** (2 concurrent lanes) | `51.34 ms` | **`48.75 ms`** | **`−5.0%`** | **`97.8 tok/s`** |
| **B=3** (3 concurrent lanes) | `67.01 ms` | **`64.53 ms`** | **`−3.7%`** | **`102.4 tok/s`** |
| **B=4** (4 concurrent lanes) | `80.39 ms` | **`78.54 ms`** | **`−2.3%`** | **`112.5 tok/s`** |
| **Prefill (256 rows, `decode-profile`)** | `283.25 ms` (`903.8 tok/s`) | **`269.42 ms` (`947.8 tok/s`)** | **`−4.9%`** | **`1,171 tok/s`** *(2K cold ANE+GPU)* |

---

### 3. Hard Intelligence Gauntlet v4 (`H1–H8`, 100% Uncapped, 131K Context)

All three local frontier models were evaluated strictly sequentially with **zero thinking-token caps**, **zero draft restrictions**, native reasoning effort, `131K` context, and a `1h30` (`5400s`) hard per-task ceiling. Every single task (**24/24**) completed naturally (`stop=stop`), generating **`1,002,242` total tokens**.

![Hard Intelligence Gauntlet v4 3-Way Comparison](docs/assets/hard_gauntlet_v4_3way.png)

| Model & Engine | Wired RAM | Mean Score | Perfect Tasks | Sustained Agg tok/s | Peak Live tok/s | Verified Peak / B4 | Total Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Muse-Glimmer-1.5-30B** · **Riptide `main`** (`INT4 draft + ANE`) | **`20.5 GB`** | **`87.50 / 100`** | **`7 / 8`** | `25.47 tok/s` | `30.87 tok/s` | **`88–92 tok/s`** *(code)* | `288,056` *(max 106K)* |
| **Mistral 5 Nano 95B-A7B** · `ds4-mistral5` Pass 8 (`SoA Q8_0`) | `51.6 GB` | **`85.50 / 100`** | **`6 / 8`** | `28.37 tok/s` | `35.86 tok/s` | **`53.65 tok/s`** *(sampled)* | `328,768` *(max 79K)* |
| **Qwen4-35B-A3B (`Q4_K_M`)** · **Riptide `main`** (`DFlash2 + ANE`) | **`24.0 GB`** | **`85.31 / 100`** | **`5 / 8`** | **`74.73 tok/s`** | **`104.40 tok/s`** | **`112.5 tok/s`** *(B4)* | **`385,418`** *(max 92K)* |

#### Per-Task Breakdown (`H1–H8`, Uncapped v4)

| Task | Domain | Muse-Glimmer 30B (Riptide) | Qwen4-35B-A3B (Riptide) | Mistral 5 Nano 95B (ds4 Pass 8) |
| --- | --- | ---: | ---: | ---: |
| **H1** | 4-Service Incident Forensics & Ledger | **100** (`27.7 t/s`) | **100** (`104.4 t/s`) | **100** (`35.9 t/s`) |
| **H2** | C11 Compiler + Bytecode VM (18 tests) | 0 (`26.3 t/s`, 50K tok) | 0 (`78.8 t/s`, 77K tok) | 0 (`25.8 t/s`, 74K tok) |
| **H3** | Cryptanalysis (CBC + LCG + ECDSA) | **100** (`24.3 t/s`) | **100** (`75.0 t/s`) | **100** (`26.3 t/s`) |
| **H4** | Hard Algorithms (MCMF + NFA + Sheet) | **100** (`23.7 t/s`) | 95 (`67.3 t/s`) | **100** (`26.7 t/s`) |
| **H5** | 7-Bug Raft + WAL + Jepsen Audit | **100** (`21.5 t/s`) | 87.5 (`59.7 t/s`) | **100** (`31.5 t/s`) |
| **H6** | C2 Beacon Reverse Eng. + CRC16 + Suricata | **100** (`27.0 t/s`, 106K tok) | **100** (`77.0 t/s`, 92K tok) | 84 (`31.9 t/s`, 79K tok) |
| **H7** | Formal Math & Queueing (Markov/KKT/CRT) | **100** (`30.9 t/s`) | **100** (`91.1 t/s`) | **100** (`27.0 t/s`) |
| **H8** | Bi-Temporal Multi-Currency Audit SQL | **100** (`26.0 t/s`) | **100** (`74.8 t/s`) | **100** (`25.2 t/s`) |

---

### 4. Apple M1 Max (64 GB) Intelligence × Speed × RAM Pareto Frontier

![Apple M1 Max Pareto Frontier](docs/assets/m1max_pareto_frontier.png)

Riptide dominates both ends of the 64 GB Apple Silicon Pareto frontier in under 25 GB of unified RAM:
- **Peak local intelligence:** `Muse-Glimmer-1.5-30B` (**`87.5/100`**, 7/8 perfect, `20.5 GB` RAM — beats 95B `51.6 GB` Mistral 5 Nano by `+2.0` pts while using `2.5×` less RAM).
- **Peak speed at frontier intelligence:** `Qwen4-35B-A3B` (**`85.3/100`**, **`74.7 tok/s`** sustained over 385K tokens, `24 GB` RAM — **`2.6×–2.9×` faster** than both 30B dense and 95B MoE while sitting within `0.19` pts of Mistral 5 Nano).

---

## Requirements

- **Hardware:** Apple Silicon Mac (M1 / M2 / M3 / M4 / M5; tuned for Apple7/Apple8 by default).
- **OS:** macOS **26.4** or later (`MACOS_MIN_VERSION := 26.4`).
- **Toolchain:** Xcode / Command Line Tools with Metal 4.0 compiler (`clang++`, `metal`, `metallib`).
- **Python:** Python 3.12+ (for the HTTP server, model installer, and test suite).

---

## Building from Source

```bash
# Build native engine binary (build/splash) and Metal libraries (build/splash.metallib, build/host-step.metallib)
make -j$(sysctl -n hw.ncpu)

# If using a mounted MetalToolchain cryptex explicitly:
# make -j$(sysctl -n hw.ncpu) METAL="/path/to/metal" METALLIB="/path/to/metallib"

# Clean build artifacts
make clean
```

To bootstrap the local Python environment for the HTTP server:

```bash
make install-environment
```

---

## Serving Models

### Parameterized Launcher Scripts

Zero-hardcoded-path templates are provided in [`examples/`](examples/):

```bash
# Qwen4-35B-A3B (4 lanes, 131K ctx, int8 KV, fp32 GDN state, 2G PLE RAM, persistent cache)
MODEL_DIR=/path/to/prepared-qwen4 ./examples/serve-qwen4.sh

# Muse-Glimmer-1.5-30B (Meta QAT INT4 draft + ANE FFN, 4 lanes, 131K ctx, int8 KV)
MODEL_DIR=/path/to/prepared-muse-glimmer ./examples/serve-muse-glimmer.sh
```

### Direct CLI (`./splash serve`)

```bash
# Serve directly from Hugging Face Hub
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M

# Serve local GGUF / MLX weights offline
./splash serve \
  --model local/qwen4-q4km \
  --model-dir /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  --draft-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --host 127.0.0.1 --port 18188 \
  --max-context 131072 \
  --kv-format int8 --cached-states int8 --state-format fp32 \
  --weights original --verify-rows auto \
  --persistent-cache --max-cache-disk 16G
```

### Supported Model Families

`Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Qwen3.8-Flash-Next`, `Ornith-1.5-122B`, `Flint`, `Inkling-2-Mini`, and `Ternary-Bonsai-2/2.5` (GGUF 1–8 bit including UD mixed-precision & NVFP4, plus MLX 2–8 bit / MXFP4 / MXFP8 / NVFP4). See [docs/models.md](docs/models.md).

### Runtime Environment Controls

| Variable | Default | Purpose |
| --- | --- | --- |
| `SPLASH_DISABLE_ANE_MIXER` | `0` | Set to `1` to disable the 3-step ANE mixer prefill offload (GPU-only). |
| `SPLASH_ANE_MIXER_NO_OUT` | `0` | Offload mixer input projections only (keep output projections on GPU). |
| `SPLASH_M1_KITANI_OPT` | `1` *(auto on Apple7)* | Toggle Apple7 direct-read MoE kernels (retained for backward compatibility). |
| `SPLASH_M1_PAIR_Q4K` | `1` *(auto on Apple7)* | Toggle fused gate/up pair `Q4_K` expert shaders. |
| `SPLASH_M1_SHUFFLE_Q4K` | `1` *(auto on Apple7)* | Toggle SIMD-shuffled `Q4_K` expert shaders. |
| `SPLASH_Q80_MOE` | `1` *(auto on Apple7)* | Toggle Apple7 `Q8_0` MoE kernels. |
| `SPLASH_Q80_LT16F` | `1` *(auto on Apple7)* | Toggle fused `HyperLow + Table16F` down projection (`L=1..4`). |
| `SPLASH_Q80_NF4` | `1` *(auto on Apple7)* | Toggle wide-grid 32-col/sg (`NF=4`) `Q8_0` LM head kernel. |
| `SPLASH_MOE_SPEC_BUDGET` | `0` *(exact)* | Opt-in Anchor-Exact MoE-Spec budget (`0` = 100% exact routing). |
| `SPLASH_SGF_KV` | `0` *(stock paged KV)* | Opt-in GPU-native Semantic Gravity Fields + Orbital Memory. |

---

## Testing, Verification & Benchmarking

```bash
# Full validation gate (source checks, CPU/Metal suites, Python)
make check

# Core engine & Metal verification suites
./build/engine-tests/engine
./build/engine-tests/kernel-selection dev/tests/engine/kernel_selection_golden.txt
./build/engine-tests/qwen4-kernels build/splash.metallib
MTL_SHADER_VALIDATION=1 ./build/engine-tests/muse-glimmer-target build/splash.metallib dev/tests/fixtures/muse-glimmer-target
./build/engine-tests/muse-glimmer-target build/splash.metallib dev/tests/fixtures/muse-glimmer-target bitwise

# Microbenchmarks & real-model parity oracles
make -j$(sysctl -n hw.ncpu) \
  build/engine-tests/decode-profile \
  build/engine-tests/teacher-logits \
  build/engine-tests/gguf-moe-benchmark \
  build/engine-tests/gguf-projection-benchmark

# Profile decode latency (positional prepared model directory)
build/engine-tests/decode-profile /path/to/prepared-model --kv-format int8 --state-format fp32 --attribute off
build/engine-tests/decode-profile /path/to/prepared-model --kv-format int8 --attribute on --plain 1

# Verify real-model top-1 agreement & KL vs GPU reference
build/engine-tests/teacher-logits /path/to/prepared-model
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
│   │       ├── decode/           # Decode kernels (SG matrix, GDN, draft, MTP, sampling)
│   │       ├── prefill/          # Prefill kernels (ANE mixer/FFN pack/unpack, GDN, INT8)
│   │       └── shared/           # Shared kernels (MoE, hyper-connection, block indexer, RoPE, vision)
│   ├── ane/                      # Private Apple Neural Engine program & MTLSharedEvent handoff
│   ├── ops/                      # C++ operator dispatch & kernel selection (MoE, LinearGguf, AneMixer, AneFfn)
│   ├── model/                    # Model targets (MuseGlimmer, Qwen4Exp, Qwen4MtpDraft, Qwen3.8, DFlashDraft)
│   └── engine/                   # Scheduler, KV pool, prefix/SSD cache, memory governor, IPC protocol
├── server/                       # Python OpenAI & Anthropic HTTP server
├── install/                      # Model preparation & Hub download pipeline
├── examples/                     # Zero-hardcoded-path launcher scripts (Qwen4 & Muse-Glimmer)
├── benchmarks/                   # Versioned Hard Intelligence Gauntlet v4 JSON artifacts & summaries
├── docs/
│   └── assets/                   # Publication-grade 300 DPI PNG benchmark charts
├── dev/
│   ├── benchmarks/               # decode-profile, teacher-logits, gguf-moe/projection benchmarks
│   ├── tests/                    # C++/ObjC++/Metal unit & oracle tests + Python server tests
│   └── tools/                    # Build config/identity tools & embed_metal_source.py codegen
├── AGENTS.md                     # Engineering invariants & Apple7 optimization playbook
└── Makefile                      # Native C++20 + Metal 4.0 build system
```

---

## Documentation

- [AGENTS.md](AGENTS.md) — Engineering invariants, Apple7 optimization playbook, and verification workflow.
- [benchmarks/README.md](benchmarks/README.md) — Hard Intelligence Gauntlet v4 methodology and raw JSON results.
- [docs/README.md](docs/README.md) — Detailed documentation index ([internals](docs/internals.md), [API](docs/api.md), [server](docs/server.md), [models](docs/models.md), [quants](docs/quants.md), [validation](docs/validate.md)).

---

## License

Licensed under the [Apache License 2.0](LICENSE). Derived from [Inco Splash](https://github.com/incoai/splash) and [paperniuk/splash](https://github.com/paperniuk/splash). GGUF kernels include MIT-licensed material derived from `llama.cpp`; see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights retain their respective licenses.
