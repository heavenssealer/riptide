# AGENTS.md — Riptide Engineering Guide

Riptide is a high-performance Apple Silicon LLM inference engine (C++20 / Objective-C++ / Metal 4.0 / Apple Neural Engine / Python HTTP server), derived from [Inco Splash 1.9.1](https://github.com/incoai/splash) and [paperniuk/splash `1.9.1-m1`](https://github.com/paperniuk/splash) and specialized for **Apple7/Apple8 GPUs (M1/M2)** with hybrid GPU+ANE execution.

Read this file before modifying any kernel, runtime, scheduler, or server code.

---

## 1. Non-Negotiable Engineering Invariants

1. **Zero accuracy regression on default paths.**
   - Every default optimization must be **bit-exact** or verified within strict parity against the GPU reference (`teacher-logits` top-1 agreement = `1.0000`, `meanKL` negligible, `muse-glimmer-target` bitwise + `MTL_SHADER_VALIDATION=1` pass).
   - Any approximate or speculative routing/pruning technique (e.g., `SPLASH_MOE_SPEC_BUDGET`) **must** be opt-in behind an environment variable or flag and **default off (`0`)**.
2. **Zero compiler warnings.**
   - Both C++20 (`-std=c++20 -O3 -Wall -Wextra -Werror`) and Metal 4.0 (`-std=metal4.0 -O3 -Wall -Wextra -Werror`) compile with `-Werror` targeting `macOS 26.4+`. Do not silence warnings with broad pragmas; fix the root cause.
3. **Guard hardware-specific paths cleanly.**
   - Gate Apple7/Apple8-specific kernels and scheduling policies via `DeviceCapabilities` / `KernelSelection` so Apple9+ (M3/M4/M5) and all supported model families (`Qwen4-35B-A3B`, `Muse-Glimmer-1.5-30B`, `Qwen3.8`, `Qwen3.6`, `Inkling-2-Mini`, `Flint`, `Ornith`) continue to build and pass tests.
4. **Preserve automatic fallback & memory budgets.**
   - ANE offload paths (`ops::AneMixer`, `ops::AneFfn`) must degrade cleanly to GPU-only execution on error or when `SPLASH_DISABLE_ANE_MIXER=1` / `--disable-ane` is set.
   - Any change affecting buffer lifetimes, arenas, or route/KV allocations must pass `engine-memory-plan` and `model-configuration`.
5. **Measure before and after.**
   - Never keep an optimization on intuition alone. Every performance commit must cite before/after timings from `decode-profile` (or the relevant microbenchmark) and parity verification results.

---

## 2. Architecture & Code Map

| Area | Path | Notes |
| --- | --- | --- |
| **Metal ABI structs** | `runtime/metal/abi/` | Host ↔ shader contracts (`MoE.h`, `AneMixer.h`, `KernelABI.h`, `Sampling.h`, …). Editing any `.h` triggers AIR recompilation. |
| **Shared Metal templates** | `runtime/metal/kernels/common/` | `gguf_mma_tile.h`, `sparse_attention_sgf.h`, `quant_formats.h`, `moe_gguf_expert_tile.h`, `hyper_streams.h`. |
| **Decode kernels** | `runtime/metal/kernels/decode/` | `linear_gguf_sgmatrix.metal`, `draft.metal`, `gdn.metal`, `sampling.metal`, `mtp.metal`. |
| **Prefill kernels** | `runtime/metal/kernels/prefill/` | `ane_mixer.metal`, `ane_ffn.metal`, `gdn.metal`, `gguf_prefill_int8.metal`. |
| **Shared kernels** | `runtime/metal/kernels/shared/` | `moe.metal`, `moe_gguf_mma.metal`, `hyper_connection.metal`, `block_indexer.metal`, `gguf_float.metal`. |
| **ANE runtime** | `runtime/ane/` | Private ANE `Program.mm`, `IOSurface` + `MTLSharedEvent` `Handoff.mm`. |
| **C++ operators** | `runtime/ops/` | `MoE.cpp`, `LinearGguf.cpp`, `AneMixer.cpp`, `AneFfn.cpp`, `KernelSelection.cpp`, `ExecutionPlans.cpp`, `DraftAttention.cpp`, `GDN.cpp`. |
| **Model targets & loop** | `runtime/model/` | `Qwen4ExpTarget.cpp`, `Qwen4Steps.cpp`, `Qwen4MtpDraft.cpp`, `MuseGlimmerTarget.cpp`, `Runtime.cpp`, `DFlashDraft.cpp`, `VerifyBudget.cpp`. |
| **Engine & memory** | `runtime/engine/` | `Engine.cpp`, `Scheduler.cpp`, `MemoryPlan.cpp`, `KvPool.cpp`, `Cache.cpp`, `RuntimeResources.mm`. |
| **Embedded Metal source** | `dev/tools/embed_metal_source.py` | Expands `#include "metal/..."` headers into `build/mtp-kernel.inc` for runtime MSL 4 compilation. |
| **HTTP server** | `server/` | OpenAI + Anthropic compatible Python server. |
| **Benchmarks & tests** | `dev/benchmarks/`, `dev/tests/` | `decode_profile.mm`, `teacher_logits.mm`, `gguf_moe_benchmark.mm`, `gguf_projection_benchmark.mm`, `muse_glimmer_target_test.mm`, engine & Python test suites. |

---

## 3. Build, Test & Verification Workflow

### Build

```bash
# Full native build: build/splash + build/splash.metallib + build/host-step.metallib
make -j$(sysctl -n hw.ncpu)

# Targeted microbenchmarks & parity tools
make -j$(sysctl -n hw.ncpu) \
  build/engine-tests/decode-profile \
  build/engine-tests/teacher-logits \
  build/engine-tests/gguf-moe-benchmark \
  build/engine-tests/gguf-projection-benchmark
```

### Required Verification Gates (match scope of change)

- **Always after C++ / Metal edits:**
  ```bash
  make test-engine-cpu
  make test-engine-metal
  ```
- **MoE / GGUF / Muse / Qwen4 kernel edits:**
  ```bash
  build/engine-tests/gguf-moe-benchmark build/splash.metallib kitani-check 35b 4 q4k q6k q4k
  MTL_SHADER_VALIDATION=1 build/engine-tests/muse-glimmer-target build/splash.metallib
  build/engine-tests/muse-glimmer-target build/splash.metallib bitwise
  build/engine-tests/qwen4-kernels build/splash.metallib
  ```
- **Prefill / Decode / ANE / Attention edits (real-model parity + timing):**
  - Run `build/engine-tests/teacher-logits` across multiple windows (e.g., `1032`, `2056`, `8200`) and verify `top1_agree == 1.0` and low `meanKL` vs. GPU reference.
  - Run `build/engine-tests/decode-profile <prepared-dir> --attribute on` (and `--plain 1` for non-drafted baseline) to verify both per-kernel latency and speculative `tokens/cycle`.
- **Server / Python edits:**
  ```bash
  make test-python
  ```
- **Full pre-merge / pre-release check:**
  ```bash
  make check
  ```

---

## 4. Apple7 (M1 Max) Optimization Playbook & Known Pitfalls

Hard-won hardware findings — consult these before proposing kernel changes:

- **Register pressure & TGEM dominate Apple7 occupancy:**
  - M1 Max (Apple7, 32 GPU cores, 400 GB/s unified memory) spills registers aggressively when per-thread arrays grow or when threadgroup memory (TGEM) is large.
  - Prefer **0-TGEM factored FP16-subnormal decoding**, `float4`/`bfloat4` vectorized hyper-norm streaming, zero-TGEM `q4ku`/`af4g64` `NF=4` decode kernels (`L=1..4`), and reusing existing `coefs` TGEM when fusing epilogues (`HyperLow + Table16F` for `L=1..4`).
  - Gate 64-thread threadgroup-coef `NF=4` (`Q4_K`/`Q6_K`/`Q8_0`) to wide grids (`outputSize >= 32768`, LM heads) so narrow projection grids keep full 128-thread `4-SG/TG` occupancy.
- **Do NOT use GPU `half×half` MMA on Apple7 decode:**
  - Directly benchmarked at **+11% to +13% slower** on M1 Max than factored register paths.
- **Keep shared-expert tiles scheduled first:**
  - Heavy 8-row shared-expert tiles must launch first within the resident tile range to avoid 16-TG tail stalls across 32 cores.
- **Keep MoE router scores & weights in FP32 (`moe.metal`):**
  - On real 35B router rows, BF16-rounded scores diverge top-8 selection on 12–15% of rows (`fp32` diverges `<= 0.0024%`), and BF16 weights degrade combine precision.
- **ANE pipelining (`ops::AneMixer` & `ops::AneFfn`):**
  - Uses power-of-two scaled FP16 (mode 3, no Hadamard rotation or INT8 requantization; `~0.14%` RMS vs. GPU).
  - Keep **5 independent `MTLSharedEvent` channels** across the 3-step ring (`640 + 640 + 768 = 2048` rows, `<= 127` in-flight evaluations per program) — sharing events across stages causes race conditions and logit drift.
  - When debugging ANE numerical drift, isolate chunking vs. ANE arithmetic first (`SPLASH_DISABLE_ANE_MIXER=1`, `SPLASH_ANE_MIXER_NO_OUT=1`).
- **Draft acceptance coupling:**
  - Any modification that perturbs target logits (even slightly) can change `DFlash2` or Muse Meta QAT INT4 draft acceptance (`tokens/cycle`), which directly dominates wall-clock tok/s. Always check `tokens/cycle` alongside raw GPU cycle ms.

---

## 5. Runtime Environment Variables (`runtime/`)

- `SPLASH_DISABLE_ANE_MIXER` — Disable 3-step ANE mixer prefill offload.
- `SPLASH_ANE_MIXER_NO_OUT` — Offload mixer input projections only (keep output projections on GPU).
- `SPLASH_M1_KITANI_OPT`, `SPLASH_M1_PAIR_Q4K`, `SPLASH_M1_SHUFFLE_Q4K` — Apple7 Q4_K/Q6_K direct-read MoE toggles (auto-enabled on Apple7; retained for compatibility).
- `SPLASH_Q80_MOE`, `SPLASH_Q80_LT16F`, `SPLASH_Q80_NF4` — Apple7 Q8_0 MoE, fused HyperLow, and NF=4 LM head toggles.
- `SPLASH_MOE_SPEC_BUDGET` — Opt-in Anchor-Exact MoE-Spec budget (`0` = exact routing, default).
- `SPLASH_SGF_KV` — Opt-in GPU-native Semantic Gravity Fields (`0` = stock paged KV, default; `1` = bounded O(1) pre-RoPE Metal gist field + frame RoPE + Tier-2 Orbital Memory). Optional tuning: `SPLASH_SGF_WELLS` (`1024`), `SPLASH_SGF_WINDOW` (`512`), `SPLASH_SGF_RECALL` (`256`), `SPLASH_SGF_ANCHOR` (`128`), `SPLASH_SGF_ABSORB_BATCH` (`1024`), `SPLASH_SGF_MASS_BIAS` (`1.0`), `SPLASH_SGF_DISK_DIR`.
- `SPLASH_ENGINE_STOPPED_BY_PARENT` — Internal lifecycle signal from parent server process.

---

## 6. Git & Build Hygiene

- **Never commit** `build/`, `.venv/`, `*.metallib`, model weights, logs, or temporary benchmark dumps (keep `.gitignore` clean).
- **Commit conventions:** Use conventional prefixes (`perf(moe):`, `perf(qwen4):`, `perf(muse):`, `feat(ane):`, `fix(runtime):`, `docs:`) and include measured timing deltas and parity status in the commit message.
