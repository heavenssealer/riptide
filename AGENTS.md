# AGENTS.md — Riptide Engineering Guide

Riptide is a high-performance Apple Silicon LLM inference engine (C++20 / Objective-C++ / Metal 4.0 / Apple Neural Engine / Python HTTP server), forked from Splash (`paperniuk/splash 1.7.7-m1.1`, upstream `incoai/splash`) and specialized for **Apple7/Apple8 GPUs (M1/M2)** with hybrid GPU+ANE execution.

Read this file before modifying any kernel, runtime, scheduler, or server code.

---

## 1. Non-Negotiable Engineering Invariants

1. **Zero accuracy regression on default paths.**
   - Every default optimization must be **bit-exact** or verified within strict parity against the GPU reference (`teacher-logits` top-1 agreement = `1.0000`, `meanKL` negligible, zero reasoning loops or truncation).
   - Any approximate or speculative routing/pruning technique (e.g., `SPLASH_MOE_SPEC_BUDGET`) **must** be opt-in behind an environment variable or flag and **default off (`0`)**.
2. **Zero compiler warnings.**
   - Both C++20 (`-std=c++20 -O3 -Wall -Wextra -Werror`) and Metal 4.0 (`-std=metal4.0 -O3 -Wall -Wextra -Werror`) compile with `-Werror` targeting `macOS 26.4+`. Do not silence warnings with broad pragmas; fix the root cause.
3. **Guard hardware-specific paths cleanly.**
   - Gate Apple7/Apple8-specific kernels and scheduling policies via `DeviceCapabilities` / `KernelSelection` so Apple9+ (M3/M4/M5) and all supported model families (`Qwen4-35B-A3B`, `Qwen3.8`, `Qwen3.6`, `Inkling-2-Mini`, `Flint`, `Ornith`) continue to build and pass tests.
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
| **Decode kernels** | `runtime/metal/kernels/decode/` | `linear_gguf_sgmatrix.metal`, `draft.metal`, `gdn.metal`, `sampling.metal`. |
| **Prefill kernels** | `runtime/metal/kernels/prefill/` | `ane_mixer.metal`, `ane_ffn.metal`, `gdn.metal`, `gguf_prefill_int8.metal`. |
| **Shared kernels** | `runtime/metal/kernels/shared/` | `moe.metal`, `moe_gguf_mma.metal`, `hyper_connection.metal`, `block_indexer.metal`, `gguf_float.metal`. |
| **ANE runtime** | `runtime/ane/` | Private ANE `Program.mm`, `IOSurface` + `MTLSharedEvent` `Handoff.mm`. |
| **C++ operators** | `runtime/ops/` | `MoE.cpp`, `LinearGguf.cpp`, `AneMixer.cpp`, `KernelSelection.cpp`, `ExecutionPlans.cpp`, `DraftAttention.cpp`, `GDN.cpp`. |
| **Model targets & loop** | `runtime/model/` | `Qwen4ExpTarget.cpp`, `Qwen4Steps.cpp`, `Runtime.cpp`, `DFlashDraft.cpp`, `VerifyBudget.cpp`, `LookupProposals.cpp`. |
| **Engine & memory** | `runtime/engine/` | `Engine.cpp`, `Scheduler.cpp`, `MemoryPlan.cpp`, `KvPool.cpp`, `Cache.cpp`, `RuntimeResources.mm`. |
| **Embedded Kitani source** | `dev/tools/kitani_metal_source.py` | Generates `build/kitani-kernel.inc` from `moe_gguf_mma.metal` + headers for `MetalBackend.mm`. Keep syntax valid for both AOT `.metallib` and embedded runtime compilation. |
| **HTTP server** | `server/` | OpenAI + Anthropic compatible Python server. |
| **Benchmarks & tests** | `dev/benchmarks/`, `dev/tests/` | `decode_profile.mm`, `teacher_logits.mm`, `gguf_moe_benchmark.mm`, `gguf_projection_benchmark.mm`, engine & Python test suites. |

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
- **MoE / GGUF kernel edits:**
  ```bash
  build/engine-tests/gguf-moe-benchmark build/splash.metallib kitani-check 35b 4 q4k q6k q4k
  ```
  Run `qwen4-kernels` and `gguf-projection-benchmark` when touching linear/LM-head/hyper-connection kernels.
- **Prefill / Decode / ANE / Attention edits (real-model parity + timing):**
  - Run `build/engine-tests/teacher-logits` across multiple windows (e.g., `1032`, `2056`, `8200`) and verify `top1_agree == 1.0` and low `meanKL` vs. GPU reference.
  - Run `build/engine-tests/decode-profile --model <prepared-dir> --attribute on` (and `--plain 1` for non-drafted baseline) to verify both per-kernel latency and DFlash2 `tokens/cycle`.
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

Hard-won hardware findings from v1 → v3.1 — consult these before proposing kernel changes:

- **Register pressure & TGEM dominate Apple7 occupancy:**
  - M1 Max (Apple7, 32 GPU cores, 400 GB/s unified memory) spills registers aggressively when per-thread arrays grow (`va[8]/vb[8]`, `queries[4][8]`) or when threadgroup memory (TGEM) is large.
  - Prefer **0-TGEM factored FP16-subnormal decoding** (`code * 2^-24`), hoisting `simd_shuffle_xor` out of K loops, keeping `live <= 8` in `gguf_float`, and reusing existing `coefs` TGEM when fusing epilogues (`HyperLow + Table16F`).
- **Do NOT use GPU `half×half` MMA on Apple7:**
  - Directly benchmarked at **+11% to +13% slower** on M1 Max than existing paths.
- **Keep shared-expert tiles scheduled first:**
  - Heavy 8-row shared-expert tiles must launch first within the resident tile range to avoid 16-TG tail stalls across 32 cores.
- **Keep MoE router scores & weights in FP32 (`moe.metal`):**
  - On real 35B router rows, BF16-rounded scores diverge top-8 selection on 12–15% of rows (`fp32` diverges `<= 0.0024%`), and BF16 weights degrade combine precision.
- **ANE pipelining (`ops::AneMixer`):**
  - Uses power-of-two scaled FP16 (mode 3, no Hadamard rotation or INT8 requantization; `~0.14%` RMS vs. GPU).
  - Keep **5 independent `MTLSharedEvent` channels** across the 3-step ring (`640 + 640 + 768 = 2048` rows, `<= 127` in-flight evaluations per program) — sharing events across stages causes subtle race conditions and logit drift.
  - When debugging ANE numerical drift, isolate chunking vs. ANE arithmetic first (`SPLASH_DISABLE_ANE_MIXER=1`, `SPLASH_ANE_MIXER_NO_OUT=1`).
- **DFlash2 coupling:**
  - Any modification that perturbs target logits (even slightly) can change `RadixArk/Qwen4-35B-A3B-Dflash2` acceptance (`tokens/cycle`), which directly dominates wall-clock tok/s. Always check `tokens/cycle` alongside raw GPU cycle ms.

---

## 5. Runtime Environment Variables (`runtime/`)

- `SPLASH_DISABLE_ANE_MIXER` — Disable 3-step ANE mixer prefill offload.
- `SPLASH_ANE_MIXER_NO_OUT` — Offload mixer input projections only (keep output projections on GPU).
- `SPLASH_M1_KITANI_OPT`, `SPLASH_M1_PAIR_Q4K`, `SPLASH_M1_SHUFFLE_Q4K` — Apple7 Q4_K/Q6_K Kitani MoE toggles.
- `SPLASH_Q80_MOE`, `SPLASH_Q80_LT16F`, `SPLASH_Q80_NF4` — Apple7 Q8_0 MoE, fused HyperLow, and NF=4 LM head toggles.
- `SPLASH_MOE_SPEC_BUDGET` — Opt-in Anchor-Exact MoE-Spec budget (`0` = exact routing, default).
- `SPLASH_SGF_KV` — Opt-in GPU-native Semantic Gravity Fields (`0` = stock paged KV, default; `1` = bounded O(1) pre-RoPE Metal gist field + frame RoPE + Tier-2 Orbital Memory). Optional tuning: `SPLASH_SGF_WELLS` (default `1024`), `SPLASH_SGF_WINDOW` (`512`), `SPLASH_SGF_RECALL` (`256`), `SPLASH_SGF_ANCHOR` (`128`), `SPLASH_SGF_ABSORB_BATCH` (`1024`), `SPLASH_SGF_MASS_BIAS` (`1.0`), `SPLASH_SGF_DISK_DIR`.
- `SPLASH_ENGINE_STOPPED_BY_PARENT` — Internal lifecycle signal from parent server process.

---

## 6. Git, Build Artifacts & Deployment Hygiene

- **Never commit** `build/`, `.venv/`, `*.metallib`, model weights, logs, or temporary benchmark dumps (keep `.gitignore` clean).
- **Commit conventions:** Use conventional prefixes (`perf(moe):`, `perf(q80):`, `feat(ane):`, `fix(runtime):`, `docs:`) and include measured timing deltas and parity status in the commit message.
- **Do not overwrite live deployment binaries blindly:** If deploying `build/splash` and `build/splash.metallib` to a live local server directory (e.g., `~/.local/share/omp-kitani/splash-opt/`), always create timestamped/labeled `.bak-*` backups first, verify `teacher-logits` + `engine-memory-plan`, and run a live smoke test after restart.
