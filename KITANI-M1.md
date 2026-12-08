# Kitani Q4_K_M on M1 Max

This local branch derives from [paperniuk/splash at 1.7.7-m1.1](https://github.com/paperniuk/splash/tree/1.7.7-m1.1), commit `2d651b943d362cbc868f6cc78fc65b82a49945f5`. The code uses Apache License 2.0. See `LICENSE` and `THIRD_PARTY_NOTICES`.

## Running the comparison

On this Mac, start a single foreground server in this checkout. Use `SPLASH_M1_KITANI_OPT=0 ./serve-kitani-m1` for the baseline and `SPLASH_M1_KITANI_OPT=1 ./serve-kitani-m1` for the experimental engine. Stop the server before switching arms. The local API listens on `127.0.0.1:18188/v1` and serves `local/kitani`, reusing the prepared GGUF, tokenizer and draft from the sibling `splash-trial` directory. Both arms use the same executable, 262144-token capacity, original target weights, full target verification, exact cached states and bf16 KV.

## Direct expert inputs

The quantization metadata in the local Kitani GGUF reports 41 Q4_K gate tensors and 41 Q4_K up tensors, each shaped 2048 × 512 × 256. A token routes to eight experts. The experimental decode path reads the bf16 hidden row from its original address through each expert’s route index. It removes the preceding separate gather into an expanded activation matrix. Gate and up still use Splash’s Metal column dot product or its eight-row matrix multiplication, selected by expert tile occupancy. Down projection and target verification use the upstream implementation.

The new route applies to 32-core Apple7, up to 16 decode rows, 256 experts, 2048-wide states, 512-wide expert projections, eight routes, resident experts, softcapped gates, no shared slices and matching Q4_K gate/up formats. In an instrumented cycle look for `moe_expert_gguf_mma_m8_gate_up_s0_softcap4_25_routed8` and compare the count of `moe_gather_rows`.

## Build on this Mac

The existing release houses the Metal shader libraries built for the pinned upstream tag. The V1 branch modifies native graph selection. The source build reuses those two libraries. From the root of this checkout run:

```sh
mkdir -p build
release=../splash-trial/release/splash-1.7.7-m1.1-arm64-macos26/engine
ln -sf "../$release/splash.metallib" build/splash.metallib
ln -sf "../$release/host-step.metallib" build/host-step.metallib
make -o build/splash.metallib -o build/host-step.metallib -j3 \
  build/splash build/engine-tests/decode-profile build/engine-tests/teacher-logits
```
