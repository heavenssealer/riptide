#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Linear.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// Lossless FP16 Neural Engine offload for hybrid GDN/Attention MoE mixer
// projections (Qwen4-35B-A3B and compatible layouts) using a 3-step pipelined
// ring over 3 sub-chunks (e.g. 640 + 640 + 768 = 2048 rows):
// - Runs 100% of each layer's quantized mixer input projection
//   (gdn-qkv|gdn-z = 12288x2048, attn-q|attn-k|attn-v = 9216x2048) on ANE
//   in FP16 with exact power-of-two per-row activation and per-channel weight
//   scaling (~0.14% RMS vs GPU, zero Hadamard rotation, zero int8 error).
// - Runs 100% of each layer's mixer output projection (2048x4096) on ANE in
//   a second program, overlapped completely behind GPU MoE + GDN/Attention
//   (120 in-flight evals per program <= 127 across 40 layers x 3 steps).
class AneMixer final {
public:
  static constexpr uint32_t kSteps = 3;
  static constexpr uint32_t kMinFunctionRows = 256;
  static constexpr uint32_t kMaxFunctionRows = 768;
  static constexpr uint32_t kFunctionStep = 128;
  static constexpr uint32_t kMinimumRows = kSteps * kMinFunctionRows; // 768
  static constexpr uint32_t kMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET; // 2048
  static constexpr uint32_t kMostInFlight = 127;

  struct LayerSpec final {
    bool isAttention = false;
    const Projection *inputProjection = nullptr;
    const Projection *outputProjection = nullptr;
  };

  AneMixer(metal::MetalBackend &backend, const Linear &linear, std::span<const LayerSpec> layers,
           std::function<bool()> interrupted = {}, bool offloadOutput = true);
  AneMixer(const AneMixer &) = delete;
  AneMixer &operator=(const AneMixer &) = delete;

  // Returns null if `layers` is supported, otherwise a short reason string.
  [[nodiscard]] static const char *unsupported(std::span<const LayerSpec> layers);

  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] bool retired() const;
  [[nodiscard]] std::string reason() const;
  [[nodiscard]] bool offloadsOutput() const noexcept { return offloadOutput_; }

  // Whether AneMixer accelerates a prefill command of `totalRows` rows.
  [[nodiscard]] bool splits(uint32_t totalRows) const;
  // Exact 3-step partition of `totalRows` in [kMinimumRows, kMaximumRows]
  // where each step lies in [kMinFunctionRows, kMaxFunctionRows].
  [[nodiscard]] std::array<uint32_t, kSteps> stepRows(uint32_t totalRows) const;

  // Verifies ANE FP16 accuracy against GPU alone on a GDN layer and an
  // attention layer (both inputProjection and outputProjection).
  // Returns the maximum relative RMS error across checked projections.
  [[nodiscard]] double verify(const Linear &linear);

  // Lifecycle per prefill command (mirrors AneFfn).
  bool begin();

  // Stages layer `layer`'s quantized inputProjection or outputProjection
  // weights (transposed FP16) into double-buffer slot `layer & 1`.
  void stageLayerIn(metal::CommandGraph &graph, uint32_t layer) const;
  void stageLayerOut(metal::CommandGraph &graph, uint32_t layer) const;

  // Input projection pipeline (3 IO slots: 0, 1, 2).
  void packInput(metal::CommandGraph &graph, uint32_t slot, const metal::MetalBuffer &normalized, uint32_t rows) const;
  void launchInput(metal::CommandGraph &graph, uint32_t layer, uint32_t slot, uint32_t rows);
  void joinInput(metal::CommandGraph &graph, uint32_t layer, uint32_t slot, const metal::MetalBuffer &normalized,
                 const metal::MetalBuffer &packedDst, uint32_t dstStride, const Linear &linear, uint32_t rows);

  // Output projection pipeline (2 IO slots: 0, 1). When `!offloadOutput_`,
  // packOutput/launchOutput are no-ops and joinOutput runs GPU origOutput.
  void packOutput(metal::CommandGraph &graph, uint32_t outSlot, const metal::MetalBuffer &hiddenIn, uint32_t rows) const;
  void launchOutput(metal::CommandGraph &graph, uint32_t layer, uint32_t outSlot, uint32_t rows);
  void joinOutput(metal::CommandGraph &graph, uint32_t layer, uint32_t outSlot, const metal::MetalBuffer &hiddenIn,
                  const metal::MetalBuffer &branchDst, const Linear &linear, const LinearScratch &scratch,
                  uint32_t rows);

  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});

  [[nodiscard]] bool release();
  void restore() noexcept;

private:
  struct QuantSegmentRef final {
    std::array<metal::MetalBuffer, 3> buffers;
    uint32_t groups = 0;
    uint32_t format = 0;
    uint32_t outputSize = 0;
    uint32_t columnOffset = 0;
  };

  struct LayerData final {
    bool isAttention = false;
    uint32_t inputAneCols = 0;
    uint32_t inputTotalCols = 0;
    std::vector<QuantSegmentRef> inputAneSegments;
    std::vector<QuantizedSegment> inputFloatTails;
    QuantSegmentRef outputAneSegment;
    const Projection *origInput = nullptr;
    const Projection *origOutput = nullptr;
  };

  struct PendingJob final {
    uint64_t ready = 0;
    uint64_t done = 0;
    bool isOut = false;
    bool isAttention = false;
    uint32_t fnIndex = 0;
    uint32_t slot = 0;
    uint32_t weightSet = 0;
  };

  [[nodiscard]] uint32_t functionIndex(uint32_t rows) const;
  [[nodiscard]] metal::MetalBuffer inputWeightScales(uint32_t layer) const;
  [[nodiscard]] metal::MetalBuffer outputWeightScales(uint32_t layer) const;

  metal::MetalBackend &backend_;
  uint32_t hiddenSize_ = 0;
  uint32_t attentionWidth_ = 0;
  uint32_t gdnAneCols_ = 0;
  uint32_t attnAneCols_ = 0;
  uint32_t maxInputAneCols_ = 0;
  bool offloadOutput_ = false;
  uint64_t allocatedBytes_ = 0;

  std::vector<LayerData> layers_;
  std::vector<uint32_t> functionRows_;

  // Input projection: 3 IO slots (one per step), 2 weight sets (layer & 1).
  std::array<ane::Surface, kSteps> xIn_;
  std::array<ane::Surface, 2> wIn_;
  std::array<ane::Surface, kSteps> yIn_;
  std::array<metal::MetalBuffer, kSteps> xInScales_;
  metal::MetalBuffer wInScales_;

  // Output projection: 2 IO slots (t & 1), 2 weight sets (layer & 1).
  std::array<ane::Surface, 2> xOut_;
  std::array<ane::Surface, 2> wOut_;
  std::array<ane::Surface, 2> yOut_;
  std::array<metal::MetalBuffer, 2> xOutScales_;
  metal::MetalBuffer wOutScales_;
  metal::MetalBuffer status_;

  std::unique_ptr<ane::Program> progIn_;
  std::unique_ptr<ane::Program> progOut_;
  // [fnIndex][slot][weightSet]
  std::vector<std::array<std::array<ane::Program::Binding, 2>, kSteps>> gdnBindings_;
  std::vector<std::array<std::array<ane::Program::Binding, 2>, kSteps>> attnBindings_;
  // [fnIndex][outSlot][weightSet]
  std::vector<std::array<std::array<ane::Program::Binding, 2>, 2>> outBindings_;

  // Five independent MTLSharedEvent handoffs — one per IO slot (3 input slots
  // + 2 output slots) — so at most one (ready -> done) evaluation is ever in
  // flight on any event and a later launch's ready signal can never jump past
  // an earlier evaluation's done value.
  std::array<std::unique_ptr<ane::Handoff>, kSteps> handoffIn_;
  std::array<std::unique_ptr<ane::Handoff>, 2> handoffOut_;
  bool loaded_ = true;
  bool active_ = false;
  std::array<uint64_t, kSteps> pendingInputDone_{0, 0, 0};
  std::array<uint64_t, 2> pendingOutputDone_{0, 0};
  std::vector<PendingJob> queuedJobs_;
};

} // namespace splash::ops
