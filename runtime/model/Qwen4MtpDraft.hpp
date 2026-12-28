#pragma once

// Native Qwen4 Multi-Token Prediction (blk.40 / nextn_predict_layers = 1)
// speculative draft head. Reuses target token_embd and output.weight (zero
// duplicate vocabulary RAM) and Riptide's existing Apple7 Metal HyperConnection,
// Linear, and Kitani MoE kernels over a lightweight private 1-layer BF16 KV ring.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Qwen4Exp.hpp"
#include "ops/ExecutionPlans.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace splash::model {

struct Qwen4MtpWeights final {
  metal::MetalBuffer image;
  ops::NormWeights enorm;
  ops::NormWeights hnorm;
  ops::Projection ehProj;
  Qwen4HyperWeights mixerHyper;
  QwenAttentionWeights attention;
  Qwen4HyperWeights ffnHyper;
  ops::BlockMoeWeights ffn;
  Qwen4HyperWeights headHyper;
  uint64_t residentBytes = 0;
};

class Qwen4MtpDraft final {
public:
  // Private 1-layer BF16 KV ring capacity per lane (2048 tokens = 4 MiB/lane).
  static constexpr uint32_t kRingTokens = 2048;
  // Max rows processed in one batched catch-up ingest pass (rows * 4 <= 128 keeps ehProj within decode linear bounds).
  static constexpr uint32_t kMaxIngestRows = 32;

  // Env mode for SPLASH_MTP_DRAFT:
  //   Disabled ("0"/"off"), Auto (default / "1"/"auto"), Force ("force"/"always").
  enum class Mode : uint8_t { Disabled, Auto, Force };
  [[nodiscard]] static Mode envMode() noexcept;

  // Loads blk.<layers>.nextn.* from GGUF path(s) when present and enabled.
  // Returns nullptr cleanly when absent or unsupported.
  [[nodiscard]] static std::unique_ptr<Qwen4MtpDraft>
  loadOptional(metal::MetalBackend &backend, const std::vector<std::filesystem::path> &ggufPaths,
               const Qwen4ExpLayout &layout, const ops::ExecutionPlans &operators, uint32_t lanes,
               gguf::Float16Weights float16Weights = gguf::Float16Weights::Published);

  ~Qwen4MtpDraft() = default;
  Qwen4MtpDraft(const Qwen4MtpDraft &) = delete;
  Qwen4MtpDraft &operator=(const Qwen4MtpDraft &) = delete;

  [[nodiscard]] uint64_t weightBytes() const noexcept { return weights_.residentBytes; }
  [[nodiscard]] const Qwen4MtpWeights &weights() const noexcept { return weights_; }
  [[nodiscard]] Mode mode() const noexcept { return mode_; }
  [[nodiscard]] bool hasHidden(uint32_t lane) const noexcept { return lanes_.at(lane).ringCount > 0; }

  // Resets a lane's MTP KV ring and deferred hidden/token queue (new request / cold reset).
  void resetLane(uint32_t lane);

  // GPU-side capture of trailing prefill rows into the lane's hidden ring (zero CPU sync).
  // Returns the number of rows scheduled for capture (capped at kMaxIngestRows).
  uint32_t addCapturePrefillSuffix(metal::CommandGraph &graph, uint32_t lane,
                                   const metal::MetalBuffer &prefillStreams, uint32_t srcRowFirst, uint32_t srcRows);
  void notePrefillSuffix(uint32_t lane, uint32_t capturedRows);

  // GPU-side capture after verify commit: reads lane_layout[batchLane] and retained_rows[batchLane]
  // directly on GPU and appends accepted rows into the lane's hidden ring.
  void addCaptureAfterVerify(metal::CommandGraph &graph, uint32_t stateLane, uint32_t batchLane,
                             const metal::MetalBuffer &targetStreams, const metal::MetalBuffer &laneLayout,
                             const metal::MetalBuffer &retainedRows, uint32_t maxRows);
  void noteAfterVerify(uint32_t stateLane, uint32_t retainedRowsCount);

  // Buffers in DecodeArena populated directly on GPU by mtp_write_verify_rows.
  struct VerifyWriteBuffers final {
    metal::MetalBuffer inputTokens;
    metal::MetalBuffer treeRows;
    metal::MetalBuffer verifySources;
    metal::MetalBuffer laneLayout;
    metal::MetalBuffer draftTreeSizes;
    metal::MetalBuffer draftTreeDraws;
    metal::MetalBuffer draftTreeScores;
  };

  // Flushes pending un-ingested (h_{t-1}, tok_t) pairs from the lane's hidden ring,
  // runs blk.40 + shared lm_head + argmax for (tailHidden, anchorToken), and writes
  // the 2-row verify chain [anchorToken, mtp_pred] directly into DecodeArena on GPU.
  // Returns the number of rows ingested into blk.40's KV ring (pass to noteMtpDrafted on commit).
  uint32_t addCatchUpDraftAndWriteVerify(metal::CommandGraph &graph, uint32_t stateLane, uint32_t anchorToken,
                                         std::span<const uint32_t> committedTokens,
                                         const ops::EmbeddingWeights &tokenEmbedding,
                                         const ops::Projection &logitsProjection,
                                         const metal::MetalBuffer &ropeInverseFrequencies, float ropeScale,
                                         const VerifyWriteBuffers &verifyOut);
  void noteMtpDrafted(uint32_t stateLane, uint32_t ingestedRows);

  // Adaptive dual-drafter decision & feedback per stateLane.
  [[nodiscard]] bool shouldUseMtp(uint32_t stateLane, bool allowAuto) const noexcept;
  void observeCycle(uint32_t stateLane, bool usedMtp, uint32_t retainedTokens, double wallMs,
                    std::span<const uint32_t> emittedTokens);

  // Standalone / test APIs (used by mtp-check):
  void addCaptureStreams(metal::CommandGraph &graph, uint32_t lane, const metal::MetalBuffer &targetStreams,
                         uint32_t rowFirst, uint32_t pathMask, uint32_t maxRows);
  void noteCaptured(uint32_t lane, std::span<const uint32_t> tokens);
  void addSetTailHidden(metal::CommandGraph &graph, uint32_t lane, const metal::MetalBuffer &targetStreams,
                        uint32_t sourceRow);
  void addForward(metal::CommandGraph &graph, uint32_t lane, uint32_t rows,
                  std::span<const uint32_t> tokenIds, const metal::MetalBuffer &hidden4s, bool hiddenIsFp32,
                  uint32_t startPos, bool computeArgmax, const ops::EmbeddingWeights &tokenEmbedding,
                  const ops::Projection &logitsProjection, const metal::MetalBuffer &ropeInverseFrequencies,
                  float ropeScale, bool reverseOrder = false);
  uint32_t addCatchUpAndDraft(metal::CommandGraph &graph, uint32_t lane, uint32_t anchorToken,
                              const ops::EmbeddingWeights &tokenEmbedding,
                              const ops::Projection &logitsProjection,
                              const metal::MetalBuffer &ropeInverseFrequencies, float ropeScale,
                              bool reverseOrder = false);
  void addSingleDraft(metal::CommandGraph &graph, uint32_t lane, uint32_t anchorToken,
                      const ops::EmbeddingWeights &tokenEmbedding, const ops::Projection &logitsProjection,
                      const metal::MetalBuffer &ropeInverseFrequencies, float ropeScale,
                      bool reverseOrder = false);
  void advanceKv(uint32_t lane, uint32_t committedRows);

  // Shared GPU/CPU buffer holding the 1-element uint32 argmax draft token from the last step.
  [[nodiscard]] const metal::MetalBuffer &draftTokenOut() const noexcept { return scratch_.outToken; }
  [[nodiscard]] uint32_t readDraftToken() const noexcept;
  [[nodiscard]] uint32_t laneKvLength(uint32_t lane) const noexcept { return lanes_.at(lane).kvLen; }
  [[nodiscard]] uint32_t laneKvWritePos(uint32_t lane) const noexcept { return lanes_.at(lane).kvWritePos; }
  [[nodiscard]] const metal::MetalBuffer &laneTailHidden(uint32_t lane) const noexcept {
    return lanes_.at(lane).tailHidden;
  }

  // Adaptive dual-drafter state per lane (tracks rolling DFlash2 vs MTP efficiency).
  struct DualState final {
    bool useMtp = false;
    float dflashAlEma = 4.5F;
    float dflashTpsEma = 110.0F;
    float mtpAlEma = 1.65F;
    float mtpTpsEma = 64.0F;
    uint32_t dflashCycles = 0;
    uint32_t lowStreak = 0;
    uint32_t mtpStepsSinceProbe = 0;
    uint32_t mtpProbeInterval = 24;
  };
  [[nodiscard]] DualState &dualState(uint32_t lane) noexcept { return lanes_.at(lane).dual; }
  [[nodiscard]] const DualState &dualState(uint32_t lane) const noexcept { return lanes_.at(lane).dual; }

private:
  struct LaneState final {
    metal::MetalBuffer kvK;            // bf16[kRingTokens, kvHeads, headDim]
    metal::MetalBuffer kvV;            // bf16[kRingTokens, kvHeads, headDim]
    metal::MetalBuffer deferredHidden; // bf16[kRingTokens, 4 * hidden]
    metal::MetalBuffer tailHidden;     // bf16[1, 4 * hidden] (for standalone mtp-check)
    std::vector<uint32_t> deferredTokens;
    uint32_t kvLen = 0;
    uint32_t kvWritePos = 0;
    uint32_t deferredWritePos = 0;
    uint64_t ringCount = 0;
    uint64_t kvIngested = 0;
    bool hasTailHidden = false;
    DualState dual{};
  };

  struct Scratch final {
    metal::MetalBuffer tokens;      // u32[kMaxIngestRows]
    metal::MetalBuffer positions;   // u32[kMaxIngestRows]
    metal::MetalBuffer ropeCos;     // f32[kMaxIngestRows, rotaryPairs]
    metal::MetalBuffer ropeSin;     // f32[kMaxIngestRows, rotaryPairs]
    metal::MetalBuffer embed;       // bf16[kMaxIngestRows, hidden]
    metal::MetalBuffer ehIn;        // bf16[kMaxIngestRows * 4, 2 * hidden]
    metal::MetalBuffer ehOut;       // bf16[kMaxIngestRows * 4, hidden]
    metal::MetalBuffer streams;     // f32[kMaxIngestRows, 4 * hidden]
    metal::MetalBuffer normalized;  // bf16[kMaxIngestRows, 4 * hidden]
    metal::MetalBuffer low;         // bf16[kMaxIngestRows, hyperRank]
    metal::MetalBuffer lowTable;    // f32/bf16 scratch for HyperLowTable16F
    metal::MetalBuffer lowSums;     // f32 sums
    metal::MetalBuffer gate;        // bf16[kMaxIngestRows, 4 * hidden]
    metal::MetalBuffer weights;     // f32[kMaxIngestRows, 4]
    metal::MetalBuffer hyperNormPartials; // f32 partials for streams hyper-norm
    metal::MetalBuffer hyperNormCounters; // u32 counters for streams hyper-norm
    metal::MetalBuffer mixed;       // bf16[kMaxIngestRows, hidden]
    metal::MetalBuffer qkv;         // bf16[kMaxIngestRows, packedFullWidth]
    metal::MetalBuffer queries;     // bf16[kMaxIngestRows, attentionWidth]
    metal::MetalBuffer attnOut;     // bf16[kMaxIngestRows, attentionWidth]
    metal::MetalBuffer branch;      // bf16[kMaxIngestRows, hidden]
    metal::MetalBuffer zeros;       // bf16[kMaxIngestRows, hidden]
    metal::MetalBuffer finalHidden; // bf16[1, hidden]
    metal::MetalBuffer logits;      // f32[vocabularySize]
    metal::MetalBuffer partialVals; // f32[256]
    metal::MetalBuffer partialIds;  // u32[256]
    metal::MetalBuffer outToken;    // u32[1]
    // Linear scratch
    metal::MetalBuffer linearInput;
    metal::MetalBuffer linearSums;
    metal::MetalBuffer linearPartials;
    metal::MetalBuffer linearCounters;
    // MoE scratch
    ops::MoeScratch moe;
    metal::MetalBuffer moeArena;
    metal::MetalBuffer gatherHidden; // bf16[kMaxIngestRows, 4 * hidden] for contiguous ingest gather
  };

  Qwen4MtpDraft(metal::MetalBackend &backend, Qwen4MtpWeights weights, Qwen4ExpLayout layout,
                const ops::ExecutionPlans &operators, uint32_t lanes, Mode mode);

  ops::PreparedInput addMix(metal::CommandGraph &graph, const Qwen4HyperWeights &hyper, metal::MetalBuffer output,
                            uint32_t rows, bool combines, const ops::Projection *next = nullptr) const;

  metal::MetalBackend &backend_;
  Qwen4MtpWeights weights_;
  Qwen4ExpLayout layout_;
  const ops::ExecutionPlans &operators_;
  Mode mode_ = Mode::Auto;
  Scratch scratch_;
  std::vector<LaneState> lanes_;
};

} // namespace splash::model
