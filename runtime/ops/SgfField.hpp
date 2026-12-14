#pragma once

// GPU-native Semantic Gravity Fields (SGF) operator for Riptide.
// Maintains a fixed-size, position-free (pre-RoPE) well bank per (attention layer, KV head)
// in unified GPU memory, merges redundant wells via Metal compute kernels, and materializes
// age-mapped, frame-rotated gist wells + log-mass attention biases into fixed SplashKvPages.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/SgfField.h"
#include "ops/PagedKv.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

struct SgfConfig final {
  bool enabled = false;
  uint32_t anchorTokens = 128;       // Exact leading tokens (system prompt), multiple of 32
  uint32_t gistBudget = 1024;        // Max merged wells per (layer, kv_head), multiple of 32
  uint32_t recalledBudget = 256;     // Max orbital-recalled tokens per turn, multiple of 32
  uint32_t windowTokens = 512;       // Exact recent window tokens, multiple of 32
  uint32_t absorbBatchTokens = 1024; // Staging headroom per absorb pass, multiple of 32 (enables ANE mixer >= 768)
  float massBiasScale = 1.0F;        // Multiplier on log(mass) attention logit bias
  float alphaMass = 0.25F;           // Heavy-well merge protection
  float alphaHeat = 0.20F;           // Active-read heat merge protection
  float alphaTopic = 0.35F;          // Cross-topic merge penalty
  float sharpnessRatio = 8.0F;       // Protect younger sharper well when M_heavy / M_young > ratio
  float heatDecay = 1.0F;            // Per-pass heat decay (1.0 enables incremental NN cache)
  float topicEma = 0.05F;            // Online topic codebook EMA rate
  std::string diskDir;               // Optional directory for Orbital Memory disk store

  [[nodiscard]] static SgfConfig fromEnvironment();

  [[nodiscard]] uint32_t gistSlotBegin() const noexcept { return anchorTokens; }
  [[nodiscard]] uint32_t recalledSlotBegin() const noexcept { return anchorTokens + gistBudget; }
  [[nodiscard]] uint32_t windowSlotBegin() const noexcept { return anchorTokens + gistBudget + recalledBudget; }
  [[nodiscard]] uint32_t activeFrameTokens() const noexcept {
    return anchorTokens + gistBudget + recalledBudget + windowTokens;
  }
  [[nodiscard]] uint32_t totalFrameTokens() const noexcept { return activeFrameTokens() + absorbBatchTokens; }
  [[nodiscard]] uint32_t totalFramePages() const noexcept {
    return (totalFrameTokens() + kv::kPageTokens - 1) / kv::kPageTokens;
  }
  [[nodiscard]] uint32_t maxWellsPerHead() const noexcept { return gistBudget + absorbBatchTokens; }
  [[nodiscard]] uint32_t wellBiasStride() const noexcept { return totalFrameTokens() + 64u; }
};

struct SgfStats final {
  uint32_t activeWellsMin = 0;
  uint32_t activeWellsMax = 0;
  uint64_t totalAbsorbed = 0;
  uint64_t totalMerges = 0;
  uint64_t residentBytes = 0;
};

class SgfField final {
public:
  SgfField(metal::MetalBackend &backend, kv::Layout layout, SgfConfig config);
  ~SgfField() = default;
  SgfField(const SgfField &) = delete;
  SgfField &operator=(const SgfField &) = delete;

  // Reset well bank, topic codebook, head states, and well biases for a new session/request.
  void reset();

  [[nodiscard]] const SgfConfig &config() const noexcept { return config_; }
  [[nodiscard]] kv::Layout layout() const noexcept { return layout_; }
  [[nodiscard]] uint64_t residentBytes() const noexcept { return residentBytes_; }
  [[nodiscard]] const metal::MetalBuffer &wellBiasBuffer() const noexcept { return wellBias_; }
  [[nodiscard]] metal::MetalBuffer layerWellBias(uint32_t attentionLayer) const;
  [[nodiscard]] uint32_t wellBiasStride() const noexcept { return config_.wellBiasStride(); }
  [[nodiscard]] SgfStats readStats() const;

  // Absorb `count` contiguous tokens from `pageTable` starting at `srcSlotBegin` into pre-RoPE wells.
  void addAbsorb(metal::CommandGraph &graph, const metal::MetalBuffer &pageTable,
                 std::span<const SplashKvLayer> kvLayers, const metal::MetalBuffer &invFreq,
                 uint32_t srcSlotBegin, uint32_t count, uint32_t storedPosBegin, uint32_t truePosBegin,
                 float ropeScale = 1.0F, const metal::MetalBuffer *sinkMask = nullptr) const;

  // Merge wells on GPU down to config_.gistBudget using incremental nearest-neighbor caching.
  void addMerge(metal::CommandGraph &graph, uint32_t absorbedCount) const;

  // Materialize sorted, age-mapped, frame-rotated gist wells into `pageTable` at
  // [anchorTokens .. anchorTokens + gistBudget) and update wellBias_.
  void addMaterialize(metal::CommandGraph &graph, const metal::MetalBuffer &pageTable,
                      std::span<const SplashKvLayer> kvLayers, const metal::MetalBuffer &invFreq,
                      uint32_t trueLength, uint32_t windowPlusBridge, float ropeScale = 1.0F) const;

  // Copy and delta-rotate `count` exact KV slots from srcPageTable[srcSlotBegin..] to
  // dstPageTable[dstSlotBegin..] (disjoint pages to avoid races).
  void addShift(metal::CommandGraph &graph, const metal::MetalBuffer &srcPageTable,
                const metal::MetalBuffer &dstPageTable, std::span<const SplashKvLayer> srcLayers,
                std::span<const SplashKvLayer> dstLayers, const metal::MetalBuffer &invFreq,
                uint32_t srcSlotBegin, uint32_t dstSlotBegin, uint32_t count, int32_t ropeDelta,
                bool clearBias = true, float ropeScale = 1.0F) const;

  // Clear well bias to 0.0f for a slot range across all (layer, kv_head) on host (between commands).
  void clearBiasRange(uint32_t slotBegin, uint32_t count);

  // Mask well bias to -1e9f for unused slots (e.g. unfilled recalled pool slots) on host.
  void maskBiasRange(uint32_t slotBegin, uint32_t count);

  // Accessors for unit testing & verification.
  [[nodiscard]] const metal::MetalBuffer &wellsK() const noexcept { return wellsK_; }
  [[nodiscard]] const metal::MetalBuffer &wellsV() const noexcept { return wellsV_; }
  [[nodiscard]] const metal::MetalBuffer &wellsMeta() const noexcept { return wellsMeta_; }
  [[nodiscard]] const metal::MetalBuffer &headStates() const noexcept { return headStates_; }

  [[nodiscard]] static bool supports(kv::Layout layout) noexcept;

private:
  [[nodiscard]] const char *absorbKernel() const;
  [[nodiscard]] const char *materializeKernel() const;
  [[nodiscard]] const char *shiftKernel() const;

  kv::Layout layout_;
  SgfConfig config_;
  uint32_t totalHeads_ = 0;
  uint32_t maxWells_ = 0;
  uint32_t sortScratchCapacity_ = 0;
  uint64_t residentBytes_ = 0;

  metal::MetalBuffer wellsK_;          // [totalHeads, maxWells, HeadDim] fp16
  metal::MetalBuffer wellsV_;          // [totalHeads, maxWells, HeadDim] fp16
  metal::MetalBuffer wellsMeta_;       // [totalHeads, maxWells] SplashSgfWellMeta
  metal::MetalBuffer topicCentroids_;  // [totalHeads, SPLASH_SGF_TOPIC_COUNT, HeadDim] fp16
  metal::MetalBuffer topicCounts_;     // [totalHeads, SPLASH_SGF_TOPIC_COUNT] uint32
  metal::MetalBuffer nnIdx_;           // [totalHeads, maxWells] uint32
  metal::MetalBuffer nnCost_;          // [totalHeads, maxWells] float
  metal::MetalBuffer dirtyFlags_;      // [totalHeads, maxWells] uint32
  metal::MetalBuffer headStates_;      // [totalHeads] SplashSgfHeadState
  metal::MetalBuffer orderScratch_;    // [totalHeads, sortScratchCapacity] uint32
  metal::MetalBuffer posScratch_;      // [totalHeads, sortScratchCapacity] float
  metal::MetalBuffer wellBias_;        // [totalHeads, biasStride] float
  metal::MetalBuffer dummySinkMask_;   // 4 bytes zeroed when no sink mask is supplied
};

} // namespace splash::ops
