#pragma once

// Per-lane Semantic Gravity Field (SGF) session for Riptide.
// Combines:
//  - Fixed single-extent kv::PageStorage (frame pages + disjoint scratch pages)
//  - GPU-native ops::SgfField (pre-RoPE well bank + parallel Metal merge + frame RoPE + log-mass bias)
//  - Tier-2 model::OrbitalMemory (compact disk/RAM statement store + BM25/1-hop-chain recall)

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/OrbitalMemory.hpp"
#include "ops/PageStorage.hpp"
#include "ops/SgfField.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace splash::model {

struct SgfSessionStats final {
  uint32_t frameTokens = 0;
  uint64_t trueTokens = 0;
  bool compressed = false;
  uint64_t folds = 0;
  double totalFoldGpuSeconds = 0.0;
  uint64_t kvExtentBytes = 0;
  ops::SgfStats field{};
  OrbitalStats orbital{};
};

class SgfSession final {
public:
  SgfSession(metal::MetalBackend &backend, kv::Layout layout, ops::SgfConfig config);
  ~SgfSession() = default;
  SgfSession(const SgfSession &) = delete;
  SgfSession &operator=(const SgfSession &) = delete;

  void reset();

  [[nodiscard]] const ops::SgfConfig &config() const noexcept { return field_.config(); }
  [[nodiscard]] const ops::SgfField &field() const noexcept { return field_; }
  [[nodiscard]] ops::SgfField &field() noexcept { return field_; }
  [[nodiscard]] OrbitalMemory &orbital() noexcept { return orbital_; }
  [[nodiscard]] const OrbitalMemory &orbital() const noexcept { return orbital_; }
  [[nodiscard]] const kv::PageStorage &storage() const noexcept { return storage_; }
  [[nodiscard]] const metal::MetalBuffer &framePageTable() const noexcept { return framePageTable_; }
  [[nodiscard]] const metal::MetalBuffer &scratchPageTable() const noexcept { return scratchPageTable_; }
  [[nodiscard]] std::span<const metal::MetalBuffer> framePageTables() const noexcept { return framePageTables_; }
  [[nodiscard]] std::span<const metal::MetalBuffer> scratchPageTables() const noexcept { return scratchPageTables_; }
  [[nodiscard]] uint32_t scratchCapacityTokens() const noexcept { return scratchPages_ * kv::kPageTokens; }

  [[nodiscard]] uint32_t frameTokens() const noexcept { return frameTokens_; }
  [[nodiscard]] uint64_t trueTokens() const noexcept { return trueTokens_; }
  [[nodiscard]] uint64_t windowStartTruePos() const noexcept { return windowStartTruePos_; }
  [[nodiscard]] bool compressed() const noexcept { return compressed_; }
  [[nodiscard]] uint32_t availableSlots() const noexcept {
    const uint32_t cap = field_.config().totalFrameTokens();
    return frameTokens_ < cap ? cap - frameTokens_ : 0u;
  }

  void ingestTokens(std::span<const uint32_t> tokens, uint64_t truePosBegin, uint32_t turnId = 0);

  // Ensures at least `neededSlots` free slots remain in the fixed SGF frame by running
  // GPU absorb -> parallel merge -> window shift -> frame materialize when needed.
  double ensureRoom(metal::MetalBackend &backend, uint32_t neededSlots, const metal::MetalBuffer &invFreq,
                    float ropeScale = 1.0F);

  // Copies GPU-rehydrated KV tokens from scratchStorage[prefixLen .. prefixLen + recordLen)
  // into frameStorage[recalledSlotBegin + recalledOffset ..] with exact composed RoPE delta.
  void installRecalledSpan(metal::CommandGraph &graph, const metal::MetalBuffer &invFreq, uint32_t prefixLen,
                           uint32_t recordLen, uint32_t recalledOffset, float ropeScale = 1.0F) const;

  void finalizeRecalledSlots(uint32_t usedCount);

  void advance(uint32_t tokens) noexcept {
    frameTokens_ += tokens;
    trueTokens_ += tokens;
  }

  [[nodiscard]] SgfSessionStats stats() const;

private:
  [[nodiscard]] static uint32_t allocateExtentPages(kv::Layout layout, const ops::SgfConfig &config);
  [[nodiscard]] static OrbitalConfig makeOrbitalConfig(const ops::SgfConfig &config);

  ops::SgfField field_;
  OrbitalMemory orbital_;
  kv::PageStorage storage_;
  uint32_t framePages_ = 0;
  uint32_t scratchPages_ = 0;
  metal::MetalBuffer framePageTable_;
  metal::MetalBuffer scratchPageTable_;
  std::vector<metal::MetalBuffer> framePageTables_;
  std::vector<metal::MetalBuffer> scratchPageTables_;

  uint32_t frameTokens_ = 0;
  uint64_t trueTokens_ = 0;
  uint64_t windowStartTruePos_ = 0;
  bool compressed_ = false;
  uint64_t folds_ = 0;
  double totalFoldGpuSeconds_ = 0.0;
};

} // namespace splash::model
