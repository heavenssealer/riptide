#include "model/SgfSession.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace splash::model {

namespace {

uint32_t alignUpPage(uint32_t tokens) noexcept {
  return ((tokens + kv::kPageTokens - 1) / kv::kPageTokens) * kv::kPageTokens;
}

} // namespace

uint32_t SgfSession::allocateExtentPages(kv::Layout layout, const ops::SgfConfig &config) {
  const uint32_t needPages = config.totalFramePages() +
                             (config.windowTokens + config.absorbBatchTokens + kv::kPageTokens - 1) / kv::kPageTokens +
                             16u;
  const uint32_t align = std::max(1u, layout.extentAlignmentPages());
  return ((needPages + align - 1) / align) * align;
}

OrbitalConfig SgfSession::makeOrbitalConfig(const ops::SgfConfig &config) {
  OrbitalConfig ocfg;
  ocfg.unitTokens = 48;
  ocfg.prefixTokens = 48;
  if (!config.diskDir.empty()) {
    ocfg.diskPath = std::filesystem::path(config.diskDir) / "sgf_orbital.bin";
  }
  return ocfg;
}

SgfSession::SgfSession(metal::MetalBackend &backend, kv::Layout layout, ops::SgfConfig config)
    : field_(backend, layout, config),
      orbital_(makeOrbitalConfig(field_.config())),
      storage_(backend, metal::admittedWithin, layout, allocateExtentPages(layout, field_.config()),
               allocateExtentPages(layout, field_.config())) {
  if (!storage_.allocateExtent(0, kv::PageForm::Full)) {
    throw std::runtime_error("SgfSession: failed to allocate fixed SGF KV extent");
  }
  framePages_ = field_.config().totalFramePages();
  const uint32_t totalPages = storage_.pageCount();
  if (framePages_ + 16u > totalPages) {
    throw std::logic_error("SgfSession: extent too small for frame + scratch pages");
  }
  scratchPages_ = totalPages - framePages_;

  framePageTable_ = backend.allocateBuffer(uint64_t{framePages_} * sizeof(SplashKvPage), metal::BufferStorage::Shared,
                                           "sgf_frame_page_table");
  scratchPageTable_ = backend.allocateBuffer(uint64_t{scratchPages_} * sizeof(SplashKvPage),
                                             metal::BufferStorage::Shared, "sgf_scratch_page_table");

  std::vector<uint32_t> frameIds(framePages_);
  std::iota(frameIds.begin(), frameIds.end(), 0u);
  storage_.writeEntries(frameIds, 0, framePageTable_);

  std::vector<uint32_t> scratchIds(scratchPages_);
  std::iota(scratchIds.begin(), scratchIds.end(), framePages_);
  storage_.writeEntries(scratchIds, 0, scratchPageTable_);

  // Block-page spans expected by QwenTarget (1 table for non-windowed Qwen4).
  framePageTables_.assign(layout.blockPages(), framePageTable_);
  scratchPageTables_.assign(layout.blockPages(), scratchPageTable_);
  reset();
}

void SgfSession::reset() {
  field_.reset();
  orbital_.reset();
  frameTokens_ = 0;
  trueTokens_ = 0;
  windowStartTruePos_ = 0;
  compressed_ = false;
  folds_ = 0;
  totalFoldGpuSeconds_ = 0.0;
}

void SgfSession::ingestTokens(std::span<const uint32_t> tokens, uint64_t truePosBegin, uint32_t turnId) {
  orbital_.ingest(tokens, truePosBegin, turnId);
}

double SgfSession::ensureRoom(metal::MetalBackend &backend, uint32_t neededSlots, const metal::MetalBuffer &invFreq,
                              float ropeScale) {
  const ops::SgfConfig &cfg = field_.config();
  const uint32_t cap = cfg.totalFrameTokens();
  if (frameTokens_ + neededSlots <= cap) return 0.0;
  if (neededSlots > cfg.absorbBatchTokens) {
    throw std::invalid_argument("SgfSession::ensureRoom request exceeds absorbBatchTokens");
  }

  double gpuSec = 0.0;
  const std::span<const SplashKvLayer> layers = storage_.layers();

  if (!compressed_) {
    // First compression pass: transition from identity layout [0 .. frameTokens_) into
    // [anchor][gist][recalled][window].
    const uint32_t keepWindow = std::min(cfg.windowTokens, frameTokens_ > cfg.anchorTokens
                                                               ? frameTokens_ - cfg.anchorTokens
                                                               : 0u);
    const uint32_t absorbEnd = frameTokens_ - keepWindow;
    const uint32_t absorbBegin = std::min(cfg.anchorTokens, absorbEnd);
    const uint32_t totalAbsorb = absorbEnd - absorbBegin;

    // 1. Copy surviving exact recent window into scratch with exact composed RoPE delta BEFORE
    //    gist materialization overwrites [anchor .. anchor + gistBudget).
    const int32_t winDelta = static_cast<int32_t>(cfg.windowSlotBegin()) - static_cast<int32_t>(absorbEnd);
    if (keepWindow > 0) {
      metal::CommandGraph g;
      field_.addShift(g, framePageTable_, scratchPageTable_, layers, layers, invFreq, absorbEnd, 0u, keepWindow,
                      winDelta, false, ropeScale);
      gpuSec += backend.submitCommandAsync(g.command()).wait().gpuSeconds;
    }

    // 2. Absorb [absorbBegin .. absorbEnd) into pre-RoPE wells in batches of absorbBatchTokens.
    for (uint32_t off = 0; off < totalAbsorb; off += cfg.absorbBatchTokens) {
      const uint32_t batch = std::min(cfg.absorbBatchTokens, totalAbsorb - off);
      metal::CommandGraph g;
      field_.addAbsorb(g, framePageTable_, layers, invFreq, absorbBegin + off, batch, absorbBegin + off,
                       absorbBegin + off, ropeScale);
      field_.addMerge(g, batch);
      gpuSec += backend.submitCommandAsync(g.command()).wait().gpuSeconds;
    }

    // 3. Materialize gist wells into [anchor .. anchor + gistBudget) and copy shifted window into
    //    [windowSlotBegin .. windowSlotBegin + keepWindow).
    {
      metal::CommandGraph g;
      field_.addMaterialize(g, framePageTable_, layers, invFreq, static_cast<uint32_t>(trueTokens_),
                            keepWindow + cfg.absorbBatchTokens, ropeScale);
      if (keepWindow > 0) {
        field_.addShift(g, scratchPageTable_, framePageTable_, layers, layers, invFreq, 0u, cfg.windowSlotBegin(),
                        keepWindow, 0, true, ropeScale);
      }
      gpuSec += backend.submitCommandAsync(g.command()).wait().gpuSeconds;
    }

    // Mask recalled pool slots until turn-boundary orbital recall fills them.
    if (cfg.recalledBudget > 0) {
      field_.maskBiasRange(cfg.recalledSlotBegin(), cfg.recalledBudget);
    }
    field_.clearBiasRange(cfg.windowSlotBegin(), cfg.windowTokens + cfg.absorbBatchTokens);

    windowStartTruePos_ = trueTokens_ - keepWindow;
    frameTokens_ = cfg.windowSlotBegin() + keepWindow;
    compressed_ = true;
    ++folds_;
    totalFoldGpuSeconds_ += gpuSec;
    return gpuSec;
  }

  // Steady-state fold: absorb oldest overflow pages from [windowSlotBegin .. windowSlotBegin + overflow)
  // into pre-RoPE wells, merge on GPU, shift remaining window left by `overflow`, and rematerialize gist.
  const uint32_t currentWindowLen = frameTokens_ - cfg.windowSlotBegin();
  const uint32_t minOverflow = alignUpPage(frameTokens_ + neededSlots - cap);
  const uint32_t overflow =
      std::min({std::max(minOverflow, cfg.absorbBatchTokens), cfg.absorbBatchTokens, currentWindowLen});
  const uint32_t survivingWindow = currentWindowLen - overflow;

  metal::CommandGraph g;
  // 1. Absorb oldest `overflow` window slots (stored at frame positions windowSlotBegin..).
  field_.addAbsorb(g, framePageTable_, layers, invFreq, cfg.windowSlotBegin(), overflow, cfg.windowSlotBegin(),
                   static_cast<uint32_t>(windowStartTruePos_), ropeScale);
  // 2. Parallel GPU reciprocal-NN merge back to gistBudget.
  field_.addMerge(g, overflow);
  // 3. Shift surviving recent window left by `overflow` via disjoint scratch pages.
  if (survivingWindow > 0) {
    field_.addShift(g, framePageTable_, scratchPageTable_, layers, layers, invFreq, cfg.windowSlotBegin() + overflow,
                    0u, survivingWindow, -static_cast<int32_t>(overflow), false, ropeScale);
    field_.addShift(g, scratchPageTable_, framePageTable_, layers, layers, invFreq, 0u, cfg.windowSlotBegin(),
                    survivingWindow, 0, true, ropeScale);
  }
  // 4. Materialize updated sorted, age-mapped gist wells into [anchor .. anchor + gistBudget).
  field_.addMaterialize(g, framePageTable_, layers, invFreq, static_cast<uint32_t>(trueTokens_),
                        survivingWindow + cfg.absorbBatchTokens, ropeScale);
  gpuSec += backend.submitCommandAsync(g.command()).wait().gpuSeconds;

  windowStartTruePos_ += overflow;
  frameTokens_ = cfg.windowSlotBegin() + survivingWindow;
  field_.clearBiasRange(frameTokens_, cap - frameTokens_);
  ++folds_;
  totalFoldGpuSeconds_ += gpuSec;
  return gpuSec;
}

void SgfSession::installRecalledSpan(metal::CommandGraph &graph, const metal::MetalBuffer &invFreq, uint32_t prefixLen,
                                     uint32_t recordLen, uint32_t recalledOffset, float ropeScale) const {
  if (!recordLen) return;
  const ops::SgfConfig &cfg = field_.config();
  if (recalledOffset + recordLen > cfg.recalledBudget) {
    throw std::invalid_argument("SgfSession::installRecalledSpan exceeds recalledBudget");
  }
  const uint32_t dstSlot = cfg.recalledSlotBegin() + recalledOffset;
  const int32_t delta = static_cast<int32_t>(dstSlot) - static_cast<int32_t>(prefixLen);
  field_.addShift(graph, scratchPageTable_, framePageTable_, storage_.layers(), storage_.layers(), invFreq, prefixLen,
                  dstSlot, recordLen, delta, true, ropeScale);
}

void SgfSession::finalizeRecalledSlots(uint32_t usedCount) {
  const ops::SgfConfig &cfg = field_.config();
  const uint32_t clamped = std::min(usedCount, cfg.recalledBudget);
  if (clamped > 0) field_.clearBiasRange(cfg.recalledSlotBegin(), clamped);
  if (clamped < cfg.recalledBudget) {
    field_.maskBiasRange(cfg.recalledSlotBegin() + clamped, cfg.recalledBudget - clamped);
  }
}

SgfSessionStats SgfSession::stats() const {
  SgfSessionStats s;
  s.frameTokens = frameTokens_;
  s.trueTokens = trueTokens_;
  s.compressed = compressed_;
  s.folds = folds_;
  s.totalFoldGpuSeconds = totalFoldGpuSeconds_;
  s.kvExtentBytes = storage_.actualAllocatedBytes();
  s.field = field_.readStats();
  s.orbital = orbital_.stats();
  return s;
}

} // namespace splash::model
