#include "model/Qwen4MtpDraft.hpp"

#include "metal/abi/Mtp.h"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/QwenTargetLoader.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/RoPE.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace splash::model {
namespace {

constexpr uint64_t kAlign256 = 256;
constexpr uint64_t alignUp(uint64_t n, uint64_t a = kAlign256) noexcept { return (n + a - 1) / a * a; }

ops::HyperShape hyperShape(const Qwen4ExpLayout &l) noexcept {
  return {l.hiddenSize, l.hyperConnections, l.hyperRank};
}

Qwen4HyperWeights readMtpHyper(WeightFile &file, const BlockTargetFormat &format, const Qwen4ExpLayout &layout,
                               bool inject, const std::string &label) {
  const uint32_t streams = layout.streamWidth();
  Qwen4HyperWeights hyper;
  hyper.norm = format.norm(file, streams, label + "-norm");
  hyper.down = format.projection(file, layout.hyperRank, streams, label + "-down");
  hyper.up = format.projection(file, streams, layout.hyperRank, label + "-up");
  if (inject)
    hyper.inject = file.section(uint64_t{layout.hyperConnections} * streams * kFloat32Bytes, label + "-inject");
  return hyper;
}

metal::MetalBuffer makeResidentSlots(metal::MetalBackend &backend, uint32_t experts) {
  metal::MetalBuffer buf = backend.allocateBuffer(uint64_t{experts} * sizeof(uint32_t),
                                                  metal::BufferStorage::Shared, "mtp-expert-slots");
  auto *slots = static_cast<uint32_t *>(buf.contents());
  std::iota(slots, slots + experts, 0u);
  return buf;
}

metal::MetalBuffer sliceRows(const metal::MetalBuffer &buf, uint32_t firstRow, uint32_t rows, uint64_t rowBytes) {
  return buf.view(uint64_t{firstRow} * rowBytes, uint64_t{rows} * rowBytes);
}

} // namespace

Qwen4MtpDraft::Mode Qwen4MtpDraft::envMode() noexcept {
  const char *env = std::getenv("SPLASH_MTP_DRAFT");
  if (!env || !*env) return Mode::Auto;
  const std::string_view v(env);
  if (v == "0" || v == "off" || v == "OFF" || v == "false" || v == "no") return Mode::Disabled;
  if (v == "force" || v == "FORCE" || v == "always") return Mode::Force;
  return Mode::Auto;
}

std::unique_ptr<Qwen4MtpDraft>
Qwen4MtpDraft::loadOptional(metal::MetalBackend &backend, const std::vector<std::filesystem::path> &ggufPaths,
                            const Qwen4ExpLayout &layout, const ops::ExecutionPlans &operators, uint32_t lanes,
                            gguf::Float16Weights float16Weights) {
  const Mode mode = envMode();
  if (mode == Mode::Disabled) return nullptr;
  if (ggufPaths.empty() || lanes == 0 || layout.looped()) return nullptr;
  try {
    OpenGguf source(ggufPaths);
    gguf::PlanOptions options = readingValues({.streamExperts = false, .streamTable = false, .weights = float16Weights});
    const std::optional<gguf::Image> plan = gguf::planQwen4MtpImage(source.file(), layout, options);
    if (!plan) return nullptr;

    Qwen4MtpWeights w;
    w.image = backend.allocateBuffer(plan->bytes, metal::BufferStorage::Shared, "qwen4-mtp-layer");
    writeGgufImage(backend, w.image, *plan);
    w.residentBytes = plan->residentBytes;

    WeightFile file(backend, w.image, "target/mtp-layer.bin", plan->magic, plan->layer, plan->type, plan->bytes, "");
    const BlockTargetFormat format{
        .float32Norms = true, .gdnOutputOrder = ops::GdnHeadOrder::Tiled, .rmsEpsilon = layout.rmsEpsilon};
    w.enorm = format.norm(file, layout.hiddenSize, "mtp-enorm");
    w.hnorm = format.norm(file, layout.streamWidth(), "mtp-hnorm");
    w.ehProj = format.projection(file, layout.hiddenSize, 2 * layout.hiddenSize, "mtp-eh-proj");
    w.mixerHyper = readMtpHyper(file, format, layout, true, "mtp-mixer-hyper");
    w.attention = readQwenAttention(file, format, layout);
    w.ffnHyper = readMtpHyper(file, format, layout, true, "mtp-ffn-hyper");
    const MoeExperts experts{.store = nullptr, .resident = makeResidentSlots(backend, layout.experts), .experts = layout.experts};
    w.ffn = readMoeBlock(file, layout, experts, layout.layers);
    w.headHyper = readMtpHyper(file, format, layout, false, "mtp-head-hyper");
    file.finish();

    return std::unique_ptr<Qwen4MtpDraft>(new Qwen4MtpDraft(backend, std::move(w), layout, operators, lanes, mode));
  } catch (const std::exception &) {
    return nullptr;
  }
}

Qwen4MtpDraft::Qwen4MtpDraft(metal::MetalBackend &backend, Qwen4MtpWeights weights, Qwen4ExpLayout layout,
                             const ops::ExecutionPlans &operators, uint32_t lanes, Mode mode)
    : backend_(backend), weights_(std::move(weights)), layout_(layout), operators_(operators), mode_(mode) {
  const uint32_t R = kMaxIngestRows;
  const uint32_t H = layout_.hiddenSize;
  const uint32_t S = layout_.hyperConnections;
  const uint32_t SW = layout_.streamWidth();
  const auto alloc = [&](uint64_t bytes, const char *label) {
    return backend_.allocateBuffer(std::max<uint64_t>(bytes, 256), metal::BufferStorage::Shared, label);
  };

  scratch_.tokens = alloc(uint64_t{R} * sizeof(uint32_t), "mtp-tokens");
  scratch_.positions = alloc(uint64_t{R} * 3 * sizeof(uint32_t), "mtp-positions");
  scratch_.ropeCos = alloc(uint64_t{R} * layout_.rotaryPairs * sizeof(float), "mtp-rope-cos");
  scratch_.ropeSin = alloc(uint64_t{R} * layout_.rotaryPairs * sizeof(float), "mtp-rope-sin");
  scratch_.embed = alloc(uint64_t{R} * H * sizeof(uint16_t), "mtp-embed");
  scratch_.ehIn = alloc(uint64_t{R} * S * (2 * H) * sizeof(uint16_t), "mtp-eh-in");
  scratch_.ehOut = alloc(uint64_t{R} * S * H * sizeof(uint16_t), "mtp-eh-out");
  scratch_.streams = alloc(uint64_t{R} * SW * sizeof(float), "mtp-streams");
  scratch_.normalized = alloc(uint64_t{R} * SW * sizeof(uint16_t), "mtp-normalized");
  scratch_.low = alloc(uint64_t{R} * layout_.hyperRank * sizeof(uint16_t), "mtp-low");
  scratch_.lowTable = alloc(uint64_t{R} * SW * sizeof(float), "mtp-low-table");
  scratch_.lowSums = alloc(uint64_t{R} * 256 * sizeof(float), "mtp-low-sums");
  scratch_.gate = alloc(uint64_t{R} * SW * sizeof(uint16_t), "mtp-gate");
  scratch_.weights = alloc(uint64_t{R} * S * sizeof(float), "mtp-weights");
  scratch_.hyperNormPartials = alloc(ops::HyperNormScratch::kPartialsBytes, "mtp-hyper-norm-partials");
  scratch_.hyperNormCounters = alloc(ops::HyperNormScratch::kCountersBytes, "mtp-hyper-norm-counters");
  std::memset(scratch_.hyperNormCounters.contents(), 0, scratch_.hyperNormCounters.sizeBytes());
  scratch_.mixed = alloc(uint64_t{R} * H * sizeof(uint16_t), "mtp-mixed");
  scratch_.qkv = alloc(uint64_t{R} * layout_.packedFullWidth * sizeof(uint16_t), "mtp-qkv");
  scratch_.queries = alloc(uint64_t{R} * layout_.attentionWidth * sizeof(uint16_t), "mtp-queries");
  scratch_.attnOut = alloc(uint64_t{R} * layout_.attentionWidth * sizeof(uint16_t), "mtp-attn-out");
  scratch_.branch = alloc(uint64_t{R} * H * sizeof(uint16_t), "mtp-branch");
  scratch_.zeros = alloc(uint64_t{R} * H * sizeof(uint16_t), "mtp-zeros");
  std::memset(scratch_.zeros.contents(), 0, scratch_.zeros.sizeBytes());
  scratch_.finalHidden = alloc(uint64_t{1} * H * sizeof(uint16_t), "mtp-final-hidden");
  scratch_.logits = alloc(uint64_t{layout_.vocabularySize} * sizeof(float), "mtp-logits");
  scratch_.partialVals = alloc(256 * sizeof(float), "mtp-partial-vals");
  scratch_.partialIds = alloc(256 * sizeof(uint32_t), "mtp-partial-ids");
  scratch_.outToken = alloc(sizeof(uint32_t), "mtp-out-token");
  scratch_.gatherHidden = alloc(uint64_t{R} * SW * sizeof(uint16_t), "mtp-gather-hidden");

  // Linear scratch large enough for any blk.40 projection (including ehProj [R*4, 4096] & lm_head [1, vocab]).
  const ops::Linear &lin = operators_.linear();
  ops::LinearScratchSize lsz{};
  const auto growLinear = [&](const ops::Projection &p, uint32_t rows) {
    lsz.include(lin.scratchSize(p.shape(), rows));
  };
  for (uint32_t r : {1u, 4u, 8u, 16u, R}) {
    growLinear(weights_.ehProj, std::min(r * S, R * S));
    growLinear(weights_.mixerHyper.down, r);
    growLinear(weights_.mixerHyper.up, r);
    growLinear(weights_.attention.inputProjection, r);
    growLinear(weights_.attention.outputProjection, r);
    growLinear(weights_.ffnHyper.down, r);
    growLinear(weights_.ffnHyper.up, r);
    growLinear(weights_.headHyper.down, r);
    growLinear(weights_.headHyper.up, r);
  }
  lsz.include(lin.scratchSize({layout_.vocabularySize, H}, 1));
  scratch_.linearInput = alloc(lsz.input, "mtp-linear-input");
  scratch_.linearSums = alloc(lsz.sums, "mtp-linear-sums");
  scratch_.linearPartials = alloc(lsz.partials, "mtp-linear-partials");
  scratch_.linearCounters = alloc(lsz.counters, "mtp-linear-counters");

  // MoE scratch sized for up to kMaxIngestRows rows.
  const ops::MoeShape moeShape = layout_.moeBlockShape();
  const ops::MoePlan moePlan = operators_.moe(moeShape, weights_.ffn.router.formatId, R, ops::StepKind::Decode);
  const ops::MoeWorkspace &ws = moePlan.workspace();
  uint64_t totalMoe = 0;
  for (const ops::MoeScratchField &f : ops::kMoeScratchFields) totalMoe += alignUp(ws.*(f.bytes));
  scratch_.moeArena = alloc(totalMoe, "mtp-moe-arena");
  uint64_t off = 0;
  for (const ops::MoeScratchField &f : ops::kMoeScratchFields) {
    const uint64_t sz = ws.*(f.bytes);
    if (sz > 0) scratch_.moe.*(f.buffer) = scratch_.moeArena.view(off, sz);
    off += alignUp(sz);
  }

  // Per-lane private 1-layer BF16 KV ring (4 MiB/lane) + deferred hidden ring (32 MiB/lane).
  lanes_.resize(lanes);
  const uint64_t kvBytes = uint64_t{kRingTokens} * layout_.attentionKvHeads * layout_.attentionHeadDimension * sizeof(uint16_t);
  const uint64_t ringHiddenBytes = uint64_t{kRingTokens} * SW * sizeof(uint16_t);
  for (uint32_t l = 0; l < lanes; ++l) {
    lanes_[l].kvK = alloc(kvBytes, "mtp-kv-k");
    lanes_[l].kvV = alloc(kvBytes, "mtp-kv-v");
    lanes_[l].deferredHidden = alloc(ringHiddenBytes, "mtp-deferred-hidden");
    lanes_[l].tailHidden = alloc(uint64_t{SW} * sizeof(uint16_t), "mtp-tail-hidden");
    lanes_[l].deferredTokens.reserve(kRingTokens);
  }
}

void Qwen4MtpDraft::resetLane(uint32_t lane) {
  LaneState &st = lanes_.at(lane);
  st.kvLen = 0;
  st.kvWritePos = 0;
  st.deferredWritePos = 0;
  st.ringCount = 0;
  st.kvIngested = 0;
  st.deferredTokens.clear();
  st.hasTailHidden = false;
  st.dual = DualState{};
}

uint32_t Qwen4MtpDraft::addCapturePrefillSuffix(metal::CommandGraph &graph, uint32_t lane,
                                                const metal::MetalBuffer &prefillStreams, uint32_t srcRowFirst,
                                                uint32_t srcRows) {
  if (!srcRows) return 0;
  LaneState &st = lanes_.at(lane);
  const uint32_t count = std::min(srcRows, kMaxIngestRows);
  const uint32_t firstRow = srcRowFirst + (srcRows - count);
  const metal::MtpPrefillCaptureParams params{
      layout_.streamWidth(), firstRow, st.deferredWritePos, kRingTokens, count, 0u, 0u, 0u};
  graph.add("mtp_capture_prefill_suffix", {prefillStreams, st.deferredHidden}, params, {count, 1u, 1u},
            {256u, 1u, 1u});
  return count;
}

void Qwen4MtpDraft::notePrefillSuffix(uint32_t lane, uint32_t capturedRows) {
  if (!capturedRows) return;
  LaneState &st = lanes_.at(lane);
  st.deferredWritePos = (st.deferredWritePos + capturedRows) % kRingTokens;
  st.ringCount += capturedRows;
}

void Qwen4MtpDraft::addCaptureAfterVerify(metal::CommandGraph &graph, uint32_t stateLane, uint32_t batchLane,
                                          const metal::MetalBuffer &targetStreams, const metal::MetalBuffer &laneLayout,
                                          const metal::MetalBuffer &retainedRows, uint32_t maxRows) {
  if (!maxRows) return;
  LaneState &st = lanes_.at(stateLane);
  const metal::MtpVerifyCaptureParams params{
      layout_.streamWidth(), st.deferredWritePos, kRingTokens, batchLane, maxRows, 0u, 0u, 0u};
  graph.add("mtp_capture_after_verify", {targetStreams, laneLayout, retainedRows, st.deferredHidden}, params,
            {maxRows, 1u, 1u}, {256u, 1u, 1u});
}

void Qwen4MtpDraft::noteAfterVerify(uint32_t stateLane, uint32_t retainedRowsCount) {
  if (!retainedRowsCount) return;
  LaneState &st = lanes_.at(stateLane);
  st.deferredWritePos = (st.deferredWritePos + retainedRowsCount) % kRingTokens;
  st.ringCount += retainedRowsCount;
}

uint32_t Qwen4MtpDraft::addCatchUpDraftAndWriteVerify(
    metal::CommandGraph &graph, uint32_t stateLane, uint32_t anchorToken, std::span<const uint32_t> committedTokens,
    const ops::EmbeddingWeights &tokenEmbedding, const ops::Projection &logitsProjection,
    const metal::MetalBuffer &ropeInverseFrequencies, float ropeScale, const VerifyWriteBuffers &verifyOut) {
  LaneState &st = lanes_.at(stateLane);
  if (st.ringCount == 0)
    throw std::logic_error("Qwen4MtpDraft::addCatchUpDraftAndWriteVerify called without captured hidden state");
  const uint32_t SW = layout_.streamWidth();
  const uint64_t rowBytes = uint64_t{SW} * sizeof(uint16_t);
  const uint64_t avail = std::min<uint64_t>(st.ringCount, kRingTokens);
  const uint64_t uningested = (st.ringCount - 1 > st.kvIngested) ? (st.ringCount - 1 - st.kvIngested) : 0;
  const uint32_t maxEarlier = static_cast<uint32_t>(std::min<uint64_t>(
      {uningested, avail - 1, committedTokens.size() > 0 ? committedTokens.size() - 1 : 0, kMaxIngestRows - 1}));
  const uint32_t rows = maxEarlier + 1;

  std::vector<uint32_t> batchTokens;
  batchTokens.reserve(rows);
  for (uint32_t i = 0; i < rows; ++i) {
    const uint32_t dist = maxEarlier - i;
    batchTokens.push_back(dist == 0 ? anchorToken : committedTokens[committedTokens.size() - dist]);
  }

  const uint32_t firstSlot = (st.deferredWritePos + kRingTokens - rows) % kRingTokens;
  metal::MetalBuffer hiddenBuf;
  if (firstSlot + rows <= kRingTokens) {
    hiddenBuf = sliceRows(st.deferredHidden, firstSlot, rows, rowBytes);
  } else {
    for (uint32_t i = 0; i < rows; ++i) {
      const uint32_t slot = (firstSlot + i) % kRingTokens;
      ops::RowCopy::add(graph, st.deferredHidden, {slot, SW, 0}, scratch_.gatherHidden, {i, SW, 0}, 1, SW);
    }
    hiddenBuf = scratch_.gatherHidden;
  }

  addForward(graph, stateLane, rows, batchTokens, hiddenBuf, false, st.kvWritePos, true, tokenEmbedding,
             logitsProjection, ropeInverseFrequencies, ropeScale, false);

  const metal::MtpVerifyLayoutParams layoutParams{
      anchorToken, static_cast<uint32_t>(std::min<uint64_t>(verifyOut.draftTreeDraws.sizeBytes(), 64)), 0u, 0u};
  graph.add("mtp_write_verify_rows",
            {scratch_.outToken, verifyOut.inputTokens, verifyOut.treeRows, verifyOut.verifySources,
             verifyOut.laneLayout, verifyOut.draftTreeSizes, verifyOut.draftTreeDraws, verifyOut.draftTreeScores},
            layoutParams, {1u, 1u, 1u}, {32u, 1u, 1u});
  return rows;
}

void Qwen4MtpDraft::noteMtpDrafted(uint32_t stateLane, uint32_t ingestedRows) {
  LaneState &st = lanes_.at(stateLane);
  st.kvWritePos += ingestedRows;
  st.kvLen = std::min(st.kvLen + ingestedRows, kRingTokens);
  st.kvIngested = st.ringCount;
}

bool Qwen4MtpDraft::shouldUseMtp(uint32_t stateLane, bool allowAuto) const noexcept {
  const LaneState &st = lanes_.at(stateLane);
  if (st.ringCount == 0) return false;
  if (mode_ == Mode::Force) return true;
  if (mode_ == Mode::Disabled || !allowAuto) return false;
  return st.dual.useMtp;
}

void Qwen4MtpDraft::observeCycle(uint32_t stateLane, bool usedMtp, uint32_t retainedTokens, double wallMs,
                                 std::span<const uint32_t> emittedTokens) {
  LaneState &st = lanes_.at(stateLane);
  DualState &d = st.dual;
  // Structural tokens that often transition from high-entropy prose into structured
  // high-acceptance code/JSON where DFlash2 L=8 + LookupIndex reaches 100-190 tok/s:
  //   </think> = 248069, ``` = 71093 / 13874, <tool_call> = 248058
  constexpr uint32_t kToolCallOpen = 248058;
  constexpr uint32_t kThinkClose = 248069;
  constexpr uint32_t kCodeFenceA = 71093;
  constexpr uint32_t kCodeFenceB = 13874;

  bool sawProbeTrigger = false;
  for (const uint32_t tok : emittedTokens) {
    if (tok == kThinkClose || tok == kCodeFenceA || tok == kCodeFenceB || tok == kToolCallOpen) {
      sawProbeTrigger = true;
    }
  }

  const float ms = static_cast<float>(std::max(wallMs, 1.0));
  const float tps = static_cast<float>(retainedTokens) * 1000.0F / ms;
  const float al = static_cast<float>(retainedTokens);
  constexpr float kAlpha = 0.25F;

  if (usedMtp) {
    d.mtpAlEma = (1.0F - kAlpha) * d.mtpAlEma + kAlpha * al;
    d.mtpTpsEma = (1.0F - kAlpha) * d.mtpTpsEma + kAlpha * tps;
    ++d.mtpStepsSinceProbe;
    if (sawProbeTrigger || d.mtpStepsSinceProbe >= d.mtpProbeInterval) {
      d.useMtp = false;
      d.mtpStepsSinceProbe = 0;
      d.lowStreak = 0;
      d.dflashCycles = 0;
      if (!sawProbeTrigger) d.mtpProbeInterval = std::min(d.mtpProbeInterval * 2u, 192u);
    }
    return;
  }

  // DFlash2 cycle observation.
  ++d.dflashCycles;
  if (d.dflashCycles == 1) {
    d.dflashAlEma = al;
    d.dflashTpsEma = tps;
  } else {
    d.dflashAlEma = (1.0F - kAlpha) * d.dflashAlEma + kAlpha * al;
    d.dflashTpsEma = (1.0F - kAlpha) * d.dflashTpsEma + kAlpha * tps;
  }

  // Switch to MTP k=1 only when DFlash2 genuinely underperforms MTP's throughput
  // floor (ultra-high-entropy or long-context valleys where DFlash2 drops below
  // ~1.65 tok/cyc / ~55 tok/s). Riptide's DFlash2 + LookupIndex + StepCosts
  // already exceeds 61-192 tok/s on normal prose, tool calls, and code.
  const bool dflashStruggling = (d.dflashTpsEma < d.mtpTpsEma * 0.90F) && (d.dflashAlEma < 1.65F);
  if (dflashStruggling) {
    ++d.lowStreak;
    if (d.dflashCycles >= 3 && d.lowStreak >= 3) {
      d.useMtp = true;
      d.mtpStepsSinceProbe = 0;
    }
  } else {
    d.lowStreak = 0;
    if (d.dflashCycles >= 4) d.mtpProbeInterval = 24;
  }
}

void Qwen4MtpDraft::addCaptureStreams(metal::CommandGraph &graph, uint32_t lane,
                                      const metal::MetalBuffer &targetStreams, uint32_t rowFirst, uint32_t pathMask,
                                      uint32_t maxRows) {
  LaneState &st = lanes_.at(lane);
  const metal::MtpCaptureParams params{
      layout_.streamWidth(), st.deferredWritePos, kRingTokens, pathMask, rowFirst, maxRows, 0, 0};
  graph.add("mtp_capture_streams", {targetStreams, st.deferredHidden}, params, {maxRows, 1u, 1u}, {256u, 1u, 1u});
}

void Qwen4MtpDraft::noteCaptured(uint32_t lane, std::span<const uint32_t> tokens) {
  if (tokens.empty()) return;
  LaneState &st = lanes_.at(lane);
  for (const uint32_t tok : tokens) {
    st.deferredTokens.push_back(tok);
    st.deferredWritePos = (st.deferredWritePos + 1) % kRingTokens;
  }
  if (st.deferredTokens.size() > kRingTokens) {
    const size_t excess = st.deferredTokens.size() - kRingTokens;
    st.deferredTokens.erase(st.deferredTokens.begin(), st.deferredTokens.begin() + static_cast<std::ptrdiff_t>(excess));
  }
  st.hasTailHidden = true;
}

void Qwen4MtpDraft::addSetTailHidden(metal::CommandGraph &graph, uint32_t lane,
                                     const metal::MetalBuffer &targetStreams, uint32_t sourceRow) {
  LaneState &st = lanes_.at(lane);
  const uint64_t rowBytes = uint64_t{layout_.streamWidth()} * sizeof(float);
  const metal::MetalBuffer src = targetStreams.view(uint64_t{sourceRow} * rowBytes, rowBytes);
  const metal::MtpPackParams params{1u, layout_.hiddenSize, layout_.hyperConnections, 0u};
  const uint32_t total = layout_.streamWidth();
  graph.add("mtp_copy_row_f32_to_bf16", {src, st.tailHidden}, params, {(total + 255u) / 256u, 1u, 1u}, {256u, 1u, 1u});
  st.hasTailHidden = true;
}

ops::PreparedInput Qwen4MtpDraft::addMix(metal::CommandGraph &graph, const Qwen4HyperWeights &hyper,
                                         metal::MetalBuffer output, uint32_t rows, bool combines,
                                         const ops::Projection *next) const {
  const ops::Linear &lin = operators_.linear();
  const ops::HyperShape hs = hyperShape(layout_);
  const ops::LinearScratch ls{
      scratch_.linearInput, scratch_.linearSums, scratch_.linearPartials, scratch_.linearCounters, {}};
  const ops::LinearPlan downPlan = lin.plan(hyper.down, rows);
  const ops::LinearPlan upPlan = lin.plan(hyper.up, rows);
  ops::PreparedInput normPrepared = ops::HyperConnection::addNorm(
      graph, scratch_.streams, hyper.norm, hyper.inject, scratch_.normalized, scratch_.weights, hs, rows,
      combines ? scratch_.branch : metal::MetalBuffer{}, {scratch_.hyperNormPartials, scratch_.hyperNormCounters},
      operators_.hyperNormGroupRows(rows), ls, downPlan.input());
  const bool lowTableInDown = upPlan.input() == ops::LinearInput::Table16F &&
                              hs.streams == HYPER_CONNECTION_MAXIMUM_STREAMS &&
                              ops::Linear::takesHyperLowTable16F(downPlan, hyper.down);
  if (lowTableInDown) {
    lin.addHyperLowTable16F(graph,
                            {.input = scratch_.normalized, .output = scratch_.low, .scratch = ls,
                             .prepared = std::move(normPrepared)},
                            hyper.down, downPlan, scratch_.lowTable, scratch_.lowSums);
    ops::LinearScratch upLs = ls;
    upLs.input = scratch_.lowTable;
    upLs.sums = scratch_.lowSums;
    lin.add(graph,
            {.input = scratch_.low, .output = scratch_.gate, .scratch = upLs,
             .prepared = {scratch_.low, ops::LinearInput::Table16F}},
            hyper.up, upPlan);
  } else {
    const bool lowInDown = upPlan.input() == ops::LinearInput::Plain && ops::Linear::takesHyperLow(downPlan, hyper.down);
    lin.add(graph,
            {.input = scratch_.normalized, .output = scratch_.low, .scratch = ls,
             .prepared = std::move(normPrepared)},
            hyper.down,
            lowInDown ? lin.plan(hyper.down, rows, ops::LinearEpilogue::HyperLow) : downPlan);
    ops::PreparedInput prepared =
        lowInDown ? ops::PreparedInput{}
                  : ops::HyperConnection::addLow(graph, scratch_.low, hs, rows, ls, upPlan.input());
    lin.add(graph, {.input = scratch_.low, .output = scratch_.gate, .scratch = ls, .prepared = std::move(prepared)},
            hyper.up, upPlan);
  }
  const ops::LinearInput nextLayout = next ? lin.plan(*next, rows).input() : ops::LinearInput::Plain;
  return ops::HyperConnection::addMix(graph, scratch_.normalized, scratch_.gate, std::move(output), hs, rows, ls,
                                      nextLayout);
}

void Qwen4MtpDraft::addForward(metal::CommandGraph &graph, uint32_t lane, uint32_t rows,
                               std::span<const uint32_t> tokenIds, const metal::MetalBuffer &hidden4s,
                               bool hiddenIsFp32, uint32_t startPos, bool computeArgmax,
                               const ops::EmbeddingWeights &tokenEmbedding, const ops::Projection &logitsProjection,
                               const metal::MetalBuffer &ropeInverseFrequencies, float ropeScale, bool reverseOrder) {
  if (rows == 0 || rows > kMaxIngestRows || tokenIds.size() != rows)
    throw std::invalid_argument("invalid Qwen4MtpDraft::addForward row count");
  LaneState &st = lanes_.at(lane);
  const uint32_t H = layout_.hiddenSize;
  const uint32_t S = layout_.hyperConnections;
  const ops::Linear &lin = operators_.linear();
  const ops::LinearScratch ls{
      scratch_.linearInput, scratch_.linearSums, scratch_.linearPartials, scratch_.linearCounters, {}};

  // Write tokens and M-RoPE (t, h, w) positions into shared buffers.
  std::memcpy(scratch_.tokens.contents(), tokenIds.data(), rows * sizeof(uint32_t));
  auto *pos = static_cast<uint32_t *>(scratch_.positions.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t p = startPos + r;
    pos[3 * r + 0] = p;
    pos[3 * r + 1] = p;
    pos[3 * r + 2] = p;
  }

  // 1. Token embedding lookup using target's shared embedding table.
  ops::Embedding::add(graph, scratch_.tokens, tokenEmbedding, scratch_.embed, rows);

  // 2. Fuse enorm(embed) + hnorm(hidden4s) -> ehIn[rows * 4, 2 * H].
  const metal::MtpFuseParams fuseParams{rows, H, S, reverseOrder ? 1u : 0u};
  graph.add(hiddenIsFp32 ? "mtp_fuse_eh_f32" : "mtp_fuse_eh_bf16",
            {scratch_.embed, hidden4s, weights_.enorm.buffer, weights_.hnorm.buffer, scratch_.ehIn}, fuseParams,
            {rows, 1u, 1u}, {256u, 1u, 1u});

  // 3. Project [rows * 4, 4096] -> [rows * 4, 2048] via eh_proj, pack to fp32 streams[rows, 8192].
  lin.addProjection(graph, scratch_.ehIn, weights_.ehProj, scratch_.ehOut, rows * S, ls);
  const metal::MtpPackParams packParams{rows, H, S, 0u};
  const uint32_t streamElems = rows * S * H;
  graph.add("mtp_pack_streams", {scratch_.ehOut, scratch_.streams}, packParams,
            {(streamElems + 255u) / 256u, 1u, 1u}, {256u, 1u, 1u});

  // 4. RoPE tables for positions [startPos .. startPos + rows).
  const RopeTableParams ropeParams{rows, 0u, ropeScale};
  ops::RoPE::addTables(graph, scratch_.positions, scratch_.positions, ropeInverseFrequencies, ropeInverseFrequencies,
                       scratch_.ropeCos, scratch_.ropeSin, scratch_.ropeCos, scratch_.ropeSin, ropeParams,
                       kMaxIngestRows, layout_.rotaryPairs);

  // 5. Attention hyper-connection mix -> QKV projection -> Q/K norm + RoPE + KV write -> GQA + gate -> O proj.
  ops::PreparedInput qkvPrepared =
      addMix(graph, weights_.mixerHyper, scratch_.mixed, rows, false, &weights_.attention.inputProjection);
  const ops::LinearPlan qkvPlan = lin.plan(weights_.attention.inputProjection, rows);
  lin.add(graph, {.input = scratch_.mixed, .output = scratch_.qkv, .scratch = ls, .prepared = std::move(qkvPrepared)},
          weights_.attention.inputProjection, qkvPlan);

  const metal::MtpQkvParams qkvParams{rows,
                                      layout_.attentionQueryHeads,
                                      layout_.attentionKvHeads,
                                      layout_.attentionHeadDimension,
                                      layout_.rotaryPairs,
                                      st.kvWritePos,
                                      kRingTokens,
                                      0u};
  graph.add("mtp_qkv_rope_write",
            {scratch_.qkv, weights_.attention.queryNorm.buffer, weights_.attention.keyNorm.buffer, scratch_.ropeCos,
             scratch_.ropeSin, scratch_.queries, st.kvK, st.kvV},
            qkvParams, {layout_.attentionQueryHeads + layout_.attentionKvHeads, rows, 1u},
            {layout_.attentionHeadDimension, 1u, 1u});

  const metal::MtpAttnParams attnParams{rows,
                                        layout_.attentionQueryHeads,
                                        layout_.attentionKvHeads,
                                        layout_.attentionHeadDimension,
                                        st.kvLen,
                                        st.kvWritePos,
                                        kRingTokens,
                                        1.0F / std::sqrt(static_cast<float>(layout_.attentionHeadDimension))};
  const bool sg32Attn = layout_.attentionHeadDimension == 256u;
  graph.add(sg32Attn ? "mtp_attention_bf16_sg32" : "mtp_attention_bf16",
            {scratch_.queries, scratch_.qkv, st.kvK, st.kvV, scratch_.attnOut}, attnParams,
            {layout_.attentionQueryHeads, rows, 1u}, {sg32Attn ? 32u : layout_.attentionHeadDimension, 1u, 1u});

  lin.addProjection(graph, scratch_.attnOut, weights_.attention.outputProjection, scratch_.branch, rows, ls);

  // 6. FFN hyper-connection mix (combines attn branch) -> 256-expert Kitani MoE -> combine.
  static_cast<void>(addMix(graph, weights_.ffnHyper, scratch_.mixed, rows, true, nullptr));
  const ops::MoePlan moePlan =
      operators_.moe(layout_.moeBlockShape(), weights_.ffn.router.formatId, rows, ops::StepKind::Decode);
  const ops::MoeBuffers moeBufs{
      .input = scratch_.mixed, .residual = scratch_.zeros, .output = scratch_.branch, .scratch = scratch_.moe};
  ops::MoE::addRouting(graph, moeBufs, weights_.ffn, moePlan);
  ops::MoE::addRouted(graph, moeBufs, weights_.ffn, moePlan);

  if (computeArgmax) {
    // Combine FFN branch into streams inside headHyper's addMix, then run shared lm_head on the last row!
    ops::PreparedInput headPrepared =
        addMix(graph, weights_.headHyper, scratch_.mixed, rows, true, rows == 1u ? &logitsProjection : nullptr);
    const uint64_t rowBytes = uint64_t{H} * sizeof(uint16_t);
    const metal::MetalBuffer lastMixed = sliceRows(scratch_.mixed, rows - 1, 1, rowBytes);
    const ops::LinearPlan headPlan = lin.plan(logitsProjection, 1);
    lin.add(graph,
            {.input = lastMixed,
             .output = scratch_.logits,
             .scratch = ls,
             .prepared = rows == 1u ? std::move(headPrepared) : ops::PreparedInput{}},
            logitsProjection, headPlan);

    constexpr uint32_t kShards = 128;
    const metal::MtpArgmaxParams amParams{layout_.vocabularySize, kShards, 0u, 0u};
    graph.add("mtp_argmax_sharded", {scratch_.logits, scratch_.partialVals, scratch_.partialIds}, amParams,
              {kShards, 1u, 1u}, {256u, 1u, 1u});
    graph.add("mtp_argmax_reduce", {scratch_.partialVals, scratch_.partialIds, scratch_.outToken}, amParams,
              {1u, 1u, 1u}, {256u, 1u, 1u});
  } else {
    ops::HyperConnection::addCombine(graph, scratch_.streams, scratch_.branch, scratch_.weights, hyperShape(layout_),
                                     rows);
  }
}

uint32_t Qwen4MtpDraft::addCatchUpAndDraft(metal::CommandGraph &graph, uint32_t lane, uint32_t anchorToken,
                                           const ops::EmbeddingWeights &tokenEmbedding,
                                           const ops::Projection &logitsProjection,
                                           const metal::MetalBuffer &ropeInverseFrequencies, float ropeScale,
                                           bool reverseOrder) {
  LaneState &st = lanes_.at(lane);
  // Note: for multi-chunk catch-up > kMaxIngestRows, caller may invoke in chunks;
  // here we ingest up to kMaxIngestRows - 1 most recent deferred pairs + current anchor.
  const uint32_t SW = layout_.streamWidth();
  const uint64_t rowBytes = uint64_t{SW} * sizeof(uint16_t);
  const size_t avail = st.deferredTokens.size();
  const uint32_t take = static_cast<uint32_t>(std::min<size_t>(avail, kMaxIngestRows - 1));

  std::vector<uint32_t> batchTokens;
  batchTokens.reserve(take + 1);
  if (take > 0) {
    // Copy the `take` most recent deferred hidden slots into contiguous scratch_.gatherHidden.
    const size_t startIdx = avail - take;
    const uint32_t firstRingSlot = (st.deferredWritePos + kRingTokens - take) % kRingTokens;
    for (uint32_t i = 0; i < take; ++i) {
      batchTokens.push_back(st.deferredTokens[startIdx + i]);
      const uint32_t slot = (firstRingSlot + i) % kRingTokens;
      ops::RowCopy::add(graph, st.deferredHidden, {slot, SW, 0}, scratch_.gatherHidden, {i, SW, 0}, 1, SW);
    }
    // Final row uses tailHidden paired with anchorToken.
    ops::RowCopy::add(graph, st.tailHidden, {0, SW, 0}, scratch_.gatherHidden, {take, SW, 0}, 1, SW);
    batchTokens.push_back(anchorToken);
    addForward(graph, lane, take + 1, batchTokens, scratch_.gatherHidden, false, st.kvWritePos, true, tokenEmbedding,
               logitsProjection, ropeInverseFrequencies, ropeScale, reverseOrder);
    st.deferredTokens.clear();
    return take + 1;
  }

  // Already caught up: 1-row fast path.
  static_cast<void>(rowBytes);
  addSingleDraft(graph, lane, anchorToken, tokenEmbedding, logitsProjection, ropeInverseFrequencies, ropeScale,
                 reverseOrder);
  return 1;
}

void Qwen4MtpDraft::addSingleDraft(metal::CommandGraph &graph, uint32_t lane, uint32_t anchorToken,
                                   const ops::EmbeddingWeights &tokenEmbedding,
                                   const ops::Projection &logitsProjection,
                                   const metal::MetalBuffer &ropeInverseFrequencies, float ropeScale,
                                   bool reverseOrder) {
  LaneState &st = lanes_.at(lane);
  const std::array<uint32_t, 1> tok{anchorToken};
  addForward(graph, lane, 1u, tok, st.tailHidden, false, st.kvWritePos, true, tokenEmbedding, logitsProjection,
             ropeInverseFrequencies, ropeScale, reverseOrder);
}

void Qwen4MtpDraft::advanceKv(uint32_t lane, uint32_t committedRows) {
  LaneState &st = lanes_.at(lane);
  st.kvWritePos += committedRows;
  st.kvLen = std::min(st.kvLen + committedRows, kRingTokens);
}

uint32_t Qwen4MtpDraft::readDraftToken() const noexcept {
  return *static_cast<const uint32_t *>(scratch_.outToken.contents());
}

} // namespace splash::model
