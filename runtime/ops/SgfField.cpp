#include "ops/SgfField.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace splash::ops {

namespace {

uint32_t parseEnvU32(const char *name, uint32_t fallback, uint32_t minVal, uint32_t maxVal) {
  const char *raw = std::getenv(name);
  if (!raw || !*raw) return fallback;
  uint32_t parsed = 0;
  const char *end = raw + std::strlen(raw);
  const auto [ptr, ec] = std::from_chars(raw, end, parsed);
  if (ec != std::errc{} || ptr != end) return fallback;
  return std::clamp(parsed, minVal, maxVal);
}

float parseEnvF32(const char *name, float fallback, float minVal, float maxVal) {
  const char *raw = std::getenv(name);
  if (!raw || !*raw) return fallback;
  char *end = nullptr;
  const float parsed = std::strtof(raw, &end);
  if (end == raw || !std::isfinite(parsed)) return fallback;
  return std::clamp(parsed, minVal, maxVal);
}

uint32_t alignUpPage(uint32_t tokens) noexcept {
  return ((tokens + kv::kPageTokens - 1) / kv::kPageTokens) * kv::kPageTokens;
}

uint32_t nextPow2(uint32_t v) noexcept {
  uint32_t p = 1;
  while (p < v && p < (1u << 20)) p <<= 1u;
  return p;
}

} // namespace

SgfConfig SgfConfig::fromEnvironment() {
  SgfConfig cfg;
  if (const char *enabled = std::getenv("SPLASH_SGF_KV")) {
    cfg.enabled = (enabled[0] == '1' || enabled[0] == 'y' || enabled[0] == 'Y' || enabled[0] == 't' ||
                   enabled[0] == 'T');
  }
  cfg.anchorTokens = alignUpPage(parseEnvU32("SPLASH_SGF_ANCHOR", cfg.anchorTokens, 32, 1024));
  cfg.gistBudget = alignUpPage(parseEnvU32("SPLASH_SGF_WELLS", cfg.gistBudget, 64, 4096));
  cfg.recalledBudget = alignUpPage(parseEnvU32("SPLASH_SGF_RECALL", cfg.recalledBudget, 0, 1024));
  cfg.windowTokens = alignUpPage(parseEnvU32("SPLASH_SGF_WINDOW", cfg.windowTokens, 64, 2048));
  cfg.absorbBatchTokens = alignUpPage(parseEnvU32("SPLASH_SGF_ABSORB_BATCH", cfg.absorbBatchTokens, 64, 2048));
  cfg.massBiasScale = parseEnvF32("SPLASH_SGF_MASS_BIAS", cfg.massBiasScale, 0.0F, 2.0F);
  cfg.alphaMass = parseEnvF32("SPLASH_SGF_ALPHA_MASS", cfg.alphaMass, 0.0F, 5.0F);
  cfg.alphaHeat = parseEnvF32("SPLASH_SGF_ALPHA_HEAT", cfg.alphaHeat, 0.0F, 5.0F);
  cfg.alphaTopic = parseEnvF32("SPLASH_SGF_ALPHA_TOPIC", cfg.alphaTopic, 0.0F, 5.0F);
  cfg.sharpnessRatio = parseEnvF32("SPLASH_SGF_SHARPNESS_RATIO", cfg.sharpnessRatio, 1.0F, 64.0F);
  cfg.heatDecay = parseEnvF32("SPLASH_SGF_HEAT_DECAY", cfg.heatDecay, 0.5F, 1.0F);
  cfg.topicEma = parseEnvF32("SPLASH_SGF_TOPIC_EMA", cfg.topicEma, 0.001F, 0.5F);
  if (const char *dir = std::getenv("SPLASH_SGF_DISK_DIR"); dir && *dir) {
    cfg.diskDir = dir;
  }
  return cfg;
}

bool SgfField::supports(kv::Layout layout) noexcept {
  if (!layout.valid()) return false;
  if (layout.attentionLayers == 0 || layout.attentionLayers > SPLASH_SGF_MAX_LAYERS) return false;
  if (layout.headDimension != 256) return false;
  if (layout.kvHeads != 2 && layout.kvHeads != 4) return false;
  if (layout.kvHeads == 4 && layout.valuesTokenMajor) return false;
  return layout.format == kv::Format::Int8 || layout.format == kv::Format::BFloat16;
}

SgfField::SgfField(metal::MetalBackend &backend, kv::Layout layout, SgfConfig config)
    : layout_(layout), config_(std::move(config)) {
  if (!supports(layout_)) {
    throw std::invalid_argument("SgfField does not support this KV layout");
  }
  config_.anchorTokens = alignUpPage(std::max(config_.anchorTokens, kv::kPageTokens));
  config_.gistBudget = alignUpPage(std::max(config_.gistBudget, kv::kPageTokens));
  config_.recalledBudget = alignUpPage(config_.recalledBudget);
  config_.windowTokens = alignUpPage(std::max(config_.windowTokens, kv::kPageTokens));
  config_.absorbBatchTokens = alignUpPage(std::max(config_.absorbBatchTokens, kv::kPageTokens));

  totalHeads_ = layout_.attentionLayers * layout_.kvHeads;
  maxWells_ = config_.maxWellsPerHead();
  sortScratchCapacity_ = nextPow2(maxWells_);

  const auto alloc = [&](uint64_t bytes, const char *label) {
    metal::MetalBuffer buf = backend.allocateBuffer(std::max<uint64_t>(bytes, 16), metal::BufferStorage::Shared, label);
    residentBytes_ += buf.allocatedBytes();
    return buf;
  };

  const uint64_t headWells = uint64_t{totalHeads_} * maxWells_;
  wellsK_ = alloc(headWells * layout_.headDimension * sizeof(uint16_t), "sgf_wells_k");
  wellsV_ = alloc(headWells * layout_.headDimension * sizeof(uint16_t), "sgf_wells_v");
  wellsMeta_ = alloc(headWells * sizeof(SplashSgfWellMeta), "sgf_wells_meta");
  topicCentroids_ = alloc(uint64_t{totalHeads_} * SPLASH_SGF_TOPIC_COUNT * layout_.headDimension * sizeof(uint16_t),
                          "sgf_topic_centroids");
  topicCounts_ = alloc(uint64_t{totalHeads_} * SPLASH_SGF_TOPIC_COUNT * sizeof(uint32_t), "sgf_topic_counts");
  nnIdx_ = alloc(headWells * sizeof(uint32_t), "sgf_nn_idx");
  nnCost_ = alloc(headWells * sizeof(float), "sgf_nn_cost");
  dirtyFlags_ = alloc(headWells * sizeof(uint32_t), "sgf_dirty_flags");
  headStates_ = alloc(uint64_t{totalHeads_} * sizeof(SplashSgfHeadState), "sgf_head_states");
  orderScratch_ = alloc(uint64_t{totalHeads_} * sortScratchCapacity_ * sizeof(uint32_t), "sgf_order_scratch");
  posScratch_ = alloc(uint64_t{totalHeads_} * sortScratchCapacity_ * sizeof(float), "sgf_pos_scratch");
  wellBias_ = alloc(uint64_t{totalHeads_} * config_.wellBiasStride() * sizeof(float), "sgf_well_bias");
  dummySinkMask_ = alloc(16, "sgf_dummy_sink_mask");

  reset();
}

void SgfField::reset() {
  std::memset(headStates_.contents(), 0, headStates_.sizeBytes());
  std::memset(topicCounts_.contents(), 0, topicCounts_.sizeBytes());
  std::memset(topicCentroids_.contents(), 0, topicCentroids_.sizeBytes());
  std::memset(wellsMeta_.contents(), 0, wellsMeta_.sizeBytes());
  std::memset(wellBias_.contents(), 0, wellBias_.sizeBytes());
  std::memset(dummySinkMask_.contents(), 0, dummySinkMask_.sizeBytes());

  auto *costs = static_cast<float *>(nnCost_.contents());
  const size_t nCost = nnCost_.sizeBytes() / sizeof(float);
  std::fill(costs, costs + nCost, std::numeric_limits<float>::infinity());
}

metal::MetalBuffer SgfField::layerWellBias(uint32_t attentionLayer) const {
  if (attentionLayer >= layout_.attentionLayers) {
    throw std::out_of_range("SgfField::layerWellBias layer out of range");
  }
  const uint64_t layerBytes = uint64_t{layout_.kvHeads} * config_.wellBiasStride() * sizeof(float);
  return wellBias_.view(uint64_t{attentionLayer} * layerBytes, layerBytes);
}

SgfStats SgfField::readStats() const {
  SgfStats stats;
  stats.residentBytes = residentBytes_;
  const auto *states = static_cast<const SplashSgfHeadState *>(headStates_.contents());
  if (!totalHeads_) return stats;
  stats.activeWellsMin = std::numeric_limits<uint32_t>::max();
  for (uint32_t h = 0; h < totalHeads_; ++h) {
    stats.activeWellsMin = std::min(stats.activeWellsMin, states[h].count);
    stats.activeWellsMax = std::max(stats.activeWellsMax, states[h].count);
    stats.totalAbsorbed += states[h].absorbed_total;
    stats.totalMerges += states[h].merges_done;
  }
  return stats;
}

const char *SgfField::absorbKernel() const {
  const bool q8 = layout_.format == kv::Format::Int8;
  if (layout_.kvHeads == 2) {
    if (layout_.valuesTokenMajor) return q8 ? "sgf_absorb_q8_kv2_vt" : "sgf_absorb_bf16_kv2_vt";
    return q8 ? "sgf_absorb_q8_kv2_dm" : "sgf_absorb_bf16_kv2_dm";
  }
  return q8 ? "sgf_absorb_q8_kv4_dm" : "sgf_absorb_bf16_kv4_dm";
}

const char *SgfField::materializeKernel() const {
  const bool q8 = layout_.format == kv::Format::Int8;
  if (layout_.kvHeads == 2) {
    if (layout_.valuesTokenMajor) return q8 ? "sgf_materialize_q8_kv2_vt" : "sgf_materialize_bf16_kv2_vt";
    return q8 ? "sgf_materialize_q8_kv2_dm" : "sgf_materialize_bf16_kv2_dm";
  }
  return q8 ? "sgf_materialize_q8_kv4_dm" : "sgf_materialize_bf16_kv4_dm";
}

const char *SgfField::shiftKernel() const {
  const bool q8 = layout_.format == kv::Format::Int8;
  if (layout_.kvHeads == 2) {
    if (layout_.valuesTokenMajor) return q8 ? "sgf_shift_q8_kv2_vt" : "sgf_shift_bf16_kv2_vt";
    return q8 ? "sgf_shift_q8_kv2_dm" : "sgf_shift_bf16_kv2_dm";
  }
  return q8 ? "sgf_shift_q8_kv4_dm" : "sgf_shift_bf16_kv4_dm";
}

void SgfField::addAbsorb(metal::CommandGraph &graph, const metal::MetalBuffer &pageTable,
                         std::span<const SplashKvLayer> kvLayers, const metal::MetalBuffer &invFreq,
                         uint32_t srcSlotBegin, uint32_t count, uint32_t storedPosBegin, uint32_t truePosBegin,
                         float ropeScale, const metal::MetalBuffer *sinkMask) const {
  if (!count) return;
  if (kvLayers.size() != layout_.attentionLayers) {
    throw std::invalid_argument("SgfField::addAbsorb layer count mismatch");
  }
  if (count > config_.absorbBatchTokens) {
    throw std::invalid_argument("SgfField::addAbsorb batch exceeds absorbBatchTokens");
  }

  SplashSgfAbsorbParams params{};
  params.layers = layout_.attentionLayers;
  params.kv_heads = layout_.kvHeads;
  params.max_wells = maxWells_;
  params.src_slot_begin = srcSlotBegin;
  params.count = count;
  params.stored_pos_begin = storedPosBegin;
  params.true_pos_begin = truePosBegin;
  params.rope_scale = ropeScale;
  params.has_sink_mask = sinkMask ? 1u : 0u;
  for (uint32_t l = 0; l < layout_.attentionLayers; ++l) params.kv_layers[l] = kvLayers[l];

  graph.add(absorbKernel(),
            {pageTable, invFreq, sinkMask ? *sinkMask : dummySinkMask_, wellsK_, wellsV_, wellsMeta_, headStates_},
            params, {count, layout_.kvHeads, layout_.attentionLayers}, {layout_.headDimension, 1, 1});
}

void SgfField::addMerge(metal::CommandGraph &graph, uint32_t absorbedCount) const {
  if (!absorbedCount) return;
  SplashSgfMergeParams params{};
  params.layers = layout_.attentionLayers;
  params.kv_heads = layout_.kvHeads;
  params.max_wells = maxWells_;
  params.budget = config_.gistBudget;
  params.absorbed_count = absorbedCount;
  params.pad0 = 0;
  params.alpha_mass = config_.alphaMass;
  params.alpha_heat = config_.alphaHeat;
  params.alpha_topic = config_.alphaTopic;
  params.sharpness_ratio = config_.sharpnessRatio;
  params.heat_decay = config_.heatDecay;
  params.topic_ema = config_.topicEma;

  // Step 1: Compact newly absorbed slots and update the online topic codebook.
  graph.add("sgf_compact_topics_d256",
            {wellsK_, wellsV_, wellsMeta_, topicCentroids_, topicCounts_, headStates_}, params,
            {layout_.kvHeads, layout_.attentionLayers, 1}, {layout_.headDimension, 1, 1});

  // Step 2: Run massively-parallel reciprocal-NN merge rounds across all GPU cores.
  // Each kernel early-outs immediately once count <= budget; the final pass finishes any
  // remaining tail with exact incremental NN merging.
  const uint32_t rounds = std::clamp((absorbedCount + 255u) / 256u + 2u, 4u, 8u);
  for (uint32_t round = 0; round < rounds; ++round) {
    SplashSgfMergeParams roundParams = params;
    roundParams.pad0 = (round + 1 == rounds) ? 1u : 0u;
    graph.add("sgf_build_nn_d256", {wellsK_, wellsMeta_, nnIdx_, nnCost_, headStates_}, roundParams,
              {maxWells_, layout_.kvHeads, layout_.attentionLayers}, {layout_.headDimension, 1, 1});
    graph.add("sgf_merge_batch_d256",
              {wellsK_, wellsV_, wellsMeta_, nnIdx_, nnCost_, dirtyFlags_, headStates_}, roundParams,
              {layout_.kvHeads, layout_.attentionLayers, 1}, {layout_.headDimension, 1, 1});
  }
}

void SgfField::addMaterialize(metal::CommandGraph &graph, const metal::MetalBuffer &pageTable,
                              std::span<const SplashKvLayer> kvLayers, const metal::MetalBuffer &invFreq,
                              uint32_t trueLength, uint32_t windowPlusBridge, float ropeScale) const {
  if (kvLayers.size() != layout_.attentionLayers) {
    throw std::invalid_argument("SgfField::addMaterialize layer count mismatch");
  }
  SplashSgfMaterializeParams params{};
  params.layers = layout_.attentionLayers;
  params.kv_heads = layout_.kvHeads;
  params.max_wells = maxWells_;
  params.anchor_tokens = config_.anchorTokens;
  params.gist_span = config_.gistBudget;
  params.window_plus_bridge = windowPlusBridge;
  params.true_length = trueLength;
  params.bias_stride = config_.wellBiasStride();
  params.rope_scale = ropeScale;
  params.mass_bias_scale = config_.massBiasScale;
  for (uint32_t l = 0; l < layout_.attentionLayers; ++l) params.kv_layers[l] = kvLayers[l];

  // Pass A: Bitonic sort + exact §3.2 age-map upward spacing (1 TG per head).
  graph.add("sgf_plan_frame", {wellsMeta_, headStates_, orderScratch_, posScratch_, wellBias_}, params,
            {layout_.kvHeads, layout_.attentionLayers, 1}, {layout_.headDimension, 1, 1});
  // Pass B: Massively parallel forward-RoPE + INT8/BF16 KV page writer (1 TG per gist slot x head x layer).
  graph.add(materializeKernel(),
            {wellsK_, wellsV_, wellsMeta_, headStates_, orderScratch_, posScratch_, pageTable, invFreq, wellBias_},
            params, {config_.gistBudget, layout_.kvHeads, layout_.attentionLayers}, {layout_.headDimension, 1, 1});
}

void SgfField::addShift(metal::CommandGraph &graph, const metal::MetalBuffer &srcPageTable,
                        const metal::MetalBuffer &dstPageTable, std::span<const SplashKvLayer> srcLayers,
                        std::span<const SplashKvLayer> dstLayers, const metal::MetalBuffer &invFreq,
                        uint32_t srcSlotBegin, uint32_t dstSlotBegin, uint32_t count, int32_t ropeDelta,
                        bool clearBias, float ropeScale) const {
  if (!count) return;
  if (srcLayers.size() != layout_.attentionLayers || dstLayers.size() != layout_.attentionLayers) {
    throw std::invalid_argument("SgfField::addShift layer count mismatch");
  }
  SplashSgfShiftParams params{};
  params.layers = layout_.attentionLayers;
  params.kv_heads = layout_.kvHeads;
  params.src_slot_begin = srcSlotBegin;
  params.dst_slot_begin = dstSlotBegin;
  params.count = count;
  params.rope_delta = ropeDelta;
  params.rope_scale = ropeScale;
  params.clear_bias = clearBias ? 1u : 0u;
  params.bias_stride = config_.wellBiasStride();
  for (uint32_t l = 0; l < layout_.attentionLayers; ++l) {
    params.src_layers[l] = srcLayers[l];
    params.dst_layers[l] = dstLayers[l];
  }

  graph.add(shiftKernel(), {srcPageTable, dstPageTable, invFreq, wellBias_}, params,
            {count, layout_.kvHeads, layout_.attentionLayers}, {layout_.headDimension, 1, 1});
}

void SgfField::clearBiasRange(uint32_t slotBegin, uint32_t count) {
  auto *bias = static_cast<float *>(wellBias_.contents());
  const uint32_t stride = config_.wellBiasStride();
  const uint32_t end = std::min(slotBegin + count, stride);
  if (slotBegin >= end) return;
  for (uint32_t h = 0; h < totalHeads_; ++h) {
    std::fill(bias + uint64_t{h} * stride + slotBegin, bias + uint64_t{h} * stride + end, 0.0F);
  }
}

void SgfField::maskBiasRange(uint32_t slotBegin, uint32_t count) {
  auto *bias = static_cast<float *>(wellBias_.contents());
  const uint32_t stride = config_.wellBiasStride();
  const uint32_t end = std::min(slotBegin + count, stride);
  if (slotBegin >= end) return;
  for (uint32_t h = 0; h < totalHeads_; ++h) {
    std::fill(bias + uint64_t{h} * stride + slotBegin, bias + uint64_t{h} * stride + end, -1e9F);
  }
}

} // namespace splash::ops
