#include "ops/AneMixer.hpp"

#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneMixer.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;

constexpr auto kHandoffBound = std::chrono::seconds(2);
static_assert(kHandoffBound < supervision::kGpuWaitLimit);
constexpr auto kProgramLimit = std::chrono::seconds(120);
constexpr auto kReloadLimit = std::chrono::seconds(10);

std::string dims4(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
  return "[" + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + ", " + std::to_string(d) +
         "]";
}
std::string ten4(const char *type, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
  return std::string("tensor<") + type + ", " + dims4(a, b, c, d) + ">";
}

// Mode 3 FP16 matmul: X[R, K] @ W[K, M] -> Y[R, M] (fastest on Apple7 ANE,
// zero transpose on X and Y, ~0.02% relative RMS with power-of-two scaling).
std::string makeMatmulFunction(const std::string &name, const ane::Surface &xSurf, const ane::Surface &wSurf,
                               const ane::Surface &ySurf, uint32_t R, uint32_t K, uint32_t M) {
  std::string params = xSurf.bufferType(R, K) + " x, " + wSurf.bufferType(K, M) + " w";
  std::string body;
  auto line = [&](const std::string &s) { body += "        " + s + ";\n"; };
  line(ten4("fp16", 1, 1, R, K) + " x_t = tensor_buffer_to_tensor<ios17>(input = x)");
  line(ten4("fp16", 1, 1, K, M) + " w_t = tensor_buffer_to_tensor<ios17>(input = w)");
  line(ten4("fp16", 1, 1, R, M) +
       " y_t = matmul(transpose_x = bool(false), transpose_y = bool(false), x = x_t, y = w_t)");
  line(ySurf.bufferType(R, M) +
       " y = tensor_to_tensor_buffer<ios17>(input = y_t, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" +
       ySurf.strides(R) + "))");
  return "    func " + name + "<ios18>(" + params + ") {\n" + body + "    } -> (y);\n";
}

std::vector<uint32_t> defaultFunctionRows() {
  std::vector<uint32_t> rows;
  for (uint32_t r = AneMixer::kMinFunctionRows; r <= AneMixer::kMaxFunctionRows; r += AneMixer::kFunctionStep)
    rows.push_back(r);
  return rows;
}

} // namespace

const char *AneMixer::unsupported(std::span<const LayerSpec> layers) {
  if (layers.empty()) return "ANE mixer has no layers";
  if (uint64_t{layers.size()} * kSteps > kMostInFlight)
    return "ANE mixer exceeds max in-flight evaluations per program";
  uint32_t hidden = 0, attnWidth = 0, gdnCols = 0, attnCols = 0;
  for (const LayerSpec &spec : layers) {
    if (!spec.inputProjection || !spec.outputProjection) return "ANE mixer layer missing projection";
    if (spec.inputProjection->blocks().segments.empty() || spec.outputProjection->blocks().segments.empty())
      return "ANE mixer requires blocked quantized projections";
    if (spec.inputProjection->rotation || spec.outputProjection->rotation)
      return "ANE mixer requires unrotated projections";
    const uint32_t h = spec.inputProjection->inputSize;
    const uint32_t aw = spec.outputProjection->inputSize;
    if (!hidden) {
      hidden = h;
      attnWidth = aw;
    } else if (h != hidden || aw != attnWidth) {
      return "ANE mixer layers differ in hidden or attention width";
    }
    if (hidden % 128 != 0 || attnWidth % 128 != 0)
      return "ANE mixer requires hidden and attention widths divisible by 128";
    if (spec.outputProjection->outputSize != hidden || !spec.outputProjection->takesPlaneViews())
      return "ANE mixer output projection must be a single unrotated quantized tensor";
    uint32_t qCols = 0;
    for (const QuantizedSegment &s : spec.inputProjection->blocks().segments) {
      if (s.isFloat()) continue;
      if (s.layout != QuantizedSegment::Layout::Planes || s.outputSize % ANE_MIXER_WEIGHT_TILE != 0 ||
          s.columnOffset != qCols)
        return "ANE mixer input segments must be contiguous leading planes aligned to 32";
      qCols += s.outputSize;
    }
    if (!qCols) return "ANE mixer input projection has no quantized segments";
    uint32_t &expected = spec.isAttention ? attnCols : gdnCols;
    if (!expected) expected = qCols;
    else if (expected != qCols) return "ANE mixer input projection widths differ across layers";
  }
  return nullptr;
}

AneMixer::AneMixer(metal::MetalBackend &backend, const Linear &, std::span<const LayerSpec> layers,
                   std::function<bool()> interrupted, bool offloadOutput)
    : backend_(backend), offloadOutput_(offloadOutput) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  if (const auto reason = ane::unavailable()) throw std::runtime_error(*reason);
  for (uint32_t i = 0; i < kSteps; ++i) handoffIn_[i] = std::make_unique<ane::Handoff>(backend_, kHandoffBound);
  for (uint32_t i = 0; i < 2; ++i) handoffOut_[i] = std::make_unique<ane::Handoff>(backend_, kHandoffBound);

  hiddenSize_ = layers.front().inputProjection->inputSize;
  attentionWidth_ = layers.front().outputProjection->inputSize;
  functionRows_ = defaultFunctionRows();

  layers_.reserve(layers.size());
  for (const LayerSpec &spec : layers) {
    LayerData data;
    data.isAttention = spec.isAttention;
    data.origInput = spec.inputProjection;
    data.origOutput = spec.outputProjection;
    data.inputTotalCols = spec.inputProjection->outputSize;
    for (const QuantizedSegment &s : spec.inputProjection->blocks().segments) {
      if (s.isFloat()) {
        data.inputFloatTails.push_back(s);
      } else {
        data.inputAneSegments.push_back({{s.plane0, s.plane1Slot(), s.meta},
                                         s.inputSize / 32,
                                         s.formatId,
                                         s.outputSize,
                                         s.columnOffset});
        data.inputAneCols += s.outputSize;
      }
    }
    const QuantizedSegment &outSeg = spec.outputProjection->blocks().segments.front();
    data.outputAneSegment = {{outSeg.plane0, outSeg.plane1Slot(), outSeg.meta},
                             outSeg.inputSize / 32,
                             outSeg.formatId,
                             hiddenSize_,
                             0};
    if (spec.isAttention) attnAneCols_ = data.inputAneCols;
    else gdnAneCols_ = data.inputAneCols;
    maxInputAneCols_ = std::max(maxInputAneCols_, data.inputAneCols);
    layers_.push_back(std::move(data));
  }

  const auto makeBuf = [&](uint64_t bytes, const char *label) {
    metal::MetalBuffer b = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    allocatedBytes_ += b.allocatedBytes();
    return b;
  };
  const auto makeSurf = [&](uint32_t rows, uint32_t width) {
    ane::Surface s = ane::Surface::create(backend_, rows, width, Element::Float16);
    allocatedBytes_ += s.buffer.allocatedBytes();
    return s;
  };

  for (uint32_t i = 0; i < kSteps; ++i) {
    xIn_[i] = makeSurf(kMaxFunctionRows, hiddenSize_);
    yIn_[i] = makeSurf(kMaxFunctionRows, maxInputAneCols_);
    xInScales_[i] = makeBuf(uint64_t{kMaxFunctionRows} * sizeof(float), "ane mixer x_in scales");
  }
  for (uint32_t i = 0; i < 2; ++i) wIn_[i] = makeSurf(hiddenSize_, maxInputAneCols_);
  wInScales_ = makeBuf(uint64_t{layers_.size()} * maxInputAneCols_ * sizeof(float), "ane mixer w_in scales");
  status_ = makeBuf(sizeof(uint32_t), "ane mixer status");
  *static_cast<uint32_t *>(status_.contents()) = 0;

  if (offloadOutput_) {
    for (uint32_t i = 0; i < 2; ++i) {
      xOut_[i] = makeSurf(kMaxFunctionRows, attentionWidth_);
      wOut_[i] = makeSurf(attentionWidth_, hiddenSize_);
      yOut_[i] = makeSurf(kMaxFunctionRows, hiddenSize_);
      xOutScales_[i] = makeBuf(uint64_t{kMaxFunctionRows} * sizeof(float), "ane mixer x_out scales");
    }
    wOutScales_ = makeBuf(uint64_t{layers_.size()} * hiddenSize_ * sizeof(float), "ane mixer w_out scales");
  }

  // Program 1: GDN + Attention inputProjection across R = 256..768 (10 functions).
  {
    std::string mil = "program(1.3)\n{\n";
    for (uint32_t R : functionRows_) {
      if (gdnAneCols_)
        mil += makeMatmulFunction("gdn_" + std::to_string(R), xIn_[0], wIn_[0], yIn_[0], R, hiddenSize_, gdnAneCols_);
      if (attnAneCols_)
        mil += makeMatmulFunction("attn_" + std::to_string(R), xIn_[0], wIn_[0], yIn_[0], R, hiddenSize_, attnAneCols_);
    }
    mil += "}\n";
    progIn_ = std::make_unique<ane::Program>(mil, std::span<const uint8_t>{},
                                             ane::Program::Limits{kProgramLimit, interrupted});
    const auto bindIn = [&](const std::string &fn, uint32_t slot, uint32_t wSet) {
      const uint32_t proc = progIn_->procedure(fn);
      std::vector<ane::Surface> ins;
      for (const std::string &nm : progIn_->inputs(proc)) ins.push_back(nm == "x" ? xIn_[slot] : wIn_[wSet]);
      return progIn_->bind(proc, ins, yIn_[slot]);
    };
    if (gdnAneCols_) gdnBindings_.reserve(functionRows_.size());
    if (attnAneCols_) attnBindings_.reserve(functionRows_.size());
    for (uint32_t R : functionRows_) {
      const std::string gdnFn = "gdn_" + std::to_string(R);
      const std::string attnFn = "attn_" + std::to_string(R);
      if (gdnAneCols_) {
        gdnBindings_.push_back({std::array{bindIn(gdnFn, 0, 0), bindIn(gdnFn, 0, 1)},
                                std::array{bindIn(gdnFn, 1, 0), bindIn(gdnFn, 1, 1)},
                                std::array{bindIn(gdnFn, 2, 0), bindIn(gdnFn, 2, 1)}});
      }
      if (attnAneCols_) {
        attnBindings_.push_back({std::array{bindIn(attnFn, 0, 0), bindIn(attnFn, 0, 1)},
                                 std::array{bindIn(attnFn, 1, 0), bindIn(attnFn, 1, 1)},
                                 std::array{bindIn(attnFn, 2, 0), bindIn(attnFn, 2, 1)}});
      }
    }
  }

  // Program 2: full outputProjection (2048x4096) across R = 256..768 (5 functions).
  if (offloadOutput_) {
    std::string mil = "program(1.3)\n{\n";
    for (uint32_t R : functionRows_)
      mil += makeMatmulFunction("out_" + std::to_string(R), xOut_[0], wOut_[0], yOut_[0], R, attentionWidth_,
                                hiddenSize_);
    mil += "}\n";
    progOut_ = std::make_unique<ane::Program>(mil, std::span<const uint8_t>{},
                                              ane::Program::Limits{kProgramLimit, interrupted});
    outBindings_.reserve(functionRows_.size());
    for (uint32_t R : functionRows_) {
      const uint32_t proc = progOut_->procedure("out_" + std::to_string(R));
      auto makeBind = [&](uint32_t outSlot, uint32_t wSet) {
        std::vector<ane::Surface> ins;
        for (const std::string &nm : progOut_->inputs(proc)) ins.push_back(nm == "x" ? xOut_[outSlot] : wOut_[wSet]);
        return progOut_->bind(proc, ins, yOut_[outSlot]);
      };
      outBindings_.push_back({std::array{makeBind(0, 0), makeBind(0, 1)},
                              std::array{makeBind(1, 0), makeBind(1, 1)}});
    }
  }

  // Precompute per-channel power-of-two weight scales for every layer ONCE on GPU.
  metal::CommandGraph graph;
  for (uint32_t layer = 0; layer < layers_.size(); ++layer) {
    const LayerData &ld = layers_[layer];
    const metal::MetalBuffer inScales = inputWeightScales(layer);
    for (const QuantSegmentRef &seg : ld.inputAneSegments) {
      graph.add("ane_mixer_row_scale_gguf", {seg.buffers[0], seg.buffers[1], seg.buffers[2], inScales},
                AneMixerRowScaleParams{seg.groups, 0, seg.columnOffset, seg.outputSize, seg.format},
                {(seg.outputSize + ANE_MIXER_ROW_SCALE_ROWS - 1) / ANE_MIXER_ROW_SCALE_ROWS, 1, 1},
                {ANE_MIXER_ROW_SCALE_THREADS, 1, 1});
    }
    if (offloadOutput_) {
      const QuantSegmentRef &seg = ld.outputAneSegment;
      graph.add("ane_mixer_row_scale_gguf", {seg.buffers[0], seg.buffers[1], seg.buffers[2], outputWeightScales(layer)},
                AneMixerRowScaleParams{seg.groups, 0, 0, seg.outputSize, seg.format},
                {(seg.outputSize + ANE_MIXER_ROW_SCALE_ROWS - 1) / ANE_MIXER_ROW_SCALE_ROWS, 1, 1},
                {ANE_MIXER_ROW_SCALE_THREADS, 1, 1});
    }
  }
  static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());
}

uint32_t AneMixer::functionIndex(uint32_t rows) const {
  for (uint32_t i = 0; i < functionRows_.size(); ++i)
    if (rows <= functionRows_[i]) return i;
  throw std::invalid_argument("ANE mixer rows exceed max function rows");
}

metal::MetalBuffer AneMixer::inputWeightScales(uint32_t layer) const {
  return backend_.view(wInScales_, uint64_t{layer} * maxInputAneCols_ * sizeof(float),
                       uint64_t{maxInputAneCols_} * sizeof(float));
}

metal::MetalBuffer AneMixer::outputWeightScales(uint32_t layer) const {
  return backend_.view(wOutScales_, uint64_t{layer} * hiddenSize_ * sizeof(float),
                       uint64_t{hiddenSize_} * sizeof(float));
}

bool AneMixer::retired() const {
  for (const auto &h : handoffIn_)
    if (h && h->retired()) return true;
  for (const auto &h : handoffOut_)
    if (h && h->retired()) return true;
  return false;
}

std::string AneMixer::reason() const {
  for (const auto &h : handoffIn_)
    if (h && h->retired()) return h->reason();
  for (const auto &h : handoffOut_)
    if (h && h->retired()) return h->reason();
  return {};
}

bool AneMixer::splits(uint32_t totalRows) const {
  return loaded_ && !retired() && totalRows >= kMinimumRows && totalRows <= kMaximumRows;
}

std::array<uint32_t, AneMixer::kSteps> AneMixer::stepRows(uint32_t totalRows) const {
  if (!splits(totalRows)) return {totalRows, 0, 0};
  // Choose r0, r1 on function boundaries (multiples of 128 in [256, 768])
  // minimizing total ANE padded rows and maximizing balance.
  std::array<uint32_t, 3> best{totalRows / 3, totalRows / 3, totalRows - 2 * (totalRows / 3)};
  uint32_t bestPad = UINT32_MAX;
  uint32_t bestSpread = UINT32_MAX;
  for (uint32_t r0 : functionRows_) {
    for (uint32_t r1 : functionRows_) {
      if (r0 + r1 >= totalRows) continue;
      const uint32_t r2 = totalRows - r0 - r1;
      if (r2 < kMinFunctionRows || r2 > kMaxFunctionRows) continue;
      const uint32_t pad2 = functionRows_[functionIndex(r2)];
      const uint32_t pad = (r0 + r1 + pad2) - totalRows;
      const uint32_t hi = std::max({r0, r1, r2}), lo = std::min({r0, r1, r2});
      const uint32_t spread = hi - lo;
      if (pad < bestPad || (pad == bestPad && spread < bestSpread)) {
        best = {r0, r1, r2};
        bestPad = pad;
        bestSpread = spread;
      }
    }
  }
  return best;
}

bool AneMixer::begin() {
  if (!loaded_ || retired()) return false;
  active_ = true;
  queuedJobs_.clear();
  pendingInputDone_ = {0, 0, 0};
  pendingOutputDone_ = {0, 0};
  *static_cast<uint32_t *>(status_.contents()) = 0;
  return true;
}

void AneMixer::stageLayerIn(metal::CommandGraph &graph, uint32_t layer) const {
  const LayerData &ld = layers_.at(layer);
  const uint32_t wSet = layer & 1u;
  const uint32_t wInStride = wIn_[wSet].strideBytes / sizeof(_Float16);
  const metal::MetalBuffer inScales = inputWeightScales(layer);
  for (const QuantSegmentRef &seg : ld.inputAneSegments) {
    graph.add("ane_mixer_stage_weights_gguf",
              {seg.buffers[0], seg.buffers[1], seg.buffers[2], inScales, wIn_[wSet].buffer},
              AneMixerStageWeightParams{seg.groups, 0, seg.columnOffset, seg.outputSize, wInStride, seg.format},
              {(seg.outputSize + ANE_MIXER_WEIGHT_TILE - 1) / ANE_MIXER_WEIGHT_TILE, seg.groups, 1},
              {ANE_MIXER_WEIGHT_THREADS, 1, 1});
  }
}

void AneMixer::stageLayerOut(metal::CommandGraph &graph, uint32_t layer) const {
  if (!offloadOutput_) return;
  const LayerData &ld = layers_.at(layer);
  const uint32_t wSet = layer & 1u;
  const QuantSegmentRef &seg = ld.outputAneSegment;
  const uint32_t wOutStride = wOut_[wSet].strideBytes / sizeof(_Float16);
  graph.add("ane_mixer_stage_weights_gguf",
            {seg.buffers[0], seg.buffers[1], seg.buffers[2], outputWeightScales(layer), wOut_[wSet].buffer},
            AneMixerStageWeightParams{seg.groups, 0, 0, seg.outputSize, wOutStride, seg.format},
            {(seg.outputSize + ANE_MIXER_WEIGHT_TILE - 1) / ANE_MIXER_WEIGHT_TILE, seg.groups, 1},
            {ANE_MIXER_WEIGHT_THREADS, 1, 1});
}

void AneMixer::packInput(metal::CommandGraph &graph, uint32_t slot, const metal::MetalBuffer &normalized,
                         uint32_t rows) const {
  const uint32_t fnRows = functionRows_[functionIndex(rows)];
  const uint32_t xStride = xIn_[slot].strideBytes / sizeof(_Float16);
  graph.add("ane_mixer_pack_bf16_to_fp16", {normalized, xIn_[slot].buffer, xInScales_[slot]},
            AneMixerPackParams{rows, fnRows, hiddenSize_, xStride}, {fnRows, 1, 1}, {ANE_MIXER_PACK_THREADS, 1, 1});
}

void AneMixer::launchInput(metal::CommandGraph &graph, uint32_t layer, uint32_t slot, uint32_t rows) {
  if (pendingInputDone_[slot])
    throw std::logic_error("ANE mixer launched input slot while previous evaluation is unjoined");
  const uint32_t fnIdx = functionIndex(rows);
  ane::Handoff &h = *handoffIn_[slot];
  const uint64_t ready = h.next();
  const uint64_t done = h.next();
  graph.signal(h.event(), ready);
  pendingInputDone_[slot] = done;
  queuedJobs_.push_back({ready, done, false, layers_.at(layer).isAttention, fnIdx, slot, layer & 1u});
}

void AneMixer::joinInput(metal::CommandGraph &graph, uint32_t layer, uint32_t slot,
                         const metal::MetalBuffer &normalized, const metal::MetalBuffer &packedDst, uint32_t dstStride,
                         const Linear &linear, uint32_t rows) {
  const LayerData &ld = layers_.at(layer);
  if (const uint64_t done = std::exchange(pendingInputDone_[slot], 0))
    graph.wait(handoffIn_[slot]->event(), done);
  const uint32_t yStride = yIn_[slot].strideBytes / sizeof(_Float16);
  const uint32_t vecCols = ld.inputAneCols / 4u;
  graph.add("ane_mixer_unpack_fp16_to_bf16",
            {yIn_[slot].buffer, xInScales_[slot], inputWeightScales(layer), packedDst, status_},
            AneMixerUnpackParams{rows, ld.inputAneCols, yStride, dstStride, 0},
            {(vecCols + ANE_MIXER_UNPACK_THREADS - 1) / ANE_MIXER_UNPACK_THREADS, rows, 1},
            {ANE_MIXER_UNPACK_THREADS, 1, 1});
  for (const QuantizedSegment &tail : ld.inputFloatTails) {
    addGgufFloat(graph, normalized, tail, packedDst, rows, dstStride, tail.columnOffset, FloatOutput::BFloat16,
                 linear.ggufFloatTile(rows, tail.outputSize, tail.formatId));
  }
}

void AneMixer::packOutput(metal::CommandGraph &graph, uint32_t outSlot, const metal::MetalBuffer &hiddenIn,
                          uint32_t rows) const {
  if (!offloadOutput_) return;
  const uint32_t fnRows = functionRows_[functionIndex(rows)];
  const uint32_t xStride = xOut_[outSlot].strideBytes / sizeof(_Float16);
  graph.add("ane_mixer_pack_bf16_to_fp16", {hiddenIn, xOut_[outSlot].buffer, xOutScales_[outSlot]},
            AneMixerPackParams{rows, fnRows, attentionWidth_, xStride}, {fnRows, 1, 1},
            {ANE_MIXER_PACK_THREADS, 1, 1});
}

void AneMixer::launchOutput(metal::CommandGraph &graph, uint32_t layer, uint32_t outSlot, uint32_t rows) {
  if (!offloadOutput_) return;
  if (pendingOutputDone_[outSlot])
    throw std::logic_error("ANE mixer launched output slot while previous evaluation is unjoined");
  const uint32_t fnIdx = functionIndex(rows);
  ane::Handoff &h = *handoffOut_[outSlot];
  const uint64_t ready = h.next();
  const uint64_t done = h.next();
  graph.signal(h.event(), ready);
  pendingOutputDone_[outSlot] = done;
  queuedJobs_.push_back({ready, done, true, layers_.at(layer).isAttention, fnIdx, outSlot, layer & 1u});
}

void AneMixer::joinOutput(metal::CommandGraph &graph, uint32_t layer, uint32_t outSlot,
                          const metal::MetalBuffer &hiddenIn, const metal::MetalBuffer &branchDst, const Linear &linear,
                          const LinearScratch &scratch, uint32_t rows) {
  const LayerData &ld = layers_.at(layer);
  if (!offloadOutput_) {
    linear.add(graph, {.input = hiddenIn, .output = branchDst, .scratch = scratch}, *ld.origOutput,
               linear.plan(*ld.origOutput, rows));
    return;
  }
  if (const uint64_t done = std::exchange(pendingOutputDone_[outSlot], 0))
    graph.wait(handoffOut_[outSlot]->event(), done);
  const uint32_t yStride = yOut_[outSlot].strideBytes / sizeof(_Float16);
  const uint32_t vecCols = hiddenSize_ / 4u;
  graph.add("ane_mixer_unpack_fp16_to_bf16",
            {yOut_[outSlot].buffer, xOutScales_[outSlot], outputWeightScales(layer), branchDst, status_},
            AneMixerUnpackParams{rows, hiddenSize_, yStride, hiddenSize_, 0},
            {(vecCols + ANE_MIXER_UNPACK_THREADS - 1) / ANE_MIXER_UNPACK_THREADS, rows, 1},
            {ANE_MIXER_UNPACK_THREADS, 1, 1});
}

metal::CommandTicket AneMixer::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  if (!active_) return backend_.submitCommandAsync(graph.command(), std::move(completion));
  if (pendingInputDone_[0] || pendingInputDone_[1] || pendingInputDone_[2] || pendingOutputDone_[0] ||
      pendingOutputDone_[1])
    throw std::logic_error("ANE mixer committed with unjoined evaluation");
  metal::CommandTicket ticket;
  try {
    ticket = backend_.submitCommandAsync(graph.command(), std::move(completion));
  } catch (...) {
    active_ = false;
    queuedJobs_.clear();
    for (auto &h : handoffIn_) h->retire("Metal command submission failed");
    for (auto &h : handoffOut_) h->retire("Metal command submission failed");
    throw;
  }
  for (const PendingJob &job : queuedJobs_) {
    const ane::Program::Binding &binding =
        job.isOut ? outBindings_[job.fnIndex][job.slot][job.weightSet]
                  : (job.isAttention ? attnBindings_[job.fnIndex][job.slot][job.weightSet]
                                     : gdnBindings_[job.fnIndex][job.slot][job.weightSet]);
    ane::Program &program = job.isOut ? *progOut_ : *progIn_;
    ane::Handoff &h = job.isOut ? *handoffOut_[job.slot] : *handoffIn_[job.slot];
    h.queue(job.ready, job.done,
            [&program, &binding](const metal::SharedEvent &ev, uint64_t wait, uint64_t sig,
                                 ane::Handoff::Report report) {
              program.enqueue(binding, ev, wait, sig, std::move(report));
            });
  }
  return ticket;
}

bool AneMixer::finish(const metal::CommandTiming &) {
  if (!active_) return true;
  active_ = false;
  queuedJobs_.clear();
  bool ok = true;
  for (auto &h : handoffIn_)
    if (!h->finish()) ok = false;
  for (auto &h : handoffOut_)
    if (!h->finish()) ok = false;
  if (!ok) {
    const std::string why = reason();
    for (auto &h : handoffIn_) h->retire(why);
    for (auto &h : handoffOut_) h->retire(why);
    logWarning("Neural Engine mixer offload stopped (", why, "); falling back to GPU alone.");
    return false;
  }
  if (*static_cast<const uint32_t *>(status_.contents()) != 0) {
    for (auto &h : handoffIn_) h->retire("Neural Engine mixer produced a non-finite value");
    for (auto &h : handoffOut_) h->retire("Neural Engine mixer produced a non-finite value");
    logWarning("Neural Engine mixer offload stopped (non-finite output); falling back to GPU alone.");
    return false;
  }
  return true;
}

bool AneMixer::release() {
  if (active_) throw std::logic_error("cannot release ANE mixer while a command is active");
  if (!loaded_) return false;
  for (const auto &h : handoffIn_)
    if (!h->idle()) return false;
  for (const auto &h : handoffOut_)
    if (!h->idle()) return false;
  try {
    progIn_->unload({kReloadLimit, {}});
    if (progOut_) progOut_->unload({kReloadLimit, {}});
    loaded_ = false;
    return true;
  } catch (const std::exception &error) {
    const std::string why = std::string("ANE mixer unload failed: ") + error.what();
    for (auto &h : handoffIn_) h->retire(why);
    for (auto &h : handoffOut_) h->retire(why);
    return false;
  }
}

void AneMixer::restore() noexcept {
  if (loaded_ || retired()) return;
  try {
    progIn_->load({kReloadLimit, {}});
    if (progOut_) progOut_->load({kReloadLimit, {}});
    loaded_ = true;
  } catch (const std::exception &error) {
    const std::string why = std::string("ANE mixer reload failed: ") + error.what();
    for (auto &h : handoffIn_) h->retire(why);
    for (auto &h : handoffOut_) h->retire(why);
  }
}

double AneMixer::verify(const Linear &linear) {
  const uint32_t rows = kMinFunctionRows;
  std::vector<uint32_t> checkLayers;
  for (uint32_t i = 0; i < layers_.size(); ++i) {
    if (!layers_[i].isAttention) { checkLayers.push_back(i); break; }
  }
  for (uint32_t i = 0; i < layers_.size(); ++i) {
    if (layers_[i].isAttention) { checkLayers.push_back(i); break; }
  }

  std::mt19937 rng(20261210);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  auto bf16 = [](float f) -> uint16_t { return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16); };
  auto fromBf16 = [](uint16_t b) -> float { return std::bit_cast<float>(uint32_t{b} << 16); };

  const metal::MetalBuffer xInBuf =
      backend_.allocateBuffer(uint64_t{rows} * hiddenSize_ * sizeof(uint16_t), metal::BufferStorage::Shared, "v_xin");
  const metal::MetalBuffer xOutBuf =
      backend_.allocateBuffer(uint64_t{rows} * attentionWidth_ * sizeof(uint16_t), metal::BufferStorage::Shared, "v_xout");
  for (uint64_t i = 0; i < uint64_t{rows} * hiddenSize_; ++i)
    static_cast<uint16_t *>(xInBuf.contents())[i] = bf16(dist(rng));
  for (uint64_t i = 0; i < uint64_t{rows} * attentionWidth_; ++i)
    static_cast<uint16_t *>(xOutBuf.contents())[i] = bf16(dist(rng));

  uint32_t maxCols = 0;
  for (uint32_t l : checkLayers) maxCols = std::max(maxCols, layers_[l].inputTotalCols);
  const metal::MetalBuffer yRef =
      backend_.allocateBuffer(uint64_t{rows} * maxCols * sizeof(uint16_t), metal::BufferStorage::Shared, "v_yref");
  const metal::MetalBuffer yAne =
      backend_.allocateBuffer(uint64_t{rows} * maxCols * sizeof(uint16_t), metal::BufferStorage::Shared, "v_yane");

  LinearScratchSize sz;
  for (uint32_t l : checkLayers) {
    sz.include(linear.scratchSize(layers_[l].origInput->shape(), rows));
    sz.include(linear.scratchSize(layers_[l].origOutput->shape(), rows));
  }
  LinearScratch scratch;
  if (sz.input) scratch.input = backend_.allocateBuffer(sz.input, metal::BufferStorage::Shared, "v_si");
  if (sz.sums) scratch.sums = backend_.allocateBuffer(sz.sums, metal::BufferStorage::Shared, "v_ss");
  if (sz.partials) scratch.partials = backend_.allocateBuffer(sz.partials, metal::BufferStorage::Shared, "v_sp");
  if (sz.counters) scratch.counters = backend_.allocateBuffer(sz.counters, metal::BufferStorage::Shared, "v_sc");

  auto relRms = [&](uint32_t cols, uint32_t stride) {
    const auto *r = static_cast<const uint16_t *>(yRef.contents());
    const auto *a = static_cast<const uint16_t *>(yAne.contents());
    double err2 = 0.0, ref2 = 0.0;
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t col = 0; col < cols; ++col) {
        const double rv = fromBf16(r[uint64_t{row} * stride + col]);
        const double av = fromBf16(a[uint64_t{row} * stride + col]);
        if (!std::isfinite(av)) throw ane::Refused("ANE mixer verify produced non-finite value");
        err2 += (av - rv) * (av - rv);
        ref2 += rv * rv;
      }
    }
    return ref2 > 0.0 ? std::sqrt(err2 / ref2) : 0.0;
  };

  double worst = 0.0;
  for (uint32_t l : checkLayers) {
    const LayerData &ld = layers_[l];
    {
      std::memset(yRef.contents(), 0, yRef.sizeBytes());
      std::memset(yAne.contents(), 0, yAne.sizeBytes());
      metal::CommandGraph gRef;
      linear.add(gRef, {.input = xInBuf, .output = yRef, .scratch = scratch}, *ld.origInput,
                 linear.plan(*ld.origInput, rows));
      static_cast<void>(backend_.submitCommandAsync(gRef.command()).wait());

      if (!begin()) throw ane::Refused("ANE mixer retired before verify");
      metal::CommandGraph gAne;
      stageLayerIn(gAne, l);
      packInput(gAne, 0, xInBuf, rows);
      launchInput(gAne, l, 0, rows);
      joinInput(gAne, l, 0, xInBuf, yAne, ld.inputTotalCols, linear, rows);
      static_cast<void>(commit(gAne, {}).wait());
      if (!finish()) throw ane::Refused("ANE mixer input verify failed: " + reason());
      uint32_t checkCols = ld.inputAneCols;
      for (const QuantizedSegment &tail : ld.inputFloatTails)
        checkCols = std::max(checkCols, tail.columnOffset + tail.outputSize);
      worst = std::max(worst, relRms(checkCols, ld.inputTotalCols));
    }
    if (offloadOutput_) {
      std::memset(yRef.contents(), 0, yRef.sizeBytes());
      std::memset(yAne.contents(), 0, yAne.sizeBytes());
      metal::CommandGraph gRef;
      linear.add(gRef, {.input = xOutBuf, .output = yRef, .scratch = scratch}, *ld.origOutput,
                 linear.plan(*ld.origOutput, rows));
      static_cast<void>(backend_.submitCommandAsync(gRef.command()).wait());

      if (!begin()) throw ane::Refused("ANE mixer retired before output verify");
      metal::CommandGraph gAne;
      stageLayerOut(gAne, l);
      packOutput(gAne, 0, xOutBuf, rows);
      launchOutput(gAne, l, 0, rows);
      joinOutput(gAne, l, 0, xOutBuf, yAne, linear, scratch, rows);
      static_cast<void>(commit(gAne, {}).wait());
      if (!finish()) throw ane::Refused("ANE mixer output verify failed: " + reason());
      worst = std::max(worst, relRms(hiddenSize_, hiddenSize_));
    }
  }
  constexpr double kMaxAllowedError = 0.02;
  if (worst > kMaxAllowedError) {
    const std::string why = "ANE mixer verification error too high: " + std::to_string(worst);
    for (auto &h : handoffIn_) h->retire(why);
    for (auto &h : handoffOut_) h->retire(why);
    throw ane::Refused("ANE mixer verification error " + std::to_string(worst) + " exceeds bound");
  }
  return worst;
}

} // namespace splash::ops
