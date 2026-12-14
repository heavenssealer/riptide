// Real-telemetry GPU trace recorder for Riptide Prism (Qwen4-35B-A3B on Apple Silicon).
//
//   prism-trace METALLIB MODEL_ROOT PROMPT_TOKENS_BIN OUT_JSON
//               [--max-new N] [--kv-format int8|bf16] [--label NAME] [--plain]
//
// Captures real GPU outputs per decode cycle via zero-sync state_copy into Shared Metal memory:
//   - All 40 layers' exact top-8/256 routed expert IDs + FP32 routing weights + shared gate weight
//   - 64-bin pooled final residual activation vector per verified row
//   - DFlash2 speculative verify rows, retained bitmask, proposed/accepted/pruned tokens
//   - Real round latency (ms), tok/s, prefill speed, KV pool MiB, and peak Metal GiB

#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SsdReaders.hpp"
#include "ops/PageStorage.hpp"
#include "ops/SgfField.hpp"
#include "tools/LoadOptions.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

void require(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}

std::vector<uint32_t> readTokens(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
  require(static_cast<bool>(file) && bytes.size() % sizeof(uint32_t) == 0 && !bytes.empty(),
          "cannot read uint32 token ids from " + path.string());
  std::vector<uint32_t> tokens(bytes.size() / sizeof(uint32_t));
  std::memcpy(tokens.data(), bytes.data(), bytes.size());
  return tokens;
}

std::string jsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

struct RecordedRound {
  uint32_t roundIdx = 0;
  double tSec = 0.0;
  double roundMs = 0.0;
  double tokPerSec = 0.0;
  uint32_t verifyRows = 0;
  uint32_t retainedMask = 0;
  uint32_t acceptedCount = 0;
  uint32_t prunedCount = 0;
  std::vector<uint32_t> verifyTokens;
  std::vector<uint32_t> emittedTokens;
};

struct RecordedStep {
  uint32_t stepIdx = 0;
  uint32_t roundIdx = 0;
  uint32_t verifyRow = 0;
  uint32_t tokenId = 0;
  bool draftAccepted = false;
  double tSec = 0.0;
  double roundMs = 0.0;
  double tokPerSec = 0.0;
  uint32_t acceptedLen = 1;
  uint32_t prunedCount = 0;
  std::vector<float> residual64;
  // [layer * expertsPerToken]
  std::vector<uint32_t> expertIds;
  std::vector<float> expertWeights;
  std::vector<float> sharedWeights;
};

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 5) {
        std::cerr << "usage: prism-trace METALLIB MODEL_ROOT PROMPT_TOKENS_BIN OUT_JSON "
                     "[--max-new N] [--kv-format int8|bf16] [--label NAME] [--plain]\n";
        return 2;
      }
      uint32_t maxNew = 128;
      kv::Format kvFormat = kv::Format::Int8;
      std::string label = "coding";
      bool plain = false;
      model::ModelLoadOptions loadOptions;

      for (int i = 5; i < argc; ++i) {
        const std::string_view opt(argv[i]);
        if (opt == "--plain") {
          plain = true;
          continue;
        }
        require(i + 1 < argc, std::string(opt) + " requires a value");
        const std::string_view val(argv[++i]);
        if (opt == "--max-new") {
          maxNew = static_cast<uint32_t>(std::stoul(std::string(val)));
        } else if (opt == "--kv-format") {
          kvFormat = (val == "bf16") ? kv::Format::BFloat16 : kv::Format::Int8;
        } else if (opt == "--label") {
          label = std::string(val);
        } else if (!tools::takeLoadOption(opt, val, loadOptions)) {
          throw std::invalid_argument("unknown option: " + std::string(opt));
        }
      }

      const std::vector<uint32_t> prompt = readTokens(argv[3]);
      const std::filesystem::path outJsonPath(argv[4]);
      const ops::SgfConfig sgfCfg = ops::SgfConfig::fromEnvironment();

      metal::MetalBackend backend(argv[1]);
      const std::filesystem::path root(argv[2]);
      loadOptions.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      const model::ModelDescriptor descriptor = model::inspectModelRoot(root);
      model::LoadedModel loaded = model::loadModel(backend, root, descriptor, loadOptions);
      ops::ExecutionPlans operators(backend.capabilities(), descriptor.activations());

      const kv::Layout kvLayout = loaded.targetKvLayout(kvFormat);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      const uint32_t lanePages =
          sgfCfg.enabled
              ? std::max(sgfCfg.totalFramePages(), extentPages)
              : static_cast<uint32_t>((prompt.size() + maxNew + 64 + kv::kPageTokens - 1) / kv::kPageTokens);
      const uint32_t pageCount = (lanePages * kvLayout.blockPages() + extentPages - 1) / extentPages * extentPages;

      MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0);
      const MemoryGovernor::Scope runScope(governor, governor.ledger().open({.cls = ClaimClass::Floor}));
      kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout, pageCount, extentPages);
      for (uint32_t e = 0; e < pageCount / extentPages; ++e) {
        require(static_cast<bool>(pages.allocateExtent(e)), "failed to allocate KV extent");
      }
      model::QwenStateStorage states(backend, governor.allocationAdmission(),
                                     loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      model::RuntimeContext ctx{backend, loaded, pages, states, operators};
      ctx.verifyRows = model::VerifyRows::All;
      model::Runtime executor(ctx);
      model::RuntimeInstrumentation::enablePrismCapture(executor, true);
      if (plain) {
        model::RuntimeInstrumentation::skipDraft(executor, 1);
      }

      const uint64_t kvPoolMiB = pages.actualAllocatedBytes() / (1024ULL * 1024ULL);
      std::vector<uint32_t> pageTable(lanePages);
      std::iota(pageTable.begin(), pageTable.end(), 0u);
      std::vector<std::vector<uint32_t>> windowTables(kvLayout.blockPages() - 1);
      for (size_t t = 0; t < windowTables.size(); ++t) {
        windowTables[t].resize(lanePages);
        for (uint32_t p = 0; p < lanePages; ++p) windowTables[t][p] = p + static_cast<uint32_t>(t + 1) * lanePages;
      }

      const uint64_t reqId = 1;
      ModelRequest req{};
      req.id = reqId;
      req.prompt = prompt;
      req.maxNewTokens = maxNew;
      req.sampling = SamplingParameters{};
      executor.beginColdRequest(req, 0);

      // Prefill
      const uint32_t chunkCap = executor.commandLimits().commandRows;
      const auto tPrefill0 = std::chrono::steady_clock::now();
      std::vector<uint32_t> generated;
      bool finished = false;
      for (uint64_t pos = 0; pos < prompt.size();) {
        const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(chunkCap, prompt.size() - pos));
        BatchPlan plan{.kind = WorkKind::Prefill,
                       .items = {{reqId, n, static_cast<uint32_t>(pos)}},
                       .decodeStage = DecodeStage::Regular};
        ModelBatchItem item{reqId, pos, n, pageTable, 1};
        item.inputTokens = std::span<const uint32_t>(prompt.data() + pos, n);
        item.windowTables = windowTables;
        const auto res = executor.prefill(plan, std::span(&item, 1));
        require(!res.empty() && res[0].failure.empty(), "prefill failed: " + (res.empty() ? "" : res[0].failure));
        if (!res[0].outputTokens.empty()) {
          generated.insert(generated.end(), res[0].outputTokens.begin(), res[0].outputTokens.end());
        }
        finished = res[0].finished;
        pos += n;
      }
      const double prefillSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tPrefill0).count();

      // Decode loop with real per-layer MoE + residual + spec-tree capture
      const auto tDecode0 = std::chrono::steady_clock::now();
      uint64_t logicalPos = prompt.size();
      uint32_t roundIdx = 0;
      uint32_t stepIdx = 0;
      uint32_t layers = 0, numExperts = 0, expertsPerToken = 0, hiddenSize = 0;
      std::vector<uint8_t> layerKinds;
      std::vector<RecordedRound> rounds;
      std::vector<RecordedStep> steps;

      while (!finished && generated.size() < maxNew) {
        const auto tR0 = std::chrono::steady_clock::now();
        BatchPlan plan{.kind = WorkKind::Decode, .items = {{reqId, 0}}, .decodeStage = DecodeStage::Regular};
        ModelBatchItem item{reqId, logicalPos, 0, pageTable, 1};
        item.windowTables = windowTables;
        const auto res = executor.decode(plan, std::span(&item, 1));
        const auto tR1 = std::chrono::steady_clock::now();
        require(!res.empty() && res[0].failure.empty(), "decode failed: " + (res.empty() ? "" : res[0].failure));

        const double roundMs = std::chrono::duration<double, std::milli>(tR1 - tR0).count();
        const double tSec = std::chrono::duration<double>(tR1 - tDecode0).count();
        const uint32_t emitted = static_cast<uint32_t>(res[0].outputTokens.size());
        const double roundTps = (roundMs > 1e-4) ? (static_cast<double>(emitted) * 1000.0 / roundMs) : 0.0;

        const auto pt = model::RuntimeInstrumentation::lastPrismStep(executor, 0);
        if (layers == 0 && pt.layers > 0) {
          layers = pt.layers;
          numExperts = pt.numExperts;
          expertsPerToken = pt.expertsPerToken;
          hiddenSize = pt.hiddenSize;
          layerKinds = pt.layerKinds;
        }

        // Retained rows in ascending order of bit index
        std::vector<uint32_t> retainedRows;
        for (uint32_t r = 0; r < pt.verifyRows; ++r) {
          if ((pt.retainedMask >> r) & 1u) retainedRows.push_back(r);
        }
        if (retainedRows.empty() && pt.verifyRows > 0) retainedRows.push_back(0u);
        const uint32_t acceptedDrafts = retainedRows.size() > 1 ? static_cast<uint32_t>(retainedRows.size() - 1) : 0u;
        const uint32_t prunedCount =
            pt.verifyRows > retainedRows.size() ? (pt.verifyRows - static_cast<uint32_t>(retainedRows.size())) : 0u;

        RecordedRound rr;
        rr.roundIdx = roundIdx;
        rr.tSec = tSec;
        rr.roundMs = roundMs;
        rr.tokPerSec = roundTps;
        rr.verifyRows = pt.verifyRows;
        rr.retainedMask = pt.retainedMask;
        rr.acceptedCount = acceptedDrafts;
        rr.prunedCount = prunedCount;
        rr.verifyTokens = pt.verifyTokens;
        rr.emittedTokens.assign(res[0].outputTokens.begin(), res[0].outputTokens.end());
        rounds.push_back(std::move(rr));

        // Record one Prism step per emitted token in this round, mapping each to its retained verify row
        for (uint32_t k = 0; k < emitted; ++k) {
          const uint32_t vrow = (k < retainedRows.size()) ? retainedRows[k] : retainedRows.back();
          RecordedStep st;
          st.stepIdx = stepIdx++;
          st.roundIdx = roundIdx;
          st.verifyRow = vrow;
          st.tokenId = res[0].outputTokens[k];
          // Row 0 is the anchor token producing the 1st accepted/target token; rows > 0 are verified draft tokens.
          st.draftAccepted = (k < acceptedDrafts);
          st.tSec = tSec;
          st.roundMs = roundMs;
          st.tokPerSec = roundTps;
          st.acceptedLen = emitted;
          st.prunedCount = prunedCount;

          if (vrow < pt.verifyRows && pt.residualBins.size() >= (size_t{vrow} + 1) * 64) {
            st.residual64.assign(pt.residualBins.begin() + static_cast<std::ptrdiff_t>(vrow * 64),
                                 pt.residualBins.begin() + static_cast<std::ptrdiff_t>((vrow + 1) * 64));
          }
          st.expertIds.resize(size_t{pt.layers} * pt.expertsPerToken);
          st.expertWeights.resize(size_t{pt.layers} * pt.expertsPerToken);
          st.sharedWeights.resize(pt.layers, 0.0F);
          for (uint32_t l = 0; l < pt.layers; ++l) {
            const size_t base = (size_t{l} * pt.verifyRows + vrow) * pt.routesPerToken;
            for (uint32_t e = 0; e < pt.expertsPerToken; ++e) {
              st.expertIds[size_t{l} * pt.expertsPerToken + e] = pt.expertIds[base + e];
              st.expertWeights[size_t{l} * pt.expertsPerToken + e] = pt.expertWeights[base + e];
            }
            if (pt.routesPerToken > pt.expertsPerToken) {
              st.sharedWeights[l] = pt.expertWeights[base + pt.expertsPerToken];
            }
          }
          steps.push_back(std::move(st));
        }

        generated.insert(generated.end(), res[0].outputTokens.begin(), res[0].outputTokens.end());
        logicalPos += emitted - res[0].outputTokensWithoutKv;
        finished = res[0].finished;
        ++roundIdx;
      }

      const double decodeSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tDecode0).count();
      const auto memStats = backend.memoryStats();
      const double peakGiB = static_cast<double>(memStats.peakAllocatedBytes) / (1024.0 * 1024.0 * 1024.0);
      const double prefillTps = static_cast<double>(prompt.size()) / std::max(prefillSec, 1e-6);
      const double decodeTps = static_cast<double>(generated.size()) / std::max(decodeSec, 1e-6);
      const double tokPerCycle = roundIdx ? static_cast<double>(generated.size()) / roundIdx : 0.0;

      // Write compact JSON trace
      std::ofstream out(outJsonPath, std::ios::trunc);
      require(static_cast<bool>(out), "cannot open output JSON " + outJsonPath.string());
      out << std::fixed << std::setprecision(4);
      out << "{\n";
      out << "  \"meta\": {\n";
      out << "    \"label\": \"" << jsonEscape(label) << "\",\n";
      out << "    \"engine\": \"Riptide (Splash 1.7.7-m1.1 + Metal 4.0)\",\n";
      out << "    \"chip\": \"Apple M1 Max (32 GPU · 16 ANE · 64 GB)\",\n";
      out << "    \"model\": \"Qwen4-35B-A3B-Q4_K_M + DFlash2\",\n";
      out << "    \"mode\": \"" << (sgfCfg.enabled ? "SGF" : "FULL_KV") << "\",\n";
      out << "    \"layers\": " << layers << ",\n";
      out << "    \"num_experts\": " << numExperts << ",\n";
      out << "    \"experts_per_token\": " << expertsPerToken << ",\n";
      out << "    \"hidden_size\": " << hiddenSize << ",\n";
      out << "    \"prompt_tokens\": " << prompt.size() << ",\n";
      out << "    \"generated_tokens\": " << generated.size() << ",\n";
      out << "    \"rounds\": " << roundIdx << ",\n";
      out << "    \"prefill_ms\": " << (prefillSec * 1000.0) << ",\n";
      out << "    \"prefill_tps\": " << prefillTps << ",\n";
      out << "    \"decode_ms\": " << (decodeSec * 1000.0) << ",\n";
      out << "    \"decode_tps\": " << decodeTps << ",\n";
      out << "    \"tok_per_cycle\": " << tokPerCycle << ",\n";
      out << "    \"kv_pool_mib\": " << kvPoolMiB << ",\n";
      out << "    \"peak_metal_gib\": " << peakGiB << ",\n";
      out << "    \"layer_kinds\": [";
      for (size_t i = 0; i < layerKinds.size(); ++i) {
        if (i) out << ",";
        out << static_cast<uint32_t>(layerKinds[i]);
      }
      out << "]\n  },\n";

      out << "  \"rounds\": [\n";
      for (size_t i = 0; i < rounds.size(); ++i) {
        const auto &r = rounds[i];
        out << "    {\"r\":" << r.roundIdx << ",\"t\":" << r.tSec << ",\"ms\":" << r.roundMs
            << ",\"tps\":" << r.tokPerSec << ",\"vr\":" << r.verifyRows << ",\"mask\":" << r.retainedMask
            << ",\"acc\":" << r.acceptedCount << ",\"pruned\":" << r.prunedCount << ",\"vt\":[";
        for (size_t j = 0; j < r.verifyTokens.size(); ++j) {
          if (j) out << ",";
          out << r.verifyTokens[j];
        }
        out << "],\"et\":[";
        for (size_t j = 0; j < r.emittedTokens.size(); ++j) {
          if (j) out << ",";
          out << r.emittedTokens[j];
        }
        out << "]}" << (i + 1 < rounds.size() ? "," : "") << "\n";
      }
      out << "  ],\n";

      out << "  \"steps\": [\n";
      for (size_t i = 0; i < steps.size(); ++i) {
        const auto &s = steps[i];
        out << "    {\"i\":" << s.stepIdx << ",\"r\":" << s.roundIdx << ",\"vr\":" << s.verifyRow
            << ",\"tid\":" << s.tokenId << ",\"da\":" << (s.draftAccepted ? 1 : 0)
            << ",\"t\":" << s.tSec << ",\"ms\":" << s.roundMs << ",\"tps\":" << s.tokPerSec
            << ",\"al\":" << s.acceptedLen << ",\"pr\":" << s.prunedCount << ",\"res\":[";
        for (size_t j = 0; j < s.residual64.size(); ++j) {
          if (j) out << ",";
          const float v = std::isfinite(s.residual64[j]) ? s.residual64[j] : 0.0F;
          out << std::setprecision(3) << v;
        }
        out << "],\"sw\":[";
        for (size_t l = 0; l < s.sharedWeights.size(); ++l) {
          if (l) out << ",";
          const float w = std::isfinite(s.sharedWeights[l]) ? s.sharedWeights[l] : 0.0F;
          out << std::setprecision(3) << w;
        }
        out << "],\"exp\":[";
        for (uint32_t l = 0; l < layers; ++l) {
          if (l) out << ",";
          out << "[";
          for (uint32_t e = 0; e < expertsPerToken; ++e) {
            if (e) out << ",";
            const uint32_t eid = s.expertIds[size_t{l} * expertsPerToken + e];
            const float ew = s.expertWeights[size_t{l} * expertsPerToken + e];
            out << "[" << eid << "," << std::setprecision(4) << (std::isfinite(ew) ? ew : 0.0F) << "]";
          }
          out << "]";
        }
        out << "]}" << (i + 1 < steps.size() ? "," : "") << "\n";
      }
      out << "  ]\n}\n";

      std::printf("prism-trace OK label=%s mode=%s prompt=%zu gen=%zu rounds=%u tok/cyc=%.2f decode_tps=%.1f prefill_tps=%.1f peak=%.2fGiB -> %s\n",
                  label.c_str(), sgfCfg.enabled ? "SGF" : "FULL_KV", prompt.size(), generated.size(),
                  roundIdx, tokPerCycle, decodeTps, prefillTps, peakGiB, outJsonPath.c_str());

      executor.end(reqId);
      return 0;
    } catch (const std::exception &exc) {
      std::fprintf(stderr, "prism-trace error: %s\n", exc.what());
      return 1;
    }
  }
}
