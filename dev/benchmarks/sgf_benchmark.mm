// End-to-end real-model benchmark for GPU-native Semantic Gravity Fields (SGF) vs Full KV.
//
//   sgf-benchmark METALLIB MODEL_ROOT PROMPT_TOKENS_BIN [--max-new N] [--kv-format int8|bf16]
//                 [--out-tokens FILE] [--plain]
//
// Set SPLASH_SGF_KV=1 to run with GPU-native SGF (bounded O(1) KV extent + pre-RoPE GPU gist field
// + Tier-2 Orbital Memory & GPU rehydration), or leave unset for stock Full-KV baseline.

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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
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

void writeTokens(const std::filesystem::path &path, const std::vector<uint32_t> &tokens) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  require(static_cast<bool>(out), "cannot open output token file " + path.string());
  if (!tokens.empty()) {
    out.write(reinterpret_cast<const char *>(tokens.data()),
              static_cast<std::streamsize>(tokens.size() * sizeof(uint32_t)));
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 4) {
        std::cerr << "usage: sgf-benchmark METALLIB MODEL_ROOT PROMPT_TOKENS_BIN "
                     "[--max-new N] [--kv-format int8|bf16] [--out-tokens FILE] [--plain]\n";
        return 2;
      }
      uint32_t maxNew = 64;
      kv::Format kvFormat = kv::Format::Int8;
      std::string outTokensPath;
      bool plain = false;
      model::ModelLoadOptions loadOptions;

      for (int i = 4; i < argc; ++i) {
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
        } else if (opt == "--out-tokens") {
          outTokensPath = std::string(val);
        } else if (!tools::takeLoadOption(opt, val, loadOptions)) {
          throw std::invalid_argument("unknown option: " + std::string(opt));
        }
      }

      const std::vector<uint32_t> prompt = readTokens(argv[3]);
      const ops::SgfConfig sgfCfg = ops::SgfConfig::fromEnvironment();

      metal::MetalBackend backend(argv[1]);
      const std::filesystem::path root(argv[2]);
      loadOptions.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
      const model::ModelDescriptor descriptor = model::inspectModelRoot(root);
      model::LoadedModel loaded = model::loadModel(backend, root, descriptor, loadOptions);
      ops::ExecutionPlans operators(backend.capabilities(), descriptor.activations());

      const kv::Layout kvLayout = loaded.targetKvLayout(kvFormat);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      // Under SGF, only 1 minimal runway extent is needed in KvPool regardless of prompt length!
      const uint32_t lanePages = sgfCfg.enabled
                                     ? std::max(sgfCfg.totalFramePages(), extentPages)
                                     : static_cast<uint32_t>((prompt.size() + maxNew + 32 + kv::kPageTokens - 1) /
                                                             kv::kPageTokens);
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
      req.sampling = SamplingParameters{}; // Greedy deterministic
      executor.beginColdRequest(req, 0);

      // Prefill in commandRows chunks.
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

      // Decode loop.
      const auto tDecode0 = std::chrono::steady_clock::now();
      uint64_t logicalPos = prompt.size();
      uint32_t decodeCycles = 0;
      while (!finished && generated.size() < maxNew) {
        BatchPlan plan{.kind = WorkKind::Decode, .items = {{reqId, 0}}, .decodeStage = DecodeStage::Regular};
        ModelBatchItem item{reqId, logicalPos, 0, pageTable, 1};
        item.windowTables = windowTables;
        const auto res = executor.decode(plan, std::span(&item, 1));
        require(!res.empty() && res[0].failure.empty(), "decode failed: " + (res.empty() ? "" : res[0].failure));
        ++decodeCycles;
        const uint32_t emitted = static_cast<uint32_t>(res[0].outputTokens.size());
        generated.insert(generated.end(), res[0].outputTokens.begin(), res[0].outputTokens.end());
        logicalPos += emitted - res[0].outputTokensWithoutKv;
        finished = res[0].finished;
      }
      const double decodeSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tDecode0).count();

      const auto memStats = backend.memoryStats();
      const double peakGiB = static_cast<double>(memStats.peakAllocatedBytes) / (1024.0 * 1024.0 * 1024.0);
      const double prefillTps = static_cast<double>(prompt.size()) / std::max(prefillSec, 1e-6);
      const double decodeTps = static_cast<double>(generated.size()) / std::max(decodeSec, 1e-6);
      const double tokPerCycle = decodeCycles ? static_cast<double>(generated.size()) / decodeCycles : 0.0;

      std::printf("mode=%s prompt=%zu max_new=%u kv_pool_mib=%llu peak_metal_gib=%.2f "
                  "prefill_s=%.3f prefill_tps=%.1f decode_s=%.3f decode_tok=%zu cycles=%u "
                  "tok_per_cycle=%.2f decode_tps=%.1f\n",
                  sgfCfg.enabled ? "SGF" : "FULL_KV", prompt.size(), maxNew,
                  static_cast<unsigned long long>(kvPoolMiB), peakGiB, prefillSec, prefillTps, decodeSec,
                  generated.size(), decodeCycles, tokPerCycle, decodeTps);
      std::printf("generated_ids:");
      for (uint32_t id : generated) std::printf(" %u", id);
      std::printf("\n");
      if (!outTokensPath.empty()) writeTokens(outTokensPath, generated);

      executor.end(reqId);
      return 0;
    } catch (const std::exception &exc) {
      std::fprintf(stderr, "sgf-benchmark error: %s\n", exc.what());
      return 1;
    }
  }
}
