// Real-model Qwen4 blk.40 MTP draft head verification & latency benchmark.
// Usage: mtp-check METALLIB MODEL_ROOT [--steps N]

#include "engine/MemoryGovernor.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/GgufTarget.hpp"
#include "model/ModelFactory.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/Qwen4MtpDraft.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "model/SsdReaders.hpp"
#include "ops/PageStorage.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::engine;
using namespace splash::model;

namespace {
void require(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 3) {
        std::cerr << "usage: mtp-check METALLIB MODEL_ROOT [--steps N]\n";
        return 2;
      }
      const std::string metallib = argv[1];
      const std::filesystem::path root = argv[2];
      uint32_t steps = 32;
      bool dualBench = false;
      for (int i = 3; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--steps" && i + 1 < argc) {
          steps = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (std::string_view(argv[i]) == "--dual-bench") {
          dualBench = true;
        }
      }

      metal::MetalBackend backend(metallib);
      const ModelDescriptor descriptor = inspectModelRoot(root);
      const auto *q4Layout = std::get_if<Qwen4ExpLayout>(&descriptor.target);
      require(q4Layout != nullptr, "model is not Qwen4ExpLayout");

      ModelLoadOptions loadOpts{};
      loadOpts.streamedTableBytes = 2ULL << 30;
      loadOpts.readers = std::make_shared<SsdReaders>(kSsdReaders);
      loadOpts.weights = gguf::Float16Weights::Published;
      LoadedModel loaded = loadModel(backend, root, descriptor, loadOpts);
      const auto *q4Weights = std::get_if<Qwen4ExpWeights>(&loaded.target);
      require(q4Weights != nullptr, "target weights are not Qwen4ExpWeights");

      ops::ExecutionPlans operators(backend.capabilities(), descriptor.activations());

      const auto tMtp0 = std::chrono::steady_clock::now();
      const auto ggufs = findTargetGgufs(root / "target");
      auto mtp = Qwen4MtpDraft::loadOptional(backend, ggufs, *q4Layout, operators, 1, gguf::Float16Weights::Published);
      const auto tMtp1 = std::chrono::steady_clock::now();
      require(mtp != nullptr, "Qwen4MtpDraft::loadOptional returned nullptr");
      const double mtpLoadMs = std::chrono::duration<double, std::milli>(tMtp1 - tMtp0).count();
      std::printf("Loaded Qwen4 blk.40 MTP head: %.2f MiB in %.1f ms\n",
                  static_cast<double>(mtp->weightBytes()) / (1024.0 * 1024.0), mtpLoadMs);

      const kv::Layout kvLayout = loaded.targetKvLayout(kv::Format::Int8);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      const uint32_t lanePages = extentPages;
      const uint32_t pageCount = lanePages * kvLayout.blockPages();

      MemoryGovernor governor(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0);
      const MemoryGovernor::Scope runScope(governor, governor.ledger().open({.cls = ClaimClass::Floor}));
      kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout, pageCount, extentPages);
      for (uint32_t e = 0; e < pageCount / extentPages; ++e) {
        require(static_cast<bool>(pages.allocateExtent(e)), "failed to allocate KV extent");
      }
      QwenStateStorage states(backend, governor.allocationAdmission(),
                              loaded.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      RuntimeContext ctx{backend, loaded, pages, states, operators};
      ctx.verifyRows = VerifyRows::All;
      Runtime runtime(ctx);
      RuntimeInstrumentation::skipDraft(runtime, 1);

      std::vector<uint32_t> pageTable(lanePages);
      std::iota(pageTable.begin(), pageTable.end(), 0u);
      std::vector<std::vector<uint32_t>> windowTables(kvLayout.blockPages() - 1);

      const uint32_t pairs = q4Layout->rotaryPairs;
      metal::MetalBuffer invFreq =
          backend.allocateBuffer(uint64_t{pairs} * sizeof(float), metal::BufferStorage::Shared, "mtp-inv-freq");
      auto *invPtr = static_cast<float *>(invFreq.contents());
      for (uint32_t i = 0; i < pairs; ++i)
        invPtr[i] = 1.0F / std::pow(q4Layout->rotaryTheta, static_cast<float>(2 * i) / static_cast<float>(2 * pairs));
      const float ropeScale = loaded.descriptor.ropeScaling.attentionFactor();

      // Real Qwen4-tokenized prompts (prose, code, tool_call)
      struct PromptCase {
        const char *name;
        std::vector<uint32_t> tokens;
      };
      const std::vector<PromptCase> cases = {
          {"prose",
           {248045, 846, 198, 814, 20139, 303, 40630, 58655, 3069, 5365, 17415, 91698, 6922, 799, 314, 279,
            3140, 33872, 3929, 4659, 383, 8964, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}},
          {"code",
           {248045, 846, 198, 7734, 264, 61446, 12654, 436, 34810, 6297, 523, 1608, 449, 51425, 440, 615,
            11, 2113, 11, 321, 8390, 75555, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}},
          {"tool",
           {248045, 8678, 198, 2523, 599, 264, 5224, 2512, 615, 67017, 42063, 25, 592, 553, 6920, 424,
            1608, 220, 248058, 4754, 591, 763, 328, 447, 67017, 487, 328, 15889, 763, 5046, 8656, 763,
            328, 20564, 3307, 248059, 13, 248046, 198, 248045, 846, 198, 3710, 369, 279, 8831, 303, 25358,
            1245, 1381, 30, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}},
          {"multi_tool",
           {248045, 8678, 198, 2523, 599, 7141, 25, 615, 67017, 42063, 11, 7896, 681, 615, 4919, 2707, 43861,
            11, 3099, 11, 2321, 681, 321, 2236, 32325, 300, 42063, 11, 20803, 11, 7786, 553, 38224, 440, 2250,
            220, 248058, 90, 1076, 92, 248059, 9714, 13, 248046, 198, 248045, 846, 198, 19860, 264, 220, 19,
            42855, 8151, 494, 5655, 12510, 310, 25358, 1727, 6394, 25, 1716, 25358, 8831, 303, 272, 38915, 11,
            1423, 326, 3660, 397, 39, 7812, 24118, 11, 321, 2624, 23568, 1172, 393, 17, 20, 15, 14, 9011, 13,
            248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}},
          {"fiction",
           {248045, 846, 198, 7734, 449, 16015, 11, 82298, 908, 8306, 13901, 314, 264, 23407, 51290, 2716, 3255,
            716, 303, 264, 18484, 8598, 1715, 292, 66025, 2261, 264, 35622, 25568, 11, 29436, 60482, 5229, 13,
            248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}},
          {"french",
           {248045, 846, 198, 49, 21682, 647, 644, 52543, 3091, 94705, 1778, 192012, 1147, 186225, 293, 29027,
            37587, 62537, 600, 8087, 41567, 7639, 1298, 909, 1505, 8814, 2131, 5843, 1096, 1489, 37058, 13,
            248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271}},
      };

      if (dualBench) {
        mtp.reset();
        const auto runMode = [&](const char *envVal, const char *label, const PromptCase &pc, uint64_t reqBase,
                                 std::vector<uint32_t> &outTokens) {
          setenv("SPLASH_MTP_DRAFT", envVal, 1);
          RuntimeContext mctx{backend, loaded, pages, states, operators};
          mctx.verifyRows = VerifyRows::Auto;
          Runtime rt(mctx);
          // Warmup once on 4 tokens to compile pipelines & populate PLE cache
          {
            ModelRequest wreq{};
            wreq.id = reqBase;
            wreq.prompt = pc.tokens;
            wreq.maxNewTokens = 6;
            rt.beginColdRequest(wreq, 0);
            BatchPlan wp{.kind = WorkKind::Prefill,
                         .items = {{wreq.id, static_cast<uint32_t>(pc.tokens.size()), 0u}},
                         .decodeStage = DecodeStage::Regular};
            ModelBatchItem wi{wreq.id, 0, static_cast<uint32_t>(pc.tokens.size()), pageTable, 1};
            wi.inputTokens = pc.tokens;
            wi.windowTables = windowTables;
            static_cast<void>(rt.prefill(wp, std::span(&wi, 1)));
            uint64_t pos = pc.tokens.size();
            for (int c = 0; c < 2; ++c) {
              BatchPlan dp{.kind = WorkKind::Decode, .items = {{wreq.id, 0}}, .decodeStage = DecodeStage::Regular};
              ModelBatchItem di{wreq.id, pos, 0, pageTable, 1};
              di.windowTables = windowTables;
              auto dr = rt.decode(dp, std::span(&di, 1));
              pos += dr[0].outputTokens.size();
              if (dr[0].finished || pos >= pc.tokens.size() + wreq.maxNewTokens) break;
            }
            rt.end(wreq.id);
          }

          ModelRequest req{};
          req.id = reqBase + 1;
          req.prompt = pc.tokens;
          req.maxNewTokens = steps;
          rt.beginColdRequest(req, 0);
          BatchPlan plan{.kind = WorkKind::Prefill,
                         .items = {{req.id, static_cast<uint32_t>(pc.tokens.size()), 0u}},
                         .decodeStage = DecodeStage::Regular};
          ModelBatchItem item{req.id, 0, static_cast<uint32_t>(pc.tokens.size()), pageTable, 1};
          item.inputTokens = pc.tokens;
          item.windowTables = windowTables;
          const auto pres = rt.prefill(plan, std::span(&item, 1));
          require(!pres.empty() && pres[0].failure.empty(), "prefill failed");

          outTokens.clear();
          uint64_t pos = pc.tokens.size();
          uint32_t cycles = 0;
          const auto t0 = std::chrono::steady_clock::now();
          while (outTokens.size() < steps) {
            BatchPlan dp{.kind = WorkKind::Decode, .items = {{req.id, 0}}, .decodeStage = DecodeStage::Regular};
            ModelBatchItem di{req.id, pos, 0, pageTable, 1};
            di.windowTables = windowTables;
            const auto dr = rt.decode(dp, std::span(&di, 1));
            require(!dr.empty() && dr[0].failure.empty(), "decode failed");
            ++cycles;
            outTokens.insert(outTokens.end(), dr[0].outputTokens.begin(), dr[0].outputTokens.end());
            pos += dr[0].outputTokens.size();
            if (dr[0].finished) break;
          }
          const auto t1 = std::chrono::steady_clock::now();
          const double wallMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
          const double tps = wallMs > 0.0 ? (static_cast<double>(outTokens.size()) * 1000.0 / wallMs) : 0.0;
          const double al = cycles ? (static_cast<double>(outTokens.size()) / cycles) : 0.0;
          std::printf("  [%10s] %-14s: %3zu tok in %3u cyc (%.2f tok/cyc), %7.1f ms -> %6.1f tok/s\n",
                      pc.name, label, outTokens.size(), cycles, al, wallMs, tps);
          rt.end(req.id);
        };

        std::printf("\n=== Dual-Drafter A/B/C Benchmark & Parity Check (steps=%u) ===\n", steps);
        uint64_t rid = 100;
        for (const PromptCase &pc : cases) {
          std::vector<uint32_t> tokPlainL2, tokDflash, tokAuto, tokForce;
          // Reference Plain L=2 (same target verify row count as MTP k=1!)
          {
            setenv("SPLASH_MTP_DRAFT", "0", 1);
            RuntimeContext pctx{backend, loaded, pages, states, operators};
            pctx.verifyRows = VerifyRows::All;
            Runtime prt(pctx);
            RuntimeInstrumentation::skipDraft(prt, 2);
            ModelRequest req{};
            req.id = rid++;
            req.prompt = pc.tokens;
            req.maxNewTokens = steps;
            prt.beginColdRequest(req, 0);
            BatchPlan plan{.kind = WorkKind::Prefill,
                           .items = {{req.id, static_cast<uint32_t>(pc.tokens.size()), 0u}},
                           .decodeStage = DecodeStage::Regular};
            ModelBatchItem item{req.id, 0, static_cast<uint32_t>(pc.tokens.size()), pageTable, 1};
            item.inputTokens = pc.tokens;
            item.windowTables = windowTables;
            static_cast<void>(prt.prefill(plan, std::span(&item, 1)));
            uint64_t pos = pc.tokens.size();
            while (tokPlainL2.size() < steps) {
              BatchPlan dp{.kind = WorkKind::Decode, .items = {{req.id, 0}}, .decodeStage = DecodeStage::Regular};
              ModelBatchItem di{req.id, pos, 0, pageTable, 1};
              di.windowTables = windowTables;
              const auto dr = prt.decode(dp, std::span(&di, 1));
              tokPlainL2.insert(tokPlainL2.end(), dr[0].outputTokens.begin(), dr[0].outputTokens.end());
              pos += dr[0].outputTokens.size();
              if (dr[0].finished) break;
            }
            prt.end(req.id);
          }
          runMode("0", "DFlash2-only", pc, rid, tokDflash); rid += 10;
          runMode("auto", "Dual(Auto)", pc, rid, tokAuto); rid += 10;
          runMode("force", "MTP-k1(Force)", pc, rid, tokForce); rid += 10;
          const auto firstDiff = [](const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) -> int {
            const size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i)
              if (a[i] != b[i]) return static_cast<int>(i);
            return a.size() == b.size() ? -1 : static_cast<int>(n);
          };
          const int dFL2 = firstDiff(tokForce, tokPlainL2);
          const int dAD = firstDiff(tokAuto, tokDflash);
          const int dFD = firstDiff(tokForce, tokDflash);
          std::printf("  [%10s] parity: MTP-vs-PlainL2=%d, Auto-vs-DFlash=%d, Force-vs-DFlash=%d\n",
                      pc.name, dFL2, dAD, dFD);
          if (dFL2 >= 0) {
            std::printf("    PlainL2[%d..%d]:", std::max(0, dFL2 - 2), std::min<int>(tokPlainL2.size(), dFL2 + 4));
            for (int j = std::max(0, dFL2 - 2); j < std::min<int>(tokPlainL2.size(), dFL2 + 4); ++j)
              std::printf(" %u", tokPlainL2[j]);
            std::printf("\n    MTP    [%d..%d]:", std::max(0, dFL2 - 2), std::min<int>(tokForce.size(), dFL2 + 4));
            for (int j = std::max(0, dFL2 - 2); j < std::min<int>(tokForce.size(), dFL2 + 4); ++j)
              std::printf(" %u", tokForce[j]);
            std::printf("\n    DFlash [%d..%d]:", std::max(0, dFL2 - 2), std::min<int>(tokDflash.size(), dFL2 + 4));
            for (int j = std::max(0, dFL2 - 2); j < std::min<int>(tokDflash.size(), dFL2 + 4); ++j)
              std::printf(" %u", tokDflash[j]);
            std::printf("\n");
          }
        }
        return 0;
      }

      uint64_t nextReqId = 1;
      for (const PromptCase &pc : cases) {
        const std::vector<uint32_t> &prompt = pc.tokens;
        const bool reverseOrder = false;
        mtp->resetLane(0);
        const uint64_t reqId = nextReqId++;
        ModelRequest req{};
        req.id = reqId;
        req.prompt = prompt;
        req.maxNewTokens = steps + 4;
        req.sampling = SamplingParameters{};
        runtime.beginColdRequest(req, 0);

        BatchPlan plan{.kind = WorkKind::Prefill,
                       .items = {{reqId, static_cast<uint32_t>(prompt.size()), 0u}},
                       .decodeStage = DecodeStage::Regular};
        ModelBatchItem item{reqId, 0, static_cast<uint32_t>(prompt.size()), pageTable, 1};
        item.inputTokens = prompt;
        item.windowTables = windowTables;
        const auto prefillRes = runtime.prefill(plan, std::span(&item, 1));
        require(!prefillRes.empty() && prefillRes[0].failure.empty(), "prefill failed");

        const auto firstPending = RuntimeInstrumentation::pendingToken(runtime, reqId);
        require(firstPending.has_value(), "no pending token after prefill");
        uint32_t anchor = *firstPending;

        // Ingest prompt pairs (h_{t-1}, prompt[t]) for t = 1..N-1 into blk.40 KV ring in kMaxIngestRows chunks.
        const metal::MetalBuffer prefillStreams = RuntimeInstrumentation::prefillStreamsBuffer(runtime, 0);
        if (prompt.size() >= 2) {
          const uint32_t total = static_cast<uint32_t>(prompt.size() - 1);
          const uint64_t streamRowBytes = uint64_t{q4Layout->streamWidth()} * sizeof(float);
          for (uint32_t off = 0; off < total; off += Qwen4MtpDraft::kMaxIngestRows) {
            const uint32_t chunk = std::min(total - off, Qwen4MtpDraft::kMaxIngestRows);
            const metal::MetalBuffer hiddenChunk =
                prefillStreams.view(uint64_t{off} * streamRowBytes, uint64_t{chunk} * streamRowBytes);
            metal::CommandGraph g;
            mtp->addForward(g, 0, chunk, std::span(prompt).subspan(1 + off, chunk), hiddenChunk, true, off, false,
                            q4Weights->tokenEmbedding, q4Weights->logitsProjection, invFreq, ropeScale, reverseOrder);
            static_cast<void>(backend.submitCommandAsync(g.command()).wait());
            mtp->advanceKv(0, chunk);
          }
        }
        {
          metal::CommandGraph g;
          mtp->addSetTailHidden(g, 0, prefillStreams, static_cast<uint32_t>(prompt.size() - 1));
          static_cast<void>(backend.submitCommandAsync(g.command()).wait());
        }

        uint64_t logicalPos = prompt.size();
        uint32_t exactMatches = 0;
        uint32_t evaluated = 0;
        double totalMtpGpuMs = 0.0;
        std::vector<uint32_t> generated = {anchor};

        for (uint32_t s = 0; s < steps; ++s) {
          metal::CommandGraph mg;
          mtp->addSingleDraft(mg, 0, anchor, q4Weights->tokenEmbedding, q4Weights->logitsProjection, invFreq, ropeScale,
                              reverseOrder);
          const auto timing = backend.submitCommandAsync(mg.command()).wait();
          const uint32_t mtpPred = mtp->readDraftToken();
          mtp->advanceKv(0, 1);
          const double mtpMs = timing.gpuSeconds * 1000.0;
          if (s >= 2) totalMtpGpuMs += mtpMs;

          BatchPlan decPlan{.kind = WorkKind::Decode, .items = {{reqId, 0}}, .decodeStage = DecodeStage::Regular};
          ModelBatchItem decItem{reqId, logicalPos, 0, pageTable, 1};
          decItem.windowTables = windowTables;
          const auto decRes = runtime.decode(decPlan, std::span(&decItem, 1));
          require(!decRes.empty() && decRes[0].failure.empty(), "decode failed");

          const auto nextPending = RuntimeInstrumentation::pendingToken(runtime, reqId);
          if (!nextPending) break;
          const uint32_t targetNext = *nextPending;
          generated.push_back(targetNext);
          if (mtpPred == targetNext) ++exactMatches;
          ++evaluated;

          if (s < 10) {
            std::printf("  [%s] step %2u: anchor=%6u mtp_pred=%6u target_next=%6u %s (mtp_gpu=%.2f ms)\n",
                        pc.name, s, anchor, mtpPred, targetNext,
                        mtpPred == targetNext ? "HIT" : "miss", mtpMs);
          }

          const metal::MetalBuffer decStreams = RuntimeInstrumentation::decodeStreamsBuffer(runtime);
          {
            metal::CommandGraph cg;
            mtp->addSetTailHidden(cg, 0, decStreams, 0);
            static_cast<void>(backend.submitCommandAsync(cg.command()).wait());
          }
          anchor = targetNext;
          logicalPos += 1;
          if (decRes[0].finished) break;
        }
        const uint32_t timed = evaluated > 2 ? (evaluated - 2) : evaluated;
        std::printf("==> [%s] %u / %u exact hits (%.1f%%), steady MTP GPU = %.2f ms\n",
                    pc.name, exactMatches, evaluated,
                    evaluated ? (100.0 * exactMatches / evaluated) : 0.0,
                    timed ? (totalMtpGpuMs / timed) : 0.0);
        runtime.end(reqId);
      }
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "FAIL: " << e.what() << "\n";
      return 1;
    }
  }
}
