#pragma once

// Tier-2 Orbital Memory for Semantic Gravity Fields (SGF).
// Stores exact statement/passage token spans alongside their original preceding context
// in a compact binary disk store (orders of magnitude smaller than KV caches), indexed in
// RAM by rare-token IDF + 1-hop entity/update chains for fast turn-boundary GPU rehydration.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <unordered_map>
#include <vector>

namespace splash::model {

struct OrbitalConfig final {
  uint32_t unitTokens = 48;          // Target statement/passage unit length in tokens
  uint32_t prefixTokens = 48;        // Preceding context tokens kept per record for faithful KV rehydration
  uint32_t maxPostingsPerToken = 64; // Cap postings per common token to keep index O(1) per rare token
  uint32_t maxRecords = 262144;      // Upper bound on indexed records
  float minSalience = 0.0F;          // Minimum salience/surprisal gate (0 = keep all non-trivial units)
  std::filesystem::path diskPath;    // Optional disk backing file; if empty, stores records compactly in RAM
};

struct OrbitalRecallRecord final {
  uint32_t recordId = 0;
  uint64_t truePosition = 0;
  uint32_t turnId = 0;
  float score = 0.0F;
  std::vector<uint32_t> prefixTokens;
  std::vector<uint32_t> recordTokens;
};

struct OrbitalStats final {
  uint64_t recordCount = 0;
  uint64_t diskBytes = 0;
  uint64_t ramIndexBytes = 0;
  uint64_t totalIngestedTokens = 0;
};

class OrbitalMemory final {
public:
  explicit OrbitalMemory(OrbitalConfig config = {});
  ~OrbitalMemory();
  OrbitalMemory(const OrbitalMemory &) = delete;
  OrbitalMemory &operator=(const OrbitalMemory &) = delete;

  void reset();

  // Ingest a contiguous slice of tokens from a prompt/turn at true logical position `truePosBegin`.
  // Optional `surprisal` (same length as `tokens`) boosts record salience when available.
  void ingest(std::span<const uint32_t> tokens, uint64_t truePosBegin, uint32_t turnId = 0,
              std::span<const float> surprisal = {});

  // Select top records relevant to `queryTokens` up to `maxRecallTokens`, skipping records
  // whose true position falls inside the exact recent window `[currentTrueLength - windowTokens, currentTrueLength)`.
  // Returned records are ordered chronologically by truePosition and include their original prefix tokens.
  [[nodiscard]] std::vector<OrbitalRecallRecord> select(std::span<const uint32_t> queryTokens,
                                                        uint64_t currentTrueLength, uint32_t windowTokens,
                                                        uint32_t maxRecallTokens,
                                                        uint32_t anchorTokens = 0) const;

  [[nodiscard]] OrbitalStats stats() const noexcept;

private:
  struct RecordMeta final {
    uint64_t truePosition = 0;
    uint64_t diskOffset = 0;   // Byte offset in disk file (or element offset in ramBlob_)
    uint32_t prefixLen = 0;
    uint32_t recordLen = 0;
    uint32_t turnId = 0;
    uint32_t linkedPrev = UINT32_MAX; // Previous record sharing rare entity/key tokens (update/multi-hop chain)
    float salience = 1.0F;
  };

  void appendRecord(std::span<const uint32_t> prefix, std::span<const uint32_t> unit, uint64_t truePosition,
                    uint32_t turnId, float salience);
  void loadRecordTokens(const RecordMeta &meta, std::vector<uint32_t> &prefixOut,
                        std::vector<uint32_t> &recordOut) const;

  OrbitalConfig config_;
  std::vector<RecordMeta> records_;
  std::unordered_map<uint32_t, std::vector<uint32_t>> invertedIndex_;
  std::unordered_map<uint32_t, uint32_t> tokenDocFreq_;
  std::vector<uint32_t> recentContextTail_; // Rolling tail for cross-chunk prefix continuity
  std::vector<uint32_t> ramBlob_;           // Used when diskPath is empty
  mutable std::fstream diskFile_;
  uint64_t diskBytes_ = 0;
  uint64_t totalIngestedTokens_ = 0;
};

} // namespace splash::model
