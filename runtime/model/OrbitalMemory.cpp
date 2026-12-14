#include "model/OrbitalMemory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace splash::model {

OrbitalMemory::OrbitalMemory(OrbitalConfig config) : config_(std::move(config)) {
  if (config_.unitTokens == 0) config_.unitTokens = 48;
  reset();
}

OrbitalMemory::~OrbitalMemory() {
  if (diskFile_.is_open()) {
    diskFile_.close();
  }
}

void OrbitalMemory::reset() {
  records_.clear();
  invertedIndex_.clear();
  tokenDocFreq_.clear();
  recentContextTail_.clear();
  ramBlob_.clear();
  diskBytes_ = 0;
  totalIngestedTokens_ = 0;

  if (diskFile_.is_open()) diskFile_.close();
  if (!config_.diskPath.empty()) {
    if (config_.diskPath.has_parent_path()) {
      std::filesystem::create_directories(config_.diskPath.parent_path());
    }
    diskFile_.open(config_.diskPath, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc);
    if (!diskFile_.is_open()) {
      throw std::runtime_error("OrbitalMemory: unable to open disk store " + config_.diskPath.string());
    }
  }
}

void OrbitalMemory::appendRecord(std::span<const uint32_t> prefix, std::span<const uint32_t> unit,
                                 uint64_t truePosition, uint32_t turnId, float salience) {
  if (unit.empty() || records_.size() >= config_.maxRecords) return;

  const uint32_t recordId = static_cast<uint32_t>(records_.size());
  RecordMeta meta{};
  meta.truePosition = truePosition;
  meta.prefixLen = static_cast<uint32_t>(prefix.size());
  meta.recordLen = static_cast<uint32_t>(unit.size());
  meta.turnId = turnId;
  meta.salience = salience;

  if (diskFile_.is_open()) {
    diskFile_.clear();
    diskFile_.seekp(0, std::ios::end);
    meta.diskOffset = diskBytes_;
    if (!prefix.empty()) {
      diskFile_.write(reinterpret_cast<const char *>(prefix.data()),
                      static_cast<std::streamsize>(prefix.size() * sizeof(uint32_t)));
    }
    diskFile_.write(reinterpret_cast<const char *>(unit.data()),
                    static_cast<std::streamsize>(unit.size() * sizeof(uint32_t)));
    diskBytes_ += (prefix.size() + unit.size()) * sizeof(uint32_t);
  } else {
    meta.diskOffset = ramBlob_.size();
    ramBlob_.insert(ramBlob_.end(), prefix.begin(), prefix.end());
    ramBlob_.insert(ramBlob_.end(), unit.begin(), unit.end());
  }

  // Extract unique tokens in this unit to update inverted index and entity/update chain links.
  std::vector<uint32_t> uniqueTokens(unit.begin(), unit.end());
  std::sort(uniqueTokens.begin(), uniqueTokens.end());
  uniqueTokens.erase(std::unique(uniqueTokens.begin(), uniqueTokens.end()), uniqueTokens.end());

  // Link to the most recent prior record sharing a rare token (for fact updates & multi-hop variable tracking).
  uint32_t bestPrev = UINT32_MAX;
  uint32_t rarestFreq = UINT32_MAX;
  for (uint32_t tok : uniqueTokens) {
    uint32_t &df = tokenDocFreq_[tok];
    df += 1;
    auto &postings = invertedIndex_[tok];
    if (df <= config_.maxPostingsPerToken) {
      if (!postings.empty() && df <= 8 && df < rarestFreq) {
        rarestFreq = df;
        bestPrev = postings.back();
      }
      postings.push_back(recordId);
    } else if (!postings.empty()) {
      // Stop-token exceeded posting cap: drop its postings list to keep RAM tiny.
      std::vector<uint32_t>().swap(postings);
    }
  }
  meta.linkedPrev = bestPrev;
  records_.push_back(meta);
}

void OrbitalMemory::loadRecordTokens(const RecordMeta &meta, std::vector<uint32_t> &prefixOut,
                                     std::vector<uint32_t> &recordOut) const {
  prefixOut.resize(meta.prefixLen);
  recordOut.resize(meta.recordLen);
  if (diskFile_.is_open()) {
    diskFile_.clear();
    diskFile_.flush();
    diskFile_.seekg(static_cast<std::streamoff>(meta.diskOffset), std::ios::beg);
    if (meta.prefixLen) {
      diskFile_.read(reinterpret_cast<char *>(prefixOut.data()),
                     static_cast<std::streamsize>(meta.prefixLen * sizeof(uint32_t)));
    }
    if (meta.recordLen) {
      diskFile_.read(reinterpret_cast<char *>(recordOut.data()),
                     static_cast<std::streamsize>(meta.recordLen * sizeof(uint32_t)));
    }
  } else {
    const uint64_t base = meta.diskOffset;
    if (meta.prefixLen) {
      std::memcpy(prefixOut.data(), ramBlob_.data() + base, meta.prefixLen * sizeof(uint32_t));
    }
    if (meta.recordLen) {
      std::memcpy(recordOut.data(), ramBlob_.data() + base + meta.prefixLen, meta.recordLen * sizeof(uint32_t));
    }
  }
}

void OrbitalMemory::ingest(std::span<const uint32_t> tokens, uint64_t truePosBegin, uint32_t turnId,
                           std::span<const float> surprisal) {
  if (tokens.empty()) return;
  const bool hasSurprisal = surprisal.size() == tokens.size();
  const uint32_t unitLen = config_.unitTokens;
  const uint32_t prefixLen = config_.prefixTokens;

  std::vector<uint32_t> prefixBuf;
  prefixBuf.reserve(prefixLen);

  for (size_t offset = 0; offset < tokens.size(); offset += unitLen) {
    const size_t len = std::min<size_t>(unitLen, tokens.size() - offset);
    const std::span<const uint32_t> unit = tokens.subspan(offset, len);

    // Build preceding prefix from earlier part of this chunk + rolling tail from previous chunk.
    prefixBuf.clear();
    if (prefixLen > 0) {
      if (offset >= prefixLen) {
        const auto prev = tokens.subspan(offset - prefixLen, prefixLen);
        prefixBuf.assign(prev.begin(), prev.end());
      } else {
        const size_t fromTail = std::min<size_t>(recentContextTail_.size(), prefixLen - offset);
        if (fromTail > 0) {
          prefixBuf.insert(prefixBuf.end(), recentContextTail_.end() - static_cast<std::ptrdiff_t>(fromTail),
                           recentContextTail_.end());
        }
        if (offset > 0) {
          prefixBuf.insert(prefixBuf.end(), tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(offset));
        }
      }
    }

    // Compute unit salience: mean surprisal if supplied, otherwise token uniqueness / rarity heuristic.
    float salience = 1.0F;
    if (hasSurprisal) {
      float sum = 0.0F;
      for (size_t i = 0; i < len; ++i) sum += surprisal[offset + i];
      salience = sum / static_cast<float>(len);
    } else {
      // Higher salience for units containing rare or diverse tokens.
      uint32_t rareCount = 0;
      for (uint32_t tok : unit) {
        const auto it = tokenDocFreq_.find(tok);
        if (it == tokenDocFreq_.end() || it->second <= 4) ++rareCount;
      }
      salience = 0.5F + static_cast<float>(rareCount) / static_cast<float>(len);
    }

    if (salience >= config_.minSalience) {
      appendRecord(prefixBuf, unit, truePosBegin + offset, turnId, salience);
    }
  }

  // Update rolling tail for cross-chunk prefix continuity.
  if (prefixLen > 0) {
    if (tokens.size() >= prefixLen) {
      recentContextTail_.assign(tokens.end() - static_cast<std::ptrdiff_t>(prefixLen), tokens.end());
    } else {
      recentContextTail_.insert(recentContextTail_.end(), tokens.begin(), tokens.end());
      if (recentContextTail_.size() > prefixLen) {
        recentContextTail_.erase(
            recentContextTail_.begin(),
            recentContextTail_.end() - static_cast<std::ptrdiff_t>(prefixLen));
      }
    }
  }
  totalIngestedTokens_ += tokens.size();
}

std::vector<OrbitalRecallRecord> OrbitalMemory::select(std::span<const uint32_t> queryTokens,
                                                       uint64_t currentTrueLength, uint32_t windowTokens,
                                                       uint32_t maxRecallTokens,
                                                       uint32_t anchorTokens) const {
  std::vector<OrbitalRecallRecord> result;
  if (queryTokens.empty() || records_.empty() || maxRecallTokens == 0) return result;

  const uint64_t windowStart = currentTrueLength > windowTokens ? (currentTrueLength - windowTokens) : 0;
  const float numDocs = static_cast<float>(records_.size()) + 1.0F;

  // Deduplicate query tokens while tracking query term frequency.
  std::unordered_map<uint32_t, uint32_t> qtf;
  qtf.reserve(queryTokens.size());
  for (uint32_t tok : queryTokens) qtf[tok] += 1;

  // Score candidate records via IDF-weighted rare-token overlap (BM25-style).
  std::unordered_map<uint32_t, float> scores;
  for (const auto &[tok, tf] : qtf) {
    const auto it = invertedIndex_.find(tok);
    if (it == invertedIndex_.end() || it->second.empty()) continue;
    const uint32_t df = tokenDocFreq_.at(tok);
    const float idf = std::log((numDocs + 0.5F) / (static_cast<float>(df) + 0.5F) + 1.0F);
    const float qWeight = 1.0F + 0.25F * std::log(static_cast<float>(tf));
    for (uint32_t recId : it->second) {
      const RecordMeta &meta = records_[recId];
      // Skip records already verbatim in the leading anchor or exact recent window.
      if (meta.truePosition + meta.recordLen <= anchorTokens) continue;
      if (meta.truePosition + meta.recordLen > windowStart) continue;
      scores[recId] += idf * qWeight * (0.8F + 0.2F * std::min(meta.salience, 3.0F));
    }
  }

  if (scores.empty()) return result;

  // 1-hop entity/update chain expansion: boost linked predecessors of top-scoring records
  // so fact updates and multi-hop variable assignments are recalled together.
  std::vector<std::pair<uint32_t, float>> initial(scores.begin(), scores.end());
  std::sort(initial.begin(), initial.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
  const size_t expandTop = std::min<size_t>(initial.size(), 8);
  for (size_t i = 0; i < expandTop; ++i) {
    const uint32_t recId = initial[i].first;
    const float baseScore = initial[i].second;
    const uint32_t prev = records_[recId].linkedPrev;
    if (prev != UINT32_MAX && prev < records_.size()) {
      const RecordMeta &pm = records_[prev];
      if (pm.truePosition + pm.recordLen > anchorTokens && pm.truePosition + pm.recordLen <= windowStart) {
        scores[prev] += 0.55F * baseScore;
      }
    }
  }

  // Rank candidates by score descending (tie-break by newer position first so updates win).
  std::vector<std::pair<uint32_t, float>> ranked(scores.begin(), scores.end());
  std::sort(ranked.begin(), ranked.end(), [&](const auto &a, const auto &b) {
    if (a.second != b.second) return a.second > b.second;
    return records_[a.first].truePosition > records_[b.first].truePosition;
  });

  // Pack selected records up to maxRecallTokens, skipping low-scoring noise (< 25% of top score)
  // and appending a short continuation suffix from the immediately following contiguous record
  // so facts/keys spanning a 48-token record boundary are never truncated.
  constexpr uint32_t kBoundarySuffixTokens = 16;
  const float minKeepScore = ranked.empty() ? 0.0F : 0.25F * ranked.front().second;
  uint32_t budgetLeft = maxRecallTokens;
  std::unordered_set<uint32_t> selectedIds;
  for (const auto &[recId, score] : ranked) {
    if (score < minKeepScore) break;
    const RecordMeta &meta = records_[recId];
    if (meta.recordLen > budgetLeft) continue;
    OrbitalRecallRecord out;
    out.recordId = recId;
    out.truePosition = meta.truePosition;
    out.turnId = meta.turnId;
    out.score = score;
    loadRecordTokens(meta, out.prefixTokens, out.recordTokens);
    budgetLeft -= meta.recordLen;
    selectedIds.insert(recId);

    if (budgetLeft > 0 && recId + 1 < records_.size() && !selectedIds.contains(recId + 1)) {
      const RecordMeta &nextMeta = records_[recId + 1];
      if (nextMeta.truePosition == meta.truePosition + meta.recordLen && nextMeta.truePosition < windowStart) {
        const uint32_t suffixLen = std::min({kBoundarySuffixTokens, nextMeta.recordLen, budgetLeft});
        if (suffixLen > 0) {
          std::vector<uint32_t> nextPrefix, nextRec;
          loadRecordTokens(nextMeta, nextPrefix, nextRec);
          out.recordTokens.insert(out.recordTokens.end(), nextRec.begin(),
                                  nextRec.begin() + static_cast<std::ptrdiff_t>(suffixLen));
          budgetLeft -= suffixLen;
        }
      }
    }

    result.push_back(std::move(out));
    if (budgetLeft < 16) break;
  }

  // Order chronologically so recalled KV blocks preserve natural timeline order in the recalled pool.
  std::sort(result.begin(), result.end(),
            [](const OrbitalRecallRecord &a, const OrbitalRecallRecord &b) { return a.truePosition < b.truePosition; });
  return result;
}

OrbitalStats OrbitalMemory::stats() const noexcept {
  OrbitalStats s;
  s.recordCount = records_.size();
  s.diskBytes = diskBytes_;
  s.totalIngestedTokens = totalIngestedTokens_;
  uint64_t ram = records_.capacity() * sizeof(RecordMeta) + ramBlob_.capacity() * sizeof(uint32_t);
  for (const auto &[tok, list] : invertedIndex_) {
    (void)tok;
    ram += sizeof(uint32_t) + sizeof(std::vector<uint32_t>) + list.capacity() * sizeof(uint32_t);
  }
  ram += tokenDocFreq_.size() * (sizeof(uint32_t) * 2 + 16);
  s.ramIndexBytes = ram;
  return s;
}

} // namespace splash::model
