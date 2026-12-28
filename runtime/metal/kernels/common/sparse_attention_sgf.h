#pragma once

#include "metal/kernels/common/paged_attention_sgf.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// Apple7/8 (M1/M2) register-matrix sparse attention (the Register tile of
// sparse_attention_tile.h): the MPP tile's lists, partition, masks, partials
// and statistics, on q8sgf's fragments. Each of the tile's G simdgroups owns
// eight fused rows and keeps their scores, softmax and O^T in registers, as
// q8sgf::tile does over a page. A step takes kSparseSgfBlocks list entries,
// 32 tokens: the entries' pages and places, and the step's values transposed
// to [dimension][token] (the dense page's value layout, which PV reads as
// q8sgf::tile does), go through threadgroup memory; each lane reads its keys
// and scales from the cache itself. Tokens of a slot past the list's end, of
// a block a row does not attend, past a row's causal end or, in a tree, off
// the row's path never contribute.
namespace q8sgf {

constant constexpr uint kSparseSgfBlocks = 32 / SPLASH_ATTENTION_BLOCK_TOKENS;
static_assert(SplashSparsePartitionBlocks % kSparseSgfBlocks == 0,
              "a partition unit is whole register steps");

template <typename CacheElement> struct SparseStageType {
  using type = typename SplashKvFormat<CacheElement>::Staged;
};
template <> struct SparseStageType<SplashKvNvfp4> {
  using type = half;
};

template <typename CacheElement> struct SparseScratch {
  uint entries[kSparseSgfBlocks];
  SplashKvPage pages[kSparseSgfBlocks];
  uint places[kSparseSgfBlocks];
  alignas(16) typename SparseStageType<CacheElement>::type values[SPLASH_KV_HEAD_DIMENSION * 32];
};

// Copies the step's values, token-major in the cache, into the stage as
// [dimension][token]; tokens of a slot past the list's end are zero.
// For NVFP4, expands each 16-dimension E2M1 block (8 code bytes + 1 E4M3 scale)
// directly into exact IEEE half values in the transposed stage (2x MMA rate).
template <uint KVHeads, typename CacheElement>
inline void sparse_gather_values(threadgroup SparseScratch<CacheElement> &scratch,
                                 const SplashKvAddressing<KVHeads, SPLASH_KV_HEAD_DIMENSION, CacheElement> addressing,
                                 uint thread_index, uint threads) {
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  if constexpr (is_same<CacheElement, SplashKvNvfp4>::value) {
    constexpr uint BlocksPerRow = D / 16;
    for (uint chunk = thread_index; chunk < 32 * BlocksPerRow; chunk += threads) {
      const uint token = chunk / BlocksPerRow, blk = chunk % BlocksPerRow;
      const uint first = blk * 16;
      const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
      half2 h[8];
      if (scratch.entries[slot] != SplashSparseNoEntry) {
        const uint page_token =
            scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        const SplashKvPageTensors<SplashKvNvfp4> tensors = addressing.page(scratch.pages[slot]);
        const uint2 codes = *reinterpret_cast<device const uint2 *>(tensors.values + ulong(page_token) * (D / 2) +
                                                                    blk * 8);
        const uint scale_byte = tensors.value_scales[ulong(page_token) * BlocksPerRow + blk];
        const half scale_h = splash_nvfp4_half_scale(scale_byte);
        const ushort2 nan2 = scale_byte == SplashNvfp4NanScale ? ushort2(0x7E00u) : ushort2(0u);
        const uint w0 = codes.x, w1 = codes.y;
        h[0] = splash_nvfp4_pair_half(w0 & 0xFFu, scale_h, nan2);
        h[1] = splash_nvfp4_pair_half((w0 >> 8) & 0xFFu, scale_h, nan2);
        h[2] = splash_nvfp4_pair_half((w0 >> 16) & 0xFFu, scale_h, nan2);
        h[3] = splash_nvfp4_pair_half(w0 >> 24, scale_h, nan2);
        h[4] = splash_nvfp4_pair_half(w1 & 0xFFu, scale_h, nan2);
        h[5] = splash_nvfp4_pair_half((w1 >> 8) & 0xFFu, scale_h, nan2);
        h[6] = splash_nvfp4_pair_half((w1 >> 16) & 0xFFu, scale_h, nan2);
        h[7] = splash_nvfp4_pair_half(w1 >> 24, scale_h, nan2);
      } else {
#pragma unroll
        for (uint e = 0; e < 8; ++e) h[e] = half2(0.0h);
      }
#pragma unroll
      for (uint e = 0; e < 8; ++e) {
        scratch.values[(first + 2 * e) * 32 + token] = h[e].x;
        scratch.values[(first + 2 * e + 1) * 32 + token] = h[e].y;
      }
    }
  } else {
    constexpr uint PerChunk = 16 / sizeof(CacheElement);
    constexpr uint RowChunks = D / PerChunk;
    for (uint chunk = thread_index; chunk < 32 * RowChunks; chunk += threads) {
      const uint token = chunk / RowChunks, first = chunk % RowChunks * PerChunk;
      const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
      uint4 data = 0;
      if (scratch.entries[slot] != SplashSparseNoEntry) {
        const uint page_token =
            scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        device const CacheElement *row = addressing.page(scratch.pages[slot]).values + ulong(page_token) * D + first;
        data = *reinterpret_cast<device const uint4 *>(row);
      }
      thread const CacheElement *element = reinterpret_cast<thread const CacheElement *>(&data);
#pragma unroll
      for (uint e = 0; e < PerChunk; ++e)
        scratch.values[(first + e) * 32 + token] = element[e];
    }
  }
}

// Each lane's 16 key dimensions (64 * b + 8 * fn .. +15) match one exact NVFP4
// 16-element scale block, expanding directly into 8 exact half2 registers (16B)
// for 4-way half8x8 x float8x8 MMA ILP with zero TGEM.
template <> struct KeyRun<SplashKvNvfp4> {
  half2 v[8];
  void load(device const uchar *codes, uint scale_byte) {
    const half scale_h = splash_nvfp4_half_scale(scale_byte);
    const ushort2 nan2 = scale_byte == SplashNvfp4NanScale ? ushort2(0x7E00u) : ushort2(0u);
    const uint2 c = *reinterpret_cast<device const uint2 *>(codes);
    const uint w0 = c.x, w1 = c.y;
    v[0] = splash_nvfp4_pair_half(w0 & 0xFFu, scale_h, nan2);
    v[1] = splash_nvfp4_pair_half((w0 >> 8) & 0xFFu, scale_h, nan2);
    v[2] = splash_nvfp4_pair_half((w0 >> 16) & 0xFFu, scale_h, nan2);
    v[3] = splash_nvfp4_pair_half(w0 >> 24, scale_h, nan2);
    v[4] = splash_nvfp4_pair_half(w1 & 0xFFu, scale_h, nan2);
    v[5] = splash_nvfp4_pair_half((w1 >> 8) & 0xFFu, scale_h, nan2);
    v[6] = splash_nvfp4_pair_half((w1 >> 16) & 0xFFu, scale_h, nan2);
    v[7] = splash_nvfp4_pair_half(w1 >> 24, scale_h, nan2);
  }
  half2 step(uint t) const {
    const uint j = t & 6u;
    const half2 a = v[j], b = v[j + 1];
    return (t & 1u) ? half2(a.y, b.y) : half2(a.x, b.x);
  }
};

// One tile of eight query rows x G heads over its split's run of its block
// list (`list`, `count` entries), or with a null list over its history's
// blocks, as splash_sparse_attention_tile, a tree's rows (`tree`) each
// masked to its path's rows of its block and, through a list, to those its
// row mask holds (`attended`). Takes 32 x G threads; every thread reaches
// each barrier.
template <uint KVHeads, uint QueryHeadsPerKVHead, typename CacheElement, bool Located = false,
          bool HasWellBias = false, uint Rows = SPLASH_ATTENTION_TILE_ROWS>
__attribute__((always_inline)) inline void sparse_tile(
    device const bfloat *tile_queries, device const SplashKvPage *page_table, SplashKvLayer kv, uint kv_head,
    uint first_position, uint active_rows, device const uint *list, uint count, device const uint *locations,
    device const SplashKvPage *location_pages, uint splits, uint split, device float *partials,
    device float *statistics, ulong slot, threadgroup SparseScratch<CacheElement> &scratch,
    SplashAttentionTree tree, device const uint *attended, uint sg, uint lane,
    device const float *well_bias = nullptr, uint well_bias_stride = 0, uint first_row = 0) {
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr bool Nvfp4 = is_same<CacheElement, SplashKvNvfp4>::value;
  using Stored = typename SplashKvFormat<CacheElement>::Stored;
  using Staged = typename SparseStageType<CacheElement>::type;
  constexpr uint G = QueryHeadsPerKVHead;
  constexpr uint SlotM = SPLASH_ATTENTION_TILE_ROWS * G;
  constexpr uint M = Rows * G;
  constexpr uint Threads = (M / 8) * 32;
  constexpr uint N = 32;
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  constexpr uint BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint PageBlocks = SplashKvPageTokens / BlockTokens;
  constexpr uint AllRows = (1u << Rows) - 1u;
  static_assert(D == 256, "fragment maps assume D = 256");
  static_assert(SPLASH_ATTENTION_TILE_ROWS == 8 && M % 8 == 0,
                "one simdgroup per eight fused rows of a sparse tile or part");
  const uint per_split = splash_sparse_split_entries(count, splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);
  const uint history = splash_sparse_history_blocks(first_position, active_rows);
  const uint thread_index = sg * 32 + lane;
  const Lane l = lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  // This lane's fused rows are row and row + 1, the columns of its fragments;
  // a tile row past the active ones mirrors the last active row.
  const uint row = sg * 8 + fn;
  const uint2 tile_row(min(row / G, active_rows - 1), min((row + 1) / G, active_rows - 1));
  const uint sg_row_mask =
      (1u << min((sg * 8) / G, active_rows - 1)) | (1u << min((sg * 8 + 7) / G, active_rows - 1));
  const uint2 causal_end = first_position + tile_row + 1;
  // Of a tree's block, the row's path, through a list only its rows in
  // blocks the row attends: every other token sees all of it.
  const uint2 anchor = tree.rows ? uint2(tree.anchor) : causal_end;
  uint2 ancestors(0);
  if (tree.rows)
    ancestors = uint2(tree.rows[tile_row.x].ancestors & (attended ? attended[tile_row.x] : ~0u),
                      tree.rows[tile_row.y].ancestors & (attended ? attended[tile_row.y] : ~0u));

  // Keep Q pointers in L1 cache rather than holding 32 uint registers live
  // across the entire KV loop (prevents register spills on Apple7/8).
  device const ushort *q0_base = reinterpret_cast<device const ushort *>(tile_queries) + row * D;
  device const ushort *q1_base = q0_base + D;
  const uint q_dim0 = 16 * (fm >> 1) + 2 * (fm & 1);
  float2 output[32];
#pragma unroll
  for (uint d = 0; d < 32; ++d)
    output[d] = float2(0.0f);
  float2 row_max(-INFINITY), row_sum(0.0f);
  const SplashKvAddressing<KVHeads, D, CacheElement> addressing(kv, kv_head);

  for (uint step = begin; step < end; step += kSparseSgfBlocks) {
    if (thread_index < kSparseSgfBlocks) {
      const uint index = step + thread_index;
      uint entry = SplashSparseNoEntry;
      if (index < end)
        entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | AllRows;
      if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history)
        entry = SplashSparseNoEntry;
      const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
      scratch.entries[thread_index] = entry;
      if constexpr (Located) {
        const uint location = entry == SplashSparseNoEntry ? SPLASH_ATTENTION_PAGED : locations[index];
        const bool paged = location == SPLASH_ATTENTION_PAGED;
        scratch.pages[thread_index] = entry == SplashSparseNoEntry ? SplashKvPage(0)
                                      : paged ? page_table[block / PageBlocks]
                                              : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
        scratch.places[thread_index] = (paged ? block : location) % PageBlocks;
      } else {
        scratch.pages[thread_index] = entry == SplashSparseNoEntry ? SplashKvPage(0) : page_table[block / PageBlocks];
        scratch.places[thread_index] = block % PageBlocks;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sparse_gather_values<KVHeads, CacheElement>(scratch, addressing, thread_index, Threads);

    // Quick uniform check: does any row owned by this simdgroup attend any of
    // the even blocks {0,2,4,6} (s=0,1) or odd blocks {1,3,5,7} (s=2,3)?
    uint even_mask = 0, odd_mask = 0;
#pragma unroll
    for (uint k = 0; k < kSparseSgfBlocks; k += 2) {
      const uint e0 = scratch.entries[k];
      if (e0 != SplashSparseNoEntry) even_mask |= e0;
      const uint e1 = scratch.entries[k + 1];
      if (e1 != SplashSparseNoEntry) odd_mask |= e1;
    }
    const bool even_active = (even_mask & sg_row_mask) != 0;
    const bool odd_active = (odd_mask & sg_row_mask) != 0;
    const bool step_active = even_active || odd_active;

    float2 weights[4];
    if (step_active) {
      // This lane's four score tokens page_token(fm, s): which rows attend
      // each, its key rows, and for INT8 its scales.
      bool2 allowed[4];
      device const Stored *key_rows[4];
      device const uchar *key_scale_rows[4];
      float key_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      float value_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
      float bias_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      (void)bias_val;
      (void)well_bias;
      (void)well_bias_stride;
      (void)key_scale_rows;
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        const uint token = page_token(fm, s), slot_index = token / BlockTokens;
        const uint entry = scratch.entries[slot_index];
        const bool valid = entry != SplashSparseNoEntry;
        const uint position = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + token % BlockTokens;
        bool bias_active = true;
        if constexpr (HasWellBias) {
          if (valid && well_bias != nullptr && position < well_bias_stride) {
            const float b = well_bias[ulong(kv_head) * well_bias_stride + position];
            if (b <= -1e8f) {
              bias_active = false;
            } else {
              bias_val[s] = b;
            }
          }
        }
        allowed[s] = bool2(valid && bias_active && ((entry >> tile_row.x) & 1u) && position < causal_end.x &&
                               (position < anchor.x || ((ancestors.x >> min(position - anchor.x, 31u)) & 1u)),
                           valid && bias_active && ((entry >> tile_row.y) & 1u) && position < causal_end.y &&
                               (position < anchor.y || ((ancestors.y >> min(position - anchor.y, 31u)) & 1u)));
        key_rows[s] = nullptr;
        key_scale_rows[s] = nullptr;
        if (valid && (entry & sg_row_mask) != 0) {
          const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.pages[slot_index]);
          const uint page_token_index = scratch.places[slot_index] * BlockTokens + token % BlockTokens;
          if constexpr (Nvfp4) {
            key_rows[s] = tensors.keys + ulong(page_token_index) * (D / 2);
            key_scale_rows[s] = tensors.key_scales + ulong(page_token_index) * (D / 16);
          } else {
            key_rows[s] = tensors.keys + ulong(page_token_index) * D;
            if constexpr (Quantized) {
              key_scale[s] = tensors.key_scales[page_token_index];
              value_scale[s] = tensors.value_scales[page_token_index];
            }
          }
        }
      }

      float2 scores[4];
#pragma unroll
      for (uint s = 0; s < 4; ++s)
        scores[s] = float2(0.0f);
#pragma unroll
      for (uint b = 0; b < 4; ++b) {
        uint qb[8];
        const uint base_d = 64 * b + q_dim0;
#pragma unroll
        for (uint p = 0; p < 4; ++p) {
          const uint w0 = *reinterpret_cast<device const uint *>(q0_base + base_d + 4 * p);
          const uint w1 = *reinterpret_cast<device const uint *>(q1_base + base_d + 4 * p);
          qb[2 * p] = (w0 & 0xFFFFu) | ((w1 & 0xFFFFu) << 16);
          qb[2 * p + 1] = (w0 >> 16) | (w1 & 0xFFFF0000u);
        }
        const uint dim_off = 64 * b + 8 * fn;
        if constexpr (Quantized || Nvfp4) {
          if (even_active && odd_active) {
            KeyRun<CacheElement> r0{}, r1{}, r2{}, r3{};
            if constexpr (Nvfp4) {
              if (key_rows[0]) r0.load(key_rows[0] + dim_off / 2, key_scale_rows[0][dim_off / 16]);
              if (key_rows[1]) r1.load(key_rows[1] + dim_off / 2, key_scale_rows[1][dim_off / 16]);
              if (key_rows[2]) r2.load(key_rows[2] + dim_off / 2, key_scale_rows[2][dim_off / 16]);
              if (key_rows[3]) r3.load(key_rows[3] + dim_off / 2, key_scale_rows[3][dim_off / 16]);
            } else {
              if (key_rows[0]) r0.load(key_rows[0] + dim_off);
              if (key_rows[1]) r1.load(key_rows[1] + dim_off);
              if (key_rows[2]) r2.load(key_rows[2] + dim_off);
              if (key_rows[3]) r3.load(key_rows[3] + dim_off);
            }
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
              const float2 q = bfloat_pair(qb[t]);
              mma(scores[0], r0.step(t), q);
              mma(scores[1], r1.step(t), q);
              mma(scores[2], r2.step(t), q);
              mma(scores[3], r3.step(t), q);
            }
          } else if (even_active) {
            KeyRun<CacheElement> r0{}, r1{};
            if constexpr (Nvfp4) {
              if (key_rows[0]) r0.load(key_rows[0] + dim_off / 2, key_scale_rows[0][dim_off / 16]);
              if (key_rows[1]) r1.load(key_rows[1] + dim_off / 2, key_scale_rows[1][dim_off / 16]);
            } else {
              if (key_rows[0]) r0.load(key_rows[0] + dim_off);
              if (key_rows[1]) r1.load(key_rows[1] + dim_off);
            }
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
              const float2 q = bfloat_pair(qb[t]);
              mma(scores[0], r0.step(t), q);
              mma(scores[1], r1.step(t), q);
            }
          } else {
            KeyRun<CacheElement> r2{}, r3{};
            if constexpr (Nvfp4) {
              if (key_rows[2]) r2.load(key_rows[2] + dim_off / 2, key_scale_rows[2][dim_off / 16]);
              if (key_rows[3]) r3.load(key_rows[3] + dim_off / 2, key_scale_rows[3][dim_off / 16]);
            } else {
              if (key_rows[2]) r2.load(key_rows[2] + dim_off);
              if (key_rows[3]) r3.load(key_rows[3] + dim_off);
            }
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
              const float2 q = bfloat_pair(qb[t]);
              mma(scores[2], r2.step(t), q);
              mma(scores[3], r3.step(t), q);
            }
          }
        } else {
          if (even_active) {
            KeyRun<CacheElement> r0{}, r1{};
            if (key_rows[0]) r0.load(key_rows[0] + dim_off);
            if (key_rows[1]) r1.load(key_rows[1] + dim_off);
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
              const float2 q = bfloat_pair(qb[t]);
              mma(scores[0], r0.step(t), q);
              mma(scores[1], r1.step(t), q);
            }
          }
          if (odd_active) {
            KeyRun<CacheElement> r2{}, r3{};
            if (key_rows[2]) r2.load(key_rows[2] + dim_off);
            if (key_rows[3]) r3.load(key_rows[3] + dim_off);
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
              const float2 q = bfloat_pair(qb[t]);
              mma(scores[2], r2.step(t), q);
              mma(scores[3], r3.step(t), q);
            }
          }
        }
      }

      float2 local_max(-INFINITY);
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        float2 score = scores[s];
        if constexpr (Quantized)
          score *= key_scale[s];
        score *= 0.0625f;
        if constexpr (HasWellBias)
          score += bias_val[s];
        scores[s] = float2(allowed[s].x ? score.x : -INFINITY, allowed[s].y ? score.y : -INFINITY);
        local_max = max(local_max, scores[s]);
      }
      local_max = max(local_max, simd_shuffle_xor(local_max, 2));
      local_max = max(local_max, simd_shuffle_xor(local_max, 4));
      local_max = max(local_max, simd_shuffle_xor(local_max, 16));
      const float2 next_max = max(row_max, local_max);
      float2 probability[4];
      float2 local_sum(0.0f);
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        probability[s] = float2(allowed[s].x ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                                allowed[s].y ? fast::exp(scores[s].y - next_max.y) : 0.0f);
        local_sum += probability[s];
      }
      local_sum += simd_shuffle_xor(local_sum, 2);
      local_sum += simd_shuffle_xor(local_sum, 4);
      local_sum += simd_shuffle_xor(local_sum, 16);
      const float2 scale(next_max.x == -INFINITY || next_max.x == row_max.x ? 1.0f : fast::exp(row_max.x - next_max.x),
                         next_max.y == -INFINITY || next_max.y == row_max.y ? 1.0f : fast::exp(row_max.y - next_max.y));
      row_sum = row_sum * scale + local_sum;
      row_max = next_max;
      if (simd_any(scale.x != 1.0f || scale.y != 1.0f)) {
#pragma unroll
        for (uint d = 0; d < 32; ++d)
          output[d] *= scale;
      }
#pragma unroll
      for (uint s = 0; s < 4; ++s)
        weights[s] = float2(allowed[s].x ? float(bfloat(probability[s].x * value_scale[s])) : 0.0f,
                            allowed[s].y ? float(bfloat(probability[s].y * value_scale[s])) : 0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step_active) {
      threadgroup const Staged *value_row = scratch.values + fm * N + 4 * fn;
      if constexpr (is_same<Staged, int8_t>::value) {
        if (even_active && odd_active) {
#pragma unroll
          for (uint d = 0; d < 32; d += 4) {
            ValueRun<int8_t> r0, r1, r2, r3;
            r0.load(value_row + d * 8 * N);
            r1.load(value_row + (d + 1) * 8 * N);
            r2.load(value_row + (d + 2) * 8 * N);
            r3.load(value_row + (d + 3) * 8 * N);
            mma(output[d], r0.step(0), weights[0]);
            mma(output[d + 1], r1.step(0), weights[0]);
            mma(output[d + 2], r2.step(0), weights[0]);
            mma(output[d + 3], r3.step(0), weights[0]);
            mma(output[d], r0.step(1), weights[1]);
            mma(output[d + 1], r1.step(1), weights[1]);
            mma(output[d + 2], r2.step(1), weights[1]);
            mma(output[d + 3], r3.step(1), weights[1]);
            mma(output[d], r0.step(2), weights[2]);
            mma(output[d + 1], r1.step(2), weights[2]);
            mma(output[d + 2], r2.step(2), weights[2]);
            mma(output[d + 3], r3.step(2), weights[2]);
            mma(output[d], r0.step(3), weights[3]);
            mma(output[d + 1], r1.step(3), weights[3]);
            mma(output[d + 2], r2.step(3), weights[3]);
            mma(output[d + 3], r3.step(3), weights[3]);
          }
        } else if (even_active) {
#pragma unroll
          for (uint d = 0; d < 32; d += 4) {
            ValueRun<int8_t> r0, r1, r2, r3;
            r0.load(value_row + d * 8 * N);
            r1.load(value_row + (d + 1) * 8 * N);
            r2.load(value_row + (d + 2) * 8 * N);
            r3.load(value_row + (d + 3) * 8 * N);
            mma(output[d], r0.step(0), weights[0]);
            mma(output[d + 1], r1.step(0), weights[0]);
            mma(output[d + 2], r2.step(0), weights[0]);
            mma(output[d + 3], r3.step(0), weights[0]);
            mma(output[d], r0.step(1), weights[1]);
            mma(output[d + 1], r1.step(1), weights[1]);
            mma(output[d + 2], r2.step(1), weights[1]);
            mma(output[d + 3], r3.step(1), weights[1]);
          }
        } else {
#pragma unroll
          for (uint d = 0; d < 32; d += 4) {
            ValueRun<int8_t> r0, r1, r2, r3;
            r0.load(value_row + d * 8 * N);
            r1.load(value_row + (d + 1) * 8 * N);
            r2.load(value_row + (d + 2) * 8 * N);
            r3.load(value_row + (d + 3) * 8 * N);
            mma(output[d], r0.step(2), weights[2]);
            mma(output[d + 1], r1.step(2), weights[2]);
            mma(output[d + 2], r2.step(2), weights[2]);
            mma(output[d + 3], r3.step(2), weights[2]);
            mma(output[d], r0.step(3), weights[3]);
            mma(output[d + 1], r1.step(3), weights[3]);
            mma(output[d + 2], r2.step(3), weights[3]);
            mma(output[d + 3], r3.step(3), weights[3]);
          }
        }
      } else {
        if (even_active && odd_active) {
#pragma unroll
          for (uint d = 0; d < 32; d += 2) {
            ValueRun<Staged> r0, r1;
            r0.load(value_row + d * 8 * N);
            r1.load(value_row + (d + 1) * 8 * N);
            mma(output[d], r0.step(0), weights[0]);
            mma(output[d + 1], r1.step(0), weights[0]);
            mma(output[d], r0.step(1), weights[1]);
            mma(output[d + 1], r1.step(1), weights[1]);
            mma(output[d], r0.step(2), weights[2]);
            mma(output[d + 1], r1.step(2), weights[2]);
            mma(output[d], r0.step(3), weights[3]);
            mma(output[d + 1], r1.step(3), weights[3]);
          }
        } else if (even_active) {
#pragma unroll
          for (uint d = 0; d < 32; d += 2) {
            ValueRun<Staged> r0, r1;
            r0.load(value_row + d * 8 * N);
            r1.load(value_row + (d + 1) * 8 * N);
            mma(output[d], r0.step(0), weights[0]);
            mma(output[d + 1], r1.step(0), weights[0]);
            mma(output[d], r0.step(1), weights[1]);
            mma(output[d + 1], r1.step(1), weights[1]);
          }
        } else {
#pragma unroll
          for (uint d = 0; d < 32; d += 2) {
            ValueRun<Staged> r0, r1;
            r0.load(value_row + d * 8 * N);
            r1.load(value_row + (d + 1) * 8 * N);
            mma(output[d], r0.step(2), weights[2]);
            mma(output[d + 1], r1.step(2), weights[2]);
            mma(output[d], r0.step(3), weights[3]);
            mma(output[d + 1], r1.step(3), weights[3]);
          }
        }
      }
    }
    // PV's reads of the stage and every lane's reads of the entries end
    // before the next step replaces them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const ulong part = slot * SlotM + first_row * G;
  device float *target = partials + part * D;
#pragma unroll
  for (uint d = 0; d < 32; ++d) {
    target[row * D + 8 * d + fm] = output[d].x;
    target[(row + 1) * D + 8 * d + fm] = output[d].y;
  }
  if (fm == 0) {
    device float *stat = statistics + (part + row) * 2;
    stat[0] = row_max.x;
    stat[1] = row_sum.x;
    stat[2] = row_max.y;
    stat[3] = row_sum.y;
  }
}
} // namespace q8sgf
