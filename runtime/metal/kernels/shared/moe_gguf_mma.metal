// GGUF MoE experts for Apple7/8 (M1/M2) on the simdgroup MMA tile (kernels/common/gguf_mma_tile.h): the bindings,
// grids and outputs of moe_expert_gguf_m<rows>_gate_up[_mixed] and _down (kernels/shared/moe_gguf.metal), whose MPP
// matmul2d runs far below the MMA rate there. A tile runs the 8-, 16-, 24- or 32-row MMAs that hold its live rows, over the
// tiles of its pass's range (MOE_TILES_*, metal/abi/MoE.h).
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_mma_tile.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/softcapped_swiglu.h"

using namespace gguf_mma;

// Bit-exact low-overhead Q4_K paired gate/up dot product (1 row, 2-way K-parallel across SIMD halves).
// Loads superblock meta once per 8 groups (8x fewer meta loads), overlaps weight prefetch for g+2,
// and preserves exact per-group half dequantization and fp32 reduction order (0 bit differences vs reference).
inline void kitani_dot_q4k_pair(device const bfloat *x, uint input_size,
                                device uchar *a0, device uchar *ameta,
                                device uchar *b0, device uchar *bmeta,
                                uint column, uint half_id,
                                thread float &first, thread float &second) {
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *ta0 = a0 + at * FmtQ4K::P0, *tameta = ameta + meta_at * FmtQ4K::MetaBytes;
  device uchar *tb0 = b0 + at * FmtQ4K::P0, *tbmeta = bmeta + meta_at * FmtQ4K::MetaBytes;
  first = 0.0f;
  second = 0.0f;
  uint g = half_id;
  FmtQ4K::Payload wa = FmtQ4K::load(ta0 + ulong(g) * QUANT_TILE_ROWS * FmtQ4K::P0, nullptr);
  FmtQ4K::Payload wb = FmtQ4K::load(tb0 + ulong(g) * QUANT_TILE_ROWS * FmtQ4K::P0, nullptr);
  for (uint u = 0; u < units; ++u) {
    const FmtQ4K::Meta ma = FmtQ4K::loadMeta(tameta + ulong(u) * QUANT_TILE_ROWS * FmtQ4K::MetaBytes);
    const FmtQ4K::Meta mb = FmtQ4K::loadMeta(tbmeta + ulong(u) * QUANT_TILE_ROWS * FmtQ4K::MetaBytes);
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      const ushort j = ushort(s * 2 + half_id);
      const FmtQ4K::Payload cur_a = wa, cur_b = wb;
      const uint ng = g + 2;
      if (ng < groups) {
        wa = FmtQ4K::load(ta0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ4K::P0, nullptr);
        wb = FmtQ4K::load(tb0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ4K::P0, nullptr);
      }
      half4 va[8], vb[8];
      dequant32_chunks<FmtQ4K>(cur_a, ma, j, nullptr,
                               [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                                 va[c] = lo;
                                 va[4 + c] = hi;
                               });
      dequant32_chunks<FmtQ4K>(cur_b, mb, j, nullptr,
                               [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                                 vb[c] = lo;
                                 vb[4 + c] = hi;
                               });
      device const uint4 *xr = reinterpret_cast<device const uint4 *>(x + g * 32);
      float sa = 0.0f, sb = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), av = float4(va[i]), bv = float4(vb[i]);
        sa = sa + av.x * xv.x;
        sb = sb + bv.x * xv.x;
        sa = sa + av.y * xv.y;
        sb = sb + bv.y * xv.y;
        sa = sa + av.z * xv.z;
        sb = sb + bv.z * xv.z;
        sa = sa + av.w * xv.w;
        sb = sb + bv.w * xv.w;
      }
      const float otherA = simd_shuffle_xor(sa, 16);
      const float otherB = simd_shuffle_xor(sb, 16);
      first += sa;
      first += otherA;
      second += sb;
      second += otherB;
      g = ng;
    }
  }
}

// Bit-exact unrolled Q6_K register dot product for 1-row and 2-row MoE down tiles.
// Hoists Q6_K superblock metadata to the outer loop (compile-time scale-pair index s=0..7),
// overlaps payload prefetch for g+1, and reuses loaded Q6_K weights across both rows when
// tile.rows == 2 (halving Q6_K DRAM traffic on 2-row tiles) while preserving exact fp32
// reduction order (0 bit differences vs column_dot).
template <ushort LiveRows>
inline void kitani_dot_q6k(device const bfloat *x, uint input_size,
                           device uchar *w0, device uchar *w1, device uchar *meta,
                           uint column, thread float (&sums)[LiveRows]) {
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *tw0 = w0 + at * FmtQ6K::P0;
  device uchar *tw1 = w1 + at * FmtQ6K::P1;
  device uchar *tmeta = meta + meta_at * FmtQ6K::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < LiveRows; ++r) sums[r] = 0.0f;
  uint g = 0;
  FmtQ6K::Payload w = FmtQ6K::load(tw0, tw1);
  for (uint u = 0; u < units; ++u) {
    const FmtQ6K::Meta m = FmtQ6K::loadMeta(tmeta + ulong(u) * QUANT_TILE_ROWS * FmtQ6K::MetaBytes);
#pragma unroll
    for (ushort s = 0; s < 8; ++s) {
      const FmtQ6K::Payload cur = w;
      const uint ng = g + 1;
      if (ng < groups)
        w = FmtQ6K::load(tw0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ6K::P0,
                         tw1 + ulong(ng) * QUANT_TILE_ROWS * FmtQ6K::P1);
      half4 v[8];
      dequant32_chunks<FmtQ6K>(cur, m, s, nullptr,
                               [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                                 v[c] = lo;
                                 v[4 + c] = hi;
                               });
#pragma unroll
      for (ushort r = 0; r < LiveRows; ++r) {
        device const uint4 *xr = reinterpret_cast<device const uint4 *>(x + ulong(r) * input_size + g * 32);
        float sum = 0.0f;
#pragma unroll
        for (ushort i = 0; i < 8; ++i) {
          const uint4 q = xr[i / 2];
          const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
          sum = sum + wv.x * xv.x;
          sum = sum + wv.y * xv.y;
          sum = sum + wv.z * xv.z;
          sum = sum + wv.w * xv.w;
        }
        sums[r] += sum;
      }
      g = ng;
    }
  }
}

namespace gguf_mma {
struct RoutedInputPair {
  device const bfloat *first;
  device const bfloat *second;
};

template <uint FM>
inline void load_inputs(RoutedInputPair pair, uint, uint k0, sgmatrix::Lane lane, thread uint2 (&v)[FM][2]) {
  static_assert(FM == 1, "the routed pair serves one row fragment");
  const uint column = k0 + 4 * (lane.fm >> 1) + 16 * (lane.fm & 1);
  v[0][0] = *reinterpret_cast<device const uint2 *>(pair.first + column);
  v[0][1] = *reinterpret_cast<device const uint2 *>(pair.second + column);
}
}

template <uint Routes>
inline auto moe_mma_inputs(device bfloat *input, device const uchar *routes, MoeTileDescriptor tile,
                           uint width, sgmatrix::Lane lane) {
  if constexpr (Routes) {
    device const uint *grouped = reinterpret_cast<device const uint *>(routes) + tile.first_row;
    const uint last = tile.rows - 1;
    return RoutedInputPair{input + ulong(grouped[min(uint(lane.fn), last)] / Routes) * width,
                           input + ulong(grouped[min(uint(lane.fn) + 1, last)] / Routes) * width};
  } else {
    return input + ulong(tile.first_row) * width;
  }
}

// A pass decodes its tensors' formats alone, as moe_gguf.metal's do: function constants 0 and 1 for the down pass
// (routed, shared) and 0-3 for the gate/up pass (ops/MoE.cpp passFormats: each once in ascending order, the last
// repeated past them). With every format's loops a pipeline holds each format's MMA walk for each live-row height,
// which the Metal compiler takes minutes to build on an M1 or M2, on the thread that first dispatches it.
constant uint kMmaMoeFormat0 [[function_constant(0)]];
constant uint kMmaMoeFormat1 [[function_constant(1)]];
constant uint kMmaMoeFormat2 [[function_constant(2)]];
constant uint kMmaMoeFormat3 [[function_constant(3)]];
template <uint Count> struct moe_mma_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if constexpr (Count > 3)
      if (kMmaMoeFormat3 != kMmaMoeFormat2 && format == kMmaMoeFormat3) return quant_format_switch(kMmaMoeFormat3, body);
    if constexpr (Count > 2)
      if (kMmaMoeFormat2 != kMmaMoeFormat1 && format == kMmaMoeFormat2) return quant_format_switch(kMmaMoeFormat2, body);
    if (kMmaMoeFormat1 != kMmaMoeFormat0 && format == kMmaMoeFormat1) return quant_format_switch(kMmaMoeFormat1, body);
    quant_format_switch(kMmaMoeFormat0, body);
  }
};

// Writes the elements of `acc` through write(row, column, v), the tile's `live` rows alone: a tile's grouped rows
// start at its first_row and the next tile's follow its live rows (moe_expert_slab.h), so a partial tile's padding
// rows are the next tile's. When FullFastPath is true (the down pass's plain store), a full tile writes every row
// without the guard; gate/up keeps one guarded path so the SiLU epilogue is not duplicated across fragment counts.
template <uint FM, bool FullFastPath = true, class Write>
inline void moe_mma_store(thread float2 (&acc)[FN][FM], sgmatrix::Lane l, uint live, Write write) {
  if constexpr (FullFastPath) {
    if (live == FM * 8) {
      elements(acc, l, write);
      return;
    }
  }
  elements(acc, l, [&](uint row, uint column, float v) {
    if (row < live) write(row, column, v);
  });
}

// The grid formats on the column tile in a pass of Rows-row tiles (moe_mma_column_format but Q2_0, which the passes
// run on their own paths). Their path is in the 8-row passes alone: in the 32-row pass it gained 6-12% on Flash-Next's
// 64- and 128-row prefill chunks but cost its 2048-row chunk 0.6% with IQ2_XXS experts (M2 Max).
template <ushort Rows> constexpr bool moe_mma_grid_column_format(uint format) {
  return format != FmtQ20::Id && moe_mma_column_format(format, Rows);
}
// Whether one of a pass's formats (function constants 0 to Count - 1) is such a grid format: a constant of the
// pipeline, so a pass of none holds none of their column path, and Q2_0's pipelines stay as they were.
template <ushort Rows, uint Count> inline bool moe_mma_grid_column_pass() {
  bool any = moe_mma_grid_column_format<Rows>(kMmaMoeFormat0) || moe_mma_grid_column_format<Rows>(kMmaMoeFormat1);
  if constexpr (Count > 2)
    any = any || moe_mma_grid_column_format<Rows>(kMmaMoeFormat2) || moe_mma_grid_column_format<Rows>(kMmaMoeFormat3);
  return any;
}
// Runs body(f) for `format` when it is such a grid format.
template <ushort Rows, uint Count, class Body> inline void moe_mma_grid_column(uint format, Body body) {
  moe_mma_formats<Count>()(format, [&](auto f) {
    if constexpr (moe_mma_grid_column_format<Rows>(decltype(f)::Id)) body(f);
  });
}

// Whether a pass's formats (function constants 0 to Count - 1) are all a split format (moe_mma_split_format): its
// grid holds MOE_MMA_SPLIT times its column tiles.
template <ushort Rows, uint Count> inline bool moe_mma_split_pass() {
  bool all = moe_mma_split_format(kMmaMoeFormat0, Rows) && moe_mma_split_format(kMmaMoeFormat1, Rows);
  if constexpr (Count > 2)
    all = all && moe_mma_split_format(kMmaMoeFormat2, Rows) && moe_mma_split_format(kMmaMoeFormat3, Rows);
  return all;
}
// A split pass's column tile: lane l sums column `column + l % W` (W = 32 / MOE_MMA_SPLIT) over part l / W of K's
// groups, and the lanes add the other parts' down to the first W, which hold the W columns' sums.
constant constexpr uint kSplitWidth = 32 / MOE_MMA_SPLIT;
template <ushort Rows, uint Count, class RowInput>
inline void moe_mma_split_column(uint format, RowInput row_input, uint rows, uint K, MoeGgufSegment s, uint column,
                                 uint lane, threadgroup half2 *table, thread float (&sums)[GGUF_COLUMN_ROWS]) {
  const uint groups = K / 32, which = lane / kSplitWidth;
  moe_mma_grid_column<Rows, Count>(format, [&](auto f) {
    column_dot_rows_independent<decltype(f), GGUF_COLUMN_ROWS, true>(row_input, rows, K, s.w0, s.w1, s.meta,
                                                        column + lane % kSplitWidth, which * groups / MOE_MMA_SPLIT,
                                                        (which + 1) * groups / MOE_MMA_SPLIT, table, sums);
  });
  for (uint r = 0; r < GGUF_COLUMN_ROWS; ++r)
    for (uint width = 16; width >= kSplitWidth; width /= 2) sums[r] += simd_shuffle_down(sums[r], width);
}

// Runs body(integral_constant<uint, FM>) with the fewest 8-row fragments that hold a tile's live rows.
template <ushort Rows, class Body> inline void moe_mma_live_rows(uint rows, Body body) {
  if constexpr (Rows == 8) body(integral_constant<uint, 1>{});
  else if (rows <= 8) body(integral_constant<uint, 1>{});
  else if (rows <= 16) body(integral_constant<uint, 2>{});
  else if (rows <= 24) body(integral_constant<uint, 3>{});
  else body(integral_constant<uint, 4>{});
}

// The down pass: projection 2 of the tiles' experts over the intermediate into bf16 outputs. Threadgroup (x, y)
// computes 64 columns of tile y of the pass's range, two simdgroups of 32 columns each.
template <ushort Rows, uint Shared>
kernel void moe_expert_gguf_mma_down(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                     device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                     device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                     device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                     device const float *expert_scales [[buffer(8)]],
                                     constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns, thread_index = simd_group * 32 + simd_lane;
  if (moe_column_tile(tiles, t) && s.format == FmtQ20::Id) {
    float sums[GGUF_COLUMN_ROWS];
    column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, 0,
                                             p.input_size / 32, tl, sums);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  if constexpr (Rows == 8) {
    if ((kMmaMoeFormat0 == FmtQ6K::Id || kMmaMoeFormat1 == FmtQ6K::Id) &&
        moe_column_tile(tiles, t) && s.format == FmtQ6K::Id) {
      if (tile.rows == 1) {
        float sums[1];
        kitani_dot_q6k<1>(x, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, sums);
        output[out + origin + simd_lane] = bfloat(sums[0] * scale);
      } else {
        float sums[2];
        kitani_dot_q6k<2>(x, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, sums);
        output[out + origin + simd_lane] = bfloat(sums[0] * scale);
        output[out + ulong(p.output_size) + origin + simd_lane] = bfloat(sums[1] * scale);
      }
      return;
    }
  }
  if (moe_mma_grid_column_pass<Rows, 2>() && moe_column_tile(tiles, t) &&
      moe_mma_grid_column_format<Rows>(s.format)) {
    // The column formats but Q2_0 (moe_mma_grid_column_pass): the grids' constant tables, or NVFP4's and IQ4_NL's
    // pair tables, which every thread fills first.
    float sums[GGUF_COLUMN_ROWS];
    moe_mma_grid_column<Rows, 2>(s.format, [&](auto f) {
      quant_pair_table<decltype(f)>(tl, thread_index, GGUF_STAGED_THREADS);
      column_dot_rows_independent<decltype(f), GGUF_COLUMN_ROWS, true>([&](uint r) { return x + ulong(r) * p.input_size; },
                                                           tile.rows, p.input_size, s.w0, s.w1, s.meta,
                                                           origin + simd_lane, 0, p.input_size / 32, tl, sums);
    });
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  moe_mma_live_rows<Rows>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    moe_mma_formats<2>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      quant_pair_table<F>(tl, thread_index, GGUF_STAGED_THREADS);
      accumulate<F, FM>(x, s.w0, s.w1, s.meta, p.input_size, origin, stage + simd_group * kSimdgroupStage, tl,
                        simd_lane, 0, p.input_size / kStep, acc);
    });
    // Reload the tile descriptor after the K loop so the 64-bit output offset and live row count are not held live
    // across accumulate.
    const MoeTileDescriptor dst = tiles[t];
    const ulong dst_out = ulong(dst.first_row) * p.output_size;
    moe_mma_store(acc, sgmatrix::lane_map(simd_lane), dst.rows, [&](uint row, uint column, float v) {
      output[dst_out + ulong(row) * p.output_size + origin + column] = bfloat(v * scale);
    });
  });
}
using MoeExpertGgufMmaDownKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                        device uchar *, device uchar *, device uchar *, device bfloat *,
                                        device const uint *, device const float *, constant MoeGgufExpertParams &, constant ulong *, uint2,
                                        uint, uint);
#ifndef SPLASH_KITANI_PAIR_ONLY
template [[host_name("moe_expert_gguf_mma_m8_down")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 1>;
template [[host_name("moe_expert_gguf_mma_m32_down")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 1>;
// Flint's shared expert of two slices (CompiledMoeRouting "_s2").
template [[host_name("moe_expert_gguf_mma_m8_down_s2")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 2>;
template [[host_name("moe_expert_gguf_mma_m32_down_s2")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 2>;

template [[host_name("moe_expert_gguf_mma_m8_down_s0")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 0>;
template [[host_name("moe_expert_gguf_mma_m32_down_s0")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 0>;

#endif

// Gate and up in one pass: the bindings and grid of moe_expert_gguf_m<rows>_gate_up (kernels/shared/moe_gguf.metal),
// threadgroup (x, y) a gate and an up simdgroup on the same 32 columns of tile y of the pass's range. The gate
// simdgroup parks bf16(gate) in its stage, which it no longer reads, and the up simdgroup writes bf16(up) * silu(gate)
// as gguf_epilogue<EpUpWithGate> does, so the intermediate is bitwise that of the gate and up passes apart.
//
// A column tile (moe_column_tile: an expert's only tile, of at most GGUF_COLUMN_ROWS live rows) runs each
// projection on the tile its own pass would take: the column tile for the formats of moe_mma_column_format, the 8-row
// MMA otherwise. Where Q2_0 gate and up both take the column tile, a lane runs its column's two chains interleaved
// (column_dot_pair), whose FMAs overlap and whose activation loads serve both; the even threadgroup's two simdgroups
// take its columns and the odd one's, which has none. On an M2 Max (38 cores), against the two passes, a layer of
// Qwen3.8-Flash-Next's shape (gguf-moe-benchmark flash-next) decodes 8 to 32 rows 3-16% faster in Q2_0 and 0.4-6%
// faster with IQ2_S or IQ3_XXS gate and up, and Flash-Next Q2_0's decode cycle is 3.2-4.4% shorter at one to four
// lanes. IQ2_XXS and IQ2_S gate and up run column_dot on their own simdgroups, which beat their pair at pooled routing
// (a verify's rows sharing their experts) on an M2 Max; their decode layer runs 8 to 32 rows 16-19% faster at random
// routing and 1-4% at pooled than on the 8-row MMA. Other tiles run the MMAs that hold their live rows.
template <ushort Rows, ushort Tables, uint Shared, bool Softcap = false, uint Routes = 0, bool PairedQ4K = false, bool ParallelK = false>
kernel void moe_expert_gguf_mma_gate_up(device bfloat *input [[buffer(0)]],
                                        device const MoeTileDescriptor *tiles [[buffer(1)]],
                                        device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
                                        device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
                                        device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
                                        device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
                                        device const uint *slots [[buffer(10)]],
                                        device const float *expert_scales [[buffer(11)]],
                                        constant MoeGgufGateUpParams &p [[buffer(12)]],
                                        constant ulong *chunks [[buffer(13)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint simd_lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  // Kitani has a real shared gate tensor. All four Q4_K projections have zero-sized
  // plane 1, so the native graph binds its route IDs in the shared gate plane-1 slot.
  // The older shared-less Inkling kernel uses its vacant plane-0 slot instead.
  constexpr bool Kitani = Shared == 1 && Routes == 9;
  device const uchar *routedRows = Kitani ? gsw1 : gsw0;
  const uint K = p.input_size, N = p.output_size;
  static_assert(!Routes || (Rows == 8 && (Shared == 0 || Kitani)), "direct input uses one routed fragment");
  device bfloat *x = Routes ? input : input + ulong(tile.first_row) * K;
  const ulong out = ulong(tile.first_row) * N;
  // A split pass's MOE_MMA_SPLIT threadgroups (moe_mma_split_format): the first runs an MMA tile, and of a column
  // tile each takes its part of the 32 columns.
  const bool split = moe_mma_split_pass<Rows, 4>();
  const uint tile_x = split ? group.x / MOE_MMA_SPLIT : group.x, part = split ? group.x % MOE_MMA_SPLIT : 0;
  const uint origin = tile_x * kColumns, thread_index = simd_group * 32 + simd_lane;
  const bool up = simd_group == 1;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  // A column tile reads its rows where they are: ungrouped (Routes) through the tile's grouped routes. Ungrouped
  // tiles take the column tile only where both projections' formats run it on the grid path.
  const auto row_input = [&](uint r) -> device const bfloat * {
    if constexpr (Routes)
      return input + ulong(reinterpret_cast<device const uint *>(routedRows)[tile.first_row + r] / Routes) * K;
    else
      return x + ulong(r) * K;
  };
  const bool column = moe_column_tile(tiles, t) &&
                      (!Routes || (moe_mma_grid_column_format<Rows>(gs.format) &&
                                   moe_mma_grid_column_format<Rows>(us.format)));
  const bool gate_column = column && gs.format == FmtQ20::Id, up_column = column && us.format == FmtQ20::Id;
  const bool grid = moe_mma_grid_column_pass<Rows, 4>() && column;
  const bool gate_grid = grid && moe_mma_grid_column_format<Rows>(gs.format);
  const bool up_grid = grid && moe_mma_grid_column_format<Rows>(us.format);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  const auto product = [](float v, bfloat g) {
    const float u = float(bfloat(v));
    if constexpr (Softcap) return bfloat(SoftcappedSwiglu<4, 25>::value(u, float(g)));
    return bfloat(u * splash_silu(float(g)));
  };
  if constexpr (PairedQ4K) {
    static_assert(Rows == 8 && Kitani && !Softcap, "Kitani Q4_K routed kernel");
    // A SIMD lane owns both outputs for the same column. Two independent fp32 chains
    // share the original activation and retire together. The partner threadgroup's
    // simdgroups cover its columns. For MMA tiles the original path remains in use.
    if (column) {
      if constexpr (!ParallelK) {
        if (group.x % 2) return;
      }
      // With K parallel, one SIMD group covers 16 columns; lanes 0..15 and 16..31
      // independently evaluate consecutive groups of 32 inputs for the same columns.
      const uint pairColumn = ParallelK ? origin + simd_group * 16 + simd_lane % 16
                                        : origin + simd_group * kColumns + simd_lane;
      const float gateScale = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
      const float upScale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
      static_assert(FmtQ4K::Kind != QuantCodebook, "the pair kernel needs no codebook");
      if constexpr (ParallelK) {
        const uint half_id = simd_lane >> 4;
        for (uint row = 0; row < tile.rows; ++row) {
          float g, u;
          kitani_dot_q4k_pair(row_input(row), K, gs.w0, gs.meta, us.w0, us.meta, pairColumn, half_id, g, u);
          if (simd_lane < 16)
            output[out + ulong(row) * N + pairColumn] = product(u * upScale, bfloat(g * gateScale));
        }
      } else {
        for (uint row = 0; row < tile.rows; ++row) {
          float g[1], u[1];
          column_dot_pair<FmtQ4K, 1>(row_input(row), 1, K, gs.w0, gs.w1, gs.meta,
                                     us.w0, us.w1, us.meta, pairColumn, tl, g, u);
          output[out + ulong(row) * N + pairColumn] = product(u[0] * upScale, bfloat(g[0] * gateScale));
        }
      }
      return;
    }
  }
  if (gate_column && up_column) {
    // As many simdgroups as the two passes' column tiles run: the even threadgroup's two take the odd one's columns
    // (N is a multiple of the passes' 64 columns, so every odd threadgroup has an even one).
    if (group.x % 2) return;
    // Q2_0 has no pair table, so tl is left unfilled here on purpose.
    const uint pair_column = origin + simd_group * kColumns + simd_lane;
    float g[GGUF_COLUMN_ROWS], u[GGUF_COLUMN_ROWS];
    column_dot_pair<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, gs.w0, gs.w1, gs.meta, us.w0, us.w1, us.meta,
                                                  pair_column, tl, g, u);
    const float gate_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
    const float up_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * N + pair_column] = product(u[row] * up_scale, bfloat(g[row] * gate_scale));
    return;
  }
  // Every thread fills the pair tables before one barrier, the up's in the second table where the formats differ.
  bool tables = false;
  moe_mma_formats<4>()(gs.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_mma_formats<4>()(us.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  threadgroup half *my = stage + simd_group * kSimdgroupStage;
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  static_assert(Rows * kColumns * sizeof(bfloat) <= kSimdgroupStage * sizeof(half), "the gate fits a stage");
  if (split && column) {
    // Each simdgroup its projection's columns of the threadgroup's part; the gate parks bf16(gate) for the up.
    float sums[GGUF_COLUMN_ROWS];
    const uint first = origin + part * kSplitWidth;
    moe_mma_split_column<Rows, 4>(s.format, row_input, tile.rows, K, s, first, simd_lane, table, sums);
    if (!up && simd_lane < kSplitWidth)
      for (uint row = 0; row < tile.rows; ++row) gate[row * kColumns + simd_lane] = bfloat(sums[row] * scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up && simd_lane < kSplitWidth)
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + first + simd_lane] = product(sums[row] * scale, gate[row * kColumns + simd_lane]);
    return;
  }
  if (split && part) return;
  if (column) {
    // At most GGUF_COLUMN_ROWS live rows, one fragment. Each simdgroup sums its projection on its own tile, the
    // gate parks bf16(gate) in its stage, and both meet at the one barrier before the up writes the products: the
    // simdgroups may take different tiles (a shared expert of Q2_0 gate and another up format), so neither tile's
    // branch holds a barrier of its own.
    const bool on_column = up ? up_column : gate_column;
    float sums[GGUF_COLUMN_ROWS];
    float2 acc[FN][1];
    const bool on_grid = up ? up_grid : gate_grid, on_dot = on_column || on_grid;
    if (on_column) {
      column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, s.w0, s.w1, s.meta, origin + simd_lane, 0, K / 32,
                                               table, sums);
    } else if (on_grid) {
      moe_mma_grid_column<Rows, 4>(s.format, [&](auto f) {
        column_dot_rows_independent<decltype(f), GGUF_COLUMN_ROWS, true>(row_input, tile.rows, K, s.w0, s.w1, s.meta,
                                                             origin + simd_lane, 0, K / 32, table, sums);
      });
    } else {
      zero(acc);
      moe_mma_formats<4>()(s.format, [&](auto f) {
        accumulate<decltype(f), 1>(x, s.w0, s.w1, s.meta, K, origin, my, table, simd_lane, 0, K / kStep, acc);
      });
    }
    if (!up) {
      if (on_dot)
        for (uint row = 0; row < tile.rows; ++row) gate[row * kColumns + simd_lane] = bfloat(sums[row] * scale);
      else
        elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!up) return;
    if (on_dot)
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = product(sums[row] * scale, gate[row * kColumns + simd_lane]);
    else
      moe_mma_store<1, false>(acc, l, tile.rows, [&](uint row, uint column, float v) {
        output[out + ulong(row) * N + origin + column] = product(v * scale, gate[row * kColumns + column]);
      });
    return;
  }
  // Both simdgroups run the MMAs of the tile's live rows, which the tile gives them alike.
  const auto inputs = moe_mma_inputs<Routes>(input, routedRows, tile, K, l);
  moe_mma_live_rows<Rows>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    moe_mma_formats<4>()(s.format, [&](auto f) {
      accumulate<decltype(f), FM>(inputs, s.w0, s.w1, s.meta, K, origin, my, table, simd_lane, 0, K / kStep, acc);
    });
    if (!up) elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
      // Reload the tile descriptor after the K loop so the 64-bit output offset and live row count are not held live
      // across accumulate; single guarded store path avoids duplicating the SiLU epilogue across fragment counts.
      const MoeTileDescriptor dst = tiles[t];
      const ulong dst_out = ulong(dst.first_row) * N;
      moe_mma_store<FM, false>(acc, l, dst.rows, [&](uint row, uint column, float v) {
        output[dst_out + ulong(row) * N + origin + column] = product(v * scale, gate[row * kColumns + column]);
      });
    }
  });
}
using MoeExpertGgufMmaGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                          device uchar *, device uchar *, device uchar *, device uchar *,
                                          device uchar *, device uchar *, device bfloat *, device const uint *,
                                          device const float *, constant MoeGgufGateUpParams &, constant ulong *, uint2, uint, uint);
template [[host_name("kitani_q4k_gate_up_shuffle")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 1, false, 9, true, true>;
template [[host_name("kitani_q4k_gate_up_pair")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 1, false, 9, true>;
template [[host_name("kitani_q4k_gate_up_routed9")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 1, false, 9, false>;
#ifndef SPLASH_KITANI_PAIR_ONLY
#define MOE_MMA_GATE_UP(R)                                                                                      \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up")]] kernel MoeExpertGgufMmaGateUpKernel            \
      moe_expert_gguf_mma_gate_up<R, 1, 1>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_mixed")]] kernel MoeExpertGgufMmaGateUpKernel      \
      moe_expert_gguf_mma_gate_up<R, 2, 1>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_s2")]] kernel MoeExpertGgufMmaGateUpKernel         \
      moe_expert_gguf_mma_gate_up<R, 1, 2>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_mixed_s2")]] kernel MoeExpertGgufMmaGateUpKernel   \
      moe_expert_gguf_mma_gate_up<R, 2, 2>;
MOE_MMA_GATE_UP(8)
MOE_MMA_GATE_UP(32)
#undef MOE_MMA_GATE_UP

template [[host_name("moe_expert_gguf_mma_m8_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 0, true>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_s0_softcap4_25_routed8")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 0, true, 8>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 1, 0, true>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 2, 0, true>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 2, 0, true>;
#endif
