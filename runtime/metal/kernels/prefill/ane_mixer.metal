#include "metal/abi/KernelABI.h"
#include "metal/abi/AneMixer.h"
#include "metal/kernels/common/quant_formats.h"

// Lossless FP16 ANE mixer offload kernels (ops/AneMixer.cpp).
// Uses exact power-of-two per-row activation scales and per-channel weight
// scales so that bf16 -> fp16 loses zero mantissa bits, every product stays
// far above fp16 subnormals (6.1e-5) and mathematically cannot overflow fp16
// (65504) for K <= 16384.

inline float ane_mixer_pow2_scale(float peak) {
  const float clamped = max(peak, 0x1p-20f);
  return as_type<float>(as_type<uint>(clamped) & 0x7F800000u);
}

inline bool ane_mixer_not_finite(half value) { return (as_type<ushort>(value) & 0x7c00) == 0x7c00; }

// Packs bf16 [rows, width] -> fp16 [fn_rows, x_stride] with exact power-of-two
// per-row scale x_scale[row] using vectorized 4-element loads/stores.
// Padded rows [rows, fn_rows) are zeroed.
kernel void ane_mixer_pack_bf16_to_fp16(device const bfloat *input [[buffer(0)]],
                                        device half *output [[buffer(1)]],
                                        device float *x_scale [[buffer(2)]],
                                        constant AneMixerPackParams &params [[buffer(3)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float peaks[32];
  const uint vecs = params.width >> 2;
  device half4 *dst4 = reinterpret_cast<device half4 *>(output + ulong(row) * params.x_stride);
  if (row >= params.rows) {
    for (uint v = tid; v < vecs; v += ANE_MIXER_PACK_THREADS) dst4[v] = half4(0.0f);
    if (tid == 0) x_scale[row] = 1.0f;
    return;
  }
  device const bfloat4 *src4 = reinterpret_cast<device const bfloat4 *>(input + ulong(row) * params.width);
  float4 peak4 = float4(0.0f);
  for (uint v = tid; v < vecs; v += ANE_MIXER_PACK_THREADS)
    peak4 = max(peak4, fabs(float4(src4[v])));
  float peak = max(max(peak4.x, peak4.y), max(peak4.z, peak4.w));
  peak = simd_max(peak);
  if (lane == 0) peaks[simd_group] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_peak = 0.0f;
  for (uint g = 0; g < simd_groups; ++g) row_peak = max(row_peak, peaks[g]);
  const float scale = ane_mixer_pow2_scale(row_peak);
  const float inv = 1.0f / scale;
  if (tid == 0) x_scale[row] = scale;
  for (uint v = tid; v < vecs; v += ANE_MIXER_PACK_THREADS)
    dst4[v] = half4(float4(src4[v]) * inv);
}

// Decodes both halves (h=0 and h=1, 8 total values) of chunk c in group g of
// row `row` from a GGUF image tensor of format F.
template <class F>
inline void ane_mixer_decode_chunk8(thread float (&v0)[4], thread float (&v1)[4], device uchar *plane0,
                                    device uchar *plane1, device uchar *meta, uint groups, uint row, uint group,
                                    ushort c) {
  const ulong unit = quant_tile_index(row, group, groups);
  device uchar *p0 = plane0 + unit * F::P0, *p1 = plane1 + unit * F::P1;
  const typename F::Meta header =
      F::loadMeta(meta + quant_tile_index(row, group / F::MetaGroups, groups / F::MetaGroups) * F::MetaBytes);
  const typename F::Chunk q = F::loadChunk(p0, p1, c);
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(header, F::loadChunk(p0, p1, 0));
  else k = F::coef(header, ushort(group % F::MetaGroups));
  const float s0 = k.s.x, m0 = k.m.x;
  const float s1 = k.s.y, m1 = k.m.y;
  float4 r0, r1;
  if constexpr (F::Kind == QuantLinear) {
    const uint4 pairs = F::codes(q);
    const float4 c0 = float4(pairs.x & 0xFFFFu, pairs.x >> 16, pairs.y & 0xFFFFu, pairs.y >> 16) - float(F::Zero);
    const float4 c1 = float4(pairs.z & 0xFFFFu, pairs.z >> 16, pairs.w & 0xFFFFu, pairs.w >> 16) - float(F::Zero);
    r0 = F::Zero ? c0 * s0 : fma(c0, float4(s0), float4(m0));
    r1 = F::Zero ? c1 * s1 : fma(c1, float4(s1), float4(m1));
  } else if constexpr (F::Kind == QuantCodebook) {
    const uchar4 bytes = as_type<uchar4>(F::indices(q));
    r0 = float4(F::value(bytes.x & 15), F::value(bytes.x >> 4), F::value(bytes.y & 15), F::value(bytes.y >> 4)) * s0;
    r1 = float4(F::value(bytes.z & 15), F::value(bytes.z >> 4), F::value(bytes.w & 15), F::value(bytes.w >> 4)) * s1;
  } else if constexpr (F::Kind == QuantInt8) {
    const uint2 codes = F::values(q);
    r0 = float4(as_type<char4>(codes.x)) * s0;
    r1 = float4(as_type<char4>(codes.y)) * s1;
  } else if constexpr (F::Kind == QuantFloat8) {
    const uint2 codes = F::values(q);
    r0 = float4(quant_e4m3_word(codes.x)) * s0;
    r1 = float4(quant_e4m3_word(codes.y)) * s1;
  } else if constexpr (F::Kind == QuantFloat16) {
    typedef vec<typename F::Value, 2> V2;
    const uint4 values = F::values(q);
    r0 = float4(float2(as_type<V2>(values.x)), float2(as_type<V2>(values.y))) * s0;
    r1 = float4(float2(as_type<V2>(values.z)), float2(as_type<V2>(values.w))) * s1;
  } else {
    const uint2 grid = F::grid(q);
    const uint signs0 = F::signs(q);
    const uint signs1 = signs0 >> 4;
    r0 = float4(as_type<uchar4>(grid.x)) * s0;
    r1 = float4(as_type<uchar4>(grid.y)) * s1;
    r0 = select(r0, -r0, bool4(signs0 & 1, signs0 & 2, signs0 & 4, signs0 & 8));
    r1 = select(r1, -r1, bool4(signs1 & 1, signs1 & 2, signs1 & 4, signs1 & 8));
  }
  for (uint e = 0; e < 4; ++e) {
    v0[e] = r0[e];
    v1[e] = r1[e];
  }
}

template <class F>
inline void ane_mixer_row_scale_body(device uchar *a, device uchar *b, device uchar *c, device float *w_scale,
                                     constant AneMixerRowScaleParams &params, uint tg, uint simd_group, uint lane) {
  const uint local_row = tg * ANE_MIXER_ROW_SCALE_ROWS + simd_group;
  if (local_row >= params.out_rows) return;
  const uint src_row = params.src_row_offset + local_row;
  float peak = 0.0f;
  // 32 lanes = 8 groups x 4 chunks per step (256 inputs per step).
  const uint lane_chunk = lane & 3;
  const uint lane_group = lane >> 2;
  for (uint g0 = 0; g0 < params.groups; g0 += 8) {
    const uint g = g0 + lane_group;
    if (g < params.groups) {
      float v0[4], v1[4];
      ane_mixer_decode_chunk8<F>(v0, v1, a, b, c, params.groups, src_row, g, ushort(lane_chunk));
      for (uint e = 0; e < 4; ++e) peak = max(peak, max(fabs(v0[e]), fabs(v1[e])));
    }
  }
  peak = simd_max(peak);
  if (lane == 0) w_scale[params.dst_col_offset + local_row] = ane_mixer_pow2_scale(peak);
}

kernel void ane_mixer_row_scale_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
                                     device uchar *c [[buffer(2)]], device float *w_scale [[buffer(3)]],
                                     constant AneMixerRowScaleParams &params [[buffer(4)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  quant_format_switch(params.format, [&](auto format) {
    ane_mixer_row_scale_body<decltype(format)>(a, b, c, w_scale, params, tg, simd_group, lane);
  });
}

// Dequantizes a 32x32 tile (32 output rows x 1 GGUF group of 32 inputs) and
// writes W_scaled^T into ANE surface w_out[K, w_stride] at columns
// [dst_col_offset + tile.x * 32, ...).
template <class F>
inline void ane_mixer_stage_weight_body(device uchar *a, device uchar *b, device uchar *c, device const float *w_scale,
                                        device half *w_out, threadgroup half (&staged)[32][33],
                                        constant AneMixerStageWeightParams &params, uint2 tile, uint tid) {
  const uint row_local = tid >> 2;
  const ushort chunk = ushort(tid & 3);
  const uint local_m = tile.x * ANE_MIXER_WEIGHT_TILE + row_local;
  const uint group = tile.y;
  if (local_m < params.out_rows) {
    const float inv = 1.0f / w_scale[params.dst_col_offset + local_m];
    float v0[4], v1[4];
    ane_mixer_decode_chunk8<F>(v0, v1, a, b, c, params.groups, params.src_row_offset + local_m, group, chunk);
    const uint k0 = uint(chunk) * 4;
    const uint k1 = 16u + uint(chunk) * 4;
    for (uint e = 0; e < 4; ++e) {
      staged[k0 + e][row_local] = half(v0[e] * inv);
      staged[k1 + e][row_local] = half(v1[e] * inv);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint col_local = tid & 31;
  const uint dst_m = tile.x * ANE_MIXER_WEIGHT_TILE + col_local;
  if (dst_m >= params.out_rows) return;
  const uint k_base = group * 32u;
  const uint w_col = params.dst_col_offset + dst_m;
  for (uint k_local = tid >> 5; k_local < 32u; k_local += 4u)
    w_out[ulong(k_base + k_local) * params.w_stride + w_col] = staged[k_local][col_local];
}

kernel void ane_mixer_stage_weights_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
                                         device uchar *c [[buffer(2)]], device const float *w_scale [[buffer(3)]],
                                         device half *w_out [[buffer(4)]],
                                         constant AneMixerStageWeightParams &params [[buffer(5)]],
                                         uint2 tile [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half staged[32][33];
  quant_format_switch(params.format, [&](auto format) {
    ane_mixer_stage_weight_body<decltype(format)>(a, b, c, w_scale, w_out, staged, params, tile, tid);
  });
}

// Unpacks ANE fp16 output [rows, cols] -> bf16 dst[row, dst_col_offset + col]
// multiplying by x_scale[row] * w_scale[col] in fp32 (4 elements per thread).
kernel void ane_mixer_unpack_fp16_to_bf16(device const half *src [[buffer(0)]],
                                          device const float *x_scale [[buffer(1)]],
                                          device const float *w_scale [[buffer(2)]],
                                          device bfloat *dst [[buffer(3)]],
                                          device atomic_uint *status [[buffer(4)]],
                                          constant AneMixerUnpackParams &params [[buffer(5)]],
                                          uint2 gid [[thread_position_in_grid]]) {
  const uint vec = gid.x, row = gid.y;
  if (vec * 4u >= params.cols || row >= params.rows) return;
  const half4 raw = reinterpret_cast<device const half4 *>(src + ulong(row) * params.src_stride)[vec];
  if (ane_mixer_not_finite(raw.x) || ane_mixer_not_finite(raw.y) ||
      ane_mixer_not_finite(raw.z) || ane_mixer_not_finite(raw.w))
    atomic_store_explicit(status, 1u, memory_order_relaxed);
  const float4 ws = reinterpret_cast<device const float4 *>(w_scale)[vec];
  const float4 val = float4(raw) * (ws * x_scale[row]);
  reinterpret_cast<device bfloat4 *>(dst + ulong(row) * params.dst_stride + params.dst_col_offset)[vec] = bfloat4(val);
}

// Merges GPU leading [rows, gpu_cols] (bf16) and ANE trailing [rows, ane_cols]
// (fp16, scaled by x_scale[row] * w_scale[col]) into dst[rows, dst_stride].
kernel void ane_mixer_merge_out_bf16(device const bfloat *gpu_part [[buffer(0)]],
                                     device const half *ane_part [[buffer(1)]],
                                     device const float *x_scale [[buffer(2)]],
                                     device const float *w_scale [[buffer(3)]],
                                     device bfloat *dst [[buffer(4)]],
                                     device atomic_uint *status [[buffer(5)]],
                                     constant AneMixerMergeOutParams &params [[buffer(6)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, row = gid.y;
  const uint total = params.gpu_cols + params.ane_cols;
  if (col >= total || row >= params.rows) return;
  if (col < params.gpu_cols) {
    dst[ulong(row) * params.dst_stride + col] = gpu_part[ulong(row) * params.gpu_cols + col];
  } else {
    const uint m = col - params.gpu_cols;
    const half raw = ane_part[ulong(row) * params.ane_stride + m];
    if (ane_mixer_not_finite(raw)) atomic_store_explicit(status, 1u, memory_order_relaxed);
    dst[ulong(row) * params.dst_stride + col] = bfloat(float(raw) * (x_scale[row] * w_scale[m]));
  }
}
