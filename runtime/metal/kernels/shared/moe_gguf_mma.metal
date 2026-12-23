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

// Factored subnormal Q4_K paired gate/up dot product (1 row, 2-way K-parallel across SIMD halves).
// Uses fp16 subnormal nibble decoding (code * 2^-24) with zero va[8]/vb[8] register arrays and
// shared x_sum across gate & up: ~5x fewer dequant ALU ops and ~32 fewer registers per thread.
inline void kitani_dot_q4k_pair(device const bfloat *x, uint input_size,
                                device uchar *a0, device uchar *ameta,
                                device uchar *b0, device uchar *bmeta,
                                uint column, uint half_id,
                                thread float &first, thread float &second) {
  constexpr float kSubScale = 16777216.0f; // 2^24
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
      device const uint2 *xr = reinterpret_cast<device const uint2 *>(x + g * 32);
      float sa_q = 0.0f, sb_q = 0.0f, xsum = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint2 lo_raw = xr[c];
        const uint2 hi_raw = xr[4 + c];
        const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
        const float2 x1_raw = float2(as_type<bfloat2>(lo_raw.y));
        const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
        const float2 x3_raw = float2(as_type<bfloat2>(hi_raw.y));
        xsum += (x0.x + x0.y) + (x1_raw.x + x1_raw.y) + (x2.x + x2.y) + (x3_raw.x + x3_raw.y);
        const float2 x1 = x1_raw * 0.0625f;
        const float2 x3 = x3_raw * 0.0625f;

        const uint qa = cur_a.a[c];
        const uint qah = qa >> 8;
        const float2 a0v = float2(as_type<half2>(qa & 0x000F000Fu));
        const float2 a1v = float2(as_type<half2>(qa & 0x00F000F0u));
        const float2 a2v = float2(as_type<half2>(qah & 0x000F000Fu));
        const float2 a3v = float2(as_type<half2>(qah & 0x00F000F0u));
        sa_q += a0v.x * x0.x + a0v.y * x0.y + a1v.x * x1.x + a1v.y * x1.y +
                a2v.x * x2.x + a2v.y * x2.y + a3v.x * x3.x + a3v.y * x3.y;

        const uint qb = cur_b.a[c];
        const uint qbh = qb >> 8;
        const float2 b0v = float2(as_type<half2>(qb & 0x000F000Fu));
        const float2 b1v = float2(as_type<half2>(qb & 0x00F000F0u));
        const float2 b2v = float2(as_type<half2>(qbh & 0x000F000Fu));
        const float2 b3v = float2(as_type<half2>(qbh & 0x00F000F0u));
        sb_q += b0v.x * x0.x + b0v.y * x0.y + b1v.x * x1.x + b1v.y * x1.y +
                b2v.x * x2.x + b2v.y * x2.y + b3v.x * x3.x + b3v.y * x3.y;
      }
      const QuantCoef ka = FmtQ4K::coef(ma, j);
      const QuantCoef kb = FmtQ4K::coef(mb, j);
      first += (ka.s.x * kSubScale) * sa_q + ka.m.x * xsum;
      second += (kb.s.x * kSubScale) * sb_q + kb.m.x * xsum;
      g = ng;
    }
  }
  first += simd_shuffle_xor(first, 16);
  second += simd_shuffle_xor(second, 16);
}

// Ultra-lean 2-row factored subnormal Q4_K paired gate/up dot product:
// loads & decodes weights ONCE for both rows (+5 float regs vs 1-row), avoiding
// padded 8-row MMA on 2-row tiles (~3x fewer ALU ops).
inline void kitani_dot_q4k_pair2(device const bfloat *x0_ptr, device const bfloat *x1_ptr,
                                 uint input_size,
                                 device uchar *a0, device uchar *ameta,
                                 device uchar *b0, device uchar *bmeta,
                                 uint column, uint half_id,
                                 thread float &first0, thread float &second0,
                                 thread float &first1, thread float &second1) {
  constexpr float kSubScale = 16777216.0f; // 2^24
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *ta0 = a0 + at * FmtQ4K::P0, *tameta = ameta + meta_at * FmtQ4K::MetaBytes;
  device uchar *tb0 = b0 + at * FmtQ4K::P0, *tbmeta = bmeta + meta_at * FmtQ4K::MetaBytes;
  first0 = 0.0f; second0 = 0.0f;
  first1 = 0.0f; second1 = 0.0f;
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
      device const uint2 *xr0 = reinterpret_cast<device const uint2 *>(x0_ptr + g * 32);
      device const uint2 *xr1 = reinterpret_cast<device const uint2 *>(x1_ptr + g * 32);
      float sa0 = 0.0f, sb0 = 0.0f, xs0 = 0.0f;
      float sa1 = 0.0f, sb1 = 0.0f, xs1 = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint qa = cur_a.a[c], qah = qa >> 8;
        const float2 a0v = float2(as_type<half2>(qa & 0x000F000Fu));
        const float2 a1v = float2(as_type<half2>(qa & 0x00F000F0u));
        const float2 a2v = float2(as_type<half2>(qah & 0x000F000Fu));
        const float2 a3v = float2(as_type<half2>(qah & 0x00F000F0u));

        const uint qb = cur_b.a[c], qbh = qb >> 8;
        const float2 b0v = float2(as_type<half2>(qb & 0x000F000Fu));
        const float2 b1v = float2(as_type<half2>(qb & 0x00F000F0u));
        const float2 b2v = float2(as_type<half2>(qbh & 0x000F000Fu));
        const float2 b3v = float2(as_type<half2>(qbh & 0x00F000F0u));

        {
          const uint2 lo_raw = xr0[c], hi_raw = xr0[4 + c];
          const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
          const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
          const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
          const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
          xs0 += (x0.x + x0.y) + (x1_r.x + x1_r.y) + (x2.x + x2.y) + (x3_r.x + x3_r.y);
          const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
          sa0 += a0v.x * x0.x + a0v.y * x0.y + a1v.x * x1.x + a1v.y * x1.y +
                 a2v.x * x2.x + a2v.y * x2.y + a3v.x * x3.x + a3v.y * x3.y;
          sb0 += b0v.x * x0.x + b0v.y * x0.y + b1v.x * x1.x + b1v.y * x1.y +
                 b2v.x * x2.x + b2v.y * x2.y + b3v.x * x3.x + b3v.y * x3.y;
        }
        {
          const uint2 lo_raw = xr1[c], hi_raw = xr1[4 + c];
          const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
          const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
          const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
          const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
          xs1 += (x0.x + x0.y) + (x1_r.x + x1_r.y) + (x2.x + x2.y) + (x3_r.x + x3_r.y);
          const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
          sa1 += a0v.x * x0.x + a0v.y * x0.y + a1v.x * x1.x + a1v.y * x1.y +
                 a2v.x * x2.x + a2v.y * x2.y + a3v.x * x3.x + a3v.y * x3.y;
          sb1 += b0v.x * x0.x + b0v.y * x0.y + b1v.x * x1.x + b1v.y * x1.y +
                 b2v.x * x2.x + b2v.y * x2.y + b3v.x * x3.x + b3v.y * x3.y;
        }
      }
      const QuantCoef ka = FmtQ4K::coef(ma, j);
      const QuantCoef kb = FmtQ4K::coef(mb, j);
      const float as = ka.s.x * kSubScale, am = ka.m.x;
      const float bs = kb.s.x * kSubScale, bm = kb.m.x;
      first0 += as * sa0 + am * xs0;
      second0 += bs * sb0 + bm * xs0;
      first1 += as * sa1 + am * xs1;
      second1 += bs * sb1 + bm * xs1;
      g = ng;
    }
  }
  first0 += simd_shuffle_xor(first0, 16);
  second0 += simd_shuffle_xor(second0, 16);
  first1 += simd_shuffle_xor(first1, 16);
  second1 += simd_shuffle_xor(second1, 16);
}

// Zero-TGEM, zero-barrier, ultra-low-register subnormal Q4_K 8-row MMA (FM=1, FN=4 = 32 cols).
// No hdr[4] or q[4] prefetch arrays: -24 registers/thread for maximum Apple7 occupancy;
// metadata (512 B/simdgroup) hits L1 cache every group.
inline void kitani_mma_q4k(device const bfloat *row0, device const bfloat *row1,
                           device uchar *w0, device uchar *meta,
                           uint input_size, uint origin, uint lane,
                           thread float2 (&acc)[FN][1]) {
  constexpr float kSubScale = 16777216.0f; // 2^24
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = origin / QUANT_TILE_ROWS;
  const uint base_row = origin % QUANT_TILE_ROWS + l.fm;
  const uint c_w = l.fn >> 1;
  const uint c_x = l.fm >> 1;
  const uint e_x = l.fm & 1;
  device uchar *base_w0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + base_row) * FmtQ4K::P0 + 4 * c_w;
  device uchar *base_m = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + base_row) * FmtQ4K::MetaBytes;
  for (uint u = 0; u < units; ++u) {
    const ulong meta_u = ulong(u) * QUANT_TILE_ROWS * FmtQ4K::MetaBytes;
#pragma unroll
    for (ushort s = 0; s < 8; ++s) {
      const uint g = u * 8 + s;
      const uint xoff = g * 32 + 4 * c_x;
      const uint2 v0_lo = *reinterpret_cast<device const uint2 *>(row0 + xoff);
      const uint2 v0_hi = *reinterpret_cast<device const uint2 *>(row0 + xoff + 16);
      const uint2 v1_lo = *reinterpret_cast<device const uint2 *>(row1 + xoff);
      const uint2 v1_hi = *reinterpret_cast<device const uint2 *>(row1 + xoff + 16);
      const float2 b0 = float2(bf16_at(v0_lo, e_x), bf16_at(v1_lo, e_x));
      const float2 b1_r = float2(bf16_at(v0_lo, 2 + e_x), bf16_at(v1_lo, 2 + e_x));
      const float2 b2 = float2(bf16_at(v0_hi, e_x), bf16_at(v1_hi, e_x));
      const float2 b3_r = float2(bf16_at(v0_hi, 2 + e_x), bf16_at(v1_hi, 2 + e_x));
      float2 xsum = (b0 + b1_r) + (b2 + b3_r);
      xsum += simd_shuffle_xor(xsum, 2u);
      xsum += simd_shuffle_xor(xsum, 4u);
      xsum += simd_shuffle_xor(xsum, 16u);
      const float2 b1 = b1_r * 0.0625f;
      const float2 b3 = b3_r * 0.0625f;

      simdgroup_float8x8 B0, B1, B2, B3;
      sgmatrix::te(B0) = b0;
      sgmatrix::te(B1) = b1;
      sgmatrix::te(B2) = b2;
      sgmatrix::te(B3) = b3;
      const ulong w_g = ulong(g) * QUANT_TILE_ROWS * FmtQ4K::P0;
#pragma unroll
      for (uint i = 0; i < FN; ++i) {
        const uint w = *reinterpret_cast<device const uint *>(base_w0 + w_g + ulong(8 * i) * FmtQ4K::P0);
        const uint wh = w >> 8;
        float2 sq = float2(0.0f);
        {
          simdgroup_half8x8 A; simdgroup_float8x8 C, D;
          sgmatrix::te(A) = as_type<half2>(w & 0x000F000Fu);
          sgmatrix::te(C) = sq;
          simdgroup_multiply_accumulate(D, A, B0, C);
          sq = sgmatrix::te(D);
        }
        {
          simdgroup_half8x8 A; simdgroup_float8x8 C, D;
          sgmatrix::te(A) = as_type<half2>(w & 0x00F000F0u);
          sgmatrix::te(C) = sq;
          simdgroup_multiply_accumulate(D, A, B1, C);
          sq = sgmatrix::te(D);
        }
        {
          simdgroup_half8x8 A; simdgroup_float8x8 C, D;
          sgmatrix::te(A) = as_type<half2>(wh & 0x000F000Fu);
          sgmatrix::te(C) = sq;
          simdgroup_multiply_accumulate(D, A, B2, C);
          sq = sgmatrix::te(D);
        }
        {
          simdgroup_half8x8 A; simdgroup_float8x8 C, D;
          sgmatrix::te(A) = as_type<half2>(wh & 0x00F000F0u);
          sgmatrix::te(C) = sq;
          simdgroup_multiply_accumulate(D, A, B3, C);
          sq = sgmatrix::te(D);
        }
        const FmtQ4K::Meta m = FmtQ4K::loadMeta(base_m + meta_u + ulong(8 * i) * FmtQ4K::MetaBytes);
        const QuantCoef k = FmtQ4K::coef(m, s);
        acc[i][0] += (k.s.x * kSubScale) * sq + k.m.x * xsum;
      }
    }
  }
}

// Zero-TGEM, zero-barrier, ultra-low-register subnormal Q6_K 8-row MMA (FM=1, FN=4 = 32 cols).
// Drops hdr[4], ql[4], qh_raw[4], cur_l[4], cur_h[4]: -34 registers/thread on Apple7.
inline void kitani_mma_q6k(device const bfloat *row0, device const bfloat *row1,
                           device uchar *w0, device uchar *w1, device uchar *meta,
                           uint input_size, uint origin, uint lane,
                           thread float2 (&acc)[FN][1]) {
  constexpr float kSubScale = 16777216.0f; // 2^24
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = origin / QUANT_TILE_ROWS;
  const uint base_row = origin % QUANT_TILE_ROWS + l.fm;
  const uint c_w = l.fn >> 1;
  const uint c_x = l.fm >> 1;
  const uint e_x = l.fm & 1;
  device uchar *base_w0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + base_row) * FmtQ6K::P0 + 4 * c_w;
  device uchar *base_w1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + base_row) * FmtQ6K::P1 + 2 * c_w;
  device uchar *base_m = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + base_row) * FmtQ6K::MetaBytes;
  for (uint u = 0; u < units; ++u) {
    const ulong meta_u = ulong(u) * QUANT_TILE_ROWS * FmtQ6K::MetaBytes;
#pragma unroll
    for (ushort s = 0; s < 8; ++s) {
      const uint g = u * 8 + s;
      const uint xoff = g * 32 + 4 * c_x;
      const uint2 v0_lo = *reinterpret_cast<device const uint2 *>(row0 + xoff);
      const uint2 v0_hi = *reinterpret_cast<device const uint2 *>(row0 + xoff + 16);
      const uint2 v1_lo = *reinterpret_cast<device const uint2 *>(row1 + xoff);
      const uint2 v1_hi = *reinterpret_cast<device const uint2 *>(row1 + xoff + 16);
      const float2 b0 = float2(bf16_at(v0_lo, e_x), bf16_at(v1_lo, e_x));
      const float2 b1_r = float2(bf16_at(v0_lo, 2 + e_x), bf16_at(v1_lo, 2 + e_x));
      const float2 b2 = float2(bf16_at(v0_hi, e_x), bf16_at(v1_hi, e_x));
      const float2 b3_r = float2(bf16_at(v0_hi, 2 + e_x), bf16_at(v1_hi, 2 + e_x));
      float2 xlo = b0 + b1_r;
      float2 xhi = b2 + b3_r;
      xlo += simd_shuffle_xor(xlo, 2u); xlo += simd_shuffle_xor(xlo, 4u); xlo += simd_shuffle_xor(xlo, 16u);
      xhi += simd_shuffle_xor(xhi, 2u); xhi += simd_shuffle_xor(xhi, 4u); xhi += simd_shuffle_xor(xhi, 16u);
      const float2 b1 = b1_r * 0.0625f;
      const float2 b3 = b3_r * 0.0625f;

      simdgroup_float8x8 B0, B1, B2, B3;
      sgmatrix::te(B0) = b0;
      sgmatrix::te(B1) = b1;
      sgmatrix::te(B2) = b2;
      sgmatrix::te(B3) = b3;
      const ulong w_g0 = ulong(g) * QUANT_TILE_ROWS * FmtQ6K::P0;
      const ulong w_g1 = ulong(g) * QUANT_TILE_ROWS * FmtQ6K::P1;
#pragma unroll
      for (uint i = 0; i < FN; ++i) {
        const uint wl = *reinterpret_cast<device const uint *>(base_w0 + w_g0 + ulong(8 * i) * FmtQ6K::P0);
        const uint qh = quant_spread2(*reinterpret_cast<device const ushort *>(base_w1 + w_g1 + ulong(8 * i) * FmtQ6K::P1));
        const uint wh = wl >> 8;
        const uint hl = qh << 4, hh = qh >> 4;
        float2 slo = float2(0.0f), shi = float2(0.0f);
        {
          simdgroup_half8x8 A; simdgroup_float8x8 C, D;
          sgmatrix::te(A) = as_type<half2>((wl & 0x000F000Fu) | (hl & 0x00300030u));
          sgmatrix::te(C) = slo;
          simdgroup_multiply_accumulate(D, A, B0, C);
          slo = sgmatrix::te(D);
        }
        {
          simdgroup_half8x8 A; simdgroup_float8x8 C, D;
          sgmatrix::te(A) = as_type<half2>((wl & 0x00F000F0u) | (hl & 0x03000300u));
          sgmatrix::te(C) = slo;
          simdgroup_multiply_accumulate(D, A, B1, C);
          slo = sgmatrix::te(D);
        }
        {
          simdgroup_half8x8 A; simdgroup_float8x8 C, D;
          sgmatrix::te(A) = as_type<half2>((wh & 0x000F000Fu) | (hh & 0x00300030u));
          sgmatrix::te(C) = shi;
          simdgroup_multiply_accumulate(D, A, B2, C);
          shi = sgmatrix::te(D);
        }
        {
          simdgroup_half8x8 A; simdgroup_float8x8 C, D;
          sgmatrix::te(A) = as_type<half2>((wh & 0x00F000F0u) | (hh & 0x03000300u));
          sgmatrix::te(C) = shi;
          simdgroup_multiply_accumulate(D, A, B3, C);
          shi = sgmatrix::te(D);
        }
        const FmtQ6K::Meta m = FmtQ6K::loadMeta(base_m + meta_u + ulong(8 * i) * FmtQ6K::MetaBytes);
        const QuantCoef k = FmtQ6K::coef(m, s);
        acc[i][0] += ((k.s.x * kSubScale) * slo + (-32.0f * k.s.x) * xlo) +
                     ((k.s.y * kSubScale) * shi + (-32.0f * k.s.y) * xhi);
      }
    }
  }
}

// Ultra-lean 1-row factored subnormal Q4_K dot product (0 B TGEM) for MoE down column tiles.
inline float kitani_dot_q4k_1(device const bfloat *x, uint input_size,
                              device uchar *w0, device uchar *meta, uint column) {
  constexpr float kSubScale = 16777216.0f;
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *tw0 = w0 + at * FmtQ4K::P0, *tmeta = meta + meta_at * FmtQ4K::MetaBytes;
  float total = 0.0f;
  uint g = 0;
  FmtQ4K::Payload w = FmtQ4K::load(tw0, nullptr);
  for (uint u = 0; u < units; ++u) {
    const FmtQ4K::Meta m = FmtQ4K::loadMeta(tmeta + ulong(u) * QUANT_TILE_ROWS * FmtQ4K::MetaBytes);
#pragma unroll
    for (ushort s = 0; s < 8; ++s) {
      const FmtQ4K::Payload cur = w;
      const uint ng = g + 1;
      if (ng < groups) w = FmtQ4K::load(tw0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ4K::P0, nullptr);
      device const uint2 *xr = reinterpret_cast<device const uint2 *>(x + g * 32);
      float sq = 0.0f, xsum = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint2 lo_raw = xr[c], hi_raw = xr[4 + c];
        const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
        const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
        const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
        const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
        xsum += (x0.x + x0.y) + (x1_r.x + x1_r.y) + (x2.x + x2.y) + (x3_r.x + x3_r.y);
        const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
        const uint q = cur.a[c], qh = q >> 8;
        const float2 w0v = float2(as_type<half2>(q & 0x000F000Fu));
        const float2 w1v = float2(as_type<half2>(q & 0x00F000F0u));
        const float2 w2v = float2(as_type<half2>(qh & 0x000F000Fu));
        const float2 w3v = float2(as_type<half2>(qh & 0x00F000F0u));
        sq += w0v.x * x0.x + w0v.y * x0.y + w1v.x * x1.x + w1v.y * x1.y +
              w2v.x * x2.x + w2v.y * x2.y + w3v.x * x3.x + w3v.y * x3.y;
      }
      const QuantCoef k = FmtQ4K::coef(m, s);
      total += (k.s.x * kSubScale) * sq + k.m.x * xsum;
      g = ng;
    }
  }
  return total;
}

// Ultra-lean 2-row factored subnormal Q4_K dot product for MoE down.
inline void kitani_dot_q4k_2(device const bfloat *x0_ptr, device const bfloat *x1_ptr, uint input_size,
                             device uchar *w0, device uchar *meta, uint column,
                             thread float &out0, thread float &out1) {
  constexpr float kSubScale = 16777216.0f;
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *tw0 = w0 + at * FmtQ4K::P0, *tmeta = meta + meta_at * FmtQ4K::MetaBytes;
  out0 = 0.0f; out1 = 0.0f;
  uint g = 0;
  FmtQ4K::Payload w = FmtQ4K::load(tw0, nullptr);
  for (uint u = 0; u < units; ++u) {
    const FmtQ4K::Meta m = FmtQ4K::loadMeta(tmeta + ulong(u) * QUANT_TILE_ROWS * FmtQ4K::MetaBytes);
#pragma unroll
    for (ushort s = 0; s < 8; ++s) {
      const FmtQ4K::Payload cur = w;
      const uint ng = g + 1;
      if (ng < groups) w = FmtQ4K::load(tw0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ4K::P0, nullptr);
      device const uint2 *xr0 = reinterpret_cast<device const uint2 *>(x0_ptr + g * 32);
      device const uint2 *xr1 = reinterpret_cast<device const uint2 *>(x1_ptr + g * 32);
      float sq0 = 0.0f, xs0 = 0.0f, sq1 = 0.0f, xs1 = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint q = cur.a[c], qh = q >> 8;
        const float2 w0v = float2(as_type<half2>(q & 0x000F000Fu));
        const float2 w1v = float2(as_type<half2>(q & 0x00F000F0u));
        const float2 w2v = float2(as_type<half2>(qh & 0x000F000Fu));
        const float2 w3v = float2(as_type<half2>(qh & 0x00F000F0u));
        {
          const uint2 lo_raw = xr0[c], hi_raw = xr0[4 + c];
          const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
          const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
          const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
          const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
          xs0 += (x0.x + x0.y) + (x1_r.x + x1_r.y) + (x2.x + x2.y) + (x3_r.x + x3_r.y);
          const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
          sq0 += w0v.x * x0.x + w0v.y * x0.y + w1v.x * x1.x + w1v.y * x1.y +
                 w2v.x * x2.x + w2v.y * x2.y + w3v.x * x3.x + w3v.y * x3.y;
        }
        {
          const uint2 lo_raw = xr1[c], hi_raw = xr1[4 + c];
          const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
          const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
          const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
          const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
          xs1 += (x0.x + x0.y) + (x1_r.x + x1_r.y) + (x2.x + x2.y) + (x3_r.x + x3_r.y);
          const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
          sq1 += w0v.x * x0.x + w0v.y * x0.y + w1v.x * x1.x + w1v.y * x1.y +
                 w2v.x * x2.x + w2v.y * x2.y + w3v.x * x3.x + w3v.y * x3.y;
        }
      }
      const QuantCoef k = FmtQ4K::coef(m, s);
      const float ks = k.s.x * kSubScale;
      out0 += ks * sq0 + k.m.x * xs0;
      out1 += ks * sq1 + k.m.x * xs1;
      g = ng;
    }
  }
}

// Ultra-lean 1-row factored subnormal Q6_K dot product (0 B TGEM) for MoE down column tiles.
inline float kitani_dot_q6k_1(device const bfloat *x, uint input_size,
                              device uchar *w0, device uchar *w1, device uchar *meta, uint column) {
  constexpr float kSubScale = 16777216.0f;
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *tw0 = w0 + at * FmtQ6K::P0, *tw1 = w1 + at * FmtQ6K::P1, *tmeta = meta + meta_at * FmtQ6K::MetaBytes;
  float total = 0.0f;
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
      device const uint2 *xr = reinterpret_cast<device const uint2 *>(x + g * 32);
      float slo = 0.0f, shi = 0.0f, xlo = 0.0f, xhi = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint2 lo_raw = xr[c], hi_raw = xr[4 + c];
        const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
        const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
        const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
        const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
        xlo += (x0.x + x0.y) + (x1_r.x + x1_r.y);
        xhi += (x2.x + x2.y) + (x3_r.x + x3_r.y);
        const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
        const uint2 ch = FmtQ6K::chunk(cur, c);
        const uint ql = ch.x, qh = ch.x >> 8;
        const uint hl = ch.y << 4, hh = ch.y >> 4;
        const float2 w0v = float2(as_type<half2>((ql & 0x000F000Fu) | (hl & 0x00300030u)));
        const float2 w1v = float2(as_type<half2>((ql & 0x00F000F0u) | (hl & 0x03000300u)));
        const float2 w2v = float2(as_type<half2>((qh & 0x000F000Fu) | (hh & 0x00300030u)));
        const float2 w3v = float2(as_type<half2>((qh & 0x00F000F0u) | (hh & 0x03000300u)));
        slo += w0v.x * x0.x + w0v.y * x0.y + w1v.x * x1.x + w1v.y * x1.y;
        shi += w2v.x * x2.x + w2v.y * x2.y + w3v.x * x3.x + w3v.y * x3.y;
      }
      const QuantCoef k = FmtQ6K::coef(m, s);
      total += ((k.s.x * kSubScale) * slo + (-32.0f * k.s.x) * xlo) +
               ((k.s.y * kSubScale) * shi + (-32.0f * k.s.y) * xhi);
      g = ng;
    }
  }
  return total;
}

// Ultra-lean 2-row factored subnormal Q6_K dot product (0 B TGEM) for MoE down.
inline void kitani_dot_q6k_2(device const bfloat *x0_ptr, device const bfloat *x1_ptr, uint input_size,
                             device uchar *w0, device uchar *w1, device uchar *meta, uint column,
                             thread float &out0, thread float &out1) {
  constexpr float kSubScale = 16777216.0f;
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *tw0 = w0 + at * FmtQ6K::P0, *tw1 = w1 + at * FmtQ6K::P1, *tmeta = meta + meta_at * FmtQ6K::MetaBytes;
  out0 = 0.0f; out1 = 0.0f;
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
      device const uint2 *xr0 = reinterpret_cast<device const uint2 *>(x0_ptr + g * 32);
      device const uint2 *xr1 = reinterpret_cast<device const uint2 *>(x1_ptr + g * 32);
      float slo0 = 0.0f, shi0 = 0.0f, xlo0 = 0.0f, xhi0 = 0.0f;
      float slo1 = 0.0f, shi1 = 0.0f, xlo1 = 0.0f, xhi1 = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint2 ch = FmtQ6K::chunk(cur, c);
        const uint ql = ch.x, qh = ch.x >> 8;
        const uint hl = ch.y << 4, hh = ch.y >> 4;
        const float2 w0v = float2(as_type<half2>((ql & 0x000F000Fu) | (hl & 0x00300030u)));
        const float2 w1v = float2(as_type<half2>((ql & 0x00F000F0u) | (hl & 0x03000300u)));
        const float2 w2v = float2(as_type<half2>((qh & 0x000F000Fu) | (hh & 0x00300030u)));
        const float2 w3v = float2(as_type<half2>((qh & 0x00F000F0u) | (hh & 0x03000300u)));
        {
          const uint2 lo_raw = xr0[c], hi_raw = xr0[4 + c];
          const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
          const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
          const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
          const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
          xlo0 += (x0.x + x0.y) + (x1_r.x + x1_r.y);
          xhi0 += (x2.x + x2.y) + (x3_r.x + x3_r.y);
          const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
          slo0 += w0v.x * x0.x + w0v.y * x0.y + w1v.x * x1.x + w1v.y * x1.y;
          shi0 += w2v.x * x2.x + w2v.y * x2.y + w3v.x * x3.x + w3v.y * x3.y;
        }
        {
          const uint2 lo_raw = xr1[c], hi_raw = xr1[4 + c];
          const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
          const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
          const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
          const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
          xlo1 += (x0.x + x0.y) + (x1_r.x + x1_r.y);
          xhi1 += (x2.x + x2.y) + (x3_r.x + x3_r.y);
          const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
          slo1 += w0v.x * x0.x + w0v.y * x0.y + w1v.x * x1.x + w1v.y * x1.y;
          shi1 += w2v.x * x2.x + w2v.y * x2.y + w3v.x * x3.x + w3v.y * x3.y;
        }
      }
      const QuantCoef k = FmtQ6K::coef(m, s);
      const float sx = k.s.x * kSubScale, mx = -32.0f * k.s.x;
      const float sy = k.s.y * kSubScale, my = -32.0f * k.s.y;
      out0 += (sx * slo0 + mx * xlo0) + (sy * shi0 + my * xhi0);
      out1 += (sx * slo1 + mx * xlo1) + (sy * shi1 + my * xhi1);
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

// The column tile of the grid formats (column_dot_rows_independent, Fp4Raw) with each group's values from mma_chunks:
// a codebook's pair-table entries and, with Codes (after mma_pair_table<F, true>), a nibble-code format's codes found
// by byte offsets two to a word, with Q4_K's header repacked (mma_meta). The same values in the same chains as
// gguf_column_tile.h's, where the one-row loops spent 40 instructions a group on IQ4_XS's 16 table addresses and 76
// on Q4_K's nibbles and halves. Other formats, whose decode mma_chunks does not change, run gguf_column_tile.h's.
template <class F, bool Codes>
constant constexpr bool kMmaColumnChunks =
    !kFp4Raw<F, true> && (F::Kind == QuantCodebook || (Codes && kNibbleCodes<F>));
template <class F, ushort Rows, bool Codes, class RowAt>
inline void moe_mma_column_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                                device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                                thread float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  // Groups and units by 32-bit offsets from the column's first (plane_group), where a 64-bit multiply-add a group
  // formed each address.
  const auto header = [&](uint u) { return mma_meta<F, Codes>(F::loadMeta(plane_group(tmeta, u, F::MetaBytes))); };
  typename F::Payload w = F::load(plane_group(tw0, g_begin, F::P0), plane_group(tw1, g_begin, F::P1));
  MmaMeta<F, Codes> m = header(g_begin / F::MetaGroups);
  for (uint g = g_begin; g < g_end; ++g) {
    // A header for several groups loads at its unit's first, where the last unit's is dead: loaded with the next
    // payload, it took the place of the one the group's coefficients still read, and the one-row Q4_K loop held both
    // (8 registers, 12 movs a group).
    if constexpr (F::MetaGroups > 1)
      if (g % F::MetaGroups == 0 && g != g_begin) m = header(g / F::MetaGroups);
    half4 v[8];  // v[i]: elements 4i..4i+3 of the group
    mma_chunks<F, Codes>(w, m, ushort(g % F::MetaGroups), tl,
                         [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                           v[c] = lo;
                           v[4 + c] = hi;
                         });
    if (g + 1 < g_end) {
      w = F::load(plane_group(tw0, g + 1, F::P0), plane_group(tw1, g + 1, F::P1));
      if constexpr (F::MetaGroups == 1) m = header(g + 1);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const uint4 *xr = reinterpret_cast<device const uint4 *>(row_at(r) + g * 32);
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
  }
}
template <class F, ushort Rows, bool Codes, class RowInput>
inline void moe_mma_column(RowInput row_input, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                           device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                           thread float (&sums)[Rows]) {
  if constexpr (!kMmaColumnChunks<F, Codes>) {
    column_dot_rows_independent<F, Rows, true>(row_input, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl,
                                               sums);
  } else if (Rows >= 2 && rows >= 2) {
    moe_mma_column_rows<F, Rows, Codes>(row_input, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl, sums);
  } else {
    for (ushort r = 0; r < Rows; ++r) {
      float one[1] = {0.0f};
      if (r < rows) {
        const auto x = row_input(r);
        moe_mma_column_rows<F, 1, Codes>([&](uint) { return x; }, 1, input_size, w0, w1, meta, column, g_begin, g_end,
                                         tl, one);
      }
      sums[r] = one[0];
    }
  }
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
  if (moe_mma_grid_column_pass<Rows, 2>() && moe_column_tile(tiles, t) &&
      moe_mma_grid_column_format<Rows>(s.format)) {
    // The column formats but Q2_0 (moe_mma_grid_column_pass): the grids' constant tables, or NVFP4's and IQ4_NL's
    // pair tables, or a 4-bit linear format's codes (mma_pair_table), which every thread fills first.
    float sums[GGUF_COLUMN_ROWS];
    moe_mma_grid_column<Rows, 2>(s.format, [&](auto f) {
      typedef decltype(f) F;
      mma_pair_table<F, true>(tl, thread_index, GGUF_STAGED_THREADS);
      moe_mma_column<F, GGUF_COLUMN_ROWS, true>([&](uint r) { return x + ulong(r) * p.input_size; }, tile.rows,
                                                p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, 0,
                                                p.input_size / 32, tl, sums);
    });
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = bfloat(sums[row] * scale);
    return;
  }
  moe_mma_live_rows<Rows>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    // A 4-bit linear format takes its codes from the pair table (mma_pair_table), which its decode otherwise leaves
    // unused: a lookup for two codes, where making them halves took ~5 operations.
    moe_mma_formats<2>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      mma_pair_table<F, true>(tl, thread_index, GGUF_STAGED_THREADS);
      accumulate<F, FM, Rows == 8, true>(x, s.w0, s.w1, s.meta, p.input_size, origin,
                                         stage + simd_group * kSimdgroupStage, tl, simd_lane, 0, p.input_size / kStep,
                                         acc);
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

// Dedicated zero-TGEM, zero-barrier Kitani decode down kernels:
// - kitani_down_q4k_m8: pure Q4_K (both routed & shared are Q4_K)
// - kitani_down_q6k_m8: pure Q6_K (both routed & shared are Q6_K)
// Allocates 0 bytes of threadgroup memory (vs 6,144 B in moe_expert_gguf_mma_m8_down) and compiles
// only a single quant format per pipeline, maximizing Apple7 occupancy.
template <bool IsQ6K>
kernel void kitani_down_m8(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                           device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                           device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                           device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                           device const float *expert_scales [[buffer(8)]],
                           constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                          slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns;
  if (tile.rows == 1) {
    float sum;
    if constexpr (IsQ6K)
      sum = kitani_dot_q6k_1(x, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane);
    else
      sum = kitani_dot_q4k_1(x, p.input_size, s.w0, s.meta, origin + simd_lane);
    output[out + origin + simd_lane] = bfloat(sum * scale);
    return;
  }
  if (tile.rows == 2) {
    float sum0, sum1;
    if constexpr (IsQ6K)
      kitani_dot_q6k_2(x, x + p.input_size, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, sum0, sum1);
    else
      kitani_dot_q4k_2(x, x + p.input_size, p.input_size, s.w0, s.meta, origin + simd_lane, sum0, sum1);
    output[out + origin + simd_lane] = bfloat(sum0 * scale);
    output[out + p.output_size + origin + simd_lane] = bfloat(sum1 * scale);
    return;
  }
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  const uint last = tile.rows - 1;
  device const bfloat *row0 = x + ulong(min(uint(l.fn), last)) * p.input_size;
  device const bfloat *row1 = x + ulong(min(uint(l.fn) + 1, last)) * p.input_size;
  float2 acc[FN][1];
  zero(acc);
  if constexpr (IsQ6K) {
    kitani_mma_q6k(row0, row1, s.w0, s.w1, s.meta, p.input_size, origin, simd_lane, acc);
  } else {
    kitani_mma_q4k(row0, row1, s.w0, s.meta, p.input_size, origin, simd_lane, acc);
  }
  const MoeTileDescriptor dst = tiles[t];
  const ulong dst_out = ulong(dst.first_row) * p.output_size;
  moe_mma_store<1>(acc, l, dst.rows, [&](uint row, uint column, float v) {
    output[dst_out + ulong(row) * p.output_size + origin + column] = bfloat(v * scale);
  });
}
template [[host_name("kitani_down_q4k_m8")]] kernel MoeExpertGgufMmaDownKernel kitani_down_m8<false>;
template [[host_name("kitani_down_q6k_m8")]] kernel MoeExpertGgufMmaDownKernel kitani_down_m8<true>;

// Ultra-lean exact Q8_0 K-parallel paired gate/up dot products (0 B TGEM) for MoE gate/up column tiles.
// Q8_0 stores 32 signed int8 weights + 1 half scale per group (zero offset, zero bit unpacking).
inline void kitani_dot_q80_pair(device const bfloat *x, uint input_size,
                                device uchar *a0, device uchar *ameta,
                                device uchar *b0, device uchar *bmeta,
                                uint column, uint half_id,
                                thread float &first, thread float &second) {
  const uint groups = input_size / 32;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  device uchar *ta0 = a0 + at * FmtQ80::P0, *tameta = ameta + at * FmtQ80::MetaBytes;
  device uchar *tb0 = b0 + at * FmtQ80::P0, *tbmeta = bmeta + at * FmtQ80::MetaBytes;
  first = 0.0f;
  second = 0.0f;
  uint g = half_id;
  FmtQ80::Payload wa = FmtQ80::load(ta0 + ulong(g) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
  FmtQ80::Payload wb = FmtQ80::load(tb0 + ulong(g) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
  for (; g < groups; g += 2) {
    const FmtQ80::Payload cur_a = wa, cur_b = wb;
    const uint ng = g + 2;
    if (ng < groups) {
      wa = FmtQ80::load(ta0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
      wb = FmtQ80::load(tb0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
    }
    device const uint2 *xr = reinterpret_cast<device const uint2 *>(x + g * 32);
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const uint2 lo_raw = xr[c], hi_raw = xr[4 + c];
      const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
      const float2 x1 = float2(as_type<bfloat2>(lo_raw.y));
      const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
      const float2 x3 = float2(as_type<bfloat2>(hi_raw.y));
      const uint2 va = FmtQ80::chunk(cur_a, c);
      const float4 a01 = float4(as_type<char4>(va.x));
      const float4 a23 = float4(as_type<char4>(va.y));
      sa += a01.x * x0.x + a01.y * x0.y + a01.z * x1.x + a01.w * x1.y +
            a23.x * x2.x + a23.y * x2.y + a23.z * x3.x + a23.w * x3.y;
      const uint2 vb = FmtQ80::chunk(cur_b, c);
      const float4 b01 = float4(as_type<char4>(vb.x));
      const float4 b23 = float4(as_type<char4>(vb.y));
      sb += b01.x * x0.x + b01.y * x0.y + b01.z * x1.x + b01.w * x1.y +
            b23.x * x2.x + b23.y * x2.y + b23.z * x3.x + b23.w * x3.y;
    }
    const float da = float(as_type<half>(FmtQ80::loadMeta(tameta + ulong(g) * QUANT_TILE_ROWS * FmtQ80::MetaBytes)));
    const float db = float(as_type<half>(FmtQ80::loadMeta(tbmeta + ulong(g) * QUANT_TILE_ROWS * FmtQ80::MetaBytes)));
    first += da * sa;
    second += db * sb;
  }
  first += simd_shuffle_xor(first, 16);
  second += simd_shuffle_xor(second, 16);
}

inline void kitani_dot_q80_pair2(device const bfloat *x0_ptr, device const bfloat *x1_ptr,
                                 uint input_size,
                                 device uchar *a0, device uchar *ameta,
                                 device uchar *b0, device uchar *bmeta,
                                 uint column, uint half_id,
                                 thread float &first0, thread float &second0,
                                 thread float &first1, thread float &second1) {
  const uint groups = input_size / 32;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  device uchar *ta0 = a0 + at * FmtQ80::P0, *tameta = ameta + at * FmtQ80::MetaBytes;
  device uchar *tb0 = b0 + at * FmtQ80::P0, *tbmeta = bmeta + at * FmtQ80::MetaBytes;
  first0 = 0.0f; second0 = 0.0f;
  first1 = 0.0f; second1 = 0.0f;
  uint g = half_id;
  FmtQ80::Payload wa = FmtQ80::load(ta0 + ulong(g) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
  FmtQ80::Payload wb = FmtQ80::load(tb0 + ulong(g) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
  for (; g < groups; g += 2) {
    const FmtQ80::Payload cur_a = wa, cur_b = wb;
    const uint ng = g + 2;
    if (ng < groups) {
      wa = FmtQ80::load(ta0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
      wb = FmtQ80::load(tb0 + ulong(ng) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
    }
    device const uint2 *xr0 = reinterpret_cast<device const uint2 *>(x0_ptr + g * 32);
    device const uint2 *xr1 = reinterpret_cast<device const uint2 *>(x1_ptr + g * 32);
    float sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const uint2 va = FmtQ80::chunk(cur_a, c);
      const float4 a01 = float4(as_type<char4>(va.x));
      const float4 a23 = float4(as_type<char4>(va.y));
      const uint2 vb = FmtQ80::chunk(cur_b, c);
      const float4 b01 = float4(as_type<char4>(vb.x));
      const float4 b23 = float4(as_type<char4>(vb.y));
      {
        const uint2 lo_raw = xr0[c], hi_raw = xr0[4 + c];
        const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
        const float2 x1 = float2(as_type<bfloat2>(lo_raw.y));
        const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
        const float2 x3 = float2(as_type<bfloat2>(hi_raw.y));
        sa0 += a01.x * x0.x + a01.y * x0.y + a01.z * x1.x + a01.w * x1.y +
               a23.x * x2.x + a23.y * x2.y + a23.z * x3.x + a23.w * x3.y;
        sb0 += b01.x * x0.x + b01.y * x0.y + b01.z * x1.x + b01.w * x1.y +
               b23.x * x2.x + b23.y * x2.y + b23.z * x3.x + b23.w * x3.y;
      }
      {
        const uint2 lo_raw = xr1[c], hi_raw = xr1[4 + c];
        const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
        const float2 x1 = float2(as_type<bfloat2>(lo_raw.y));
        const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
        const float2 x3 = float2(as_type<bfloat2>(hi_raw.y));
        sa1 += a01.x * x0.x + a01.y * x0.y + a01.z * x1.x + a01.w * x1.y +
               a23.x * x2.x + a23.y * x2.y + a23.z * x3.x + a23.w * x3.y;
        sb1 += b01.x * x0.x + b01.y * x0.y + b01.z * x1.x + b01.w * x1.y +
               b23.x * x2.x + b23.y * x2.y + b23.z * x3.x + b23.w * x3.y;
      }
    }
    const float da = float(as_type<half>(FmtQ80::loadMeta(tameta + ulong(g) * QUANT_TILE_ROWS * FmtQ80::MetaBytes)));
    const float db = float(as_type<half>(FmtQ80::loadMeta(tbmeta + ulong(g) * QUANT_TILE_ROWS * FmtQ80::MetaBytes)));
    first0 += da * sa0;
    second0 += db * sb0;
    first1 += da * sa1;
    second1 += db * sb1;
  }
  first0 += simd_shuffle_xor(first0, 16);
  second0 += simd_shuffle_xor(second0, 16);
  first1 += simd_shuffle_xor(first1, 16);
  second1 += simd_shuffle_xor(second1, 16);
}

inline float kitani_dot_q80_1(device const bfloat *x, uint input_size,
                              device uchar *w0, device uchar *meta, uint column) {
  const uint groups = input_size / 32;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  device uchar *tw0 = w0 + at * FmtQ80::P0, *tmeta = meta + at * FmtQ80::MetaBytes;
  float total = 0.0f;
  FmtQ80::Payload w = FmtQ80::load(tw0, nullptr);
  for (uint g = 0; g < groups; ++g) {
    const FmtQ80::Payload cur = w;
    if (g + 1 < groups)
      w = FmtQ80::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
    device const uint2 *xr = reinterpret_cast<device const uint2 *>(x + g * 32);
    float sq = 0.0f;
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const uint2 lo_raw = xr[c], hi_raw = xr[4 + c];
      const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
      const float2 x1 = float2(as_type<bfloat2>(lo_raw.y));
      const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
      const float2 x3 = float2(as_type<bfloat2>(hi_raw.y));
      const uint2 v = FmtQ80::chunk(cur, c);
      const float4 w01 = float4(as_type<char4>(v.x));
      const float4 w23 = float4(as_type<char4>(v.y));
      sq += w01.x * x0.x + w01.y * x0.y + w01.z * x1.x + w01.w * x1.y +
            w23.x * x2.x + w23.y * x2.y + w23.z * x3.x + w23.w * x3.y;
    }
    const float d = float(as_type<half>(FmtQ80::loadMeta(tmeta + ulong(g) * QUANT_TILE_ROWS * FmtQ80::MetaBytes)));
    total += d * sq;
  }
  return total;
}

inline void kitani_dot_q80_2(device const bfloat *x0_ptr, device const bfloat *x1_ptr, uint input_size,
                             device uchar *w0, device uchar *meta, uint column,
                             thread float &out0, thread float &out1) {
  const uint groups = input_size / 32;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  device uchar *tw0 = w0 + at * FmtQ80::P0, *tmeta = meta + at * FmtQ80::MetaBytes;
  out0 = 0.0f; out1 = 0.0f;
  FmtQ80::Payload w = FmtQ80::load(tw0, nullptr);
  for (uint g = 0; g < groups; ++g) {
    const FmtQ80::Payload cur = w;
    if (g + 1 < groups)
      w = FmtQ80::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * FmtQ80::P0, nullptr);
    device const uint2 *xr0 = reinterpret_cast<device const uint2 *>(x0_ptr + g * 32);
    device const uint2 *xr1 = reinterpret_cast<device const uint2 *>(x1_ptr + g * 32);
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const uint2 v = FmtQ80::chunk(cur, c);
      const float4 w01 = float4(as_type<char4>(v.x));
      const float4 w23 = float4(as_type<char4>(v.y));
      {
        const uint2 lo_raw = xr0[c], hi_raw = xr0[4 + c];
        const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
        const float2 x1 = float2(as_type<bfloat2>(lo_raw.y));
        const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
        const float2 x3 = float2(as_type<bfloat2>(hi_raw.y));
        s0 += w01.x * x0.x + w01.y * x0.y + w01.z * x1.x + w01.w * x1.y +
              w23.x * x2.x + w23.y * x2.y + w23.z * x3.x + w23.w * x3.y;
      }
      {
        const uint2 lo_raw = xr1[c], hi_raw = xr1[4 + c];
        const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
        const float2 x1 = float2(as_type<bfloat2>(lo_raw.y));
        const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
        const float2 x3 = float2(as_type<bfloat2>(hi_raw.y));
        s1 += w01.x * x0.x + w01.y * x0.y + w01.z * x1.x + w01.w * x1.y +
              w23.x * x2.x + w23.y * x2.y + w23.z * x3.x + w23.w * x3.y;
      }
    }
    const float d = float(as_type<half>(FmtQ80::loadMeta(tmeta + ulong(g) * QUANT_TILE_ROWS * FmtQ80::MetaBytes)));
    out0 += d * s0;
    out1 += d * s1;
  }
}

// Zero-TGEM, zero-barrier exact Q8_0 8-row register MMA (FM=1, FN=4 = 32 cols).
inline void kitani_mma_q80(device const bfloat *row0, device const bfloat *row1,
                           device uchar *w0, device uchar *meta,
                           uint input_size, uint origin, uint lane,
                           thread float2 (&acc)[FN][1]) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint groups = input_size / 32;
  const uint plane_tile = origin / QUANT_TILE_ROWS;
  const uint base_row = origin % QUANT_TILE_ROWS + l.fm;
  const uint c_w = l.fn >> 1;
  const uint c_x = l.fm >> 1;
  const uint e_x = l.fm & 1;
  device uchar *base_w0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + base_row) * FmtQ80::P0 + 8 * c_w;
  device uchar *base_m = meta + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + base_row) * FmtQ80::MetaBytes;
  for (uint g = 0; g < groups; ++g) {
    const uint xoff = g * 32 + 4 * c_x;
    const uint2 v0_lo = *reinterpret_cast<device const uint2 *>(row0 + xoff);
    const uint2 v0_hi = *reinterpret_cast<device const uint2 *>(row0 + xoff + 16);
    const uint2 v1_lo = *reinterpret_cast<device const uint2 *>(row1 + xoff);
    const uint2 v1_hi = *reinterpret_cast<device const uint2 *>(row1 + xoff + 16);
    simdgroup_float8x8 B0, B1, B2, B3;
    sgmatrix::te(B0) = float2(bf16_at(v0_lo, e_x), bf16_at(v1_lo, e_x));
    sgmatrix::te(B1) = float2(bf16_at(v0_lo, 2 + e_x), bf16_at(v1_lo, 2 + e_x));
    sgmatrix::te(B2) = float2(bf16_at(v0_hi, e_x), bf16_at(v1_hi, e_x));
    sgmatrix::te(B3) = float2(bf16_at(v0_hi, 2 + e_x), bf16_at(v1_hi, 2 + e_x));
    const ulong w_g = ulong(g) * QUANT_TILE_ROWS * FmtQ80::P0;
    const ulong m_g = ulong(g) * QUANT_TILE_ROWS * FmtQ80::MetaBytes;
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
      const uint2 ch = *reinterpret_cast<device const uint2 *>(base_w0 + w_g + ulong(8 * i) * FmtQ80::P0);
      float2 sq = float2(0.0f);
      {
        simdgroup_half8x8 A; simdgroup_float8x8 C, D;
        sgmatrix::te(A) = half2(as_type<char2>(ushort(ch.x)));
        sgmatrix::te(C) = sq;
        simdgroup_multiply_accumulate(D, A, B0, C);
        sq = sgmatrix::te(D);
      }
      {
        simdgroup_half8x8 A; simdgroup_float8x8 C, D;
        sgmatrix::te(A) = half2(as_type<char2>(ushort(ch.x >> 16)));
        sgmatrix::te(C) = sq;
        simdgroup_multiply_accumulate(D, A, B1, C);
        sq = sgmatrix::te(D);
      }
      {
        simdgroup_half8x8 A; simdgroup_float8x8 C, D;
        sgmatrix::te(A) = half2(as_type<char2>(ushort(ch.y)));
        sgmatrix::te(C) = sq;
        simdgroup_multiply_accumulate(D, A, B2, C);
        sq = sgmatrix::te(D);
      }
      {
        simdgroup_half8x8 A; simdgroup_float8x8 C, D;
        sgmatrix::te(A) = half2(as_type<char2>(ushort(ch.y >> 16)));
        sgmatrix::te(C) = sq;
        simdgroup_multiply_accumulate(D, A, B3, C);
        sq = sgmatrix::te(D);
      }
      const float d = float(as_type<half>(FmtQ80::loadMeta(base_m + m_g + ulong(8 * i) * FmtQ80::MetaBytes)));
      acc[i][0] += d * sq;
    }
  }
}

// Pure Q8_0 MoE down kernel (0 B TGEM, 1/2-row column reuse + 0-TGEM 8-row MMA).
kernel void kitani_down_q80_m8(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                               device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                               device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                               device const float *expert_scales [[buffer(8)]],
                               constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                          slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 2);
  device const bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns;
  if (tile.rows == 1) {
    const float sum = kitani_dot_q80_1(x, p.input_size, s.w0, s.meta, origin + simd_lane);
    output[out + origin + simd_lane] = bfloat(sum * scale);
    return;
  }
  if (tile.rows == 2) {
    float sum0, sum1;
    kitani_dot_q80_2(x, x + p.input_size, p.input_size, s.w0, s.meta, origin + simd_lane, sum0, sum1);
    output[out + origin + simd_lane] = bfloat(sum0 * scale);
    output[out + p.output_size + origin + simd_lane] = bfloat(sum1 * scale);
    return;
  }
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  const uint last = tile.rows - 1;
  device const bfloat *row0 = x + ulong(min(uint(l.fn), last)) * p.input_size;
  device const bfloat *row1 = x + ulong(min(uint(l.fn) + 1, last)) * p.input_size;
  float2 acc[FN][1];
  zero(acc);
  kitani_mma_q80(row0, row1, s.w0, s.meta, p.input_size, origin, simd_lane, acc);
  const MoeTileDescriptor dst = tiles[t];
  const ulong dst_out = ulong(dst.first_row) * p.output_size;
  moe_mma_store<1>(acc, l, dst.rows, [&](uint row, uint column, float v) {
    output[dst_out + ulong(row) * p.output_size + origin + column] = bfloat(v * scale);
  });
}

// Pure Q8_0 direct-routed gate+up kernel (512 B TGEM for gate->up handoff only,
// 1/2-row K-parallel paired column reuse + 0-TGEM 8-row MMA, eliminates addGather).
kernel void kitani_q80_gate_up_shuffle(device bfloat *input [[buffer(0)]],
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
  threadgroup bfloat gate[8 * kColumns];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size,
                                                p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<1>(tile.expert, p.experts, p.input_size, p.output_size,
                                                p.up_routed_format, p.up_shared_format, slots, chunks,
                                                p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  device const uchar *routedRows = gsw1;
  const uint K = p.input_size, N = p.output_size;
  const ulong out = ulong(tile.first_row) * N;
  const uint origin = group.x * kColumns;
  const bool up = simd_group == 1;
  const auto row_input = [&](uint r) -> device const bfloat * {
    return input + ulong(reinterpret_cast<device const uint *>(routedRows)[tile.first_row + r] / 9u) * K;
  };
  const auto product = [](float v, bfloat g) {
    return bfloat(float(bfloat(v)) * splash_silu(float(g)));
  };
  if (tile.rows <= 2) {
    const uint pairColumn = origin + simd_group * 16 + (simd_lane % 16);
    const uint half_id = simd_lane >> 4;
    const float gateScale = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
    const float upScale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
    if (tile.rows == 1) {
      float g, u;
      kitani_dot_q80_pair(row_input(0), K, gs.w0, gs.meta, us.w0, us.meta, pairColumn, half_id, g, u);
      if (simd_lane < 16)
        output[out + pairColumn] = product(u * upScale, bfloat(g * gateScale));
    } else {
      float g0, u0, g1, u1;
      kitani_dot_q80_pair2(row_input(0), row_input(1), K, gs.w0, gs.meta, us.w0, us.meta, pairColumn, half_id,
                           g0, u0, g1, u1);
      if (simd_lane < 16) {
        output[out + pairColumn] = product(u0 * upScale, bfloat(g0 * gateScale));
        output[out + N + pairColumn] = product(u1 * upScale, bfloat(g1 * gateScale));
      }
    }
    return;
  }
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  const MoeGgufSegment s = up ? us : gs;
  const auto inputs = moe_mma_inputs<9>(input, routedRows, tile, K, l);
  float2 acc[FN][1];
  zero(acc);
  kitani_mma_q80(inputs.first, inputs.second, s.w0, s.meta, K, origin, simd_lane, acc);
  if (!up) elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up) {
    const MoeTileDescriptor dst = tiles[t];
    const ulong dst_out = ulong(dst.first_row) * N;
    moe_mma_store<1, false>(acc, l, dst.rows, [&](uint row, uint column, float v) {
      output[dst_out + ulong(row) * N + origin + column] = product(v * scale, gate[row * kColumns + column]);
    });
  }
}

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
  threadgroup half stage[PairedQ4K ? (8 * kColumns) : (GGUF_TILE_COLUMNS * kStride)];
  threadgroup half2 tl[PairedQ4K ? 1 : (Tables * kQuantPairTableEntries)];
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
    if (ParallelK ? (tile.rows <= 2) : column) {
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
        if (tile.rows == 1) {
          float g, u;
          kitani_dot_q4k_pair(row_input(0), K, gs.w0, gs.meta, us.w0, us.meta, pairColumn, half_id, g, u);
          if (simd_lane < 16)
            output[out + pairColumn] = product(u * upScale, bfloat(g * gateScale));
        } else {
          float g0, u0, g1, u1;
          kitani_dot_q4k_pair2(row_input(0), row_input(1), K, gs.w0, gs.meta, us.w0, us.meta, pairColumn, half_id,
                               g0, u0, g1, u1);
          if (simd_lane < 16) {
            output[out + pairColumn] = product(u0 * upScale, bfloat(g0 * gateScale));
            output[out + N + pairColumn] = product(u1 * upScale, bfloat(g1 * gateScale));
          }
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
    // Non-column tiles (tile.rows >= 3, including 8-row shared expert): zero-TGEM,
    // zero-barrier register-operand subnormal Q4_K MMA! Only 512 B TGEM for gate->up handoff.
    const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
    const MoeGgufSegment s = up ? us : gs;
    const auto inputs = moe_mma_inputs<Routes>(input, routedRows, tile, K, l);
    float2 acc[FN][1];
    zero(acc);
    kitani_mma_q4k(inputs.first, inputs.second, s.w0, s.meta, K, origin, simd_lane, acc);
    if (!up) elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
      const MoeTileDescriptor dst = tiles[t];
      const ulong dst_out = ulong(dst.first_row) * N;
      moe_mma_store<1, false>(acc, l, dst.rows, [&](uint row, uint column, float v) {
        output[dst_out + ulong(row) * N + origin + column] = product(v * scale, gate[row * kColumns + column]);
      });
    }
    return;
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
        moe_mma_column<decltype(f), GGUF_COLUMN_ROWS, false>(row_input, tile.rows, K, s.w0, s.w1, s.meta,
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
