// Decode projections of at most GGUF_COLUMN_ROWS live rows (ops::LinearTile::GgufColumn): a GEMV in registers on the
// column tile the MoE expert tiles of few rows run (kernels/common/gguf_column_tile.h), each lane one output column, in
// the format its tensor holds at run time. The staged tiles run a dequantize, barrier and matmul chain per 32-input
// step on padded 8-row MPP tiles, and the Apple9 register tile reads a table its producer must write, which bound a
// step of one or two live rows above DRAM: the column tile reads the live rows alone. A pipeline decodes its
// dispatch's formats alone (fused_formats, kernels/common/gguf_segments.h), which holds registers for those: against
// one pipeline of every format, Inkling-2-Mini's k (1024 x 2304) took 4-8% less time at one row in af4g64, af8g64,
// Q4_K, Q6_K and Q8_0 on a 16-core M5 Pro, its four projections in eight formats 1.4% less in all.
//
// One threadgroup: GGUF_COLUMN_SPLITS simdgroups over the same 32 columns of one of the plan's K partitions
// (ops::columnSplits, grid.y), simdgroup s summing its share [b + s P / S, b + (s + 1) P / S) of the partition's P
// groups from group b for every live row (column_dot), then simdgroup 0 adding the parts in simdgroup order, so a
// column's value depends on its K partitions alone, not on the other columns or rows. Unsplit, simdgroup 0 stores it
// as the tiles do (kernels/common/gguf_tile.h): bf16, or fp32 (the plain epilogue's logits), plus the residual, a
// one-pass gate/up's bf16(up) * silu(bf16(gate)), or a hyper-connection mix's low step of it (_l); split, it stores
// its fp32 partials and the last partition to arrive adds them in partition order (kernels/common/split_reduce.h) and
// stores the sum so.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_column {

// A tensor's planes, bound in slots (w0, w1, meta).
struct Planes {
  device uchar *w0, *w1, *meta;
};

// A threadgroup's memory: the codebook formats' pair table and each simdgroup's parts of the live rows' sums (a
// one-pass gate/up's of both tensors).
template <bool GateUp> struct Shared {
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][GateUp ? 2 : 1][GGUF_COLUMN_ROWS][32];
};

template <GgufEpilogue Ep, bool GateUp, class Out>
inline void project(device const bfloat *input, Planes planes, Planes up, device const bfloat *aux,
                    device Out *output, device coherent(device) float *partials, device atomic_uint *counters,
                    const GgufColumnParams p, uint tile, uint split, uint sg, uint lane,
                    threadgroup Shared<GateUp> &shared) {
  constexpr ushort Rows = GGUF_COLUMN_ROWS, Tensors = GateUp ? 2 : 1;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  // The partition's groups, then the simdgroup's share of them.
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint first = begin + sg * (end - begin) / GGUF_COLUMN_SPLITS,
             last = begin + (sg + 1) * (end - begin) / GGUF_COLUMN_SPLITS;
  const uint column = tile * GGUF_COLUMN_COLUMNS + lane;
  float sums[Tensors][Rows];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    column_dot<F, Rows>(input, p.rows, K, planes.w0, planes.w1, planes.meta, column, first, last, shared.table,
                        sums[0]);
    if constexpr (GateUp)
      column_dot<F, Rows>(input, p.rows, K, up.w0, up.w1, up.meta, column, first, last, shared.table, sums[1]);
  });
#pragma unroll
  for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) shared.parts[sg][t][r][lane] = sums[t][r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
#pragma unroll
  for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= p.rows) break;
      float total = 0.0f;
      for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][t][r][lane];
      sums[t][r] = total;
    }
  const uint destination = p.out_offset + column;
  if (p.splits > 1) {
    // Partials [split][row][column], a gate/up's the gate's columns then the up's at out_stride on; the last
    // partition to arrive adds them in split order (kernels/common/split_reduce.h).
    const uint width = Tensors * p.out_stride;
    const auto at = [&](uint s, uint t, uint r) { return (ulong(s) * p.rows + r) * width + t * p.out_stride + destination; };
#pragma unroll
    for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= p.rows) break;
        partials[at(split, t, r)] = sums[t][r];
      }
    device atomic_uint *counter = counters + p.out_offset / GGUF_COLUMN_COLUMNS + tile;
    if (!split_arrive_last_simdgroup(counter, p.splits, lane)) return;
#pragma unroll
    for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= p.rows) break;
        sums[t][r] = split_sum(sums[t][r], split, p.splits, [&](uint s) { return partials[at(s, t, r)]; });
      }
    split_release(counter, lane);
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    const ulong at = ulong(r) * p.out_stride + destination;
    if constexpr (GateUp)
      output[at] = Out(float(bfloat(sums[1][r])) * splash_silu(float(bfloat(sums[0][r]))));
    else
      output[at] = gguf_epilogue<Ep, Out>(sums[0][r], aux, at);
  }
}

// Fused hyper-connection up projection + stream average (LinearEpilogue::HyperMix):
// all GGUF_COLUMN_SPLITS simdgroups walk K in parallel (matching gguf_column_a
// bit for bit) for each stream s = 0..3 over the tile's 32 output columns,
// accumulating normalized * sigmoid(bf16(gate)) into registers and writing the
// stream mean directly to `output` with zero gate DRAM traffic.
inline void project_hyper_mix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                              device bfloat *output, const GgufColumnParams p, uint tile, uint sg, uint lane,
                              threadgroup Shared<false> &shared) {
  constexpr ushort Rows = GGUF_COLUMN_ROWS;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint first = sg * groups / GGUF_COLUMN_SPLITS, last = (sg + 1) * groups / GGUF_COLUMN_SPLITS;
  const uint hidden = p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS;
  const uint out_col = tile * GGUF_COLUMN_COLUMNS + lane;
  float mix_sum[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) mix_sum[r] = 0.0f;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    for (uint stream = 0; stream < HYPER_CONNECTION_MAXIMUM_STREAMS; ++stream) {
      const uint column = stream * hidden + out_col;
      float sums[Rows];
      column_dot<F, Rows>(input, p.rows, K, planes.w0, planes.w1, planes.meta, column, first, last, shared.table,
                          sums);
      if (stream > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) shared.parts[sg][0][r][lane] = sums[r];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!sg) {
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          if (r >= p.rows) break;
          float total = 0.0f;
          for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][0][r][lane];
          const ulong norm_at = ulong(r) * p.out_stride + column;
          mix_sum[r] = hyper_mix_accum(mix_sum[r], float(normalized[norm_at]), float(bfloat(total)));
        }
      }
    }
  });
  if (sg) return;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    output[ulong(r) * hidden + out_col] = hyper_mix_finish(mix_sum[r]);
  }
}

} // namespace gguf_column

// Grid (the tensor's columns / GGUF_COLUMN_COLUMNS, K partitions), GGUF_COLUMN_THREADS threads. Bindings: input, the
// tensor's planes (w0, w1, meta), output; then the residual (_r), or a one-pass gate/up's up planes (_gate_up: the
// first are the gate's); then the split partials and counters (any buffer when unsplit) and GgufColumnParams.
#define GGUF_COLUMN_ARGS                                                                                       \
  device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],   \
      device uchar *meta [[buffer(3)]]
#define GGUF_COLUMN_SPLIT_ARGS(i)                                                                              \
  device coherent(device) float *partials [[buffer(i)]], device atomic_uint *counters [[buffer(i + 1)]]
#define GGUF_COLUMN_THREAD_ARGS                                                                                \
  uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]
#define GGUF_COLUMN_PLAIN(Name, Ep, Out)                                                                       \
  kernel void Name(GGUF_COLUMN_ARGS, device Out *output [[buffer(4)]], GGUF_COLUMN_SPLIT_ARGS(5),              \
                   constant GgufColumnParams &p [[buffer(7)]], GGUF_COLUMN_THREAD_ARGS) {                      \
    threadgroup gguf_column::Shared<false> shared;                                                             \
    gguf_column::project<Ep, false, Out>(input, {w0, w1, meta}, {w0, w1, meta}, input, output, partials,       \
                                         counters, p, group.x, group.y, sg, lane, shared);                     \
  }
GGUF_COLUMN_PLAIN(gguf_column_a, EpNone, bfloat)
GGUF_COLUMN_PLAIN(gguf_column_a_f32, EpNone, float)
GGUF_COLUMN_PLAIN(gguf_column_l, EpHyperLow, bfloat)
kernel void gguf_column_gate_up(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                                device uchar *up_w0 [[buffer(5)]], device uchar *up_w1 [[buffer(6)]],
                                device uchar *up_meta [[buffer(7)]], GGUF_COLUMN_SPLIT_ARGS(8),
                                constant GgufColumnParams &p [[buffer(10)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<true> shared;
  gguf_column::project<EpNone, true, bfloat>(input, {w0, w1, meta}, {up_w0, up_w1, up_meta}, input, output, partials,
                                             counters, p, group.x, group.y, sg, lane, shared);
}
kernel void gguf_column_r(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                          device const bfloat *residual [[buffer(5)]], GGUF_COLUMN_SPLIT_ARGS(6),
                          constant GgufColumnParams &p [[buffer(8)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<false> shared;
  gguf_column::project<EpResidual, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, residual, output, partials,
                                                  counters, p, group.x, group.y, sg, lane, shared);
}
kernel void gguf_column_u(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                          device const bfloat *normalized [[buffer(5)]], GGUF_COLUMN_SPLIT_ARGS(6),
                          constant GgufColumnParams &p [[buffer(8)]], GGUF_COLUMN_THREAD_ARGS) {
  (void)partials;
  (void)counters;
  threadgroup gguf_column::Shared<false> shared;
  gguf_column::project_hyper_mix(input, {w0, w1, meta}, normalized, output, p, group.x, sg, lane, shared);
}
// A fused projection's segments in one dispatch (kernels/common/gguf_segments.h), as gguf_decode_fused_m<rows> runs
// them on the staged tile: the threadgroup's columns pick their segment, whose planes and format they decode as the
// segment's own dispatch does, bit for bit. Grid (the segments' columns / GGUF_COLUMN_COLUMNS, K partitions).
// Bindings: input, the segments' planes, output, the split partials and counters; then GgufColumnFusedParams.
kernel void gguf_column_fused(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS,
                              device bfloat *output [[buffer(10)]], GGUF_COLUMN_SPLIT_ARGS(11),
                              constant GgufColumnFusedParams &p [[buffer(13)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<false> shared;
  GGUF_SEGMENT_OF(group.x, p.cols, GGUF_COLUMN_COLUMNS);
  const GgufColumnParams segment{p.rows, p.input_size, p.out_stride, p.offset[s], p.fmt[s], p.splits};
  gguf_column::project<EpNone, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, input, output, partials,
                                              counters, segment, local, group.y, sg, lane, shared);
}
// Apple7/8 factored subnormal Q4_K column kernels: zero codebook TGEM, zero half4[8] staging array,
// 1 scale + 1 min multiply per 32 weights (vs 32), 4-way parallel FP32 accumulators (breaking the
// 32-deep serial dependency chain), and single-pass interleaved Gate+Up reading activations once.
namespace gguf_column {

template <bool GateUp> struct Q4kShared {
  float parts[GGUF_COLUMN_SPLITS][GateUp ? 2 : 1][GGUF_COLUMN_ROWS][32];
};

template <class F, ushort Rows>
inline void q4k_column_dot(device const bfloat *input, uint rows, uint input_size,
                           device uchar *w0, device uchar *meta, uint column,
                           uint g_begin, uint g_end, thread float (&sums)[Rows]) {
  constexpr float kSubScale = 16777216.0f;
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  if (g_begin >= g_end) return;
  typename F::Payload w = F::load(tw0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, nullptr);
  typename F::Meta m = F::loadMeta(tmeta + ulong(g_begin / 8) * QUANT_TILE_ROWS * F::MetaBytes);
  for (uint g = g_begin; g < g_end; ++g) {
    const typename F::Payload cur = w;
    float sc, mn;
    if constexpr (is_same_v<F, FmtQ4KUniform>) {
      sc = m.x * kSubScale;
      mn = m.y;
    } else {
      const QuantCoef k = F::coef(m, ushort(g & 7u));
      sc = k.s.x * kSubScale;
      mn = k.m.x;
    }
    if (g + 1 < g_end) {
      w = F::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, nullptr);
      if (((g + 1) & 7u) == 0u)
        m = F::loadMeta(tmeta + ulong((g + 1) / 8) * QUANT_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const uint2 *xr = reinterpret_cast<device const uint2 *>(input + ulong(r) * input_size + g * 32);
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, xsum = 0.0f;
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
        s0 += w0v.x * x0.x + w0v.y * x0.y;
        s1 += w1v.x * x1.x + w1v.y * x1.y;
        s2 += w2v.x * x2.x + w2v.y * x2.y;
        s3 += w3v.x * x3.x + w3v.y * x3.y;
      }
      sums[r] += sc * ((s0 + s1) + (s2 + s3)) + mn * xsum;
    }
  }
}

template <class F, ushort Rows>
inline void q4k_column_dot_pair(device const bfloat *input, uint rows, uint input_size,
                                device uchar *g0, device uchar *gmeta,
                                device uchar *u0, device uchar *umeta, uint column,
                                uint g_begin, uint g_end,
                                thread float (&gsums)[Rows], thread float (&usums)[Rows]) {
  constexpr float kSubScale = 16777216.0f;
  const uint groups = input_size / 32, units = groups / 8;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *tg0 = g0 + at * F::P0, *tgm = gmeta + meta_at * F::MetaBytes;
  device uchar *tu0 = u0 + at * F::P0, *tum = umeta + meta_at * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) gsums[r] = usums[r] = 0.0f;
  if (g_begin >= g_end) return;
  typename F::Payload wg = F::load(tg0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, nullptr);
  typename F::Payload wu = F::load(tu0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, nullptr);
  typename F::Meta mg = F::loadMeta(tgm + ulong(g_begin / 8) * QUANT_TILE_ROWS * F::MetaBytes);
  typename F::Meta mu = F::loadMeta(tum + ulong(g_begin / 8) * QUANT_TILE_ROWS * F::MetaBytes);
  for (uint g = g_begin; g < g_end; ++g) {
    const typename F::Payload cg = wg, cu = wu;
    float scg, mng, scu, mnu;
    if constexpr (is_same_v<F, FmtQ4KUniform>) {
      scg = mg.x * kSubScale;
      mng = mg.y;
      scu = mu.x * kSubScale;
      mnu = mu.y;
    } else {
      const QuantCoef kg = F::coef(mg, ushort(g & 7u));
      const QuantCoef ku = F::coef(mu, ushort(g & 7u));
      scg = kg.s.x * kSubScale;
      mng = kg.m.x;
      scu = ku.s.x * kSubScale;
      mnu = ku.m.x;
    }
    if (g + 1 < g_end) {
      wg = F::load(tg0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, nullptr);
      wu = F::load(tu0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, nullptr);
      if (((g + 1) & 7u) == 0u) {
        mg = F::loadMeta(tgm + ulong((g + 1) / 8) * QUANT_TILE_ROWS * F::MetaBytes);
        mu = F::loadMeta(tum + ulong((g + 1) / 8) * QUANT_TILE_ROWS * F::MetaBytes);
      }
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const uint2 *xr = reinterpret_cast<device const uint2 *>(input + ulong(r) * input_size + g * 32);
      float g0s = 0.0f, g1s = 0.0f, u0s = 0.0f, u1s = 0.0f, xsum = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint2 lo_raw = xr[c], hi_raw = xr[4 + c];
        const float2 x0 = float2(as_type<bfloat2>(lo_raw.x));
        const float2 x1_r = float2(as_type<bfloat2>(lo_raw.y));
        const float2 x2 = float2(as_type<bfloat2>(hi_raw.x));
        const float2 x3_r = float2(as_type<bfloat2>(hi_raw.y));
        xsum += (x0.x + x0.y) + (x1_r.x + x1_r.y) + (x2.x + x2.y) + (x3_r.x + x3_r.y);
        const float2 x1 = x1_r * 0.0625f, x3 = x3_r * 0.0625f;
        const uint qa = cg.a[c], qah = qa >> 8;
        const float2 a0 = float2(as_type<half2>(qa & 0x000F000Fu));
        const float2 a1 = float2(as_type<half2>(qa & 0x00F000F0u));
        const float2 a2 = float2(as_type<half2>(qah & 0x000F000Fu));
        const float2 a3 = float2(as_type<half2>(qah & 0x00F000F0u));
        g0s += a0.x * x0.x + a0.y * x0.y + a1.x * x1.x + a1.y * x1.y;
        g1s += a2.x * x2.x + a2.y * x2.y + a3.x * x3.x + a3.y * x3.y;
        const uint qb = cu.a[c], qbh = qb >> 8;
        const float2 b0 = float2(as_type<half2>(qb & 0x000F000Fu));
        const float2 b1 = float2(as_type<half2>(qb & 0x00F000F0u));
        const float2 b2 = float2(as_type<half2>(qbh & 0x000F000Fu));
        const float2 b3 = float2(as_type<half2>(qbh & 0x00F000F0u));
        u0s += b0.x * x0.x + b0.y * x0.y + b1.x * x1.x + b1.y * x1.y;
        u1s += b2.x * x2.x + b2.y * x2.y + b3.x * x3.x + b3.y * x3.y;
      }
      gsums[r] += scg * (g0s + g1s) + mng * xsum;
      usums[r] += scu * (u0s + u1s) + mnu * xsum;
    }
  }
}

template <class F, bool GateUp, class Out>
inline void project_q4k(device const bfloat *input, Planes planes, Planes up,
                        device Out *output, device coherent(device) float *partials,
                        device atomic_uint *counters, const GgufColumnParams p,
                        uint tile, uint split, uint sg, uint lane,
                        threadgroup Q4kShared<GateUp> &shared) {
  constexpr ushort Rows = GGUF_COLUMN_ROWS, Tensors = GateUp ? 2 : 1;
  const uint K = p.input_size, groups = K / 32;
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint first = begin + sg * (end - begin) / GGUF_COLUMN_SPLITS,
             last = begin + (sg + 1) * (end - begin) / GGUF_COLUMN_SPLITS;
  const uint column = tile * GGUF_COLUMN_COLUMNS + lane;
  float sums[Tensors][Rows];
  if constexpr (GateUp) {
    q4k_column_dot_pair<F, Rows>(input, p.rows, K, planes.w0, planes.meta, up.w0, up.meta, column, first, last,
                                 sums[0], sums[1]);
  } else {
    q4k_column_dot<F, Rows>(input, p.rows, K, planes.w0, planes.meta, column, first, last, sums[0]);
  }
#pragma unroll
  for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) shared.parts[sg][t][r][lane] = sums[t][r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
#pragma unroll
  for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= p.rows) break;
      float total = 0.0f;
      for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][t][r][lane];
      sums[t][r] = total;
    }
  const uint destination = p.out_offset + column;
  if (p.splits > 1) {
    const uint width = Tensors * p.out_stride;
    const auto at = [&](uint s, uint t, uint r) {
      return (ulong(s) * p.rows + r) * width + t * p.out_stride + destination;
    };
#pragma unroll
    for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= p.rows) break;
        partials[at(split, t, r)] = sums[t][r];
      }
    device atomic_uint *counter = counters + p.out_offset / GGUF_COLUMN_COLUMNS + tile;
    if (!split_arrive_last_simdgroup(counter, p.splits, lane)) return;
#pragma unroll
    for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= p.rows) break;
        sums[t][r] = split_sum(sums[t][r], split, p.splits, [&](uint s) { return partials[at(s, t, r)]; });
      }
    split_release(counter, lane);
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    const ulong at = ulong(r) * p.out_stride + destination;
    if constexpr (GateUp)
      output[at] = Out(float(bfloat(sums[1][r])) * splash_silu(float(bfloat(sums[0][r]))));
    else
      output[at] = Out(sums[0][r]);
  }
}

} // namespace gguf_column

#define GGUF_COLUMN_Q4K_INSTANCES(F, f)                                                                       \
  kernel void gguf_column_##f##_a(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],                      \
                                  GGUF_COLUMN_SPLIT_ARGS(5), constant GgufColumnParams &p [[buffer(7)]],      \
                                  GGUF_COLUMN_THREAD_ARGS) {                                                  \
    threadgroup gguf_column::Q4kShared<false> shared;                                                         \
    gguf_column::project_q4k<F, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, output, partials,       \
                                               counters, p, group.x, group.y, sg, lane, shared);              \
  }                                                                                                           \
  kernel void gguf_column_##f##_a_f32(GGUF_COLUMN_ARGS, device float *output [[buffer(4)]],                   \
                                      GGUF_COLUMN_SPLIT_ARGS(5), constant GgufColumnParams &p [[buffer(7)]],  \
                                      GGUF_COLUMN_THREAD_ARGS) {                                              \
    threadgroup gguf_column::Q4kShared<false> shared;                                                         \
    gguf_column::project_q4k<F, false, float>(input, {w0, w1, meta}, {w0, w1, meta}, output, partials,        \
                                              counters, p, group.x, group.y, sg, lane, shared);               \
  }                                                                                                           \
  kernel void gguf_column_##f##_gate_up(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],                \
                                        device uchar *up_w0 [[buffer(5)]], device uchar *up_w1 [[buffer(6)]], \
                                        device uchar *up_meta [[buffer(7)]], GGUF_COLUMN_SPLIT_ARGS(8),       \
                                        constant GgufColumnParams &p [[buffer(10)]], GGUF_COLUMN_THREAD_ARGS) { \
    threadgroup gguf_column::Q4kShared<true> shared;                                                          \
    gguf_column::project_q4k<F, true, bfloat>(input, {w0, w1, meta}, {up_w0, up_w1, up_meta}, output,         \
                                              partials, counters, p, group.x, group.y, sg, lane, shared);     \
  }                                                                                                           \
  kernel void gguf_column_##f##_fused(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                \
                                      device bfloat *output [[buffer(10)]], GGUF_COLUMN_SPLIT_ARGS(11),       \
                                      constant GgufColumnFusedParams &p [[buffer(13)]],                       \
                                      GGUF_COLUMN_THREAD_ARGS) {                                              \
    threadgroup gguf_column::Q4kShared<false> shared;                                                         \
    GGUF_SEGMENT_OF(group.x, p.cols, GGUF_COLUMN_COLUMNS);                                                    \
    const GgufColumnParams segment{p.rows, p.input_size, p.out_stride, p.offset[s], p.fmt[s], p.splits};      \
    gguf_column::project_q4k<F, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, output, partials,       \
                                               counters, segment, local, group.y, sg, lane, shared);          \
  }
GGUF_COLUMN_Q4K_INSTANCES(FmtQ4K, q4k)
GGUF_COLUMN_Q4K_INSTANCES(FmtQ4KUniform, q4ku)
#undef GGUF_COLUMN_Q4K_INSTANCES
#undef GGUF_COLUMN_PLAIN
#undef GGUF_COLUMN_THREAD_ARGS
#undef GGUF_COLUMN_SPLIT_ARGS
#undef GGUF_COLUMN_ARGS
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
