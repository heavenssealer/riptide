#include "metal/abi/KernelABI.h"
#include "metal/abi/Mtp.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

namespace {

constant constexpr uint kMtpThreads = 256;
constant constexpr uint kMtpSimdGroups = kMtpThreads / 32;

inline float mtp_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

template <typename HiddenT>
inline void mtp_fuse_eh_impl(device const bfloat *embed, device const HiddenT *hidden4s,
                             device const float *enorm, device const float *hnorm,
                             device bfloat *eh_in, constant MtpFuseParams &p,
                             threadgroup float *scratch, uint row, uint tid, uint lane, uint sg) {
  if (row >= p.rows) return;
  const uint H = p.hidden;
  const uint S = p.streams;
  const uint per_thread = H / kMtpThreads;

  // 1. Compute RMS inverse of embed[row] once for all streams.
  device const bfloat *e_row = embed + ulong(row) * H;
  float e_sum = 0.0f;
  for (uint i = 0; i < per_thread; ++i) {
    const uint col = i * kMtpThreads + tid;
    const float v = float(e_row[col]);
    e_sum += v * v;
  }
  const float e_inv = rms_inverse_of_sums<kMtpSimdGroups>(e_sum, H, scratch, tid, lane, sg);

  // 2. For each stream s, compute per-stream RMS norm of hidden4s[row, s]
  //    and write [norm_e, norm_h_s] (or reversed) to eh_in[row * S + s].
  for (uint s = 0; s < S; ++s) {
    device const HiddenT *h_row = hidden4s + (ulong(row) * S + s) * H;
    float h_sum = 0.0f;
    for (uint i = 0; i < per_thread; ++i) {
      const uint col = i * kMtpThreads + tid;
      const float v = float(h_row[col]);
      h_sum += v * v;
    }
    const float h_inv = rms_inverse_of_sums<kMtpSimdGroups>(h_sum, H, scratch, tid, lane, sg);

    device bfloat *dst = eh_in + (ulong(row) * S + s) * (2 * H);
    device bfloat *dst_e = p.reverse_order ? (dst + H) : dst;
    device bfloat *dst_h = p.reverse_order ? dst : (dst + H);
    device const float *hn = hnorm + ulong(s) * H;

    for (uint i = 0; i < per_thread; ++i) {
      const uint col = i * kMtpThreads + tid;
      dst_e[col] = bfloat(float(e_row[col]) * e_inv * enorm[col]);
      dst_h[col] = bfloat(float(h_row[col]) * h_inv * hn[col]);
    }
  }
}

} // namespace

// Fuse bf16 token embedding + fp32 4-stream target hidden -> bf16 [rows*S, 2*H].
kernel void mtp_fuse_eh_f32(device const bfloat *embed [[buffer(0)]],
                            device const float *hidden4s [[buffer(1)]],
                            device const float *enorm [[buffer(2)]],
                            device const float *hnorm [[buffer(3)]],
                            device bfloat *eh_in [[buffer(4)]],
                            constant MtpFuseParams &p [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kMtpSimdGroups];
  mtp_fuse_eh_impl<float>(embed, hidden4s, enorm, hnorm, eh_in, p, scratch, row, tid, lane, sg);
}

// Fuse bf16 token embedding + bf16 4-stream captured target hidden -> bf16 [rows*S, 2*H].
kernel void mtp_fuse_eh_bf16(device const bfloat *embed [[buffer(0)]],
                             device const bfloat *hidden4s [[buffer(1)]],
                             device const float *enorm [[buffer(2)]],
                             device const float *hnorm [[buffer(3)]],
                             device bfloat *eh_in [[buffer(4)]],
                             constant MtpFuseParams &p [[buffer(5)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kMtpSimdGroups];
  mtp_fuse_eh_impl<bfloat>(embed, hidden4s, enorm, hnorm, eh_in, p, scratch, row, tid, lane, sg);
}

// Pack bf16[rows * streams, hidden] into fp32[rows, streams * hidden].
kernel void mtp_pack_streams(device const bfloat *src [[buffer(0)]],
                             device float *dst [[buffer(1)]],
                             constant MtpPackParams &p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.streams * p.hidden;
  if (ulong(gid) >= total) return;
  dst[gid] = float(src[gid]);
}

// One threadgroup (head, row) of head_dim (256) threads:
//   head < q_heads: RMSNorm(q_norm) + partial RoPE -> queries[row, head, d]
//   head >= q_heads: RMSNorm(k_norm) + partial RoPE -> kv_k[slot, kh, d],
//                    raw V -> kv_v[slot, kh, d].
kernel void mtp_qkv_rope_write(device const bfloat *qkv [[buffer(0)]],
                               device const float *q_norm [[buffer(1)]],
                               device const float *k_norm [[buffer(2)]],
                               device const float *rope_cos [[buffer(3)]],
                               device const float *rope_sin [[buffer(4)]],
                               device bfloat *queries [[buffer(5)]],
                               device bfloat *kv_k [[buffer(6)]],
                               device bfloat *kv_v [[buffer(7)]],
                               constant MtpQkvParams &p [[buffer(8)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint head = group.x;
  const uint row = group.y;
  if (row >= p.rows || head >= p.q_heads + p.kv_heads || tid >= p.head_dim) return;

  const uint D = p.head_dim;
  const uint q_stride = 2 * D;
  const uint q_width = p.q_heads * q_stride;
  const uint k_width = p.kv_heads * D;
  const uint packed_stride = q_width + 2 * k_width;
  const bool is_q = head < p.q_heads;
  const uint h_idx = is_q ? head : (head - p.q_heads);

  device const bfloat *src = is_q ? (qkv + ulong(row) * packed_stride + h_idx * q_stride)
                                  : (qkv + ulong(row) * packed_stride + q_width + h_idx * D);
  device const float *w = is_q ? q_norm : k_norm;

  threadgroup float reductions[kMtpSimdGroups];
  threadgroup bfloat normalized[256];

  const float val = float(src[tid]);
  const bfloat v_val = is_q ? bfloat(0.0f) : src[k_width + tid];
  const float inv = rms_inverse_of_sums<kMtpSimdGroups>(val * val, D, reductions, tid, lane, sg);
  normalized[tid] = bfloat(val * inv * w[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bfloat out_val = normalized[tid];
  const uint pairs = p.rotary_pairs;
  if (tid < 2 * pairs) {
    const uint pair = tid % pairs;
    const float first = float(normalized[pair]);
    const float second = float(normalized[pair + pairs]);
    const float c = rope_cos[ulong(row) * pairs + pair];
    const float s = rope_sin[ulong(row) * pairs + pair];
    out_val = tid < pairs ? bfloat(first * c - second * s) : bfloat(second * c + first * s);
  }

  if (is_q) {
    queries[(ulong(row) * p.q_heads + h_idx) * D + tid] = out_val;
    return;
  }
  const uint slot = (p.write_pos + row) % p.ring_capacity;
  const ulong dst_off = (ulong(slot) * p.kv_heads + h_idx) * D + tid;
  kv_k[dst_off] = out_val;
  kv_v[dst_off] = v_val;
}

// Causal GQA attention over the circular BF16 KV ring + fused sigmoid output gate.
// One threadgroup per (q_head, row) of 256 threads (1 thread per head_dim).
kernel void mtp_attention_bf16(device const bfloat *queries [[buffer(0)]],
                               device const bfloat *qkv [[buffer(1)]],
                               device const bfloat *kv_k [[buffer(2)]],
                               device const bfloat *kv_v [[buffer(3)]],
                               device bfloat *output [[buffer(4)]],
                               constant MtpAttnParams &p [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint qh = group.x;
  const uint row = group.y;
  if (row >= p.rows || qh >= p.q_heads || tid >= p.head_dim) return;

  const uint D = p.head_dim;
  const uint gqa_group = p.q_heads / p.kv_heads;
  const uint kh = qh / gqa_group;

  // Number of valid KV entries visible to `row` (causal within [0..kv_len_before + row]).
  const uint valid_total = min(p.kv_len_before + row + 1, p.ring_capacity);
  const uint start_pos = (p.write_pos + row + 1 + p.ring_capacity - valid_total) % p.ring_capacity;

  const float q_val = float(queries[(ulong(row) * p.q_heads + qh) * D + tid]);

  threadgroup float reductions[kMtpSimdGroups];
  float running_max = -INFINITY;
  float running_sum = 0.0f;
  float acc = 0.0f;

  for (uint step = 0; step < valid_total; ++step) {
    const uint slot = (start_pos + step) % p.ring_capacity;
    const ulong kv_off = (ulong(slot) * p.kv_heads + kh) * D + tid;
    const float k_val = float(kv_k[kv_off]);
    const float v_val = float(kv_v[kv_off]);

    float dot = simd_sum(q_val * k_val);
    if (lane == 0) reductions[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_dot = 0.0f;
    for (uint g = 0; g < kMtpSimdGroups; ++g) total_dot += reductions[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float score = total_dot * p.scale;
    const float new_max = max(running_max, score);
    const float old_scale = exp(running_max - new_max);
    const float cur_weight = exp(score - new_max);
    running_sum = running_sum * old_scale + cur_weight;
    acc = acc * old_scale + cur_weight * v_val;
    running_max = new_max;
  }

  const float norm_out = running_sum > 0.0f ? (acc / running_sum) : 0.0f;
  // Read gate from packed QKV: offset = row * packed_stride + qh * (2 * D) + D + tid.
  const uint q_stride = 2 * D;
  const uint packed_stride = p.q_heads * q_stride + 2 * p.kv_heads * D;
  const float gate = float(qkv[ulong(row) * packed_stride + qh * q_stride + D + tid]);
  output[(ulong(row) * p.q_heads + qh) * D + tid] = bfloat(norm_out * mtp_sigmoid(gate));
}

// Fast zero-barrier 1-simdgroup causal GQA attention for head_dim == 256.
// One simdgroup (32 threads) per (q_head, row): each lane holds 8 dims (two bfloat4 = 16 B)
// in registers and reduces Q.K via a single hardware simd_sum with zero threadgroup barriers.
kernel void mtp_attention_bf16_sg32(device const bfloat *queries [[buffer(0)]],
                                    device const bfloat *qkv [[buffer(1)]],
                                    device const bfloat *kv_k [[buffer(2)]],
                                    device const bfloat *kv_v [[buffer(3)]],
                                    device bfloat *output [[buffer(4)]],
                                    constant MtpAttnParams &p [[buffer(5)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = group.x;
  const uint row = group.y;
  if (row >= p.rows || qh >= p.q_heads) return;

  constexpr uint D = 256;
  const uint gqa_group = p.q_heads / p.kv_heads;
  const uint kh = qh / gqa_group;

  const uint valid_total = min(p.kv_len_before + row + 1, p.ring_capacity);
  const uint start_pos = (p.write_pos + row + 1 + p.ring_capacity - valid_total) % p.ring_capacity;

  device const bfloat4 *q_ptr =
      reinterpret_cast<device const bfloat4 *>(queries + (ulong(row) * p.q_heads + qh) * D) + lane * 2;
  const float4 q0 = float4(q_ptr[0]);
  const float4 q1 = float4(q_ptr[1]);

  float running_max = -INFINITY;
  float running_sum = 0.0f;
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);

  for (uint step = 0; step < valid_total; ++step) {
    const uint slot = (start_pos + step) % p.ring_capacity;
    const ulong kv_off = (ulong(slot) * p.kv_heads + kh) * D;
    device const bfloat4 *k_ptr = reinterpret_cast<device const bfloat4 *>(kv_k + kv_off) + lane * 2;
    device const bfloat4 *v_ptr = reinterpret_cast<device const bfloat4 *>(kv_v + kv_off) + lane * 2;
    const float4 k0 = float4(k_ptr[0]);
    const float4 k1 = float4(k_ptr[1]);
    const float4 v0 = float4(v_ptr[0]);
    const float4 v1 = float4(v_ptr[1]);

    const float total_dot = simd_sum(dot(q0, k0) + dot(q1, k1));
    const float score = total_dot * p.scale;
    const float new_max = max(running_max, score);
    const float old_scale = exp(running_max - new_max);
    const float cur_weight = exp(score - new_max);
    running_sum = running_sum * old_scale + cur_weight;
    acc0 = acc0 * old_scale + cur_weight * v0;
    acc1 = acc1 * old_scale + cur_weight * v1;
    running_max = new_max;
  }

  const float inv_sum = running_sum > 0.0f ? (1.0f / running_sum) : 0.0f;
  const uint q_stride = 2 * D;
  const uint packed_stride = p.q_heads * q_stride + 2 * p.kv_heads * D;
  device const bfloat4 *g_ptr =
      reinterpret_cast<device const bfloat4 *>(qkv + ulong(row) * packed_stride + qh * q_stride + D) + lane * 2;
  const float4 g0 = float4(g_ptr[0]);
  const float4 g1 = float4(g_ptr[1]);
  const float4 s0 = 1.0f / (1.0f + exp(-g0));
  const float4 s1 = 1.0f / (1.0f + exp(-g1));
  device bfloat4 *out_ptr =
      reinterpret_cast<device bfloat4 *>(output + (ulong(row) * p.q_heads + qh) * D) + lane * 2;
  out_ptr[0] = bfloat4((acc0 * inv_sum) * s0);
  out_ptr[1] = bfloat4((acc1 * inv_sum) * s1);
}

// Copy retained rows from fp32 target streams into compact bf16 ring buffer.
// One threadgroup per retained slot (up to max_rows), 256 threads per group.
kernel void mtp_capture_streams(device const float *streams [[buffer(0)]],
                                device bfloat *ring [[buffer(1)]],
                                constant MtpCaptureParams &p [[buffer(2)]],
                                uint idx [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  uint mask = p.path_mask;
  const uint count = popcount(mask);
  if (idx >= count || idx >= p.max_rows) return;
  // Find the idx-th set bit in mask.
  uint bit = 0;
  for (uint k = 0; k <= idx; ++k) {
    bit = ctz(mask);
    mask &= mask - 1u;
  }
  const uint src_row = p.row_first + bit;
  const uint dst_slot = (p.ring_write_pos + idx) % p.ring_capacity;
  device const float *src = streams + ulong(src_row) * p.width;
  device bfloat *dst = ring + ulong(dst_slot) * p.width;
  for (uint col = tid; col < p.width; col += kMtpThreads) {
    dst[col] = bfloat(src[col]);
  }
}

// Copy single row (e.g. last prefill row) from fp32 target streams into bf16 dst.
kernel void mtp_copy_row_f32_to_bf16(device const float *src [[buffer(0)]],
                                     device bfloat *dst [[buffer(1)]],
                                     constant MtpPackParams &p [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]]) {
  const ulong total = ulong(p.rows) * p.streams * p.hidden;
  if (ulong(gid) >= total) return;
  dst[gid] = bfloat(src[gid]);
}

// Two-stage GPU argmax over fp32 logits[vocab_size]:
// Stage 1: `shards` threadgroups of 256 threads scan vectorized float4 chunks and reduce via simd_max.
kernel void mtp_argmax_sharded(device const float *logits [[buffer(0)]],
                               device float *partial_vals [[buffer(1)]],
                               device uint *partial_ids [[buffer(2)]],
                               constant MtpArgmaxParams &p [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_val[kMtpSimdGroups];
  threadgroup uint s_id[kMtpSimdGroups];
  const uint quads = p.vocab_size / 4u;
  const uint stride_q = p.shards * kMtpThreads;
  device const float4 *logits4 = reinterpret_cast<device const float4 *>(logits);
  float best_v = -INFINITY;
  uint best_i = 0xffffffffu;
  for (uint q = group * kMtpThreads + tid; q < quads; q += stride_q) {
    const float4 v4 = logits4[q];
    const uint base = q * 4u;
#pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const float v = v4[k];
      const uint idx = base + k;
      if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
  }
  const uint tail_start = quads * 4u;
  if (group == 0 && tail_start + tid < p.vocab_size) {
    const uint idx = tail_start + tid;
    const float v = logits[idx];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  const float sg_v = simd_max(best_v);
  const uint sg_i = simd_min(best_v == sg_v ? best_i : 0xffffffffu);
  if (lane == 0) {
    s_val[sg] = sg_v;
    s_id[sg] = sg_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float v = lane < kMtpSimdGroups ? s_val[lane] : -INFINITY;
    const float g_v = simd_max(v);
    const uint g_i = simd_min((lane < kMtpSimdGroups && v == g_v) ? s_id[lane] : 0xffffffffu);
    if (lane == 0) {
      partial_vals[group] = g_v;
      partial_ids[group] = g_i;
    }
  }
}

// Stage 2: 1 threadgroup of 256 threads reduces `shards` partials into out_token[0].
kernel void mtp_argmax_reduce(device const float *partial_vals [[buffer(0)]],
                              device const uint *partial_ids [[buffer(1)]],
                              device uint *out_token [[buffer(2)]],
                              constant MtpArgmaxParams &p [[buffer(3)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_val[kMtpSimdGroups];
  threadgroup uint s_id[kMtpSimdGroups];
  float best_v = -INFINITY;
  uint best_i = 0xffffffffu;
  for (uint idx = tid; idx < p.shards; idx += kMtpThreads) {
    const float v = partial_vals[idx];
    const uint i = partial_ids[idx];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  const float sg_v = simd_max(best_v);
  const uint sg_i = simd_min(best_v == sg_v ? best_i : 0xffffffffu);
  if (lane == 0) {
    s_val[sg] = sg_v;
    s_id[sg] = sg_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float v = lane < kMtpSimdGroups ? s_val[lane] : -INFINITY;
    const float g_v = simd_max(v);
    const uint g_i = simd_min((lane < kMtpSimdGroups && v == g_v) ? s_id[lane] : 0xffffffffu);
    if (lane == 0) out_token[0] = g_i;
  }
}

// GPU-side capture after verify commit: reads lane_layout[lane] and retained_rows[lane]
// directly on GPU and appends all retained fp32 stream rows into bf16 ring.
kernel void mtp_capture_after_verify(device const float *streams [[buffer(0)]],
                                     device const SplashLaneRows *lane_layout [[buffer(1)]],
                                     device const uint *retained_rows [[buffer(2)]],
                                     device bfloat *ring [[buffer(3)]],
                                     constant MtpVerifyCaptureParams &p [[buffer(4)]],
                                     uint idx [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  uint mask = retained_rows[p.lane];
  const uint count = popcount(mask);
  if (idx >= count || idx >= p.max_rows) return;
  uint bit = 0;
  for (uint k = 0; k <= idx; ++k) {
    bit = ctz(mask);
    mask &= mask - 1u;
  }
  const uint src_row = lane_layout[p.lane].first + bit;
  const uint dst_slot = (p.ring_write_pos + idx) % p.ring_capacity;
  device const float *src = streams + ulong(src_row) * p.width;
  device bfloat *dst = ring + ulong(dst_slot) * p.width;
  for (uint col = tid; col < p.width; col += kMtpThreads) {
    dst[col] = bfloat(src[col]);
  }
}

// GPU-side capture of `count` consecutive prefill rows starting at `src_row_first`
// into bf16 ring starting at `ring_write_pos`.
kernel void mtp_capture_prefill_suffix(device const float *streams [[buffer(0)]],
                                       device bfloat *ring [[buffer(1)]],
                                       constant MtpPrefillCaptureParams &p [[buffer(2)]],
                                       uint idx [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  if (idx >= p.count) return;
  const uint src_row = p.src_row_first + idx;
  const uint dst_slot = (p.ring_write_pos + idx) % p.ring_capacity;
  device const float *src = streams + ulong(src_row) * p.width;
  device bfloat *dst = ring + ulong(dst_slot) * p.width;
  for (uint col = tid; col < p.width; col += kMtpThreads) {
    dst[col] = bfloat(src[col]);
  }
}

// Writes a 2-row single-lane MTP verify chain [anchor, mtp_out_token[0]] directly into
// DecodeArena's verify buffers on GPU so target verify starts with zero CPU-GPU sync.
kernel void mtp_write_verify_rows(device const uint *mtp_out_token [[buffer(0)]],
                                  device uint *input_tokens [[buffer(1)]],
                                  device SplashTreeRow *tree_rows [[buffer(2)]],
                                  device uint *verify_sources [[buffer(3)]],
                                  device SplashLaneRows *lane_layout [[buffer(4)]],
                                  device uint *draft_tree_sizes [[buffer(5)]],
                                  device uchar *draft_tree_draws [[buffer(6)]],
                                  device float *draft_tree_scores [[buffer(7)]],
                                  constant MtpVerifyLayoutParams &p [[buffer(8)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  if (tid == 0) {
    input_tokens[0] = p.anchor_token;
    input_tokens[1] = mtp_out_token[0];
    tree_rows[0] = {1u, SPLASH_TREE_ROOT, 0u};
    tree_rows[1] = {3u, 0u, 1u};
    verify_sources[0] = 0u;
    verify_sources[1] = 1u;
    lane_layout[0] = {0u, 2u};
    draft_tree_sizes[0] = 2u;
    draft_tree_scores[0] = -1.0f;
    draft_tree_scores[1] = -1.0f;
    draft_tree_scores[2] = -1.0f;
    draft_tree_scores[3] = -1.0f;
  }
  for (uint i = tid; i < p.draws_bytes; i += 32u) {
    draft_tree_draws[i] = 0xffu;
  }
}
