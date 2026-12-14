#include "metal/abi/KernelABI.h"
#include "metal/abi/SgfField.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_paging.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/sparse_attention_sgf.h"
#include <metal_stdlib>

using namespace metal;

namespace sgf {

// Continuous-position RoPE pair using Apple7/8-safe precise trigonometry.
inline float2 rope_pair_f32(float position, device const float *inv_freq, uint pair, float scale) {
  const float angle = position * inv_freq[pair];
  float c;
  const float s = precise::sincos(angle, c);
  return float2(c, s) * scale;
}

// Compute sum across 256 threads in one threadgroup (8 simdgroups).
inline float tg_sum_256(float val, threadgroup float *red, uint simd_lane, uint simd_group) {
  const float sg_sum = simd_sum(val);
  if (simd_lane == 0) red[simd_group] = sg_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
#pragma unroll
  for (uint g = 0; g < 8; ++g) total += red[g];
  return total;
}

// Load one KV element as float from a page slab (supports int8_t quantized & bfloat).
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
inline float2 load_kv_element(const SplashKvPageTensors<CacheElement> slab, uint page_token, uint d) {
  const ulong k_idx = splash_kv_key_index<KVHeads, HeadDim>(0, 0, page_token, d);
  const ulong v_idx = splash_kv_value_index<KVHeads, HeadDim, ValuesTokenMajor>(0, 0, page_token, d);
  if constexpr (is_same<CacheElement, bfloat>::value) {
    return float2(float(slab.keys[k_idx]), float(slab.values[v_idx]));
  } else {
    const ulong s_idx = splash_q8_scale_index<KVHeads>(0, 0, page_token);
    return float2(float(slab.keys[k_idx]) * slab.key_scales[s_idx],
                  float(slab.values[v_idx]) * slab.value_scales[s_idx]);
  }
}

// Store one (key, value) vector of HeadDim threads into a KV page slot.
template <uint KVHeads, uint HeadDim, typename CacheElement, bool ValuesTokenMajor>
inline void store_kv_element(const SplashKvPageTensors<CacheElement> slab, uint page_token, uint d, float key,
                             float value, threadgroup float *maxima, uint simd_lane, uint simd_group) {
  const ulong k_idx = splash_kv_key_index<KVHeads, HeadDim>(0, 0, page_token, d);
  const ulong v_idx = splash_kv_value_index<KVHeads, HeadDim, ValuesTokenMajor>(0, 0, page_token, d);
  if constexpr (is_same<CacheElement, bfloat>::value) {
    slab.keys[k_idx] = bfloat(key);
    slab.values[v_idx] = bfloat(value);
  } else {
    const float2 maximum = splash_store_maxima<HeadDim>(key, value, maxima, simd_lane, simd_group);
    slab.keys[k_idx] = splash_store_code(key, maximum.x);
    slab.values[v_idx] = splash_store_code(value, maximum.y);
    if (d == 0) {
      const ulong s_idx = splash_q8_scale_index<KVHeads>(0, 0, page_token);
      slab.key_scales[s_idx] = maximum.x == 0.0f ? 0.0f : maximum.x / 127.0f;
      slab.value_scales[s_idx] = maximum.y == 0.0f ? 0.0f : maximum.y / 127.0f;
    }
  }
}

// Evaluate SGF pairwise merge cost between wells i and j given dot(k_i, k_j).
inline float merge_cost(float dot_ij, SplashSgfWellMeta mi, SplashSgfWellMeta mj,
                        constant SplashSgfMergeParams &p) {
  const float cos_sim = clamp(dot_ij * mi.k_norm_inv * mj.k_norm_inv, -1.0f, 1.0f);
  const float dist = 1.0f - cos_sim;
  const float min_mass = min(mi.mass, mj.mass);
  const float max_heat = max(mi.heat, mj.heat);
  const float mass_term = 1.0f + p.alpha_mass * log(1.0f + min_mass);
  const float heat_term = 1.0f + p.alpha_heat * max_heat;
  const float topic_term = (mi.topic != mj.topic) ? (1.0f + p.alpha_topic) : 1.0f;
  const float pin_term = ((mi.flags | mj.flags) & SPLASH_SGF_WELL_PINNED) ? 100.0f : 1.0f;
  return dist * mass_term * heat_term * topic_term * pin_term;
}

// Vectorized half4 dot product of threadgroup k_cur[256] and device k_other[256] across 32 lanes.
inline float simd_dot_256(threadgroup const half *k_cur, device const half *k_other, uint lane) {
  const uint base = lane * 8u;
  const half4 a0 = *reinterpret_cast<threadgroup const half4 *>(k_cur + base);
  const half4 a1 = *reinterpret_cast<threadgroup const half4 *>(k_cur + base + 4u);
  const half4 b0 = *reinterpret_cast<device const half4 *>(k_other + base);
  const half4 b1 = *reinterpret_cast<device const half4 *>(k_other + base + 4u);
  return simd_sum(dot(float4(a0), float4(b0)) + dot(float4(a1), float4(b1)));
}

// Compute best neighbor of well `i` over [j_begin, j_end) using 8 simdgroups in parallel.
inline void find_best_neighbor_range(uint i, uint j_begin, uint j_end, SplashSgfWellMeta mi,
                                     threadgroup const half *k_cur, device const half *keys_base,
                                     device const SplashSgfWellMeta *meta_base, constant SplashSgfMergeParams &p,
                                     uint sg, uint lane, threadgroup float *sg_best_cost,
                                     threadgroup uint *sg_best_idx, thread float &best_cost_out,
                                     thread uint &best_idx_out) {
  float local_cost = INFINITY;
  uint local_idx = 0xffffffffu;
  for (uint j = j_begin + sg; j < j_end; j += 8u) {
    if (j == i) continue;
    const float d = simd_dot_256(k_cur, keys_base + ulong(j) * 256ul, lane);
    if (lane == 0) {
      const float c = merge_cost(d, mi, meta_base[j], p);
      if (c < local_cost || (c == local_cost && j < local_idx)) {
        local_cost = c;
        local_idx = j;
      }
    }
  }
  if (lane == 0) {
    sg_best_cost[sg] = local_cost;
    sg_best_idx[sg] = local_idx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float best_c = INFINITY;
  uint best_j = 0xffffffffu;
#pragma unroll
  for (uint g = 0; g < 8; ++g) {
    const float c = sg_best_cost[g];
    const uint j = sg_best_idx[g];
    if (c < best_c || (c == best_c && j < best_j)) {
      best_c = c;
      best_j = j;
    }
  }
  best_cost_out = best_c;
  best_idx_out = best_j;
}

// Merge well `bj` into well `bi` using all 256 threads of the threadgroup.
inline void merge_pair_256(uint bi, uint bj, device half *keys, device half *vals,
                           device SplashSgfWellMeta *meta, constant SplashSgfMergeParams &p,
                           threadgroup float *red, uint tid, uint lane, uint sg) {
  const SplashSgfWellMeta mi = meta[bi];
  const SplashSgfWellMeta mj = meta[bj];
  const float m_total = mi.mass + mj.mass;
  float wi = mi.mass / m_total;
  float wj = mj.mass / m_total;
  if (p.sharpness_ratio > 1.0f) {
    if (mi.mass > p.sharpness_ratio * mj.mass && mj.rep_pos > mi.rep_pos) {
      wi = 0.65f;
      wj = 0.35f;
    } else if (mj.mass > p.sharpness_ratio * mi.mass && mi.rep_pos > mj.rep_pos) {
      wi = 0.35f;
      wj = 0.65f;
    }
  }
  const float new_k = wi * float(keys[ulong(bi) * 256ul + tid]) + wj * float(keys[ulong(bj) * 256ul + tid]);
  const float new_v = wi * float(vals[ulong(bi) * 256ul + tid]) + wj * float(vals[ulong(bj) * 256ul + tid]);
  const float nsq = tg_sum_256(new_k * new_k, red, lane, sg);
  keys[ulong(bi) * 256ul + tid] = half(new_k);
  vals[ulong(bi) * 256ul + tid] = half(new_v);
  if (tid == 0) {
    SplashSgfWellMeta merged;
    merged.mass = m_total;
    merged.rep_pos = (mi.mass * mi.rep_pos + mj.mass * mj.rep_pos) / m_total;
    merged.heat = max(mi.heat, mj.heat);
    merged.k_norm_inv = nsq > 1e-12f ? rsqrt(nsq) : 0.0f;
    merged.topic = (mi.mass >= mj.mass) ? mi.topic : mj.topic;
    merged.flags = (mi.flags | mj.flags) | SPLASH_SGF_WELL_ACTIVE;
    merged.frame_pos = 0.0f;
    merged.pad = 0.0f;
    meta[bi] = merged;
    meta[bj].mass = 0.0f;
    meta[bj].flags = 0u;
  }
}

template <uint KVHeads, uint HeadDim, uint RotaryPairs, typename CacheElement, bool ValuesTokenMajor>
inline void absorb_impl(device const SplashKvPage *page_table, device const float *inv_freq,
                        device const uint *sink_mask, device half *wells_k, device half *wells_v,
                        device SplashSgfWellMeta *wells_meta, device const SplashSgfHeadState *head_states,
                        constant SplashSgfAbsorbParams &p, threadgroup float *k_post, threadgroup float *red,
                        uint3 group, uint tid, uint lane, uint sg) {
  const uint idx = group.x;
  const uint kv_head = group.y;
  const uint layer = group.z;
  if (idx >= p.count || kv_head >= p.kv_heads || layer >= p.layers || tid >= HeadDim) return;

  const uint lh = layer * p.kv_heads + kv_head;
  const uint base_count = head_states[lh].count;
  const uint dst_well = base_count + idx;
  if (dst_well >= p.max_wells) return;

  const ulong well_offset = (ulong(lh) * p.max_wells + dst_well) * HeadDim;
  device SplashSgfWellMeta &dst_meta = wells_meta[ulong(lh) * p.max_wells + dst_well];

  if (p.has_sink_mask && ((sink_mask[idx >> 5] >> (idx & 31u)) & 1u) != 0u) {
    if (tid == 0) dst_meta = {0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u, 0.0f, 0.0f};
    return;
  }

  const uint src_slot = p.src_slot_begin + idx;
  const SplashKvPage page = page_table[src_slot / SplashKvPageTokens];
  const uint page_token = src_slot % SplashKvPageTokens;
  const SplashKvPageTensors<CacheElement> slab =
      SplashKvAddressing<KVHeads, HeadDim, CacheElement>(p.kv_layers[layer], kv_head).page(page);

  const float2 kv_el = load_kv_element<KVHeads, HeadDim, CacheElement, ValuesTokenMajor>(slab, page_token, tid);
  k_post[tid] = kv_el.x;
  const float v_val = kv_el.y;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float k_pre = k_post[tid];
  if (tid < 2u * RotaryPairs) {
    const uint pair = tid % RotaryPairs;
    const float inv_scale = p.rope_scale > 0.0f ? (1.0f / p.rope_scale) : 1.0f;
    const float2 cs = rope_pair_f32(float(p.stored_pos_begin + idx), inv_freq, pair, inv_scale);
    const float first = k_post[pair];
    const float second = k_post[pair + RotaryPairs];
    k_pre = (tid < RotaryPairs) ? (first * cs.x + second * cs.y) : (-first * cs.y + second * cs.x);
  }

  const float norm_sq = tg_sum_256(k_pre * k_pre, red, lane, sg);
  wells_k[well_offset + tid] = half(k_pre);
  wells_v[well_offset + tid] = half(v_val);

  if (tid == 0) {
    const bool valid = norm_sq > 1e-12f;
    dst_meta.mass = valid ? 1.0f : 0.0f;
    dst_meta.rep_pos = float(p.true_pos_begin + idx);
    dst_meta.heat = 1.0f;
    dst_meta.k_norm_inv = valid ? rsqrt(norm_sq) : 0.0f;
    dst_meta.topic = 0u;
    dst_meta.flags = valid ? SPLASH_SGF_WELL_ACTIVE : 0u;
    dst_meta.frame_pos = 0.0f;
    dst_meta.pad = 0.0f;
  }
}

template <uint KVHeads, uint HeadDim, uint RotaryPairs, typename CacheElement, bool ValuesTokenMajor>
inline void write_frame_impl(device const half *wells_k, device const half *wells_v,
                             device const SplashSgfWellMeta *wells_meta,
                             device const SplashSgfHeadState *head_states, device const uint *order_scratch,
                             device const float *pos_scratch, device const SplashKvPage *page_table,
                             device const float *inv_freq, device float *well_bias,
                             constant SplashSgfMaterializeParams &p, threadgroup float *k_pre_buf,
                             threadgroup float *maxima, uint3 group, uint tid, uint lane, uint sg) {
  const uint r = group.x;
  const uint kv_head = group.y;
  const uint layer = group.z;
  if (r >= p.gist_span || kv_head >= p.kv_heads || layer >= p.layers || tid >= HeadDim) return;

  const uint lh = layer * p.kv_heads + kv_head;
  const uint n = min(head_states[lh].count, p.gist_span);
  const uint slot = p.anchor_tokens + r;
  device float *bias = well_bias + ulong(lh) * p.bias_stride;

  if (r >= n) {
    if (tid == 0 && slot < p.bias_stride) bias[slot] = -1e9f;
    return;
  }

  const ulong bank_base = ulong(lh) * p.max_wells;
  const uint w = order_scratch[bank_base + r];
  const float x = pos_scratch[bank_base + r];
  const ulong w_off = (bank_base + w) * HeadDim;

  k_pre_buf[tid] = float(wells_k[w_off + tid]);
  const float v_val = float(wells_v[w_off + tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float k_rot = k_pre_buf[tid];
  if (tid < 2u * RotaryPairs) {
    const uint pair = tid % RotaryPairs;
    const float2 cs = rope_pair_f32(x, inv_freq, pair, p.rope_scale);
    const float first = k_pre_buf[pair];
    const float second = k_pre_buf[pair + RotaryPairs];
    k_rot = (tid < RotaryPairs) ? (first * cs.x - second * cs.y) : (second * cs.x + first * cs.y);
  }

  const SplashKvPage page = page_table[slot / SplashKvPageTokens];
  const uint page_token = slot % SplashKvPageTokens;
  const SplashKvPageTensors<CacheElement> slab =
      SplashKvAddressing<KVHeads, HeadDim, CacheElement>(p.kv_layers[layer], kv_head).page(page);
  store_kv_element<KVHeads, HeadDim, CacheElement, ValuesTokenMajor>(slab, page_token, tid, k_rot, v_val, maxima,
                                                                     lane, sg);
  if (tid == 0 && slot < p.bias_stride) {
    bias[slot] = p.mass_bias_scale * log(max(wells_meta[bank_base + w].mass, 1.0f));
  }
}

template <uint KVHeads, uint HeadDim, uint RotaryPairs, typename CacheElement, bool ValuesTokenMajor>
inline void shift_impl(device const SplashKvPage *src_page_table, device const SplashKvPage *dst_page_table,
                       device const float *inv_freq, device float *well_bias, constant SplashSgfShiftParams &p,
                       threadgroup float *k_buf, threadgroup float *maxima, uint3 group, uint tid, uint lane,
                       uint sg) {
  const uint idx = group.x;
  const uint kv_head = group.y;
  const uint layer = group.z;
  if (idx >= p.count || kv_head >= p.kv_heads || layer >= p.layers || tid >= HeadDim) return;

  const uint src_slot = p.src_slot_begin + idx;
  const uint dst_slot = p.dst_slot_begin + idx;
  const SplashKvPage src_page = src_page_table[src_slot / SplashKvPageTokens];
  const SplashKvPage dst_page = dst_page_table[dst_slot / SplashKvPageTokens];
  const SplashKvPageTensors<CacheElement> src_slab =
      SplashKvAddressing<KVHeads, HeadDim, CacheElement>(p.src_layers[layer], kv_head).page(src_page);
  const SplashKvPageTensors<CacheElement> dst_slab =
      SplashKvAddressing<KVHeads, HeadDim, CacheElement>(p.dst_layers[layer], kv_head).page(dst_page);

  const float2 kv_el = load_kv_element<KVHeads, HeadDim, CacheElement, ValuesTokenMajor>(
      src_slab, src_slot % SplashKvPageTokens, tid);
  k_buf[tid] = kv_el.x;
  const float v_val = kv_el.y;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float k_out = k_buf[tid];
  if (p.rope_delta != 0 && tid < 2u * RotaryPairs) {
    const uint pair = tid % RotaryPairs;
    const float2 cs = rope_pair_f32(float(p.rope_delta), inv_freq, pair, 1.0f);
    const float first = k_buf[pair];
    const float second = k_buf[pair + RotaryPairs];
    k_out = (tid < RotaryPairs) ? (first * cs.x - second * cs.y) : (second * cs.x + first * cs.y);
  }

  store_kv_element<KVHeads, HeadDim, CacheElement, ValuesTokenMajor>(dst_slab, dst_slot % SplashKvPageTokens, tid,
                                                                     k_out, v_val, maxima, lane, sg);
  if (p.clear_bias && tid == 0 && dst_slot < p.bias_stride) {
    const uint lh = layer * p.kv_heads + kv_head;
    well_bias[ulong(lh) * p.bias_stride + dst_slot] = 0.0f;
  }
}

} // namespace sgf

// --- 1. Absorb entry points ---
#define SGF_ABSORB_KERNEL(Name, KVHeads, HeadDim, RotaryPairs, CacheElement, ValuesTokenMajor)                \
  kernel void Name(device const SplashKvPage *page_table [[buffer(0)]],                                       \
                   device const float *inv_freq [[buffer(1)]],                                                \
                   device const uint *sink_mask [[buffer(2)]],                                                \
                   device half *wells_k [[buffer(3)]],                                                        \
                   device half *wells_v [[buffer(4)]],                                                        \
                   device SplashSgfWellMeta *wells_meta [[buffer(5)]],                                        \
                   device const SplashSgfHeadState *head_states [[buffer(6)]],                                \
                   constant SplashSgfAbsorbParams &p [[buffer(7)]],                                           \
                   uint3 group [[threadgroup_position_in_grid]],                                              \
                   uint tid [[thread_index_in_threadgroup]],                                                  \
                   uint lane [[thread_index_in_simdgroup]],                                                   \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                              \
    threadgroup float k_post[HeadDim];                                                                        \
    threadgroup float red[8];                                                                                 \
    sgf::absorb_impl<KVHeads, HeadDim, RotaryPairs, CacheElement, ValuesTokenMajor>(                          \
        page_table, inv_freq, sink_mask, wells_k, wells_v, wells_meta, head_states, p, k_post, red, group,    \
        tid, lane, sg);                                                                                       \
  }

SGF_ABSORB_KERNEL(sgf_absorb_q8_kv2_vt, 2, 256, 32, int8_t, true)
SGF_ABSORB_KERNEL(sgf_absorb_bf16_kv2_vt, 2, 256, 32, bfloat, true)
SGF_ABSORB_KERNEL(sgf_absorb_q8_kv2_dm, 2, 256, 32, int8_t, false)
SGF_ABSORB_KERNEL(sgf_absorb_bf16_kv2_dm, 2, 256, 32, bfloat, false)
SGF_ABSORB_KERNEL(sgf_absorb_q8_kv4_dm, 4, 256, 32, int8_t, false)
SGF_ABSORB_KERNEL(sgf_absorb_bf16_kv4_dm, 4, 256, 32, bfloat, false)
#undef SGF_ABSORB_KERNEL

// --- 2a. Compact newly absorbed wells + update online topic codebook (1 TG per head) ---
kernel void sgf_compact_topics_d256(device half *wells_k [[buffer(0)]],
                                    device half *wells_v [[buffer(1)]],
                                    device SplashSgfWellMeta *wells_meta [[buffer(2)]],
                                    device half *topic_centroids [[buffer(3)]],
                                    device uint *topic_counts [[buffer(4)]],
                                    device SplashSgfHeadState *head_states [[buffer(5)]],
                                    constant SplashSgfMergeParams &p [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint kv_head = group.x;
  const uint layer = group.y;
  if (kv_head >= p.kv_heads || layer >= p.layers || tid >= 256u) return;

  const uint lh = layer * p.kv_heads + kv_head;
  const ulong bank_base = ulong(lh) * p.max_wells;
  device half *keys = wells_k + bank_base * 256ul;
  device half *vals = wells_v + bank_base * 256ul;
  device SplashSgfWellMeta *meta = wells_meta + bank_base;
  device half *topics = topic_centroids + ulong(lh) * SPLASH_SGF_TOPIC_COUNT * 256ul;
  device uint *t_counts = topic_counts + ulong(lh) * SPLASH_SGF_TOPIC_COUNT;

  threadgroup float red[8];

  const uint old_count = head_states[lh].count;
  const uint raw_end = min(old_count + p.absorbed_count, p.max_wells);

  uint n = old_count;
  for (uint src = old_count; src < raw_end; ++src) {
    if (meta[src].mass > 0.0f) {
      if (src != n) {
        keys[ulong(n) * 256ul + tid] = keys[ulong(src) * 256ul + tid];
        vals[ulong(n) * 256ul + tid] = vals[ulong(src) * 256ul + tid];
        if (tid == 0) meta[n] = meta[src];
      }
      ++n;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  if (p.heat_decay < 1.0f && old_count > 0u) {
    for (uint i = tid; i < old_count; i += 256u) meta[i].heat *= p.heat_decay;
    threadgroup_barrier(mem_flags::mem_device);
  }

  for (uint i = old_count; i < n; ++i) {
    const float ki = float(keys[ulong(i) * 256ul + tid]);
    const float ki_inv = meta[i].k_norm_inv;
    float best_sim = -2.0f;
    uint best_t = 0u;
    uint empty_t = 0xffffffffu;
    for (uint t = 0; t < SPLASH_SGF_TOPIC_COUNT; ++t) {
      if (t_counts[t] == 0u) {
        if (empty_t == 0xffffffffu) empty_t = t;
        continue;
      }
      const float dot_t = sgf::tg_sum_256(ki * float(topics[ulong(t) * 256ul + tid]), red, lane, sg);
      const float sim = dot_t * ki_inv;
      if (sim > best_sim) {
        best_sim = sim;
        best_t = t;
      }
    }
    if (empty_t != 0xffffffffu && best_sim < 0.70f) {
      best_t = empty_t;
      topics[ulong(best_t) * 256ul + tid] = half(ki * ki_inv);
      if (tid == 0) t_counts[best_t] = 1u;
    } else {
      const float ema = p.topic_ema;
      const float updated = (1.0f - ema) * float(topics[ulong(best_t) * 256ul + tid]) + ema * (ki * ki_inv);
      const float nsq = sgf::tg_sum_256(updated * updated, red, lane, sg);
      topics[ulong(best_t) * 256ul + tid] = half(updated * (nsq > 1e-12f ? rsqrt(nsq) : 1.0f));
      if (tid == 0) t_counts[best_t] += 1u;
    }
    if (tid == 0) meta[i].topic = best_t;
    threadgroup_barrier(mem_flags::mem_device);
  }

  if (tid == 0) {
    head_states[lh].count = n;
    head_states[lh].absorbed_total += (n - old_count);
    head_states[lh].nn_valid_count = 0u;
  }
}

// --- 2b. Massively parallel exact nearest-neighbor finder: 1 TG per (well i, kv_head, layer) ---
// Grid: (max_wells, kv_heads, layers) x 256 threads -> saturates all 32 M1 Max cores simultaneously!
kernel void sgf_build_nn_d256(device const half *wells_k [[buffer(0)]],
                              device const SplashSgfWellMeta *wells_meta [[buffer(1)]],
                              device uint *nn_idx [[buffer(2)]],
                              device float *nn_cost [[buffer(3)]],
                              device const SplashSgfHeadState *head_states [[buffer(4)]],
                              constant SplashSgfMergeParams &p [[buffer(5)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint i = group.x;
  const uint kv_head = group.y;
  const uint layer = group.z;
  if (kv_head >= p.kv_heads || layer >= p.layers || tid >= 256u) return;

  const uint lh = layer * p.kv_heads + kv_head;
  const uint n = head_states[lh].count;
  if (n <= p.budget || i >= n) return;

  const ulong bank_base = ulong(lh) * p.max_wells;
  device const half *keys = wells_k + bank_base * 256ul;
  device const SplashSgfWellMeta *meta = wells_meta + bank_base;

  threadgroup half k_cur[256];
  threadgroup float sg_best_c[8];
  threadgroup uint sg_best_i[8];

  k_cur[tid] = keys[ulong(i) * 256ul + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float bc;
  uint bj;
  sgf::find_best_neighbor_range(i, 0u, n, meta[i], k_cur, keys, meta, p, sg, lane, sg_best_c, sg_best_i, bc, bj);
  if (tid == 0) {
    nn_cost[bank_base + i] = bc;
    nn_idx[bank_base + i] = bj;
  }
}

// --- 2c. Reciprocal-NN batch merge + exact final cleanup (1 TG per head) ---
// Merges all disjoint lowest-cost mutual nearest-neighbor pairs in parallel per pass!
// When p.pad0 != 0 (final pass), runs exact fallback merging until count <= budget.
kernel void sgf_merge_batch_d256(device half *wells_k [[buffer(0)]],
                                 device half *wells_v [[buffer(1)]],
                                 device SplashSgfWellMeta *wells_meta [[buffer(2)]],
                                 device uint *nn_idx [[buffer(3)]],
                                 device float *nn_cost [[buffer(4)]],
                                 device uint *dirty_flags [[buffer(5)]],
                                 device SplashSgfHeadState *head_states [[buffer(6)]],
                                 constant SplashSgfMergeParams &p [[buffer(7)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint kv_head = group.x;
  const uint layer = group.y;
  if (kv_head >= p.kv_heads || layer >= p.layers || tid >= 256u) return;

  const uint lh = layer * p.kv_heads + kv_head;
  uint n = head_states[lh].count;
  if (n <= p.budget || n <= 1u) return;

  const ulong bank_base = ulong(lh) * p.max_wells;
  device half *keys = wells_k + bank_base * 256ul;
  device half *vals = wells_v + bank_base * 256ul;
  device SplashSgfWellMeta *meta = wells_meta + bank_base;
  device uint *nn_i = nn_idx + bank_base;
  device float *nn_c = nn_cost + bank_base;
  device uint *dirty = dirty_flags + bank_base;

  threadgroup half k_cur[256];
  threadgroup float red[8];
  threadgroup float sg_best_c[8];
  threadgroup uint sg_best_i[8];
  threadgroup uint pair_a[1024];
  threadgroup uint pair_b[1024];
  threadgroup uint shared_scalar[4];

  const bool final_pass = (p.pad0 != 0u);
  const uint need = n - p.budget;

  // Step 1: Find global minimum nn_cost across [0, n) and clear dirty flags in parallel.
  float local_min = INFINITY;
  uint local_min_i = 0u;
  for (uint i = tid; i < n; i += 256u) {
    dirty[i] = 0u;
    const float c = nn_c[i];
    if (c < local_min || (c == local_min && i < local_min_i)) {
      local_min = c;
      local_min_i = i;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint off = 16u; off > 0u; off >>= 1u) {
    const float oc = simd_shuffle_xor(local_min, off);
    const uint oi = simd_shuffle_xor(local_min_i, off);
    if (oc < local_min || (oc == local_min && oi < local_min_i)) {
      local_min = oc;
      local_min_i = oi;
    }
  }
  if (lane == 0) {
    sg_best_c[sg] = local_min;
    sg_best_i[sg] = local_min_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float bc = INFINITY;
    uint bi = 0u;
#pragma unroll
    for (uint g = 0; g < 8; ++g) {
      if (sg_best_c[g] < bc || (sg_best_c[g] == bc && sg_best_i[g] < bi)) {
        bc = sg_best_c[g];
        bi = sg_best_i[g];
      }
    }
    shared_scalar[0] = bi;
    uint pc_local = 0u;

    // Collect strictly vertex-disjoint pairs in priority order:
    //   1) Reciprocal (mutual) nearest-neighbor pairs: nn[i]==j && nn[j]==i
    //   2) Directed + star-sibling pairs (when many new tokens point to the same heavy well,
    //      pair siblings targeting the same cluster so every round halves excess without falling
    //      into the serial fallback, while still protecting high-cost outlier needles!).
    // `dirty[k]` bit 0 = vertex claimed/waiting; bits 1..31 = (waiter_idx + 1) parked on target k.
    const float cost_cap = (need >= 64u) ? max(bc * 3.0f + 0.05f, 0.25f) : (bc * 1.25f + 1e-4f);
    const uint max_pairs = min(need, 1024u);
    for (uint i = 0; i < n && pc_local < max_pairs; ++i) {
      const uint j = nn_i[i];
      if (j > i && j < n && nn_i[j] == i && nn_c[i] <= cost_cap) {
        pair_a[pc_local] = i;
        pair_b[pc_local] = j;
        ++pc_local;
        dirty[i] |= 1u;
        dirty[j] |= 1u;
      }
    }
    if (need >= 32u && pc_local < max_pairs) {
      const float tier_caps[3] = {
          cost_cap,
          max(bc * 6.0f + 0.20f, 0.65f),
          max(bc * 12.0f + 0.50f, 1.25f),
      };
      const uint tier_count = (need >= 128u) ? 3u : 2u;
      for (uint tier = 0; tier < tier_count && pc_local < max_pairs; ++tier) {
        if (tier == 2u && pc_local * 2u >= max_pairs) break;
        const float cap = tier_caps[tier];
        for (uint i = 0; i < n && pc_local < max_pairs; ++i) {
          if ((dirty[i] & 1u) != 0u) continue;
          const uint j = nn_i[i];
          if (j >= n || j == i || nn_c[i] > cap) continue;
          if ((dirty[j] & 1u) == 0u) {
            pair_a[pc_local] = min(i, j);
            pair_b[pc_local] = max(i, j);
            ++pc_local;
            dirty[i] |= 1u;
            dirty[j] |= 1u;
          } else {
            const uint w_plus_1 = (dirty[j] >> 1u);
            if (w_plus_1 == 0u) {
              dirty[i] |= 1u;
              dirty[j] = (dirty[j] & 1u) | ((i + 1u) << 1u);
            } else {
              const uint w = w_plus_1 - 1u;
              pair_a[pc_local] = min(w, i);
              pair_b[pc_local] = max(w, i);
              ++pc_local;
              dirty[j] &= 1u;
              dirty[i] |= 1u;
            }
          }
        }
      }
    }
    // Always merge at least the global minimum pair if no pair met the cap.
    if (pc_local == 0u) {
      uint bj = nn_i[bi];
      if (bj >= n || bj == bi) bj = (bi == 0u) ? 1u : 0u;
      pair_a[0] = min(bi, bj);
      pair_b[0] = max(bi, bj);
      pc_local = 1u;
    }
    shared_scalar[3] = pc_local;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: Merge all selected disjoint pairs!
  const uint pc = shared_scalar[3];
  for (uint m = 0; m < pc; ++m) {
    sgf::merge_pair_256(pair_a[m], pair_b[m], keys, vals, meta, p, red, tid, lane, sg);
  }
  threadgroup_barrier(mem_flags::mem_device);

  // Step 3: Compact live wells (mass > 0) in-place.
  uint new_n = 0u;
  for (uint src = 0; src < n; ++src) {
    if (meta[src].mass > 0.0f) {
      if (src != new_n) {
        keys[ulong(new_n) * 256ul + tid] = keys[ulong(src) * 256ul + tid];
        vals[ulong(new_n) * 256ul + tid] = vals[ulong(src) * 256ul + tid];
        if (tid == 0) meta[new_n] = meta[src];
      }
      ++new_n;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  uint total_merges = pc;
  n = new_n;

  // Step 4: On the final pass, finish any remaining merges (if n > budget) via exact incremental NN.
  if (final_pass && n > p.budget && n > 1u) {
    // Recompute NN once for the remaining small delta.
    for (uint i = 0; i < n; ++i) {
      k_cur[tid] = keys[ulong(i) * 256ul + tid];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float bc;
      uint bj;
      sgf::find_best_neighbor_range(i, 0u, n, meta[i], k_cur, keys, meta, p, sg, lane, sg_best_c, sg_best_i, bc, bj);
      if (tid == 0) {
        nn_c[i] = bc;
        nn_i[i] = bj;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);

    while (n > p.budget && n > 1u) {
      float lc = INFINITY;
      uint li = 0u;
      for (uint i = tid; i < n; i += 256u) {
        const float c = nn_c[i];
        if (c < lc || (c == lc && i < li)) {
          lc = c;
          li = i;
        }
      }
      for (uint off = 16u; off > 0u; off >>= 1u) {
        const float oc = simd_shuffle_xor(lc, off);
        const uint oi = simd_shuffle_xor(li, off);
        if (oc < lc || (oc == lc && oi < li)) {
          lc = oc;
          li = oi;
        }
      }
      if (lane == 0) {
        sg_best_c[sg] = lc;
        sg_best_i[sg] = li;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        float bc = INFINITY;
        uint bi = 0u;
#pragma unroll
        for (uint g = 0; g < 8; ++g) {
          if (sg_best_c[g] < bc || (sg_best_c[g] == bc && sg_best_i[g] < bi)) {
            bc = sg_best_c[g];
            bi = sg_best_i[g];
          }
        }
        uint bj = nn_i[bi];
        if (bj >= n || bj == bi) bj = (bi == 0u) ? 1u : 0u;
        shared_scalar[0] = min(bi, bj);
        shared_scalar[1] = max(bi, bj);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint bi = shared_scalar[0];
      const uint bj = shared_scalar[1];
      sgf::merge_pair_256(bi, bj, keys, vals, meta, p, red, tid, lane, sg);
      k_cur[tid] = keys[ulong(bi) * 256ul + tid];

      const uint last = n - 1u;
      if (bj != last) {
        keys[ulong(bj) * 256ul + tid] = keys[ulong(last) * 256ul + tid];
        vals[ulong(bj) * 256ul + tid] = vals[ulong(last) * 256ul + tid];
        if (tid == 0) {
          meta[bj] = meta[last];
          nn_i[bj] = nn_i[last];
          nn_c[bj] = nn_c[last];
        }
      }
      --n;
      ++total_merges;
      threadgroup_barrier(mem_flags::mem_device);
      if (n <= p.budget || n <= 1u) break;

      // Compact dirty list in device dirty_flags[].
      if (tid == 0) shared_scalar[2] = 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = tid; k < n; k += 256u) {
        uint nb = nn_i[k];
        if (nb == last) {
          nb = bj;
          nn_i[k] = nb;
        }
        dirty[k] = (k == bi || nb == bi || nb == bj || nb >= n) ? 1u : 0u;
      }
      threadgroup_barrier(mem_flags::mem_device);

      const SplashSgfWellMeta m_merged = meta[bi];
      for (uint k = sg; k < n; k += 8u) {
        if (k == bi || dirty[k] != 0u) continue;
        const float d = sgf::simd_dot_256(k_cur, keys + ulong(k) * 256ul, lane);
        if (lane == 0) {
          const float c = sgf::merge_cost(d, meta[k], m_merged, p);
          if (c < nn_c[k]) {
            nn_c[k] = c;
            nn_i[k] = bi;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_device);

      for (uint k = 0; k < n; ++k) {
        if (dirty[k] == 0u) continue;
        k_cur[tid] = keys[ulong(k) * 256ul + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bc;
        uint bj_new;
        sgf::find_best_neighbor_range(k, 0u, n, meta[k], k_cur, keys, meta, p, sg, lane, sg_best_c, sg_best_i, bc,
                                       bj_new);
        if (tid == 0) {
          nn_c[k] = bc;
          nn_i[k] = bj_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      threadgroup_barrier(mem_flags::mem_device);
    }
  }

  if (tid == 0) {
    head_states[lh].count = n;
    head_states[lh].nn_valid_count = 0u;
    head_states[lh].merges_done += total_merges;
  }
}

// --- 3a. Plan read-position frame: parallel bitonic sort + exact §3.2 age-map spacing (1 TG per head) ---
kernel void sgf_plan_frame(device SplashSgfWellMeta *wells_meta [[buffer(0)]],
                           device const SplashSgfHeadState *head_states [[buffer(1)]],
                           device uint *order_scratch [[buffer(2)]],
                           device float *pos_scratch [[buffer(3)]],
                           device float *well_bias [[buffer(4)]],
                           constant SplashSgfMaterializeParams &p [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const uint kv_head = group.x;
  const uint layer = group.y;
  if (kv_head >= p.kv_heads || layer >= p.layers || tid >= 256u) return;

  const uint lh = layer * p.kv_heads + kv_head;
  const uint n = min(head_states[lh].count, p.gist_span);
  const ulong bank_base = ulong(lh) * p.max_wells;
  device SplashSgfWellMeta *meta_base = wells_meta + bank_base;
  device uint *order = order_scratch + bank_base;
  device float *pos = pos_scratch + bank_base;
  device float *bias = well_bias + ulong(lh) * p.bias_stride;

  for (uint s = tid; s < p.anchor_tokens && s < p.bias_stride; s += 256u) {
    bias[s] = 0.0f;
  }
  if (n == 0u) return;

  uint pow2 = 1u;
  while (pow2 < n) pow2 <<= 1u;
  for (uint i = tid; i < pow2; i += 256u) {
    order[i] = i;
    pos[i] = (i < n) ? meta_base[i].rep_pos : INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_device);

  for (uint k = 2u; k <= pow2; k <<= 1u) {
    for (uint j = k >> 1u; j > 0u; j >>= 1u) {
      for (uint idx = tid; idx < pow2; idx += 256u) {
        const uint ixj = idx ^ j;
        if (ixj > idx) {
          const bool asc = ((idx & k) == 0u);
          const float a = pos[idx];
          const float b = pos[ixj];
          const uint oa = order[idx];
          const uint ob = order[ixj];
          const bool do_swap = asc ? (a > b || (a == b && oa > ob)) : (a < b || (a == b && oa < ob));
          if (do_swap) {
            pos[idx] = b;
            pos[ixj] = a;
            order[idx] = ob;
            order[ixj] = oa;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_device);
    }
  }

  if (tid == 0) {
    const float p_old = pos[0];
    const float wb = float(p.window_plus_bridge);
    const float L = float(p.true_length);
    const float D = max(L - p_old - wb, 1.0f);
    const float g_far = float(p.anchor_tokens);
    const float g_near = float(p.anchor_tokens + p.gist_span - 1u);
    const float gap = min(1.0f, (g_near - g_far) / max(float(n - 1u), 1.0f));
    float running = -INFINITY;
    for (uint r = 0; r < n; ++r) {
      const float age = max(L - pos[r], wb);
      const float u = clamp((age - wb) / D, 0.0f, 1.0f);
      const float prov = g_near - u * (g_near - g_far);
      const float lo = g_far + float(r) * gap;
      const float hi = g_near - float(n - 1u - r) * gap;
      const float clamped = clamp(prov, lo, hi);
      running = max(running, clamped - float(r) * gap);
      const float x = running + float(r) * gap;
      pos[r] = x;
      meta_base[order[r]].frame_pos = x;
    }
  }
}

// --- 3b. Massively parallel frame writer: 1 TG per (gist_slot, kv_head, layer) ---
#define SGF_WRITE_FRAME_KERNEL(Name, KVHeads, HeadDim, RotaryPairs, CacheElement, ValuesTokenMajor)             \
  kernel void Name(device const half *wells_k [[buffer(0)]],                                                    \
                   device const half *wells_v [[buffer(1)]],                                                    \
                   device const SplashSgfWellMeta *wells_meta [[buffer(2)]],                                    \
                   device const SplashSgfHeadState *head_states [[buffer(3)]],                                  \
                   device const uint *order_scratch [[buffer(4)]],                                              \
                   device const float *pos_scratch [[buffer(5)]],                                               \
                   device const SplashKvPage *page_table [[buffer(6)]],                                         \
                   device const float *inv_freq [[buffer(7)]],                                                  \
                   device float *well_bias [[buffer(8)]],                                                       \
                   constant SplashSgfMaterializeParams &p [[buffer(9)]],                                        \
                   uint3 group [[threadgroup_position_in_grid]],                                                \
                   uint tid [[thread_index_in_threadgroup]],                                                    \
                   uint lane [[thread_index_in_simdgroup]],                                                     \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                                \
    threadgroup float k_pre_buf[HeadDim];                                                                       \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                                 \
    sgf::write_frame_impl<KVHeads, HeadDim, RotaryPairs, CacheElement, ValuesTokenMajor>(                       \
        wells_k, wells_v, wells_meta, head_states, order_scratch, pos_scratch, page_table, inv_freq, well_bias, \
        p, k_pre_buf, maxima, group, tid, lane, sg);                                                            \
  }

SGF_WRITE_FRAME_KERNEL(sgf_materialize_q8_kv2_vt, 2, 256, 32, int8_t, true)
SGF_WRITE_FRAME_KERNEL(sgf_materialize_bf16_kv2_vt, 2, 256, 32, bfloat, true)
SGF_WRITE_FRAME_KERNEL(sgf_materialize_q8_kv2_dm, 2, 256, 32, int8_t, false)
SGF_WRITE_FRAME_KERNEL(sgf_materialize_bf16_kv2_dm, 2, 256, 32, bfloat, false)
SGF_WRITE_FRAME_KERNEL(sgf_materialize_q8_kv4_dm, 4, 256, 32, int8_t, false)
SGF_WRITE_FRAME_KERNEL(sgf_materialize_bf16_kv4_dm, 4, 256, 32, bfloat, false)
#undef SGF_WRITE_FRAME_KERNEL

// --- 4. Shift / Re-rotate entry points ---
#define SGF_SHIFT_KERNEL(Name, KVHeads, HeadDim, RotaryPairs, CacheElement, ValuesTokenMajor)         \
  kernel void Name(device const SplashKvPage *src_page_table [[buffer(0)]],                           \
                   device const SplashKvPage *dst_page_table [[buffer(1)]],                           \
                   device const float *inv_freq [[buffer(2)]],                                        \
                   device float *well_bias [[buffer(3)]],                                             \
                   constant SplashSgfShiftParams &p [[buffer(4)]],                                    \
                   uint3 group [[threadgroup_position_in_grid]],                                      \
                   uint tid [[thread_index_in_threadgroup]],                                          \
                   uint lane [[thread_index_in_simdgroup]],                                           \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                      \
    threadgroup float k_buf[HeadDim];                                                                 \
    SPLASH_STORE_MAXIMA_##CacheElement(HeadDim)                                                       \
    sgf::shift_impl<KVHeads, HeadDim, RotaryPairs, CacheElement, ValuesTokenMajor>(                   \
        src_page_table, dst_page_table, inv_freq, well_bias, p, k_buf, maxima, group, tid, lane, sg); \
  }

SGF_SHIFT_KERNEL(sgf_shift_q8_kv2_vt, 2, 256, 32, int8_t, true)
SGF_SHIFT_KERNEL(sgf_shift_bf16_kv2_vt, 2, 256, 32, bfloat, true)
SGF_SHIFT_KERNEL(sgf_shift_q8_kv2_dm, 2, 256, 32, int8_t, false)
SGF_SHIFT_KERNEL(sgf_shift_bf16_kv2_dm, 2, 256, 32, bfloat, false)
SGF_SHIFT_KERNEL(sgf_shift_q8_kv4_dm, 4, 256, 32, int8_t, false)
SGF_SHIFT_KERNEL(sgf_shift_bf16_kv4_dm, 4, 256, 32, bfloat, false)
#undef SGF_SHIFT_KERNEL

// --- 5. Opt-in SGF Well-Bias Attention Split Kernels ---
#define SGF_WELLBIAS_SPARSE_SPLIT(Name, Heads, Group, CacheElement)                                      \
  kernel void Name(                                                                                      \
      device bfloat *queries [[buffer(0)]],                                                              \
      device float *partials [[buffer(1)]],                                                              \
      device float *statistics [[buffer(2)]],                                                            \
      device const SplashKvPage *page_table0 [[buffer(3)]],                                              \
      device const SplashKvPage *page_table1 [[buffer(4)]],                                              \
      device const SplashKvPage *page_table2 [[buffer(5)]],                                              \
      device const SplashKvPage *page_table3 [[buffer(6)]],                                              \
      device const SplashKvPage *page_table4 [[buffer(7)]],                                              \
      device const SplashKvPage *page_table5 [[buffer(8)]],                                              \
      device const SplashKvPage *page_table6 [[buffer(9)]],                                              \
      device const SplashKvPage *page_table7 [[buffer(10)]],                                             \
      device const SplashTreeRow *tree [[buffer(11)]],                                                   \
      device const SplashLaneRows *layout [[buffer(12)]],                                                \
      device const uint *lists [[buffer(13)]],                                                           \
      device const uint *counts [[buffer(14)]],                                                          \
      device const uint *row_masks [[buffer(15)]],                                                       \
      device const float *well_bias [[buffer(16)]],                                                      \
      constant SplashSgfAttentionParams &sgf_params [[buffer(17)]],                                      \
      uint3 group [[threadgroup_position_in_grid]],                                                      \
      uint sg [[simdgroup_index_in_threadgroup]],                                                        \
      uint simd_lane [[thread_index_in_simdgroup]]) {                                                    \
    constant SplashAttentionParams &params = sgf_params.base;                                            \
    threadgroup q8sgf::SparseScratch<CacheElement> scratch;                                              \
    const uint s = splash_attention_sequence_of_tile(params, group.y);                                   \
    constant SplashAttentionSequence &sequence = params.sequence[s];                                     \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s);                           \
    const uint kv_head = group.x % Heads, split = group.x / Heads;                                       \
    const uint tile_index = group.y - sequence.first_tile;                                               \
    const SplashAttentionTile tile =                                                                     \
        splash_attention_tile<Heads, Group, SPLASH_KV_HEAD_DIMENSION>(params, sequence, rows, kv_head,   \
                                                                      tile_index);                       \
    if (!tile.active || split >= tile.splits) return;                                                    \
    const uint list_count = sequence.block_stride                                                        \
                                ? min(counts[sequence.block_list + tile_index], sequence.block_stride)   \
                                : splash_sparse_history_blocks(tile.first_position, tile.active_rows);   \
    device const uint *list_entries =                                                                    \
        sequence.block_stride ? (lists + ulong(sequence.block_list + tile_index) * sequence.block_stride)\
                              : nullptr;                                                                 \
    q8sgf::sparse_tile<Heads, Group, CacheElement, false, true>(                                         \
        queries + tile.offset,                                                                           \
        SPLASH_LANE_BINDING(s, page_table0, page_table1, page_table2, page_table3, page_table4,          \
                            page_table5, page_table6, page_table7),                                      \
        params.kv, kv_head, tile.first_position, tile.active_rows, list_entries, list_count, nullptr,    \
        nullptr, tile.splits, split, partials, statistics, tile.first_slot + split, scratch,             \
        splash_attention_tree(params, sequence, rows, tree, tile.first_position),                        \
        params.trees && list_entries                                                                     \
            ? row_masks + rows.first + (tile.first_position - sequence.committed_tokens)                 \
            : nullptr,                                                                                   \
        sg, simd_lane, well_bias, sgf_params.bias_stride);                                               \
  }

SGF_WELLBIAS_SPARSE_SPLIT(attention_q8_sparse_sgf_wellbias_kv2_g8_vt, 2, 8, int8_t)
SGF_WELLBIAS_SPARSE_SPLIT(attention_bf16_sparse_sgf_wellbias_kv2_g8_vt, 2, 8, bfloat)
SGF_WELLBIAS_SPARSE_SPLIT(attention_q8_sparse_sgf_wellbias_kv2_g12_vt, 2, 12, int8_t)
SGF_WELLBIAS_SPARSE_SPLIT(attention_bf16_sparse_sgf_wellbias_kv2_g12_vt, 2, 12, bfloat)
#undef SGF_WELLBIAS_SPARSE_SPLIT
