#pragma once

// Host <-> Metal ABI for GPU-native Semantic Gravity Fields (SGF).
// All structs are standard-layout, fixed-size, and verified on both C++20 and Metal 4.0.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"
#include "metal/abi/PagedAttention.h"

#define SPLASH_SGF_MAX_LAYERS 32u
#define SPLASH_SGF_TOPIC_COUNT 16u
#define SPLASH_SGF_WELL_ACTIVE (1u << 0)
#define SPLASH_SGF_WELL_PINNED (1u << 1)

// Per-well metadata stored alongside pre-RoPE key/value centroids in GPU unified memory.
struct SplashSgfWellMeta {
  float mass;        // Accumulated merged token mass M >= 1.0 (0 = inactive/filtered)
  float rep_pos;     // Mass-weighted representative true token position p
  float heat;        // Activity / attention read heat (EMA)
  float k_norm_inv;  // 1 / ||k_pre||_2 cached for fast cosine similarity
  uint32_t topic;    // Online topic codebook cluster id [0 .. SPLASH_SGF_TOPIC_COUNT - 1]
  uint32_t flags;    // SPLASH_SGF_WELL_* bitmask
  float frame_pos;   // Continuous read-position frame coordinate x_i
  float pad;
};

static_assert(sizeof(SplashSgfWellMeta) == 32, "SplashSgfWellMeta must be 32 bytes");

// Per-(layer, kv_head) mutable well-bank state tracked entirely on GPU.
struct SplashSgfHeadState {
  uint32_t count;          // Active wells currently held in [0 .. count)
  uint32_t nn_valid_count; // Count for which nn_idx / nn_cost cache is valid
  uint32_t merges_done;    // Cumulative merge count for telemetry
  uint32_t absorbed_total; // Cumulative absorbed token count for telemetry
};

static_assert(sizeof(SplashSgfHeadState) == 16, "SplashSgfHeadState must be 16 bytes");

// Parameters for absorbing a contiguous run of tokens from paged KV into pre-RoPE wells.
struct SplashSgfAbsorbParams {
  uint32_t layers;          // Number of attention layers to absorb
  uint32_t kv_heads;        // KV heads per attention layer
  uint32_t max_wells;       // Capacity per (layer, kv_head) well bank
  uint32_t src_slot_begin;  // First logical slot in page_table to absorb
  uint32_t count;           // Number of consecutive tokens to absorb
  uint32_t stored_pos_begin;// RoPE position at which src_slot_begin was stored
  uint32_t true_pos_begin;  // True conversation token position of src_slot_begin
  float rope_scale;         // YaRN attention factor (1.0 without YaRN)
  uint32_t has_sink_mask;   // Nonzero if sink_mask buffer contains bit-per-token skip flags
  uint32_t pad0;
  SplashKvLayer kv_layers[SPLASH_SGF_MAX_LAYERS];
};

static_assert(sizeof(SplashSgfAbsorbParams) == 40 + 8 * SPLASH_SGF_MAX_LAYERS,
              "SplashSgfAbsorbParams size mismatch");

// Parameters for GPU nearest-neighbor cached well merging + online topic codebook update.
struct SplashSgfMergeParams {
  uint32_t layers;
  uint32_t kv_heads;
  uint32_t max_wells;
  uint32_t budget;          // Target maximum wells per (layer, kv_head)
  uint32_t absorbed_count;  // Number of candidate slots written by preceding absorb call
  uint32_t pad0;
  float alpha_mass;         // Heavy-well protection factor: 1 + alpha_mass * log(1 + min(Mi, Mj))
  float alpha_heat;         // Read-heat protection factor: 1 + alpha_heat * max(hi, hj)
  float alpha_topic;        // Cross-topic penalty: 1 + alpha_topic * (topic_i != topic_j)
  float sharpness_ratio;    // Ratio M_heavy / M_young above which young direction is protected
  float heat_decay;         // Per-merge-pass multiplicative heat decay (e.g. 0.98)
  float topic_ema;          // Online topic centroid EMA rate (e.g. 0.05)
};

static_assert(sizeof(SplashSgfMergeParams) == 48, "SplashSgfMergeParams size mismatch");

// Parameters for materializing sorted, age-mapped, frame-rotated gist wells into paged KV.
struct SplashSgfMaterializeParams {
  uint32_t layers;
  uint32_t kv_heads;
  uint32_t max_wells;
  uint32_t anchor_tokens;      // g_far = anchor_tokens
  uint32_t gist_span;          // Number of gist slots: [anchor_tokens, anchor_tokens + gist_span)
  uint32_t window_plus_bridge; // Exact window + bridge span for normalized age denominator
  uint32_t true_length;        // True conversation length L
  uint32_t bias_stride;        // Per-(layer, kv_head) stride in well_bias buffer
  float rope_scale;            // YaRN attention factor
  float mass_bias_scale;       // Multiplier for log(mass) attention logit bias (1.0 = exact)
  SplashKvLayer kv_layers[SPLASH_SGF_MAX_LAYERS];
};

static_assert(sizeof(SplashSgfMaterializeParams) == 40 + 8 * SPLASH_SGF_MAX_LAYERS,
              "SplashSgfMaterializeParams size mismatch");

// Parameters for shifting/re-rotating exact KV slots (window or recalled pool) on GPU.
struct SplashSgfShiftParams {
  uint32_t layers;
  uint32_t kv_heads;
  uint32_t src_slot_begin;
  uint32_t dst_slot_begin;
  uint32_t count;
  int32_t rope_delta;       // Exact delta (dst_rope_pos - src_rope_pos)
  float rope_scale;
  uint32_t clear_bias;      // Nonzero to zero well_bias for [dst_slot_begin, dst_slot_begin + count)
  uint32_t bias_stride;
  uint32_t pad0;
  SplashKvLayer src_layers[SPLASH_SGF_MAX_LAYERS];
  SplashKvLayer dst_layers[SPLASH_SGF_MAX_LAYERS];
};

static_assert(sizeof(SplashSgfShiftParams) == 40 + 16 * SPLASH_SGF_MAX_LAYERS,
              "SplashSgfShiftParams size mismatch");

// Attention params wrapper for SGF well-bias sparse/dense split kernel (leaves SplashAttentionParams untouched).
struct SplashSgfAttentionParams {
  SplashAttentionParams base;
  uint32_t bias_stride;
  uint32_t pad;
};

static_assert(sizeof(SplashSgfAttentionParams) == sizeof(SplashAttentionParams) + 8,
              "SplashSgfAttentionParams size mismatch");
