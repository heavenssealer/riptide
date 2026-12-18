#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

#ifndef __METAL_VERSION__
namespace splash::metal {
#endif

// Fuses target token embedding [rows, hidden] and 4-stream target hidden
// [rows, streams * hidden] (either bf16 or fp32) into [rows * streams, 2 * hidden]
// bf16 input rows for blk.40.nextn.eh_proj.
struct MtpFuseParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  // 0: [enorm(e), hnorm(h_s)], 1: [hnorm(h_s), enorm(e)]
  uint32_t reverse_order;
};

// Packs eh_proj output bf16[rows * streams, hidden] into fp32[rows, streams * hidden]
// hyper-connection streams for blk.40.
struct MtpPackParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t reserved;
};

// Normalizes + rotates packed QKV rows [rows, QHeads * 2 * HeadDim + 2 * KHeads * HeadDim]
// for blk.40 QSA attention and writes rotated K + raw V into a circular BF16 KV ring.
struct MtpQkvParams {
  uint32_t rows;
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t rotary_pairs;
  uint32_t write_pos;
  uint32_t ring_capacity;
  uint32_t reserved;
};

// Causal GQA attention over the lane's private circular BF16 KV ring with
// fused sigmoid output gate read directly from packed QKV rows.
struct MtpAttnParams {
  uint32_t rows;
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t kv_len_before; // number of valid KV tokens in ring BEFORE these `rows` rows
  uint32_t write_pos;     // logical position of row 0 (ring slot = pos % ring_capacity)
  uint32_t ring_capacity;
  float scale;
};

// Copies accepted target rows from fp32[src_rows, width] streams into bf16 ring
// buffer [ring_capacity, width] according to the accepted path bitmask.
struct MtpCaptureParams {
  uint32_t width;
  uint32_t ring_write_pos;
  uint32_t ring_capacity;
  uint32_t path_mask; // bitmask of retained rows from row_first
  uint32_t row_first;
  uint32_t max_rows;
  uint32_t reserved0;
  uint32_t reserved1;
};

struct MtpArgmaxParams {
  uint32_t vocab_size;
  uint32_t shards;
  uint32_t reserved0;
  uint32_t reserved1;
};

// GPU-side capture after verify commit: reads retained_rows[lane] and lane_layout[lane]
// directly on GPU and appends accepted fp32 streams rows into bf16 hidden ring.
struct MtpVerifyCaptureParams {
  uint32_t width;
  uint32_t ring_write_pos;
  uint32_t ring_capacity;
  uint32_t lane;
  uint32_t max_rows;
  uint32_t reserved0;
  uint32_t reserved1;
  uint32_t reserved2;
};

// GPU-side capture of the trailing `count` rows of a prefill chunk into bf16 hidden ring.
struct MtpPrefillCaptureParams {
  uint32_t width;
  uint32_t src_row_first;
  uint32_t ring_write_pos;
  uint32_t ring_capacity;
  uint32_t count;
  uint32_t reserved0;
  uint32_t reserved1;
  uint32_t reserved2;
};

// Writes a 2-row single-lane MTP verify chain [anchor, mtp_out_token[0]] directly
// into DecodeArena's verify buffers on GPU (zero CPU-GPU synchronization).
struct MtpVerifyLayoutParams {
  uint32_t anchor_token;
  uint32_t draws_bytes;
  uint32_t reserved0;
  uint32_t reserved1;
};

#ifndef __METAL_VERSION__
} // namespace splash::metal
#endif
