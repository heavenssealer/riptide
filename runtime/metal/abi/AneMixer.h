#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define ANE_MIXER_PACK_THREADS 256u
#define ANE_MIXER_WEIGHT_TILE 32u
#define ANE_MIXER_WEIGHT_THREADS 128u
#define ANE_MIXER_ROW_SCALE_ROWS 4u
#define ANE_MIXER_ROW_SCALE_THREADS 128u
#define ANE_MIXER_UNPACK_THREADS 256u

struct AneMixerPackParams {
  uint32_t rows;
  uint32_t fn_rows;
  uint32_t width;
  uint32_t x_stride;
};

struct AneMixerRowScaleParams {
  uint32_t groups;
  uint32_t src_row_offset;
  uint32_t dst_col_offset;
  uint32_t out_rows;
  uint32_t format;
};

struct AneMixerStageWeightParams {
  uint32_t groups;
  uint32_t src_row_offset;
  uint32_t dst_col_offset;
  uint32_t out_rows;
  uint32_t w_stride;
  uint32_t format;
};

struct AneMixerUnpackParams {
  uint32_t rows;
  uint32_t cols;
  uint32_t src_stride;
  uint32_t dst_stride;
  uint32_t dst_col_offset;
};

struct AneMixerMergeOutParams {
  uint32_t rows;
  uint32_t gpu_cols;
  uint32_t ane_cols;
  uint32_t ane_stride;
  uint32_t dst_stride;
};
