/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 */

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <optional>
#include <type_traits>

#include "../../torch_utils.h"
#include "core/cuda_compat.h"

namespace {

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kKernelWidth = 4;
constexpr int kConvStateWidth = kKernelWidth - 1;
constexpr int kMaxQueryLen = 8;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

// Plain T=1 decode: 32 V-rows per chunk (4 chunks, 4 rows/warp).
// Static SMEM: ~34.6 KiB (FP32 state) / ~18.6 KiB (BF16 state).
constexpr int kT1ChunkV = 32;
constexpr int kT1NumChunks = kDimV / kT1ChunkV;
constexpr int kT1RowsPerWarp = kT1ChunkV / kWarps;

// Multi-token MTP/RecoverSSM decode (1 <= qlen <= 8): 16 V-rows per chunk
// (8 chunks, 2 rows/warp). Static SMEM: ~34.3 KiB (FP32) / ~26.3 KiB (BF16),
// comfortably under the 48 KiB default static SMEM limit for 2+ CTAs/SM on
// SM90/SM10x/SM12x.
constexpr int kMtpChunkV = 16;
constexpr int kMtpNumChunks = kDimV / kMtpChunkV;
constexpr int kMtpRowsPerWarp = kMtpChunkV / kWarps;

constexpr float kDefaultScale = 0.08838834764831845f;  // 1 / sqrt(128)

struct KdaT1Strides {
  int64_t x_row;
  int64_t g_row;
  int64_t beta_row;
  int64_t onorm_row;
  int64_t out_row;
  int64_t conv_slot;
  int64_t conv_channel;
  int64_t conv_tap;
  int64_t state_slot;
  int64_t state_indices_row;
};

struct KdaMtpStrides {
  int64_t x_row;
  int64_t g_row;
  int64_t beta_row;
  int64_t onorm_row;
  int64_t out_row;
  int64_t conv_slot;
  int64_t conv_channel;
  int64_t conv_tap;
  int64_t state_slot;
  int64_t si_row;
  int64_t si_col;
  int64_t qsl_row;
  int64_t accepted_row;
  int64_t corr_row;
  int64_t corr_head;
  int64_t corr_pos;
  int64_t kg_row;
  int64_t kg_head;
  int64_t kg_pos;
};

__device__ __forceinline__ __nv_bfloat16 bf16_store(float value) {
  return __float2bfloat16(value);
}

__device__ __forceinline__ float sigmoid_fast(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_fast(float x) {
  return x * sigmoid_fast(x);
}

__device__ __forceinline__ float softplus_fast(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

struct Sum2 {
  float x;
  float y;
};

__device__ __forceinline__ Sum2 warp_reduce_sum_pair(float x, float y) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
    y += __shfl_xor_sync(0xffffffffu, y, offset);
  }
  return {x, y};
}

template <int kReduceWarps>
__device__ __forceinline__ float block_reduce_sum_active_for(float value,
                                                             float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  float warp_total = 0.0f;
  if (warp < kReduceWarps) {
    warp_total = warp_reduce_sum(value);
  }
  if (lane == 0 && warp < kReduceWarps) {
    scratch[warp] = warp_total;
  }
  __syncthreads();

  if (warp == 0) {
    float block_total = lane < kReduceWarps ? scratch[lane] : 0.0f;
    block_total = warp_reduce_sum(block_total);
    if (lane == 0) {
      scratch[0] = block_total;
    }
  }
  __syncthreads();
  return scratch[0];
}

template <int kReduceWarps>
__device__ __forceinline__ Sum2 block_reduce_sum2_active_for(float x, float y,
                                                             float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  float warp_x = 0.0f;
  float warp_y = 0.0f;
  if (warp < kReduceWarps) {
    warp_x = warp_reduce_sum(x);
    warp_y = warp_reduce_sum(y);
  }
  if (lane == 0 && warp < kReduceWarps) {
    scratch[warp] = warp_x;
    scratch[kReduceWarps + warp] = warp_y;
  }
  __syncthreads();

  if (warp == 0) {
    float block_x = lane < kReduceWarps ? scratch[lane] : 0.0f;
    float block_y = lane < kReduceWarps ? scratch[kReduceWarps + lane] : 0.0f;
    block_x = warp_reduce_sum(block_x);
    block_y = warp_reduce_sum(block_y);
    __syncwarp();
    if (lane == 0) {
      scratch[0] = block_x;
      scratch[1] = block_y;
    }
  }
  __syncthreads();
  return {scratch[0], scratch[1]};
}

template <typename T>
__device__ __forceinline__ void cp_async_cg_16b(T* smem_ptr,
                                                const T* gmem_ptr) {
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_group_1() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

template <typename StateT, int ChunkV>
__device__ __forceinline__ void cp_async_state_chunk(StateT* s_state,
                                                     const StateT* state_head,
                                                     int chunk) {
  constexpr int kElemsPerCopy = 16 / static_cast<int>(sizeof(StateT));
  constexpr int kCopiesPerChunk = ChunkV * kDimK / kElemsPerCopy;
  const int stage = chunk & 1;
  StateT* const dst_base = s_state + stage * ChunkV * kDimK;
  const StateT* const src_base = state_head + chunk * ChunkV * kDimK;
#pragma unroll
  for (int copy = threadIdx.x; copy < kCopiesPerChunk; copy += kThreads) {
    const int elem = copy * kElemsPerCopy;
    cp_async_cg_16b(dst_base + elem, src_base + elem);
  }
  cp_async_commit();
}

template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* ptr);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4
load_state4<__nv_bfloat16>(const __nv_bfloat16* ptr) {
  const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(ptr);
  const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(ptr + 2);
  return make_float4(__bfloat162float(lo.x), __bfloat162float(lo.y),
                     __bfloat162float(hi.x), __bfloat162float(hi.y));
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* ptr, float4 value);

template <>
__device__ __forceinline__ void store_state4<float>(float* ptr, float4 value) {
  *reinterpret_cast<float4*>(ptr) = value;
}

template <>
__device__ __forceinline__ void store_state4<__nv_bfloat16>(__nv_bfloat16* ptr,
                                                            float4 value) {
  *reinterpret_cast<__nv_bfloat162*>(ptr) =
      __floats2bfloat162_rn(value.x, value.y);
  *reinterpret_cast<__nv_bfloat162*>(ptr + 2) =
      __floats2bfloat162_rn(value.z, value.w);
}

template <bool kConvStateIsDS>
__device__ __forceinline__ int64_t conv_state_index(int channel, int tap,
                                                    int64_t cs_channel_stride,
                                                    int64_t cs_tap_stride) {
  if constexpr (kConvStateIsDS) {
    return static_cast<int64_t>(channel) * cs_channel_stride + tap;
  } else {
    return static_cast<int64_t>(channel) +
           static_cast<int64_t>(tap) * cs_tap_stride;
  }
}

template <typename StateT, bool kApplyOnorm, bool kUseLowerBound,
          bool kConvStateIsDS>
__global__ __launch_bounds__(kThreads, 2) void kda_decode_t1_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v, const float* __restrict__ w_q_t,
    const float* __restrict__ w_k_t, const float* __restrict__ w_v_t,
    const float* __restrict__ bias_q, const float* __restrict__ bias_k,
    const float* __restrict__ bias_v, __nv_bfloat16* __restrict__ cs_q,
    __nv_bfloat16* __restrict__ cs_k, __nv_bfloat16* __restrict__ cs_v,
    const float* __restrict__ a_log, const __nv_bfloat16* __restrict__ g,
    const float* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ beta,
    const __nv_bfloat16* __restrict__ onorm_g,
    const float* __restrict__ onorm_weight,
    const int* __restrict__ ssm_state_indices, StateT* __restrict__ state,
    __nv_bfloat16* __restrict__ out, int H, float lower_bound, float scale,
    float onorm_eps, KdaT1Strides strides) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int i_n = blockIdx.x;
  const int i_h = blockIdx.y;

  const int slot =
      ssm_state_indices[static_cast<int64_t>(i_n) * strides.state_indices_row];
  const int64_t out_head_offset = static_cast<int64_t>(i_n) * strides.out_row +
                                  static_cast<int64_t>(i_h) * kDimV;

  // Slot <= 0 marks NULL_BLOCK_ID (CUDA-graph padding): zero output and leave
  // both conv_state and recurrent state untouched.
  if (slot <= 0) {
    if (tid < kDimV) {
      out[out_head_offset + tid] = bf16_store(0.0f);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const int local_dim = H * kDimK;
  const int h_off = i_h * kDimK;
  StateT* const state_for_head =
      state + static_cast<int64_t>(slot) * strides.state_slot +
      static_cast<int64_t>(i_h) * kDimV * kDimK;
  const int64_t conv_slot_offset =
      static_cast<int64_t>(slot) * strides.conv_slot;
  __nv_bfloat16* const cs_q_for_slot = cs_q + conv_slot_offset;
  __nv_bfloat16* const cs_k_for_slot = cs_k + conv_slot_offset;
  __nv_bfloat16* const cs_v_for_slot = cs_v + conv_slot_offset;

  alignas(16) __shared__ StateT s_state[2][kT1ChunkV][kDimK];
  alignas(16) __shared__ float s_q[kDimK];
  alignas(16) __shared__ float s_k[kDimK];
  alignas(16) __shared__ float s_decay[kDimK];
  alignas(16) __shared__ float s_v[kDimV];
  alignas(16) __shared__ float s_o[kDimV];
  __shared__ float s_reduce[16];
  __shared__ float s_beta;

  float pre_onorm_gate = 0.0f;
  float pre_onorm_weight = 0.0f;

  cp_async_state_chunk<StateT, kT1ChunkV>(&s_state[0][0][0], state_for_head, 0);

  if (tid < kDimK) {
    const int k = tid;
    const int hk = h_off + k;
    const int64_t xq_idx = static_cast<int64_t>(i_n) * strides.x_row + hk;
    const float exp_a =
        __shfl_sync(0xffffffffu, lane == 0 ? __expf(a_log[i_h]) : 0.0f, 0);

    const int64_t idx0 = conv_state_index<kConvStateIsDS>(
        hk, 0, strides.conv_channel, strides.conv_tap);
    const int64_t idx1 = conv_state_index<kConvStateIsDS>(
        hk, 1, strides.conv_channel, strides.conv_tap);
    const int64_t idx2 = conv_state_index<kConvStateIsDS>(
        hk, 2, strides.conv_channel, strides.conv_tap);

    const __nv_bfloat16 q_s0 = cs_q_for_slot[idx0];
    const __nv_bfloat16 q_s1 = cs_q_for_slot[idx1];
    const __nv_bfloat16 q_s2 = cs_q_for_slot[idx2];
    const __nv_bfloat16 q_new = x_q[xq_idx];

    const __nv_bfloat16 k_s0 = cs_k_for_slot[idx0];
    const __nv_bfloat16 k_s1 = cs_k_for_slot[idx1];
    const __nv_bfloat16 k_s2 = cs_k_for_slot[idx2];
    const __nv_bfloat16 k_new = x_k[xq_idx];

    float q_acc = bias_q == nullptr ? 0.0f : bias_q[hk];
    float k_acc = bias_k == nullptr ? 0.0f : bias_k[hk];
    q_acc += __bfloat162float(q_s0) * w_q_t[hk];
    q_acc += __bfloat162float(q_s1) * w_q_t[local_dim + hk];
    q_acc += __bfloat162float(q_s2) * w_q_t[2 * local_dim + hk];
    q_acc += __bfloat162float(q_new) * w_q_t[3 * local_dim + hk];

    k_acc += __bfloat162float(k_s0) * w_k_t[hk];
    k_acc += __bfloat162float(k_s1) * w_k_t[local_dim + hk];
    k_acc += __bfloat162float(k_s2) * w_k_t[2 * local_dim + hk];
    k_acc += __bfloat162float(k_new) * w_k_t[3 * local_dim + hk];

    cs_q_for_slot[idx0] = q_s1;
    cs_q_for_slot[idx1] = q_s2;
    cs_q_for_slot[idx2] = q_new;
    cs_k_for_slot[idx0] = k_s1;
    cs_k_for_slot[idx1] = k_s2;
    cs_k_for_slot[idx2] = k_new;

    s_q[k] = silu_fast(q_acc);
    s_k[k] = silu_fast(k_acc);

    const int64_t gate_idx = static_cast<int64_t>(i_n) * strides.g_row + hk;
    const float g_raw = __bfloat162float(g[gate_idx]) + dt_bias[hk];
    if constexpr (kUseLowerBound) {
      s_decay[k] = __expf(lower_bound * sigmoid_fast(exp_a * g_raw));
    } else {
      s_decay[k] = __expf(-exp_a * softplus_fast(g_raw));
    }
  } else {
    const int v = tid - kDimK;
    const int hvv = h_off + v;
    const int64_t xv_idx = static_cast<int64_t>(i_n) * strides.x_row + hvv;

    const int64_t idx0 = conv_state_index<kConvStateIsDS>(
        hvv, 0, strides.conv_channel, strides.conv_tap);
    const int64_t idx1 = conv_state_index<kConvStateIsDS>(
        hvv, 1, strides.conv_channel, strides.conv_tap);
    const int64_t idx2 = conv_state_index<kConvStateIsDS>(
        hvv, 2, strides.conv_channel, strides.conv_tap);

    const __nv_bfloat16 v_s0 = cs_v_for_slot[idx0];
    const __nv_bfloat16 v_s1 = cs_v_for_slot[idx1];
    const __nv_bfloat16 v_s2 = cs_v_for_slot[idx2];
    const __nv_bfloat16 v_new = x_v[xv_idx];

    float v_acc = bias_v == nullptr ? 0.0f : bias_v[hvv];
    v_acc += __bfloat162float(v_s0) * w_v_t[hvv];
    v_acc += __bfloat162float(v_s1) * w_v_t[local_dim + hvv];
    v_acc += __bfloat162float(v_s2) * w_v_t[2 * local_dim + hvv];
    v_acc += __bfloat162float(v_new) * w_v_t[3 * local_dim + hvv];

    cs_v_for_slot[idx0] = v_s1;
    cs_v_for_slot[idx1] = v_s2;
    cs_v_for_slot[idx2] = v_new;

    s_v[v] = silu_fast(v_acc);

    if constexpr (kApplyOnorm) {
      const int64_t gate_idx =
          static_cast<int64_t>(i_n) * strides.onorm_row + hvv;
      pre_onorm_gate = sigmoid_fast(__bfloat162float(onorm_g[gate_idx]));
      pre_onorm_weight = onorm_weight[v];
    }
    if (v == 0) {
      const float beta_raw = __bfloat162float(
          beta[static_cast<int64_t>(i_n) * strides.beta_row + i_h]);
      s_beta = sigmoid_fast(beta_raw);
    }
  }
  __syncthreads();

  if constexpr (kT1NumChunks > 1) {
    cp_async_state_chunk<StateT, kT1ChunkV>(&s_state[0][0][0], state_for_head,
                                            1);
  }

  const float q_sq = tid < kDimK ? s_q[tid] * s_q[tid] : 0.0f;
  const float k_sq = tid < kDimK ? s_k[tid] * s_k[tid] : 0.0f;
  const Sum2 qk_sum =
      block_reduce_sum2_active_for<kDimK / 32>(q_sq, k_sq, s_reduce);
  if (tid < kDimK) {
    s_q[tid] *= rsqrtf(qk_sum.x + 1.0e-6f) * scale;
    s_k[tid] *= rsqrtf(qk_sum.y + 1.0e-6f);
  }
  __syncthreads();

  const int k_base = lane * 4;
  const float4 q4 = *reinterpret_cast<const float4*>(s_q + k_base);
  const float4 k4 = *reinterpret_cast<const float4*>(s_k + k_base);
  const float4 decay4 = *reinterpret_cast<const float4*>(s_decay + k_base);
  const float r_q[4] = {q4.x, q4.y, q4.z, q4.w};
  const float r_k[4] = {k4.x, k4.y, k4.z, k4.w};
  const float r_decay[4] = {decay4.x, decay4.y, decay4.z, decay4.w};
  const float beta_val = s_beta;

#pragma unroll
  for (int chunk = 0; chunk < kT1NumChunks; ++chunk) {
    if (chunk + 1 < kT1NumChunks) {
      cp_async_wait_group_1();
    } else {
      cp_async_wait_all();
    }
    __syncthreads();

    float h[kT1RowsPerWarp][4];
#pragma unroll
    for (int row = 0; row < kT1RowsPerWarp; ++row) {
      const int v_row = warp + row * kWarps;
      const float4 raw_h = load_state4(&s_state[chunk & 1][v_row][k_base]);
      h[row][0] = raw_h.x;
      h[row][1] = raw_h.y;
      h[row][2] = raw_h.z;
      h[row][3] = raw_h.w;
    }

    if (chunk + 2 < kT1NumChunks) {
      __syncthreads();
      cp_async_state_chunk<StateT, kT1ChunkV>(&s_state[0][0][0], state_for_head,
                                              chunk + 2);
    }

#pragma unroll
    for (int row = 0; row < kT1RowsPerWarp; row += 2) {
      const int v0 = chunk * kT1ChunkV + warp + row * kWarps;
      const int v1 = chunk * kT1ChunkV + warp + (row + 1) * kWarps;

      const float ha0 = h[row][0] * r_decay[0];
      const float ha1 = h[row][1] * r_decay[1];
      const float ha2 = h[row][2] * r_decay[2];
      const float ha3 = h[row][3] * r_decay[3];
      const float hb0 = h[row + 1][0] * r_decay[0];
      const float hb1 = h[row + 1][1] * r_decay[1];
      const float hb2 = h[row + 1][2] * r_decay[2];
      const float hb3 = h[row + 1][3] * r_decay[3];

      const float dot_hk_a =
          ha0 * r_k[0] + ha1 * r_k[1] + ha2 * r_k[2] + ha3 * r_k[3];
      const float dot_hk_b =
          hb0 * r_k[0] + hb1 * r_k[1] + hb2 * r_k[2] + hb3 * r_k[3];
      const Sum2 dot_hk = warp_reduce_sum_pair(dot_hk_a, dot_hk_b);

      const float u0 = (s_v[v0] - dot_hk.x) * beta_val;
      const float u1 = (s_v[v1] - dot_hk.y) * beta_val;

      const float na0 = ha0 + r_k[0] * u0;
      const float na1 = ha1 + r_k[1] * u0;
      const float na2 = ha2 + r_k[2] * u0;
      const float na3 = ha3 + r_k[3] * u0;
      const float nb0 = hb0 + r_k[0] * u1;
      const float nb1 = hb1 + r_k[1] * u1;
      const float nb2 = hb2 + r_k[2] * u1;
      const float nb3 = hb3 + r_k[3] * u1;

      store_state4(state_for_head + v0 * kDimK + k_base,
                   make_float4(na0, na1, na2, na3));
      store_state4(state_for_head + v1 * kDimK + k_base,
                   make_float4(nb0, nb1, nb2, nb3));

      const float dot_hq_a =
          na0 * r_q[0] + na1 * r_q[1] + na2 * r_q[2] + na3 * r_q[3];
      const float dot_hq_b =
          nb0 * r_q[0] + nb1 * r_q[1] + nb2 * r_q[2] + nb3 * r_q[3];
      const Sum2 dot_hq = warp_reduce_sum_pair(dot_hq_a, dot_hq_b);
      if (lane == 0) {
        s_o[v0] = dot_hq.x;
        s_o[v1] = dot_hq.y;
      }
    }
  }
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  if constexpr (kApplyOnorm) {
    const float raw_o = tid < kDimV ? s_o[tid] : 0.0f;
    const float sumsq =
        block_reduce_sum_active_for<kDimV / 32>(raw_o * raw_o, s_reduce);
    if (tid >= kDimK) {
      const int v = tid - kDimK;
      const float rstd = rsqrtf(sumsq / static_cast<float>(kDimV) + onorm_eps);
      out[out_head_offset + v] =
          bf16_store(s_o[v] * rstd * pre_onorm_weight * pre_onorm_gate);
    }
  } else {
    if (tid < kDimV) {
      out[out_head_offset + tid] = bf16_store(s_o[tid]);
    }
  }
}

struct DeferredKdaSmem {
  alignas(16) float prev_k[kMaxQueryLen][kDimK];
  alignas(16) float prev_decay[kMaxQueryLen][kDimK];
  alignas(16) float prev_u[kMaxQueryLen][kDimV];
};

template <typename StateT, bool kApplyOnorm, bool kUseLowerBound,
          bool kConvStateIsDS, bool kIsRecoverSSM,
          bool kIsDeferredRecoverSSM = false>
__global__ __launch_bounds__(kThreads, 2) void kda_decode_mtp_kernel(
    const __nv_bfloat16* __restrict__ x_q,
    const __nv_bfloat16* __restrict__ x_k,
    const __nv_bfloat16* __restrict__ x_v, const float* __restrict__ w_q_t,
    const float* __restrict__ w_k_t, const float* __restrict__ w_v_t,
    const float* __restrict__ bias_q, const float* __restrict__ bias_k,
    const float* __restrict__ bias_v, __nv_bfloat16* __restrict__ cs_q,
    __nv_bfloat16* __restrict__ cs_k, __nv_bfloat16* __restrict__ cs_v,
    const float* __restrict__ a_log, const __nv_bfloat16* __restrict__ g,
    const float* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ beta,
    const __nv_bfloat16* __restrict__ onorm_g,
    const float* __restrict__ onorm_weight,
    const int* __restrict__ ssm_state_indices,
    const int* __restrict__ query_start_loc,
    const int* __restrict__ num_accepted_tokens, StateT* __restrict__ state,
    float* __restrict__ correction_cache, __nv_bfloat16* __restrict__ kg_cache,
    const int* __restrict__ record_indices,
    const int* __restrict__ pending_commits, __nv_bfloat16* __restrict__ out,
    int H, int state_indices_width, int conv_state_len, int max_query_len,
    float lower_bound, float scale, float onorm_eps, KdaMtpStrides strides) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int i_n = blockIdx.x;
  const int i_h = blockIdx.y;

  const int bos = query_start_loc[static_cast<int64_t>(i_n) * strides.qsl_row];
  const int eos =
      query_start_loc[static_cast<int64_t>(i_n + 1) * strides.qsl_row];
  const int qlen = eos - bos;
  if (qlen <= 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const int64_t si_base = static_cast<int64_t>(i_n) * strides.si_row;
  const int conv_slot = ssm_state_indices[si_base];
  int source_slot;
  if constexpr (kIsRecoverSSM) {
    source_slot = conv_slot;
  } else {
    const int accepted = num_accepted_tokens == nullptr
                             ? 1
                             : num_accepted_tokens[static_cast<int64_t>(i_n) *
                                                   strides.accepted_row];
    const int source_col = accepted - 1;
    source_slot =
        (source_col >= 0 && source_col < state_indices_width)
            ? ssm_state_indices[si_base + static_cast<int64_t>(source_col) *
                                              strides.si_col]
            : 0;
  }

  int64_t rec_row = i_n;
  int pending_len = 0;
  int conv_offset = 0;
  if constexpr (kIsDeferredRecoverSSM) {
    if (conv_slot > 0) {
      rec_row = static_cast<int64_t>(record_indices[i_n]);
      if (rec_row >= 0) {
        int p = pending_commits[rec_row];
        if (p > max_query_len) p = max_query_len;
        if (p < 0) p = 0;
        pending_len = p;
      }
      conv_offset = pending_len > 0 ? (pending_len - 1) : 0;
    }
  } else {
    const int accepted = num_accepted_tokens == nullptr
                             ? 1
                             : num_accepted_tokens[static_cast<int64_t>(i_n) *
                                                   strides.accepted_row];
    conv_offset = accepted - 1;
  }

  // Null/padding rows (slot <= 0) zero output without modifying caches or
  // RecoverSSM verify records.
  if (conv_slot <= 0 || source_slot <= 0 || conv_offset < 0 ||
      conv_offset + kConvStateWidth > conv_state_len || qlen > max_query_len ||
      2 + qlen > conv_state_len) {
    for (int linear = tid; linear < qlen * kDimV; linear += kThreads) {
      const int t = linear / kDimV;
      const int v = linear - t * kDimV;
      const int64_t out_idx = static_cast<int64_t>(bos + t) * strides.out_row +
                              static_cast<int64_t>(i_h) * kDimV + v;
      out[out_idx] = bf16_store(0.0f);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    return;
  }

  const int local_dim = H * kDimK;
  const int h_off = i_h * kDimK;
  StateT* const source_state_head =
      state + static_cast<int64_t>(source_slot) * strides.state_slot +
      static_cast<int64_t>(i_h) * kDimV * kDimK;
  const int64_t conv_slot_offset =
      static_cast<int64_t>(conv_slot) * strides.conv_slot;
  __nv_bfloat16* const cs_q_for_slot = cs_q + conv_slot_offset;
  __nv_bfloat16* const cs_k_for_slot = cs_k + conv_slot_offset;
  __nv_bfloat16* const cs_v_for_slot = cs_v + conv_slot_offset;

  alignas(16) __shared__ StateT s_state[2][kMtpChunkV][kDimK];
  alignas(16) __shared__ float s_q[kMaxQueryLen][kDimK];
  alignas(16) __shared__ float s_k[kMaxQueryLen][kDimK];
  alignas(16) __shared__ float s_decay[kMaxQueryLen][kDimK];
  alignas(16) __shared__ __nv_bfloat16 s_v[kMaxQueryLen][kDimV];
  alignas(16) __shared__ float s_o[kMaxQueryLen][kDimV];
  __shared__ float s_beta[kMaxQueryLen];
  alignas(16)
      __shared__ std::conditional_t<kIsDeferredRecoverSSM, DeferredKdaSmem, int>
          s_deferred;

  cp_async_state_chunk<StateT, kMtpChunkV>(&s_state[0][0][0], source_state_head,
                                           0);

  if (tid < kDimK) {
    const int k = tid;
    const int hk = h_off + k;

    // Load 3 history taps and qlen raw inputs into registers first so in-place
    // rolling updates to conv_state have no read-after-write hazard.
    __nv_bfloat16 q_hist[kConvStateWidth];
    __nv_bfloat16 k_hist[kConvStateWidth];
#pragma unroll
    for (int w = 0; w < kConvStateWidth; ++w) {
      const int64_t cs_idx = conv_state_index<kConvStateIsDS>(
          hk, conv_offset + w, strides.conv_channel, strides.conv_tap);
      q_hist[w] = cs_q_for_slot[cs_idx];
      k_hist[w] = cs_k_for_slot[cs_idx];
    }

    __nv_bfloat16 q_raw[kMaxQueryLen];
    __nv_bfloat16 k_raw[kMaxQueryLen];
    for (int t = 0; t < qlen; ++t) {
      const int64_t x_idx = static_cast<int64_t>(bos + t) * strides.x_row + hk;
      q_raw[t] = x_q[x_idx];
      k_raw[t] = x_k[x_idx];
    }

    // Write rolled conv state: [hist[1], hist[2], raw[0], ..., raw[qlen-1]].
    const int64_t dst0 = conv_state_index<kConvStateIsDS>(
        hk, 0, strides.conv_channel, strides.conv_tap);
    const int64_t dst1 = conv_state_index<kConvStateIsDS>(
        hk, 1, strides.conv_channel, strides.conv_tap);
    cs_q_for_slot[dst0] = q_hist[1];
    cs_q_for_slot[dst1] = q_hist[2];
    cs_k_for_slot[dst0] = k_hist[1];
    cs_k_for_slot[dst1] = k_hist[2];
    for (int t = 0; t < qlen; ++t) {
      const int64_t dst_t = conv_state_index<kConvStateIsDS>(
          hk, 2 + t, strides.conv_channel, strides.conv_tap);
      cs_q_for_slot[dst_t] = q_raw[t];
      cs_k_for_slot[dst_t] = k_raw[t];
    }

    float wq[kKernelWidth];
    float wk[kKernelWidth];
#pragma unroll
    for (int w = 0; w < kKernelWidth; ++w) {
      wq[w] = w_q_t[static_cast<int64_t>(w) * local_dim + hk];
      wk[w] = w_k_t[static_cast<int64_t>(w) * local_dim + hk];
    }
    const float bq = bias_q == nullptr ? 0.0f : bias_q[hk];
    const float bk = bias_k == nullptr ? 0.0f : bias_k[hk];
    const float exp_a =
        __shfl_sync(0xffffffffu, lane == 0 ? __expf(a_log[i_h]) : 0.0f, 0);
    const float dt_b = dt_bias[hk];

    if constexpr (kIsDeferredRecoverSSM) {
      if (pending_len > 0) {
        const int64_t prev_kg_head_base =
            rec_row * strides.kg_row +
            static_cast<int64_t>(i_h) * strides.kg_head;
        for (int t = 0; t < pending_len; ++t) {
          const int64_t prev_kg_base =
              prev_kg_head_base + static_cast<int64_t>(t) * strides.kg_pos;
          s_deferred.prev_k[t][k] =
              __bfloat162float(kg_cache[prev_kg_base + k]);
          const float pg_val =
              __bfloat162float(kg_cache[prev_kg_base + kDimK + k]) + dt_b;
          if constexpr (kUseLowerBound) {
            s_deferred.prev_decay[t][k] =
                __expf(lower_bound * sigmoid_fast(exp_a * pg_val));
          } else {
            s_deferred.prev_decay[t][k] =
                __expf(-exp_a * softplus_fast(pg_val));
          }
        }
      }
    }

    float qw0 = __bfloat162float(q_hist[0]);
    float qw1 = __bfloat162float(q_hist[1]);
    float qw2 = __bfloat162float(q_hist[2]);
    float kw0 = __bfloat162float(k_hist[0]);
    float kw1 = __bfloat162float(k_hist[1]);
    float kw2 = __bfloat162float(k_hist[2]);

    for (int t = 0; t < qlen; ++t) {
      const float qx = __bfloat162float(q_raw[t]);
      const float kx = __bfloat162float(k_raw[t]);
      const float q_acc =
          bq + qw0 * wq[0] + qw1 * wq[1] + qw2 * wq[2] + qx * wq[3];
      const float k_acc =
          bk + kw0 * wk[0] + kw1 * wk[1] + kw2 * wk[2] + kx * wk[3];
      qw0 = qw1;
      qw1 = qw2;
      qw2 = qx;
      kw0 = kw1;
      kw1 = kw2;
      kw2 = kx;

      const float q_silu = silu_fast(q_acc);
      const float k_silu = silu_fast(k_acc);
      const int64_t g_idx = static_cast<int64_t>(bos + t) * strides.g_row + hk;
      const __nv_bfloat16 g_bf16 = g[g_idx];

      if constexpr (kIsRecoverSSM) {
        // Round post-conv q/k to BF16 so RecoverSSM verify uses the exact same
        // BF16 key stored into kg_cache for post-sampling state commit.
        const __nv_bfloat16 q_bf16 = bf16_store(q_silu);
        const __nv_bfloat16 k_bf16 = bf16_store(k_silu);
        s_q[t][k] = __bfloat162float(q_bf16);
        s_k[t][k] = __bfloat162float(k_bf16);

        if (!kIsDeferredRecoverSSM || rec_row >= 0) {
          const int64_t kg_base = rec_row * strides.kg_row +
                                  static_cast<int64_t>(i_h) * strides.kg_head +
                                  static_cast<int64_t>(t) * strides.kg_pos;
          kg_cache[kg_base + k] = k_bf16;
          kg_cache[kg_base + kDimK + k] = g_bf16;
        }
      } else {
        s_q[t][k] = q_silu;
        s_k[t][k] = k_silu;
      }

      const float g_val = __bfloat162float(g_bf16) + dt_b;
      if constexpr (kUseLowerBound) {
        s_decay[t][k] = __expf(lower_bound * sigmoid_fast(exp_a * g_val));
      } else {
        s_decay[t][k] = __expf(-exp_a * softplus_fast(g_val));
      }
    }
  } else {
    const int v = tid - kDimK;
    const int hvv = h_off + v;

    if constexpr (kIsDeferredRecoverSSM) {
      if (pending_len > 0) {
        const int64_t prev_corr_head_base =
            rec_row * strides.corr_row +
            static_cast<int64_t>(i_h) * strides.corr_head;
        for (int t = 0; t < pending_len; ++t) {
          const int64_t prev_corr_base =
              prev_corr_head_base + static_cast<int64_t>(t) * strides.corr_pos;
          s_deferred.prev_u[t][v] = correction_cache[prev_corr_base + v];
        }
      }
    }

    __nv_bfloat16 v_hist[kConvStateWidth];
#pragma unroll
    for (int w = 0; w < kConvStateWidth; ++w) {
      const int64_t cs_idx = conv_state_index<kConvStateIsDS>(
          hvv, conv_offset + w, strides.conv_channel, strides.conv_tap);
      v_hist[w] = cs_v_for_slot[cs_idx];
    }

    __nv_bfloat16 v_raw[kMaxQueryLen];
    for (int t = 0; t < qlen; ++t) {
      const int64_t x_idx = static_cast<int64_t>(bos + t) * strides.x_row + hvv;
      v_raw[t] = x_v[x_idx];
    }

    const int64_t dst0 = conv_state_index<kConvStateIsDS>(
        hvv, 0, strides.conv_channel, strides.conv_tap);
    const int64_t dst1 = conv_state_index<kConvStateIsDS>(
        hvv, 1, strides.conv_channel, strides.conv_tap);
    cs_v_for_slot[dst0] = v_hist[1];
    cs_v_for_slot[dst1] = v_hist[2];
    for (int t = 0; t < qlen; ++t) {
      const int64_t dst_t = conv_state_index<kConvStateIsDS>(
          hvv, 2 + t, strides.conv_channel, strides.conv_tap);
      cs_v_for_slot[dst_t] = v_raw[t];
    }

    float wv[kKernelWidth];
#pragma unroll
    for (int w = 0; w < kKernelWidth; ++w) {
      wv[w] = w_v_t[static_cast<int64_t>(w) * local_dim + hvv];
    }
    const float bv = bias_v == nullptr ? 0.0f : bias_v[hvv];

    float vw0 = __bfloat162float(v_hist[0]);
    float vw1 = __bfloat162float(v_hist[1]);
    float vw2 = __bfloat162float(v_hist[2]);
    for (int t = 0; t < qlen; ++t) {
      const float vx = __bfloat162float(v_raw[t]);
      const float v_acc =
          bv + vw0 * wv[0] + vw1 * wv[1] + vw2 * wv[2] + vx * wv[3];
      vw0 = vw1;
      vw1 = vw2;
      vw2 = vx;
      s_v[t][v] = bf16_store(silu_fast(v_acc));
    }

    if (v < qlen) {
      const float beta_raw = __bfloat162float(
          beta[static_cast<int64_t>(bos + v) * strides.beta_row + i_h]);
      s_beta[v] = sigmoid_fast(beta_raw);
    }
  }
  __syncthreads();

  if constexpr (kMtpNumChunks > 1) {
    cp_async_state_chunk<StateT, kMtpChunkV>(&s_state[0][0][0],
                                             source_state_head, 1);
  }

  // One warp per token (qlen <= kWarps = 8): L2-normalize Q (scaled) and K.
  if (warp < qlen) {
    const int t = warp;
    const int k_off = lane * 4;
    const float4 q4 = *reinterpret_cast<const float4*>(&s_q[t][k_off]);
    const float4 k4 = *reinterpret_cast<const float4*>(&s_k[t][k_off]);
    const float q_sq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
    const float k_sq = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
    const Sum2 sums = warp_reduce_sum_pair(q_sq, k_sq);
    const float q_inv = rsqrtf(sums.x + 1.0e-6f) * scale;
    const float k_inv = rsqrtf(sums.y + 1.0e-6f);
    *reinterpret_cast<float4*>(&s_q[t][k_off]) =
        make_float4(q4.x * q_inv, q4.y * q_inv, q4.z * q_inv, q4.w * q_inv);
    *reinterpret_cast<float4*>(&s_k[t][k_off]) =
        make_float4(k4.x * k_inv, k4.y * k_inv, k4.z * k_inv, k4.w * k_inv);
  }
  if constexpr (kIsDeferredRecoverSSM) {
    if (warp < pending_len) {
      const int t = warp;
      const int k_off = lane * 4;
      const float4 pk4 =
          *reinterpret_cast<const float4*>(&s_deferred.prev_k[t][k_off]);
      const float pk_sq =
          pk4.x * pk4.x + pk4.y * pk4.y + pk4.z * pk4.z + pk4.w * pk4.w;
      const float pk_inv = rsqrtf(warp_reduce_sum(pk_sq) + 1.0e-6f);
      *reinterpret_cast<float4*>(&s_deferred.prev_k[t][k_off]) = make_float4(
          pk4.x * pk_inv, pk4.y * pk_inv, pk4.z * pk_inv, pk4.w * pk_inv);
    }
  }
  __syncthreads();

  int dst_slots[kMaxQueryLen];
  if constexpr (!kIsRecoverSSM) {
    for (int t = 0; t < qlen; ++t) {
      dst_slots[t] = (t < state_indices_width)
                         ? ssm_state_indices[si_base + static_cast<int64_t>(t) *
                                                           strides.si_col]
                         : 0;
    }
  }

  const int k_base = lane * 4;
  const int v_row_a = warp;
  const int v_row_b = warp + kWarps;

#pragma unroll
  for (int chunk = 0; chunk < kMtpNumChunks; ++chunk) {
    if (chunk + 1 < kMtpNumChunks) {
      cp_async_wait_group_1();
    } else {
      cp_async_wait_all();
    }
    __syncthreads();

    const float4 raw_a = load_state4(&s_state[chunk & 1][v_row_a][k_base]);
    const float4 raw_b = load_state4(&s_state[chunk & 1][v_row_b][k_base]);
    float h_a[4] = {raw_a.x, raw_a.y, raw_a.z, raw_a.w};
    float h_b[4] = {raw_b.x, raw_b.y, raw_b.z, raw_b.w};

    if (chunk + 2 < kMtpNumChunks) {
      __syncthreads();
      cp_async_state_chunk<StateT, kMtpChunkV>(&s_state[0][0][0],
                                               source_state_head, chunk + 2);
    }

    const int v0 = chunk * kMtpChunkV + v_row_a;
    const int v1 = chunk * kMtpChunkV + v_row_b;

    if constexpr (kIsDeferredRecoverSSM) {
      if (pending_len > 0) {
        for (int t = 0; t < pending_len; ++t) {
          const float4 pk4 =
              *reinterpret_cast<const float4*>(&s_deferred.prev_k[t][k_base]);
          const float4 pd4 = *reinterpret_cast<const float4*>(
              &s_deferred.prev_decay[t][k_base]);
          const float pu0 = s_deferred.prev_u[t][v0];
          const float pu1 = s_deferred.prev_u[t][v1];
          h_a[0] = fmaf(h_a[0], pd4.x, pk4.x * pu0);
          h_a[1] = fmaf(h_a[1], pd4.y, pk4.y * pu0);
          h_a[2] = fmaf(h_a[2], pd4.z, pk4.z * pu0);
          h_a[3] = fmaf(h_a[3], pd4.w, pk4.w * pu0);
          h_b[0] = fmaf(h_b[0], pd4.x, pk4.x * pu1);
          h_b[1] = fmaf(h_b[1], pd4.y, pk4.y * pu1);
          h_b[2] = fmaf(h_b[2], pd4.z, pk4.z * pu1);
          h_b[3] = fmaf(h_b[3], pd4.w, pk4.w * pu1);
        }
        store_state4(source_state_head + v0 * kDimK + k_base,
                     make_float4(h_a[0], h_a[1], h_a[2], h_a[3]));
        store_state4(source_state_head + v1 * kDimK + k_base,
                     make_float4(h_b[0], h_b[1], h_b[2], h_b[3]));
      }
    }

    for (int t = 0; t < qlen; ++t) {
      const float4 q4 = *reinterpret_cast<const float4*>(&s_q[t][k_base]);
      const float4 k4 = *reinterpret_cast<const float4*>(&s_k[t][k_base]);
      const float4 d4 = *reinterpret_cast<const float4*>(&s_decay[t][k_base]);

      h_a[0] *= d4.x;
      h_a[1] *= d4.y;
      h_a[2] *= d4.z;
      h_a[3] *= d4.w;
      h_b[0] *= d4.x;
      h_b[1] *= d4.y;
      h_b[2] *= d4.z;
      h_b[3] *= d4.w;

      const float dot_hk_a =
          h_a[0] * k4.x + h_a[1] * k4.y + h_a[2] * k4.z + h_a[3] * k4.w;
      const float dot_hk_b =
          h_b[0] * k4.x + h_b[1] * k4.y + h_b[2] * k4.z + h_b[3] * k4.w;
      const Sum2 dot_hk = warp_reduce_sum_pair(dot_hk_a, dot_hk_b);

      const float beta_t = s_beta[t];
      const float u0 = (__bfloat162float(s_v[t][v0]) - dot_hk.x) * beta_t;
      const float u1 = (__bfloat162float(s_v[t][v1]) - dot_hk.y) * beta_t;

      h_a[0] += k4.x * u0;
      h_a[1] += k4.y * u0;
      h_a[2] += k4.z * u0;
      h_a[3] += k4.w * u0;
      h_b[0] += k4.x * u1;
      h_b[1] += k4.y * u1;
      h_b[2] += k4.z * u1;
      h_b[3] += k4.w * u1;

      const float dot_hq_a =
          h_a[0] * q4.x + h_a[1] * q4.y + h_a[2] * q4.z + h_a[3] * q4.w;
      const float dot_hq_b =
          h_b[0] * q4.x + h_b[1] * q4.y + h_b[2] * q4.z + h_b[3] * q4.w;
      const Sum2 dot_hq = warp_reduce_sum_pair(dot_hq_a, dot_hq_b);

      if (lane == 0) {
        s_o[t][v0] = dot_hq.x;
        s_o[t][v1] = dot_hq.y;
        if constexpr (kIsRecoverSSM) {
          if (!kIsDeferredRecoverSSM || rec_row >= 0) {
            const int64_t corr_base =
                rec_row * strides.corr_row +
                static_cast<int64_t>(i_h) * strides.corr_head +
                static_cast<int64_t>(t) * strides.corr_pos;
            correction_cache[corr_base + v0] = u0;
            correction_cache[corr_base + v1] = u1;
          }
        }
      }

      if constexpr (!kIsRecoverSSM) {
        const int dst_slot = dst_slots[t];
        if (dst_slot > 0) {
          StateT* const dst_head =
              state + static_cast<int64_t>(dst_slot) * strides.state_slot +
              static_cast<int64_t>(i_h) * kDimV * kDimK;
          store_state4(dst_head + v0 * kDimK + k_base,
                       make_float4(h_a[0], h_a[1], h_a[2], h_a[3]));
          store_state4(dst_head + v1 * kDimK + k_base,
                       make_float4(h_b[0], h_b[1], h_b[2], h_b[3]));
        }
      }
    }
  }
  __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif

  // One warp per token (qlen <= kWarps = 8): optional gated RMSNorm + store.
  if (warp < qlen) {
    const int t = warp;
    const int token = bos + t;
    const int v_base = lane * 4;
    const float4 o4 = *reinterpret_cast<const float4*>(&s_o[t][v_base]);
    const int64_t out_base = static_cast<int64_t>(token) * strides.out_row +
                             static_cast<int64_t>(i_h) * kDimV + v_base;
    if constexpr (kApplyOnorm) {
      const float sq = o4.x * o4.x + o4.y * o4.y + o4.z * o4.z + o4.w * o4.w;
      const float sumsq = warp_reduce_sum(sq);
      const float rstd = rsqrtf(sumsq / static_cast<float>(kDimV) + onorm_eps);
      const int64_t g_base = static_cast<int64_t>(token) * strides.onorm_row +
                             static_cast<int64_t>(i_h) * kDimV + v_base;
      const float o_vals[4] = {o4.x, o4.y, o4.z, o4.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float gate = sigmoid_fast(__bfloat162float(onorm_g[g_base + i]));
        const float y = o_vals[i] * rstd * onorm_weight[v_base + i] * gate;
        out[out_base + i] = bf16_store(y);
      }
    } else {
      out[out_base + 0] = bf16_store(o4.x);
      out[out_base + 1] = bf16_store(o4.y);
      out[out_base + 2] = bf16_store(o4.z);
      out[out_base + 3] = bf16_store(o4.w);
    }
  }
}

template <typename KernelFn, typename... Args>
cudaError_t launch_with_pdl(dim3 grid, cudaStream_t stream, KernelFn kernel,
                            Args... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

struct KdaT1LaunchParams {
  const void* x_q;
  const void* x_k;
  const void* x_v;
  const void* w_q_t;
  const void* w_k_t;
  const void* w_v_t;
  const void* bias_q;
  const void* bias_k;
  const void* bias_v;
  void* cs_q;
  void* cs_k;
  void* cs_v;
  const float* a_log;
  const void* g;
  const float* dt_bias;
  const void* beta;
  const void* onorm_g;
  const float* onorm_weight;
  const int* ssm_state_indices;
  void* state;
  void* out;
  int B;
  int H;
  float lower_bound;
  float scale;
  float onorm_eps;
  KdaT1Strides strides;
  cudaStream_t stream;
};

struct KdaMtpLaunchParams {
  const void* x_q;
  const void* x_k;
  const void* x_v;
  const void* w_q_t;
  const void* w_k_t;
  const void* w_v_t;
  const void* bias_q;
  const void* bias_k;
  const void* bias_v;
  void* cs_q;
  void* cs_k;
  void* cs_v;
  const float* a_log;
  const void* g;
  const float* dt_bias;
  const void* beta;
  const void* onorm_g;
  const float* onorm_weight;
  const int* ssm_state_indices;
  const int* query_start_loc;
  const int* num_accepted_tokens;
  void* state;
  float* correction_cache;
  void* kg_cache;
  const int* record_indices;
  const int* pending_commits;
  void* out;
  int num_reqs;
  int H;
  int state_indices_width;
  int conv_state_len;
  int max_query_len;
  float lower_bound;
  float scale;
  float onorm_eps;
  KdaMtpStrides strides;
  cudaStream_t stream;
};

template <typename StateT, bool kApplyOnorm, bool kUseLowerBound,
          bool kConvStateIsDS>
cudaError_t launch_t1_impl(const KdaT1LaunchParams& p) {
  auto kernel = &kda_decode_t1_kernel<StateT, kApplyOnorm, kUseLowerBound,
                                      kConvStateIsDS>;
  return launch_with_pdl(dim3(p.B, p.H), p.stream, kernel,
                         reinterpret_cast<const __nv_bfloat16*>(p.x_q),
                         reinterpret_cast<const __nv_bfloat16*>(p.x_k),
                         reinterpret_cast<const __nv_bfloat16*>(p.x_v),
                         reinterpret_cast<const float*>(p.w_q_t),
                         reinterpret_cast<const float*>(p.w_k_t),
                         reinterpret_cast<const float*>(p.w_v_t),
                         reinterpret_cast<const float*>(p.bias_q),
                         reinterpret_cast<const float*>(p.bias_k),
                         reinterpret_cast<const float*>(p.bias_v),
                         reinterpret_cast<__nv_bfloat16*>(p.cs_q),
                         reinterpret_cast<__nv_bfloat16*>(p.cs_k),
                         reinterpret_cast<__nv_bfloat16*>(p.cs_v), p.a_log,
                         reinterpret_cast<const __nv_bfloat16*>(p.g), p.dt_bias,
                         reinterpret_cast<const __nv_bfloat16*>(p.beta),
                         reinterpret_cast<const __nv_bfloat16*>(p.onorm_g),
                         p.onorm_weight, p.ssm_state_indices,
                         reinterpret_cast<StateT*>(p.state),
                         reinterpret_cast<__nv_bfloat16*>(p.out), p.H,
                         p.lower_bound, p.scale, p.onorm_eps, p.strides);
}

template <typename StateT, bool kApplyOnorm, bool kUseLowerBound,
          bool kConvStateIsDS, bool kIsRecoverSSM,
          bool kIsDeferredRecoverSSM = false>
cudaError_t launch_mtp_impl(const KdaMtpLaunchParams& p) {
  auto kernel = &kda_decode_mtp_kernel<StateT, kApplyOnorm, kUseLowerBound,
                                       kConvStateIsDS, kIsRecoverSSM,
                                       kIsDeferredRecoverSSM>;
  return launch_with_pdl(
      dim3(p.num_reqs, p.H), p.stream, kernel,
      reinterpret_cast<const __nv_bfloat16*>(p.x_q),
      reinterpret_cast<const __nv_bfloat16*>(p.x_k),
      reinterpret_cast<const __nv_bfloat16*>(p.x_v),
      reinterpret_cast<const float*>(p.w_q_t),
      reinterpret_cast<const float*>(p.w_k_t),
      reinterpret_cast<const float*>(p.w_v_t),
      reinterpret_cast<const float*>(p.bias_q),
      reinterpret_cast<const float*>(p.bias_k),
      reinterpret_cast<const float*>(p.bias_v),
      reinterpret_cast<__nv_bfloat16*>(p.cs_q),
      reinterpret_cast<__nv_bfloat16*>(p.cs_k),
      reinterpret_cast<__nv_bfloat16*>(p.cs_v), p.a_log,
      reinterpret_cast<const __nv_bfloat16*>(p.g), p.dt_bias,
      reinterpret_cast<const __nv_bfloat16*>(p.beta),
      reinterpret_cast<const __nv_bfloat16*>(p.onorm_g), p.onorm_weight,
      p.ssm_state_indices, p.query_start_loc, p.num_accepted_tokens,
      reinterpret_cast<StateT*>(p.state), p.correction_cache,
      reinterpret_cast<__nv_bfloat16*>(p.kg_cache), p.record_indices,
      p.pending_commits, reinterpret_cast<__nv_bfloat16*>(p.out), p.H,
      p.state_indices_width, p.conv_state_len, p.max_query_len, p.lower_bound,
      p.scale, p.onorm_eps, p.strides);
}

template <typename StateT>
cudaError_t dispatch_t1(bool apply_onorm, bool use_lower_bound,
                        bool conv_state_is_ds, const KdaT1LaunchParams& p) {
  const int mask = (apply_onorm ? 4 : 0) | (use_lower_bound ? 2 : 0) |
                   (conv_state_is_ds ? 1 : 0);
  switch (mask) {
    case 0:
      return launch_t1_impl<StateT, false, false, false>(p);
    case 1:
      return launch_t1_impl<StateT, false, false, true>(p);
    case 2:
      return launch_t1_impl<StateT, false, true, false>(p);
    case 3:
      return launch_t1_impl<StateT, false, true, true>(p);
    case 4:
      return launch_t1_impl<StateT, true, false, false>(p);
    case 5:
      return launch_t1_impl<StateT, true, false, true>(p);
    case 6:
      return launch_t1_impl<StateT, true, true, false>(p);
    default:
      return launch_t1_impl<StateT, true, true, true>(p);
  }
}

template <typename StateT, bool kIsRecoverSSM,
          bool kIsDeferredRecoverSSM = false>
cudaError_t dispatch_mtp_flags(bool apply_onorm, bool use_lower_bound,
                               bool conv_state_is_ds,
                               const KdaMtpLaunchParams& p) {
  const int mask = (apply_onorm ? 4 : 0) | (use_lower_bound ? 2 : 0) |
                   (conv_state_is_ds ? 1 : 0);
  switch (mask) {
    case 0:
      return launch_mtp_impl<StateT, false, false, false, kIsRecoverSSM,
                             kIsDeferredRecoverSSM>(p);
    case 1:
      return launch_mtp_impl<StateT, false, false, true, kIsRecoverSSM,
                             kIsDeferredRecoverSSM>(p);
    case 2:
      return launch_mtp_impl<StateT, false, true, false, kIsRecoverSSM,
                             kIsDeferredRecoverSSM>(p);
    case 3:
      return launch_mtp_impl<StateT, false, true, true, kIsRecoverSSM,
                             kIsDeferredRecoverSSM>(p);
    case 4:
      return launch_mtp_impl<StateT, true, false, false, kIsRecoverSSM,
                             kIsDeferredRecoverSSM>(p);
    case 5:
      return launch_mtp_impl<StateT, true, false, true, kIsRecoverSSM,
                             kIsDeferredRecoverSSM>(p);
    case 6:
      return launch_mtp_impl<StateT, true, true, false, kIsRecoverSSM,
                             kIsDeferredRecoverSSM>(p);
    default:
      return launch_mtp_impl<StateT, true, true, true, kIsRecoverSSM,
                             kIsDeferredRecoverSSM>(p);
  }
}

template <typename StateT>
cudaError_t dispatch_mtp(bool apply_onorm, bool use_lower_bound,
                         bool conv_state_is_ds, bool is_recoverssm,
                         bool is_deferred_recoverssm,
                         const KdaMtpLaunchParams& p) {
  if (is_deferred_recoverssm) {
    return dispatch_mtp_flags<StateT, true, true>(apply_onorm, use_lower_bound,
                                                  conv_state_is_ds, p);
  }
  if (is_recoverssm) {
    return dispatch_mtp_flags<StateT, true, false>(apply_onorm, use_lower_bound,
                                                   conv_state_is_ds, p);
  }
  return dispatch_mtp_flags<StateT, false, false>(apply_onorm, use_lower_bound,
                                                  conv_state_is_ds, p);
}

}  // namespace

void fused_kda_decode(
    torch::stable::Tensor const& x, torch::stable::Tensor const& weight,
    std::optional<torch::stable::Tensor> bias,
    torch::stable::Tensor& conv_state, torch::stable::Tensor const& raw_g,
    torch::stable::Tensor const& raw_beta, torch::stable::Tensor const& a_log,
    torch::stable::Tensor const& dt_bias,
    torch::stable::Tensor const& state_indices, torch::stable::Tensor& state,
    torch::stable::Tensor& out, std::optional<double> lower_bound,
    std::optional<torch::stable::Tensor> output_gate,
    std::optional<torch::stable::Tensor> norm_weight, double norm_eps,
    std::optional<torch::stable::Tensor> query_start_loc,
    std::optional<torch::stable::Tensor> num_accepted_tokens,
    std::optional<torch::stable::Tensor> correction_cache,
    std::optional<torch::stable::Tensor> kg_cache,
    std::optional<torch::stable::Tensor> record_indices,
    std::optional<torch::stable::Tensor> pending_commits) {
  using torch::headeronly::ScalarType;
  constexpr int kHeadDim = kDimK;
  constexpr int kConvWidth = kKernelWidth;

  STD_TORCH_CHECK(x.is_cuda() && x.scalar_type() == ScalarType::BFloat16,
                  "x must be a CUDA bfloat16 tensor");
  auto const device_idx = x.get_device_index();
  STD_TORCH_CHECK(weight.is_cuda() && weight.get_device_index() == device_idx &&
                      weight.scalar_type() == ScalarType::Float,
                  "weight must be a CUDA float32 tensor on the same device");
  STD_TORCH_CHECK(
      conv_state.is_cuda() && conv_state.get_device_index() == device_idx &&
          conv_state.scalar_type() == ScalarType::BFloat16,
      "conv_state must be a CUDA bfloat16 tensor on the same device");
  STD_TORCH_CHECK(raw_g.is_cuda() && raw_g.get_device_index() == device_idx &&
                      raw_g.scalar_type() == ScalarType::BFloat16,
                  "raw_g must be a CUDA bfloat16 tensor on the same device");
  STD_TORCH_CHECK(raw_beta.is_cuda() &&
                      raw_beta.get_device_index() == device_idx &&
                      raw_beta.scalar_type() == ScalarType::BFloat16,
                  "raw_beta must be a CUDA bfloat16 tensor on the same device");
  STD_TORCH_CHECK(a_log.is_cuda() && a_log.get_device_index() == device_idx &&
                      a_log.scalar_type() == ScalarType::Float,
                  "A_log must be a CUDA float32 tensor on the same device");
  STD_TORCH_CHECK(dt_bias.is_cuda() &&
                      dt_bias.get_device_index() == device_idx &&
                      dt_bias.scalar_type() == ScalarType::Float,
                  "dt_bias must be a CUDA float32 tensor on the same device");
  auto const state_scalar_type = state.scalar_type();
  STD_TORCH_CHECK(
      state.is_cuda() && state.get_device_index() == device_idx &&
          (state_scalar_type == ScalarType::Float ||
           state_scalar_type == ScalarType::BFloat16),
      "state must be a CUDA float32 or bfloat16 tensor on the same device");
  STD_TORCH_CHECK(out.is_cuda() && out.get_device_index() == device_idx &&
                      out.scalar_type() == ScalarType::BFloat16,
                  "out must be a CUDA bfloat16 tensor on the same device");
  STD_TORCH_CHECK(
      state_indices.is_cuda() &&
          state_indices.get_device_index() == device_idx &&
          state_indices.scalar_type() == ScalarType::Int,
      "state_indices must be a CUDA int32 tensor on the same device");

  STD_TORCH_CHECK(x.dim() == 2, "x must have shape [T, 3 * H * 128]");
  int64_t const total_tokens = x.size(0);
  int64_t const qkv_width = x.size(1);
  STD_TORCH_CHECK(qkv_width > 0 && qkv_width % (3 * kHeadDim) == 0,
                  "x must have shape [T, 3 * H * 128]");
  int64_t const num_heads = qkv_width / (3 * kHeadDim);
  STD_TORCH_CHECK(num_heads > 0 && num_heads <= 65535,
                  "H must be in [1, 65535], got ", num_heads);
  int const dim = static_cast<int>(num_heads * kHeadDim);

  STD_TORCH_CHECK(weight.dim() == 3 && weight.is_contiguous() &&
                      weight.size(0) == 3 && weight.size(1) == kConvWidth &&
                      weight.size(2) == dim,
                  "weight must have shape [3, 4, H * 128]");
  STD_TORCH_CHECK(conv_state.dim() == 3 && conv_state.size(1) == 3 * dim &&
                      conv_state.size(2) >= kConvWidth - 1,
                  "conv_state must have shape [slots, 3 * H * 128, >= 3]");
  int const conv_state_len = static_cast<int>(conv_state.size(2));
  bool const conv_state_is_sd =
      conv_state.stride(1) == 1 && conv_state.stride(2) >= 3 * dim &&
      conv_state.stride(0) >=
          static_cast<int64_t>(conv_state_len) * conv_state.stride(2);
  bool const conv_state_is_ds =
      conv_state.stride(2) == 1 && conv_state.stride(1) >= conv_state_len &&
      conv_state.stride(0) >=
          static_cast<int64_t>(3 * dim) * conv_state.stride(1);
  STD_TORCH_CHECK(conv_state_is_sd || conv_state_is_ds,
                  "conv_state must use the SD or DS cache layout");

  STD_TORCH_CHECK(raw_g.dim() == 4 && raw_g.size(0) == 1 &&
                      raw_g.size(1) == total_tokens &&
                      raw_g.size(2) == num_heads && raw_g.size(3) == kHeadDim,
                  "raw_g must have shape [1, T, H, 128]");
  STD_TORCH_CHECK(raw_g.stride(2) == kHeadDim && raw_g.stride(3) == 1 &&
                      (total_tokens <= 1 || raw_g.stride(1) >= dim),
                  "raw_g must have contiguous [H, 128] head rows");
  STD_TORCH_CHECK(raw_beta.dim() == 3 && raw_beta.size(0) == 1 &&
                      raw_beta.size(1) == total_tokens &&
                      raw_beta.size(2) == num_heads,
                  "raw_beta must have shape [1, T, H]");
  STD_TORCH_CHECK(raw_beta.stride(2) == 1 &&
                      (total_tokens <= 1 || raw_beta.stride(1) >= num_heads),
                  "raw_beta must be contiguous in its head dimension");
  STD_TORCH_CHECK(a_log.is_contiguous() && a_log.numel() == num_heads,
                  "A_log must be contiguous with H elements");
  STD_TORCH_CHECK(dt_bias.is_contiguous() && dt_bias.numel() == dim,
                  "dt_bias must be contiguous with H * 128 elements");
  STD_TORCH_CHECK(state.dim() == 4 && state.size(1) == num_heads &&
                      state.size(2) == kHeadDim && state.size(3) == kHeadDim,
                  "state must have shape [slots, H, 128, 128]");
  STD_TORCH_CHECK(state.stride(0) >= num_heads * kHeadDim * kHeadDim &&
                      state.stride(1) == kHeadDim * kHeadDim &&
                      state.stride(2) == kHeadDim && state.stride(3) == 1,
                  "state must have contiguous [H, 128, 128] slot contents");
  int64_t const state_elem_bytes =
      state_scalar_type == ScalarType::Float
          ? static_cast<int64_t>(sizeof(float))
          : static_cast<int64_t>(sizeof(__nv_bfloat16));
  STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 &&
                      (state.stride(0) * state_elem_bytes) % 16 == 0,
                  "state base pointer and slot stride must be 16-byte aligned");
  STD_TORCH_CHECK(out.dim() == 4 && out.size(0) == 1 &&
                      out.size(1) == total_tokens && out.size(2) == num_heads &&
                      out.size(3) == kHeadDim,
                  "out must have shape [1, T, H, 128]");
  STD_TORCH_CHECK(out.stride(2) == kHeadDim && out.stride(3) == 1 &&
                      (total_tokens <= 1 || out.stride(1) >= dim),
                  "out must have contiguous [H, 128] head rows");
  STD_TORCH_CHECK(x.stride(1) == 1,
                  "x must be contiguous in its channel dimension");

  bool const apply_onorm = output_gate.has_value();
  STD_TORCH_CHECK(apply_onorm == norm_weight.has_value(),
                  "output_gate and norm_weight must be provided together");
  void const* output_gate_ptr = nullptr;
  float const* norm_weight_ptr = nullptr;
  int64_t output_gate_row_stride = 0;
  if (apply_onorm) {
    STD_TORCH_CHECK(
        output_gate->is_cuda() &&
            output_gate->get_device_index() == device_idx &&
            output_gate->scalar_type() == ScalarType::BFloat16,
        "output_gate must be a CUDA bfloat16 tensor on the same device");
    bool const gate_is_3d =
        output_gate->dim() == 3 && output_gate->size(0) == total_tokens &&
        output_gate->size(1) == num_heads && output_gate->size(2) == kHeadDim;
    bool const gate_is_4d =
        output_gate->dim() == 4 && output_gate->size(0) == 1 &&
        output_gate->size(1) == total_tokens &&
        output_gate->size(2) == num_heads && output_gate->size(3) == kHeadDim;
    STD_TORCH_CHECK(
        gate_is_3d || gate_is_4d,
        "output_gate must have shape [T, H, 128] or [1, T, H, 128]");
    int const row_dim = gate_is_3d ? 0 : 1;
    STD_TORCH_CHECK(output_gate->stride(output_gate->dim() - 1) == 1,
                    "output_gate must be contiguous in its last dimension");
    STD_TORCH_CHECK(output_gate->stride(row_dim + 1) == kHeadDim,
                    "output_gate must have contiguous head rows");
    STD_TORCH_CHECK(
        norm_weight->is_cuda() &&
            norm_weight->get_device_index() == device_idx &&
            norm_weight->scalar_type() == ScalarType::Float,
        "norm_weight must be a CUDA float32 tensor on the same device");
    STD_TORCH_CHECK(
        norm_weight->is_contiguous() && norm_weight->numel() == kHeadDim,
        "norm_weight must be contiguous with 128 elements");
    STD_TORCH_CHECK(norm_eps >= 0.0, "norm_eps must be non-negative");
    output_gate_ptr = output_gate->data_ptr();
    norm_weight_ptr = static_cast<float const*>(norm_weight->data_ptr());
    output_gate_row_stride = output_gate->stride(row_dim);
  }

  void const* bias_ptr = nullptr;
  if (bias.has_value()) {
    STD_TORCH_CHECK(bias->is_cuda() && bias->get_device_index() == device_idx &&
                        bias->scalar_type() == ScalarType::Float,
                    "bias must be a CUDA float32 tensor on the same device");
    STD_TORCH_CHECK(bias->is_contiguous() && bias->numel() == 3 * dim,
                    "bias must be contiguous with 3 * H * 128 elements");
    bias_ptr = bias->data_ptr();
  }

  bool const is_recoverssm =
      correction_cache.has_value() || kg_cache.has_value();
  STD_TORCH_CHECK(correction_cache.has_value() == kg_cache.has_value(),
                  "correction_cache and kg_cache must be provided together");
  bool const is_deferred_recoverssm =
      record_indices.has_value() || pending_commits.has_value();
  STD_TORCH_CHECK(
      record_indices.has_value() == pending_commits.has_value(),
      "record_indices and pending_commits must be provided together");
  STD_TORCH_CHECK(!is_deferred_recoverssm || is_recoverssm,
                  "deferred RecoverSSM requires correction_cache and kg_cache");
  bool const is_mtp = query_start_loc.has_value() ||
                      num_accepted_tokens.has_value() || is_recoverssm;

  bool const use_lower_bound = lower_bound.has_value();
  float const lower_bound_value =
      use_lower_bound ? static_cast<float>(*lower_bound) : 0.0f;

  auto const* x_ptr = static_cast<char const*>(x.data_ptr());
  auto const* weight_ptr = static_cast<char const*>(weight.data_ptr());
  auto* conv_ptr = static_cast<char*>(conv_state.data_ptr());
  auto const* bias_bytes = static_cast<char const*>(bias_ptr);
  int64_t const segment_bytes =
      dim * static_cast<int64_t>(sizeof(__nv_bfloat16));
  int64_t const weight_segment_bytes =
      dim * kConvWidth * static_cast<int64_t>(sizeof(float));
  int64_t const conv_segment_bytes =
      dim * conv_state.stride(1) * static_cast<int64_t>(sizeof(__nv_bfloat16));
  int64_t const bias_segment_bytes = dim * static_cast<int64_t>(sizeof(float));

  torch::stable::accelerator::DeviceGuard const device_guard(device_idx);
  cudaStream_t const stream = get_current_cuda_stream(device_idx);
  cudaError_t error = cudaSuccess;

  if (!is_mtp) {
    if (total_tokens == 0) {
      return;
    }
    int64_t state_indices_stride = 1;
    if (state_indices.dim() == 1) {
      STD_TORCH_CHECK(state_indices.size(0) == total_tokens,
                      "state_indices must have B elements");
      state_indices_stride = state_indices.stride(0);
    } else {
      STD_TORCH_CHECK(state_indices.is_contiguous() &&
                          state_indices.numel() == total_tokens,
                      "state_indices must be contiguous with B elements");
    }

    KdaT1Strides const strides{
        x.stride(0),          raw_g.stride(1),
        raw_beta.stride(1),   output_gate_row_stride,
        out.stride(1),        conv_state.stride(0),
        conv_state.stride(1), conv_state.stride(2),
        state.stride(0),      state_indices_stride,
    };

    KdaT1LaunchParams const params{
        x_ptr,
        x_ptr + segment_bytes,
        x_ptr + 2 * segment_bytes,
        weight_ptr,
        weight_ptr + weight_segment_bytes,
        weight_ptr + 2 * weight_segment_bytes,
        bias_bytes,
        bias_bytes == nullptr ? nullptr : bias_bytes + bias_segment_bytes,
        bias_bytes == nullptr ? nullptr : bias_bytes + 2 * bias_segment_bytes,
        conv_ptr,
        conv_ptr + conv_segment_bytes,
        conv_ptr + 2 * conv_segment_bytes,
        static_cast<float const*>(a_log.data_ptr()),
        raw_g.data_ptr(),
        static_cast<float const*>(dt_bias.data_ptr()),
        raw_beta.data_ptr(),
        output_gate_ptr,
        norm_weight_ptr,
        static_cast<int const*>(state_indices.data_ptr()),
        state.data_ptr(),
        out.data_ptr(),
        static_cast<int>(total_tokens),
        static_cast<int>(num_heads),
        lower_bound_value,
        kDefaultScale,
        static_cast<float>(norm_eps),
        strides,
        stream,
    };
    if (state_scalar_type == ScalarType::Float) {
      error = dispatch_t1<float>(apply_onorm, use_lower_bound, conv_state_is_ds,
                                 params);
    } else {
      error = dispatch_t1<__nv_bfloat16>(apply_onorm, use_lower_bound,
                                         conv_state_is_ds, params);
    }
  } else {
    STD_TORCH_CHECK(query_start_loc.has_value(),
                    "query_start_loc is required for multi-token/RecoverSSM "
                    "fused_kda_decode");
    STD_TORCH_CHECK(query_start_loc->is_cuda() &&
                        query_start_loc->get_device_index() == device_idx &&
                        query_start_loc->scalar_type() == ScalarType::Int &&
                        query_start_loc->dim() == 1 &&
                        query_start_loc->size(0) >= 1,
                    "query_start_loc must be a 1-D CUDA int32 tensor");
    int64_t const num_reqs = query_start_loc->size(0) - 1;
    if (num_reqs == 0 || total_tokens == 0) {
      return;
    }

    int const* accepted_ptr = nullptr;
    int64_t accepted_stride = 0;
    if (num_accepted_tokens.has_value()) {
      STD_TORCH_CHECK(
          num_accepted_tokens->is_cuda() &&
              num_accepted_tokens->get_device_index() == device_idx &&
              num_accepted_tokens->scalar_type() == ScalarType::Int &&
              num_accepted_tokens->dim() == 1 &&
              num_accepted_tokens->size(0) == num_reqs,
          "num_accepted_tokens must be a 1-D CUDA int32 tensor of length N");
      accepted_ptr = static_cast<int const*>(num_accepted_tokens->data_ptr());
      accepted_stride = num_accepted_tokens->stride(0);
    }

    int state_indices_width = 1;
    int64_t si_row_stride = 0;
    int64_t si_col_stride = 0;
    if (state_indices.dim() == 1) {
      STD_TORCH_CHECK(state_indices.size(0) == num_reqs,
                      "1-D state_indices must have length N");
      si_row_stride = state_indices.stride(0);
      state_indices_width = 1;
    } else if (state_indices.dim() == 2) {
      STD_TORCH_CHECK(state_indices.size(0) == num_reqs &&
                          state_indices.size(1) >= 1 &&
                          state_indices.size(1) <= kMaxQueryLen,
                      "2-D state_indices must have shape [N, 1..8]");
      si_row_stride = state_indices.stride(0);
      si_col_stride = state_indices.stride(1);
      state_indices_width = static_cast<int>(state_indices.size(1));
    } else {
      STD_TORCH_CHECK(false, "state_indices must be 1-D or 2-D");
    }

    float* corr_ptr = nullptr;
    void* kg_ptr = nullptr;
    int64_t corr_row_stride = 0;
    int64_t corr_head_stride = 0;
    int64_t corr_pos_stride = 0;
    int64_t kg_row_stride = 0;
    int64_t kg_head_stride = 0;
    int64_t kg_pos_stride = 0;
    if (is_recoverssm) {
      STD_TORCH_CHECK(
          correction_cache->is_cuda() &&
              correction_cache->get_device_index() == device_idx &&
              correction_cache->scalar_type() == ScalarType::Float &&
              correction_cache->dim() == 4 &&
              correction_cache->size(0) >= num_reqs &&
              correction_cache->size(1) == num_heads &&
              correction_cache->size(2) >= 1 &&
              correction_cache->size(2) <= kMaxQueryLen &&
              correction_cache->size(3) == kHeadDim &&
              correction_cache->stride(3) == 1,
          "correction_cache must have shape [>=N, H, 1..8, 128] float32");
      STD_TORCH_CHECK(
          kg_cache->is_cuda() && kg_cache->get_device_index() == device_idx &&
              kg_cache->scalar_type() == ScalarType::BFloat16 &&
              kg_cache->dim() == 4 && kg_cache->size(0) >= num_reqs &&
              kg_cache->size(1) == num_heads &&
              kg_cache->size(2) == correction_cache->size(2) &&
              kg_cache->size(3) == 2 * kHeadDim && kg_cache->stride(3) == 1,
          "kg_cache must have shape [>=N, H, Q, 256] bfloat16");
      corr_ptr = static_cast<float*>(correction_cache->data_ptr());
      kg_ptr = kg_cache->data_ptr();
      corr_row_stride = correction_cache->stride(0);
      corr_head_stride = correction_cache->stride(1);
      corr_pos_stride = correction_cache->stride(2);
      kg_row_stride = kg_cache->stride(0);
      kg_head_stride = kg_cache->stride(1);
      kg_pos_stride = kg_cache->stride(2);
    }

    int const* record_indices_ptr = nullptr;
    int const* pending_commits_ptr = nullptr;
    if (is_deferred_recoverssm) {
      STD_TORCH_CHECK(record_indices->is_cuda() &&
                          record_indices->get_device_index() == device_idx &&
                          record_indices->scalar_type() == ScalarType::Int &&
                          record_indices->dim() == 1 &&
                          record_indices->is_contiguous() &&
                          record_indices->size(0) >= num_reqs,
                      "record_indices must be a contiguous 1-D CUDA int32 "
                      "tensor of length >= N");
      STD_TORCH_CHECK(
          pending_commits->is_cuda() &&
              pending_commits->get_device_index() == device_idx &&
              pending_commits->scalar_type() == ScalarType::Int &&
              pending_commits->dim() == 1 && pending_commits->is_contiguous() &&
              pending_commits->size(0) > 0 &&
              correction_cache->size(0) >= pending_commits->size(0) &&
              kg_cache->size(0) >= pending_commits->size(0),
          "pending_commits must be a contiguous 1-D CUDA int32 tensor covered "
          "by record caches");
      record_indices_ptr = static_cast<int const*>(record_indices->data_ptr());
      pending_commits_ptr =
          static_cast<int const*>(pending_commits->data_ptr());
    }

    KdaMtpStrides const strides{
        x.stride(0),          raw_g.stride(1),
        raw_beta.stride(1),   output_gate_row_stride,
        out.stride(1),        conv_state.stride(0),
        conv_state.stride(1), conv_state.stride(2),
        state.stride(0),      si_row_stride,
        si_col_stride,        query_start_loc->stride(0),
        accepted_stride,      corr_row_stride,
        corr_head_stride,     corr_pos_stride,
        kg_row_stride,        kg_head_stride,
        kg_pos_stride,
    };

    int const max_query_len = is_recoverssm
                                  ? static_cast<int>(correction_cache->size(2))
                                  : kMaxQueryLen;

    KdaMtpLaunchParams const params{
        x_ptr,
        x_ptr + segment_bytes,
        x_ptr + 2 * segment_bytes,
        weight_ptr,
        weight_ptr + weight_segment_bytes,
        weight_ptr + 2 * weight_segment_bytes,
        bias_bytes,
        bias_bytes == nullptr ? nullptr : bias_bytes + bias_segment_bytes,
        bias_bytes == nullptr ? nullptr : bias_bytes + 2 * bias_segment_bytes,
        conv_ptr,
        conv_ptr + conv_segment_bytes,
        conv_ptr + 2 * conv_segment_bytes,
        static_cast<float const*>(a_log.data_ptr()),
        raw_g.data_ptr(),
        static_cast<float const*>(dt_bias.data_ptr()),
        raw_beta.data_ptr(),
        output_gate_ptr,
        norm_weight_ptr,
        static_cast<int const*>(state_indices.data_ptr()),
        static_cast<int const*>(query_start_loc->data_ptr()),
        accepted_ptr,
        state.data_ptr(),
        corr_ptr,
        kg_ptr,
        record_indices_ptr,
        pending_commits_ptr,
        out.data_ptr(),
        static_cast<int>(num_reqs),
        static_cast<int>(num_heads),
        state_indices_width,
        conv_state_len,
        max_query_len,
        lower_bound_value,
        kDefaultScale,
        static_cast<float>(norm_eps),
        strides,
        stream,
    };
    if (state_scalar_type == ScalarType::Float) {
      error =
          dispatch_mtp<float>(apply_onorm, use_lower_bound, conv_state_is_ds,
                              is_recoverssm, is_deferred_recoverssm, params);
    } else {
      error = dispatch_mtp<__nv_bfloat16>(apply_onorm, use_lower_bound,
                                          conv_state_is_ds, is_recoverssm,
                                          is_deferred_recoverssm, params);
    }
  }

  STD_TORCH_CHECK(
      error == cudaSuccess,
      "Fused KDA decode kernel launch failed: ", cudaGetErrorString(error));
}
