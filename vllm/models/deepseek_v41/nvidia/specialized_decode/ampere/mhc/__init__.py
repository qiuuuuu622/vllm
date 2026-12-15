# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""The mHC layer boundary of DeepSeek-V4.1 on SM80, in CuTe DSL.

DeepSeek-V4.1 carries `hc = 4` residual streams per token (manifold
hyper-connections, mHC). Every sublayer boundary does two things with them:

1. **Post and collapse** (`reference.mhc_post_collapse`). The sublayer
   output `x` enters the streams through the previous boundary's
   coefficients, `r'[j] = post[j] x + sum_k comb[k, j] r[k]` (rounded to
   BF16, the stored residual), and the next sublayer's input is the RMSNorm
   of the streams collapsed with the previous pre-mix,
   `norm(sum_j pre[j] r'[j])`. The collapse uses the *carried* pre-mix, so
   this step does not wait for this boundary's own coefficients.
2. **Coefficients** (`reference.mhc_coefficients`). A projection of the
   flattened streams `r'` (`4 x hidden` wide) onto 24 mixes and their
   RMS, then sigmoids for the pre- and post-mixes and a 20-step Sinkhorn
   normalization for the 4 x 4 `comb` matrix. They are used only at the
   next boundary.

The stock path runs both in two TileLang kernels with one CTA per token for
the coefficient math and the collapse; at a handful of decode rows they are
latency-bound (about 14 us per boundary at six rows on A100). Here each step
is its own kernel:

* `PostCollapse` -- one CTA per row, one 16-byte vector of every stream per
  thread: the post-mix, the stored residual, the collapse and its RMSNorm
  (one block reduction), and optionally the stream mean that draft models
  read.
* `Coefficients` -- `hidden / 128` CTAs, each owning 128 hidden columns
  of all four streams for every row, taken in groups of 16 rows. A CTA keeps
  the slice of the projection weights in registers, recomputes `r'` for
  its slice (so it does not wait for `PostCollapse`) and writes per-row
  partial dot products. The last CTA to finish a row group (an atomic ticket
  per group) sums the group's partials in CTA order and runs the Sinkhorn
  normalization, one 16-lane group per row; the CTAs start at different
  groups, so that different CTAs finish them. The ticket counters reset
  themselves, so the kernel needs no initialization per launch and is
  CUDA-graph safe.
* `CoefficientsMma` -- the same work on tensor cores, taken on SM80 and
  SM12x for the four streams (SM90, whose small decode batches run these
  kernels too, keeps `Coefficients`, which is faster there at six rows):
  `hidden / slice_cols` CTAs (`slice_cols = 64` on high-SM SM12x GPUs where
  `hidden / 64 + 48 <= sm_count`, `128` on SM80 and smaller GPUs), each
  staging `r'` of its columns for a row group in shared memory as BF16,
  then multiplying it by the projection with `mma.sync` m16n8k16 (each of
  eight warps one stream's half of the slice, all 24 mixes). Each warp
  loads its FP32 projection slice with coalesced 128-bit `v4.f32` loads,
  splits it once per CTA into two BF16 terms, `hi = bf16(w)` and
  `lo = bf16(w - hi)`, transposes it through warp-private swizzled shared
  memory into `mma.sync` fragment order, and reuses those packed registers
  across every row group. The sums of squares stay on CUDA cores; the
  partials, tickets and Sinkhorn finish are those of `Coefficients`.

Because the coefficients are needed only at the next boundary, the model
runs them on a side stream inside FULL CUDA graphs (see `mhc_post_pre`):
the critical path keeps only `PostCollapse`. At DeepSeek-V4.1's hidden
size of 5120 the side kernel holds 40 CTAs on SM80 (108 SMs) and 80 CTAs
on high-SM SM12x GPUs (156-188 SMs, leaving room beside a 48-row
`PostCollapse` while halving per-CTA weight traffic and register footprint).
With a CTA per slice and row group it took 120 CTAs at 48 rows, more than
A100's 108 SMs, and `PostCollapse`, whose 640-thread CTAs do not fit on an
SM beside one of them, waited about 14 us for SMs at every boundary. Fewer
side CTAs leave more SMs to the sublayers that run beside them.

Numerics: the residual and the collapse round exactly as the stock kernels
do; the projection reads the BF16 residual (as the PyTorch reference and
the stock large-batch path do; the stock fused small-batch kernel projects
the unrounded FP32 values instead, a difference within BF16 rounding of the
projection's input), and the sums run in a different order, so results
differ from the stock kernels by FP32 rounding of the reductions. The
coefficients stay within about 1e-6 of an FP64 reference. The two BF16
terms of `CoefficientsMma` keep about 16 significant bits of each
projection weight, more than the TF32 projection of the stock SM90 kernel;
their effect on the coefficients is bounded in the tests.

The ticket counters are shared per device, so launches of `Coefficients`
must be ordered on one stream at a time, which the model's boundaries are.
"""
