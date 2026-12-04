# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe launch definition for SM120 FP8 PTPC GEMM."""

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from ._fp8_ptpc_layout import PtpcLayout
from ._fp8_ptpc_mainloop import fp8_ptpc_mainloop


class Fp8PtpcGemm(PtpcLayout):
    @cute.jit
    def __call__(
        self,
        a_ptr: Int64,
        b_ptr: Int64,
        sa_ptr: Int64,
        sb_ptr: Int64,
        bias_ptr: Int64,
        y_ptr: Int64,
        partials: Int64,
        counters: Int64,
        rows: Int32,
        a_stride: Int32,
        y_stride: Int32,
        sa_is_vec: Int32,
        sb_is_vec: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            buf: cute.struct.Align[cute.struct.MemRange[Uint32, self.buf_words], 16]
            last: cute.struct.MemRange[Int32, 1]

        fp8_ptpc_mainloop(
            self,
            a_ptr,
            b_ptr,
            sa_ptr,
            sb_ptr,
            bias_ptr,
            y_ptr,
            partials,
            counters,
            rows,
            a_stride,
            y_stride,
            sa_is_vec,
            sb_is_vec,
            Storage,
        ).launch(
            grid=(self.n_blocks, self.splits, 1),
            block=[self.threads, 1, 1],
            smem=Storage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            use_pdl=self.pdl,
        )
