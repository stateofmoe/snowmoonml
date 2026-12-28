-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local layout = require("snowmoon.core.layout")
local matrix_layout = require("snowmoon.backend.blas_layout")

ffi.cdef[[
void cblas_sgemm(int layout, int trans_a, int trans_b, int rows, int columns, int inner,
    float alpha, const float *a, int lda, const float *b, int ldb, float beta, float *output, int ldc);
void cblas_dgemm(int layout, int trans_a, int trans_b, int rows, int columns, int inner,
    double alpha, const double *a, int lda, const double *b, int ldb, double beta, double *output, int ldc);
]]

return function(library)
    local sgemm, dgemm = library.cblas_sgemm, library.cblas_dgemm
    local function matmul(output, plan, left, right)
        local a_op, lda = matrix_layout(plan.rows, plan.inner, plan.left_row_stride, plan.left_inner_stride)
        local b_op, ldb = matrix_layout(plan.inner, plan.columns, plan.right_inner_stride, plan.right_column_stride)
        if plan.inner == 0 or not lda or not ldb
            or math.max(plan.rows, plan.inner, plan.columns, lda, ldb) > 2147483647 then
            return false
        end
        local gemm = left.buffer.dtype == "float64" and dgemm or sgemm
        for batch = 0, plan.batches - 1 do
            local a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
            local b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
            local out = output.buffer.data + batch * plan.rows * plan.columns
            gemm(101, a_op and 112 or 111, b_op and 112 or 111, plan.rows, plan.columns, plan.inner,
                1, left.buffer.data + a, lda, right.buffer.data + b, ldb, 0, out, plan.columns)
        end
        return true
    end

    -- Keep mixed integer and float CBLAS calls in the FFI interpreter on arm64.
    if jit.arch == "arm64" then jit.off(matmul) end
    return matmul
end
