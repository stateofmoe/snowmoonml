-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local layout = require("snowmoon.core.layout")
local dtype = require("snowmoon.core.dtype")
local openblas = require("snowmoon.backend.cpu.openblas")
local blas_matmul = openblas and openblas.matmul
if not blas_matmul then
    local accelerate = require("snowmoon.backend.cpu.accelerate")
    if accelerate then
        blas_matmul = require("snowmoon.backend.cpu.cblas_matmul")(accelerate)
    end
end

local function dot_floating(a, b, row, column, inner, left_stride, right_stride)
    local value = 0
    for k = 0, inner - 1 do
        value = value + a[row + k * left_stride] * b[column + k * right_stride]
    end
    return value
end

local round = dtype.scalar
local function dot_narrow(a, b, row, column, inner, left_stride, right_stride, decode)
    local value = 0
    for k = 0, inner - 1 do
        local left = decode(a[row + k * left_stride])
        local right = decode(b[column + k * right_stride])
        value = round(value + round(left * right))
    end
    return value
end

return function(output, plan, inputs)
    if output.count == 0 then
        return
    end
    local left, right = inputs[1], inputs[2]
    local narrow = dtype.is_narrow_float(left.buffer.dtype)
    if not narrow and blas_matmul and blas_matmul(output, plan, left, right) then
        return
    end
    local dot = narrow and dot_narrow or dot_floating
    local decode = narrow and dtype.resolve(left.buffer.dtype).decode
    local a, b, result = left.buffer.data, right.buffer.data, output.buffer.data
    local inner, left_stride, right_stride = plan.inner, plan.left_inner_stride, plan.right_inner_stride
    local rows, columns = plan.rows, plan.columns
    local row_stride, column_stride = plan.left_row_stride, plan.right_column_stride
    if not narrow and rows >= 4 then
        -- Reuse each right-hand value across eight output rows, then a
        -- four-row block and scalar tail. Per-output multiply/add order is
        -- unchanged, so results match dot_floating bitwise.
        local index = 0
        for batch = 0, plan.batches - 1 do
            local base_a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
            local base_b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
            local row = 0
            while row + 8 <= rows do
                local row0 = base_a + row * row_stride
                local row1, row2, row3 = row0 + row_stride, row0 + row_stride * 2, row0 + row_stride * 3
                local row4, row5, row6, row7 = row0 + row_stride * 4, row0 + row_stride * 5,
                    row0 + row_stride * 6, row0 + row_stride * 7
                for column = 0, columns - 1 do
                    local left0, left1, left2, left3 = row0, row1, row2, row3
                    local left4, left5, left6, left7 = row4, row5, row6, row7
                    local right_index = base_b + column * column_stride
                    local value0, value1, value2, value3 = 0, 0, 0, 0
                    local value4, value5, value6, value7 = 0, 0, 0, 0
                    for _ = 0, inner - 1 do
                        local right_value = b[right_index]
                        value0 = value0 + a[left0] * right_value
                        value1 = value1 + a[left1] * right_value
                        value2 = value2 + a[left2] * right_value
                        value3 = value3 + a[left3] * right_value
                        value4 = value4 + a[left4] * right_value
                        value5 = value5 + a[left5] * right_value
                        value6 = value6 + a[left6] * right_value
                        value7 = value7 + a[left7] * right_value
                        left0 = left0 + left_stride
                        left1 = left1 + left_stride
                        left2 = left2 + left_stride
                        left3 = left3 + left_stride
                        left4 = left4 + left_stride
                        left5 = left5 + left_stride
                        left6 = left6 + left_stride
                        left7 = left7 + left_stride
                        right_index = right_index + right_stride
                    end
                    local target = index + row * columns + column
                    result[target] = value0
                    result[target + columns] = value1
                    result[target + columns * 2] = value2
                    result[target + columns * 3] = value3
                    result[target + columns * 4] = value4
                    result[target + columns * 5] = value5
                    result[target + columns * 6] = value6
                    result[target + columns * 7] = value7
                end
                row = row + 8
            end
            if row + 4 <= rows then
                local row0 = base_a + row * row_stride
                local row1, row2, row3 = row0 + row_stride, row0 + row_stride * 2, row0 + row_stride * 3
                for column = 0, columns - 1 do
                    local left0, left1, left2, left3 = row0, row1, row2, row3
                    local right_index = base_b + column * column_stride
                    local value0, value1, value2, value3 = 0, 0, 0, 0
                    for _ = 0, inner - 1 do
                        local right_value = b[right_index]
                        value0 = value0 + a[left0] * right_value
                        value1 = value1 + a[left1] * right_value
                        value2 = value2 + a[left2] * right_value
                        value3 = value3 + a[left3] * right_value
                        left0 = left0 + left_stride
                        left1 = left1 + left_stride
                        left2 = left2 + left_stride
                        left3 = left3 + left_stride
                        right_index = right_index + right_stride
                    end
                    local target = index + row * columns + column
                    result[target] = value0
                    result[target + columns] = value1
                    result[target + columns * 2] = value2
                    result[target + columns * 3] = value3
                end
                row = row + 4
            end
            for tail = row, rows - 1 do
                local row_offset = base_a + tail * row_stride
                for column = 0, columns - 1 do
                    local column_offset = base_b + column * column_stride
                    result[index + tail * columns + column] = dot_floating(a, b, row_offset, column_offset,
                        inner, left_stride, right_stride)
                end
            end
            index = index + rows * columns
        end
        return
    end
    local index = 0
    for batch = 0, plan.batches - 1 do
        local base_a = layout.offset(batch, plan.batch_shape, plan.left_batch_strides, left.offset)
        local base_b = layout.offset(batch, plan.batch_shape, plan.right_batch_strides, right.offset)
        for row = 0, rows - 1 do
            local row_offset = base_a + row * row_stride
            for column = 0, columns - 1 do
                local column_offset = base_b + column * column_stride
                result[index] = dot(a, b, row_offset, column_offset, inner, left_stride, right_stride, decode)
                index = index + 1
            end
        end
    end
end
