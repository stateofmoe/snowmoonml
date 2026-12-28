-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local bit = require("bit")
local ffi = require("ffi")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")

local cpu = {}

local function read(input, strides, shape, index)
    if input.buffer then
        return input.buffer.data[layout.offset(index, shape, strides, input.offset)]
    end
    return input.scalar
end

cpu.read = read

local function flat(input, count)
    -- A nonempty broadcast with the same element count cannot repeat values.
    if input.buffer and input.count == count and layout.is_contiguous(input) then
        return input.buffer.data + input.offset
    end
end

function cpu.unary(operation)
    return function(output, plan, inputs)
        local data = output.buffer.data
        if output.count == 0 then return end
        local source = flat(inputs[1], output.count)
        if source then
            for index = 0, output.count - 1 do data[index] = operation(source[index]) end
            return
        end
        for index = 0, output.count - 1 do
            data[index] = operation(read(inputs[1], plan.input_strides[1], plan.shape, index))
        end
    end
end

function cpu.binary(operation)
    return function(output, plan, inputs)
        local data = output.buffer.data
        if output.count == 0 then return end
        local a, b = inputs[1], inputs[2]
        local left, right = flat(a, output.count), flat(b, output.count)
        if left and right then
            for index = 0, output.count - 1 do data[index] = operation(left[index], right[index]) end
            return
        end
        if left and not b.buffer then
            local scalar = b.scalar
            for index = 0, output.count - 1 do data[index] = operation(left[index], scalar) end
            return
        end
        if right and not a.buffer then
            local scalar = a.scalar
            for index = 0, output.count - 1 do data[index] = operation(scalar, right[index]) end
            return
        end
        local axis = #plan.shape
        local width = plan.shape[axis]
        if width and width > 1 then
            local row = left and plan.input_strides[2][axis] == 1 and flat(b, width)
            if row then
                for start = 0, output.count - 1, width do
                    for column = 0, width - 1 do
                        local index = start + column
                        data[index] = operation(left[index], row[column])
                    end
                end
                return
            end
            row = right and plan.input_strides[1][axis] == 1 and flat(a, width)
            if row then
                for start = 0, output.count - 1, width do
                    for column = 0, width - 1 do
                        local index = start + column
                        data[index] = operation(row[column], right[index])
                    end
                end
                return
            end
        end
        for index = 0, output.count - 1 do
            local x = read(a, plan.input_strides[1], plan.shape, index)
            local y = read(b, plan.input_strides[2], plan.shape, index)
            data[index] = operation(x, y)
        end
    end
end

function cpu.where(output, plan, inputs)
    local data = output.buffer.data
    if output.count == 0 then return end
    local condition, yes, no = inputs[1], inputs[2], inputs[3]
    local choose_nonzero = yes.buffer ~= nil
    local value, scalar = yes, no
    if not choose_nonzero then value, scalar = no, yes end
    local source = not scalar.buffer and flat(value, output.count)
    if source then
        local shape = plan.shape
        local axis = #shape
        -- Common for frame and token masks with one value per contiguous row.
        local width = plan.input_strides[1][axis] == 0 and shape[axis] or 1
        local rows = output.count / width
        local mask = flat(condition, rows)
        if mask then
            local fallback = scalar.scalar
            if width == 1 then
                for index = 0, rows - 1 do
                    data[index] = ((mask[index] ~= 0) == choose_nonzero) and source[index] or fallback
                end
            else
                for row = 0, rows - 1 do
                    local first, last = row * width, (row + 1) * width - 1
                    if (mask[row] ~= 0) == choose_nonzero then
                        for index = first, last do data[index] = source[index] end
                    else
                        for index = first, last do data[index] = fallback end
                    end
                end
            end
            return
        end
        if condition.buffer then
            local mask, mask_strides = condition.buffer.data, plan.input_strides[1]
            local mask_base, fallback = condition.offset, scalar.scalar
            if width == 1 then
                for row = 0, rows - 1 do
                    local selected = mask[layout.offset(row, shape, mask_strides, mask_base)]
                    data[row] = ((selected ~= 0) == choose_nonzero) and source[row] or fallback
                end
            else
                for row = 0, rows - 1 do
                    local selected = (mask[layout.offset(row * width, shape, mask_strides, mask_base)] ~= 0)
                        == choose_nonzero
                    local first, last = row * width, (row + 1) * width - 1
                    if selected then
                        for index = first, last do data[index] = source[index] end
                    else
                        for index = first, last do data[index] = fallback end
                    end
                end
            end
            return
        end
    end
    for index = 0, output.count - 1 do
        local selected = read(condition, plan.input_strides[1], plan.shape, index)
        local branch = selected ~= 0 and 2 or 3
        data[index] = read(inputs[branch], plan.input_strides[branch], plan.shape, index)
    end
end

function cpu.add3(output, plan, inputs)
    local data = output.buffer.data
    if output.count == 0 then return end
    local shape = plan.shape
    for index = 0, output.count - 1 do
        data[index] = read(inputs[1], plan.input_strides[1], shape, index)
            + read(inputs[2], plan.input_strides[2], shape, index)
            + read(inputs[3], plan.input_strides[3], shape, index)
    end
end

function cpu.copy(destination, source)
    if source.count == 0 then return end
    local target_data, source_data = destination.buffer.data, source.buffer.data
    if layout.is_contiguous(destination) then
        ffi.copy(target_data + destination.offset, source_data + source.offset,
            source.count * dtype.resolve(source.buffer.dtype).bytes)
        return
    end
    for index = 0, source.count - 1 do
        local offset = layout.offset(index, destination.shape, destination.strides, destination.offset)
        target_data[offset] = source_data[source.offset + index]
    end
end

function cpu.pack(destination, source)
    if source.count == 0 then return end
    if layout.is_contiguous(source) then
        ffi.copy(destination, source.buffer.data + source.offset, source.count * dtype.resolve(source.buffer.dtype).bytes)
        return
    end
    for index = 0, source.count - 1 do
        local offset = layout.offset(index, source.shape, source.strides, source.offset)
        destination[index] = source.buffer.data[offset]
    end
end

local band, bor, bnot, arshift = bit.band, bit.bor, bit.bnot, bit.arshift

local function negative_number_mask(word, magnitude)
    -- Interpret the sign only for IEEE-754 values up through infinity. NaNs pass through.
    return band(arshift(word, 31), arshift(magnitude - 0x7f800001, 31))
end

function cpu.relu_rows(output, _, inputs)
    local source = inputs[1]
    local values = ffi.cast("const uint32_t *", source.buffer.data + source.offset)
    local destination = ffi.cast("uint32_t *", output.buffer.data)
    for i = 0, source.count - 1 do
        local word = values[i]
        destination[i] = band(word, bnot(negative_number_mask(word, band(word, 0x7fffffff))))
    end
end

function cpu.relu_rows_backward(output, input, gradient)
    local values = ffi.cast("const uint32_t *", input.buffer.data + input.offset)
    local upstream = ffi.cast("const uint32_t *", gradient.buffer.data + gradient.offset)
    local destination = ffi.cast("uint32_t *", output.buffer.data)
    for i = 0, input.count - 1 do
        local word = values[i]
        local magnitude = band(word, 0x7fffffff)
        local inactive = bor(negative_number_mask(word, magnitude), arshift(magnitude - 1, 31))
        destination[i] = band(upstream[i], bnot(inactive))
    end
end

return cpu
