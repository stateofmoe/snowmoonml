-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local accelerate = require("snowmoon.backend.cpu.accelerate")
local capture = require("snowmoon.core.capture")
local cuda = require("snowmoon.backend.cuda.compiler")
local dtype = require("snowmoon.core.dtype")
local forward = require("snowmoon.autograd.forward")
local layout = require("snowmoon.core.layout")
local optimizer = require("snowmoon.optim.optimizer")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local float_slot = ffi.typeof("float[1]")
local tile_size = 8192
local tile, vector_scale, vector_subtract
if accelerate then
    ffi.cdef[[
    void vDSP_vsmul(const float *input, long input_stride, const float *scalar,
        float *output, long output_stride, unsigned long count);
    void vDSP_vsub(const float *subtrahend, long subtrahend_stride, const float *minuend,
        long minuend_stride, float *output, long output_stride, unsigned long count);
    ]]
    tile = ffi.new("float[?]", tile_size)
    vector_scale, vector_subtract = accelerate.vDSP_vsmul, accelerate.vDSP_vsub
end

local function cpu_step(target, source, rate)
    local values = target.buffer.data + target.offset
    local gradients = source.buffer.data + source.offset
    if tile and target.count >= tile_size then
        local scalar = float_slot(rate)
        -- Keep the separately rounded product and reuse a bounded scratch tile.
        for start = 0, target.count - 1, tile_size do
            local length = math.min(tile_size, target.count - start)
            local parameters = values + start
            vector_scale(gradients + start, 1, scalar, tile, 1, length)
            vector_subtract(tile, 1, parameters, 1, parameters, 1, length)
        end
        return
    end
    local delta = float_slot()
    for index = 0, target.count - 1 do
        delta[0] = rate * gradients[index]
        values[index] = values[index] - delta[0]
    end
end

local function cuda_step(target, source, rate)
    local args = ffi.new("sm_sgd[1]", {{
        parameter = target.buffer.data + target.offset, gradient = source.buffer.data + source.offset,
        count = target.count, rate = rate,
    }})
    cuda.enqueue("sm_sgd_kernel", target.count, args, target, source)
end

local function try_fused(active)
    if capture.current() or replay.current() or forward.active() then return false end
    local written = {}
    for _, entry in ipairs(active) do
        local target = tensor.state(entry.parameter)
        local device = target.buffer.device
        if (device ~= "cpu" and device ~= "cuda") or target.buffer.dtype ~= "float32"
            or written[target.buffer] or target.count == 0 or not layout.is_contiguous(target) then
            return false
        end
        written[target.buffer] = true
    end
    for _, entry in ipairs(active) do
        local source = tensor.state(entry.gradient)
        -- Preserve staged updates when any gradient aliases a parameter being updated.
        if written[source.buffer] or not layout.is_contiguous(source) then return false end
    end
    for _, entry in ipairs(active) do
        local target, source = tensor.state(entry.parameter), tensor.state(entry.gradient)
        local run = target.buffer.device == "cuda" and cuda_step or cpu_step
        run(target, source, dtype.scalar(entry.settings.lr))
        tensor.bump(target)
    end
    return true
end

local function update(_, gradient, _, settings)
    return settings.lr * gradient
end

return function(parameters, options)
    return optimizer.new(parameters, "SGD", optimizer.options({ lr = 0.01 }, options), update, try_fused)
end
