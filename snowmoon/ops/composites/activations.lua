-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local capture = require("snowmoon.core.capture")
local cuda = require("snowmoon.backend.cuda.elementwise")
local cpu = require("snowmoon.backend.cpu.activations_bf16")
local elementwise = require("snowmoon.backend.cpu.elementwise")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local registry = require("snowmoon.ops.registry")
local replay = require("snowmoon.core.replay")
local tensor = require("snowmoon.core.tensor")

local activations = {}
local op = registry.call

local function input_tensor(value, name)
    assert(tensor.state(value), name .. " expects a tensor")
    return value
end

local function finite(value, name)
    assert(type(value) == "number" and value == value and math.abs(value) < math.huge,
        name .. " must be a finite number")
    return value
end

registry.define{
    name = "activation_cpu_rows", arity = 1, parameters = 2, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, kind, alpha)
        assert(type(kind) == "number" and kind >= 1 and kind <= 6 and kind % 1 == 0,
            "activation_cpu_rows kind must be an integer from 1 to 6")
        assert(type(alpha) == "number" and alpha == alpha and math.abs(alpha) < math.huge,
            "activation_cpu_rows alpha must be a finite number")
        return { shape = inputs[1].shape, kind = kind, alpha = alpha }
    end,
    forward = { cpu = cpu.forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local input = node.arguments[1]
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to("cpu") end
        local input_gradient = tensor.empty(node.plan.shape, "cpu", "float32")
        cpu.backward(tensor.state(input_gradient), node.plan, tensor.state(input), tensor.state(gradient))
        return input_gradient
    end,
    jvp = false,
}

local function relu_gradient(input, gradient)
    return op("where", op("le", input, 0), 0, gradient)
end

registry.define{
    name = "relu_rows", arity = 1, internal = true,
    shape = function(inputs) return { shape = inputs[1].shape, kind = 1, alpha = 0 } end,
    forward = { cpu = elementwise.relu_rows, cuda = cuda.fused_activation_forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local input = tensor.state(node.arguments[1])
        local device = input.buffer.device
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to(device) end
        local result = tensor.empty(input.shape, device, "float32")
        if device == "cpu" then
            elementwise.relu_rows_backward(tensor.state(result), input, tensor.state(gradient))
        else
            cuda.fused_activation_backward(tensor.state(result), node.plan, input, tensor.state(gradient))
        end
        return result
    end,
    higher_order = function(gradient, node) return relu_gradient(node.arguments[1], gradient) end,
    jvp = function(tangents, _, _, input) return relu_gradient(input, tangents[1]) end,
}

registry.define{
    name = "activation_cuda_rows", arity = 1, parameters = 2, internal = true,
    mixed_dtypes = true, bfloat16 = true,
    shape = function(inputs, kind, alpha)
        assert(type(kind) == "number" and kind >= 1 and kind <= 6 and kind % 1 == 0,
            "activation_cuda_rows kind must be an integer from 1 to 6")
        assert(type(alpha) == "number" and alpha == alpha and math.abs(alpha) < math.huge,
            "activation_cuda_rows alpha must be a finite number")
        return { shape = inputs[1].shape, kind = kind, alpha = alpha }
    end,
    forward = { cuda = cuda.fused_activation_forward },
    save_inputs = { 1 },
    backward = function(gradient, node)
        local input = node.arguments[1]
        local gradient_state = tensor.state(gradient)
        if gradient_state.buffer.dtype ~= "float32" then gradient = gradient:cast("float32") end
        if not layout.is_contiguous(tensor.state(gradient)) then gradient = gradient:to("cuda") end
        local input_gradient = tensor.empty(node.plan.shape, "cuda", "float32")
        cuda.fused_activation_backward(tensor.state(input_gradient), node.plan,
            tensor.state(input), tensor.state(gradient))
        return input_gradient
    end,
    jvp = false,
}

local function native(input, kind, alpha)
    local state = tensor.state(input)
    if state and state.count > 0
        and layout.is_contiguous(state) and not capture.current() and not replay.current()
        and not registry.higher_order() and not registry.forward_active() then
        local device, format = state.buffer.device, state.buffer.dtype
        if format == "bfloat16" then
            if device == "cuda" and precision.get("activations") == "bfloat16" then
                return op("activation_cuda_rows", input, kind, alpha or 0)
            elseif device == "cpu" then
                return op("activation_cpu_rows", input, kind, alpha or 0)
            end
        elseif kind == 1 and format == "float32" then
            if device == "cpu" or (device == "cuda" and precision.get("activations") == "float32") then
                return op("relu_rows", input)
            end
        end
    end
end

local function narrow(value)
    local state = tensor.state(value)
    if state and state.buffer.dtype == "bfloat16" then
        return value:cast("float32"), true
    end
    return value, false
end

local function finish(value, narrowed)
    if narrowed then return value:cast("bfloat16") end
    local state = tensor.state(value)
    if state and state.buffer.dtype == "float32" then
        local storage = precision.activation_storage(state.buffer.device, "float32",
            capture.current() ~= nil or replay.current() ~= nil
            or registry.higher_order() or registry.forward_active())
        if storage then return value:cast(storage) end
    end
    return value
end

function activations.relu(input)
    input_tensor(input, "relu")
    local result = native(input, 1)
    if result ~= nil then return result end
    local wide, narrowed = narrow(input)
    return finish(op("where", op("le", wide, 0), 0, wide), narrowed)
end

function activations.leaky_relu(input, negative_slope)
    input_tensor(input, "leaky_relu")
    local slope = negative_slope == nil and 0.01 or finite(negative_slope, "leaky_relu negative_slope")
    local result = native(input, 2, slope)
    if result ~= nil then return result end
    local wide, narrowed = narrow(input)
    return finish(op("where", op("lt", wide, 0), op("mul", wide, slope), wide), narrowed)
end

local function elu_wide(input, alpha)
    local negative = op("lt", input, 0)
    -- Clamp the exponential input branch so unused positive values cannot overflow.
    local safe = op("where", negative, input, 0)
    local curve = op("mul", alpha, op("sub", op("exp", safe), 1))
    return op("where", negative, curve, input)
end

function activations.elu(input, alpha)
    input_tensor(input, "elu")
    alpha = alpha == nil and 1 or finite(alpha, "elu alpha")
    local result = native(input, 3, alpha)
    if result ~= nil then return result end
    local wide, narrowed = narrow(input)
    return finish(elu_wide(wide, alpha), narrowed)
end

function activations.selu(input)
    input_tensor(input, "selu")
    local alpha = 1.6732632423543772
    local scale = 1.0507009873554805
    local result = native(input, 4, alpha)
    if result ~= nil then return result end
    local wide, narrowed = narrow(input)
    return finish(op("mul", scale, elu_wide(wide, alpha)), narrowed)
end

function activations.sigmoid(input)
    input_tensor(input, "sigmoid")
    local result = native(input, 5)
    if result ~= nil then return result end
    local wide, narrowed = narrow(input)
    return finish(op("sigmoid", wide), narrowed)
end

function activations.tanh(input)
    input_tensor(input, "tanh")
    local result = native(input, 6)
    if result ~= nil then return result end
    local wide, narrowed = narrow(input)
    return finish(op("tanh", wide), narrowed)
end

return activations
