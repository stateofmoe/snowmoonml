-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local cpu = require("snowmoon.backend.cpu.cross_entropy")
local cuda = require("snowmoon.backend.cuda.cross_entropy")
local capture = require("snowmoon.core.capture")
local dtype = require("snowmoon.core.dtype")
local layout = require("snowmoon.core.layout")
local shifted_log_sum = require("snowmoon.ops.composites.logsumexp").shifted_log_sum
local registry = require("snowmoon.ops.registry")
local tensor = require("snowmoon.core.tensor")

-- The CUDA backend fuses bounded rows and uses the composition beyond this width.
local max_fused_classes = 1024
local int64 = dtype.resolve("int64")
local op = registry.call

local function prepare_rows(output, plan, inputs)
    local labels, mask = inputs[1], inputs[2]
    local result, source = output.buffer.data, labels.buffer.data
    local mask_data = mask.buffer and mask.buffer.data
    for row = 0, labels.count - 1 do
        local label = source[labels.offset + row * labels.strides[1]]
        local active = label ~= plan.ignore_index
            and (not mask_data or mask_data[mask.offset + row * mask.strides[1]] ~= 0)
        if plan.flags then
            result[row] = active and 1 or 0
        else
            result[row] = active and label or 1
        end
    end
end

registry.define{
    name = "cross_entropy_targets", arity = 2, parameters = 2, internal = true, scalars = true,
    index_argument = 1, mask_argument = 2, boolean_mask = true,
    shape = function(inputs, ignore_index, flags)
        local labels = inputs[1]
        return { shape = labels.shape, dtype = flags and "float32" or labels.buffer.dtype,
            ignore_index = ignore_index, flags = flags }
    end,
    forward = { cpu = prepare_rows, cuda = cuda.prepare_rows },
}

registry.define{
    name = "cross_entropy_rows", arity = 2, internal = true,
    index_argument = 2, mask_argument = 2, save_inputs = { 1, 2 },
    bfloat16 = true, mixed_dtypes = true,
    shape = function(inputs) return { shape = { inputs[1].shape[1] }, dtype = "float32" } end,
    forward = { cpu = cpu.forward, cuda = cuda.forward },
    backward = function(gradient, node)
        local scores = tensor.state(node.arguments[1])
        local labels = tensor.state(node.arguments[2])
        local value = gradient
        if not layout.is_contiguous(tensor.state(value)) then value = value:to(value:device()) end
        if gradient:device() == "cpu" then
            local result = tensor.empty(scores.shape, "cpu", "float32")
            cpu.backward(tensor.state(result), node.plan, tensor.state(value), scores, labels)
            return result
        end
        local result = tensor.empty(scores.shape, "cuda", "float32")
        cuda.backward(tensor.state(result), node.plan, scores, labels, tensor.state(value))
        return result
    end,
    jvp = function(d, output, plan, logits, labels)
        local tangent = d[1] or tensor.full_like(logits, 0, "float32")
        local shifted = logits - logits:max(2, true)
        local log_norm = shifted_log_sum(shifted, 2)
        local probabilities = (shifted - log_norm):exp()
        local selected = op("select_class", tangent, labels)
        return (probabilities * tangent):sum(2) - selected
    end,
    higher_order = function(gradient, node)
        local logits, labels = unpack(node.arguments)
        local rows, classes = logits:shape()[1], logits:shape()[2]
        local shifted = logits - logits:max(2, true)
        local log_norm = shifted_log_sum(shifted, 2)
        local probabilities = (shifted - log_norm):exp()
        local labels_2d = labels:contiguous():reshape({ rows, 1 })
        local ones = tensor.full_like(labels, 1, "float32"):reshape({ rows, 1 })
        local one_hot = op("scatter", tensor.full_like(logits, 0, "float32"), labels_2d, ones, 2)
        local scale = gradient:contiguous():reshape({ rows, 1 })
        return scale * (probabilities - one_hot), nil
    end,
}

local min_cpu_fused_classes = 16

local function row_losses(logits, targets, scores, labels)
    local classes = scores.shape[#scores.shape]
    local fused = (scores.buffer.dtype == "float32" or scores.buffer.dtype == "bfloat16")
        and not capture.current() and not registry.higher_order()
        and layout.is_contiguous(scores) and layout.is_contiguous(labels)
        and ((scores.buffer.device == "cpu" and (scores.buffer.dtype == "float32" or classes >= min_cpu_fused_classes))
            or (scores.buffer.device == "cuda" and classes <= max_fused_classes))
    if fused then return op("cross_entropy_rows", logits, targets) end
    local shifted = logits - logits:max(2, true)
    local log_norm = shifted_log_sum(shifted, 2):reshape({ scores.shape[1] })
    return log_norm - op("select_class", shifted, targets)
end

local function loss_options(options, rank)
    if options == nil then return "mean", rank, nil, nil, 0, nil, "weight_sum" end
    assert(type(options) == "table", "expected cross_entropy options table")
    for key in pairs(options) do
        assert(key == "axis" or key == "reduction" or key == "ignore_index" or key == "mask"
            or key == "label_smoothing" or key == "validate_targets"
            or key == "class_weight" or key == "sample_weight" or key == "normalization",
            "unknown cross_entropy option: " .. tostring(key))
    end
    local reduction, ignore, mask = options.reduction, options.ignore_index, options.mask
    if reduction == nil then reduction = "mean" end
    assert(reduction == "none" or reduction == "sum" or reduction == "mean" or reduction == "parts",
        "cross_entropy reduction must be 'none', 'sum', 'mean', or 'parts'")
    if ignore ~= nil then
        local ok, encoded = pcall(int64.encode, ignore)
        assert(ok, "cross_entropy ignore_index must be an exact signed integer")
        ignore = encoded
    end
    local axis = options.axis == nil and rank or options.axis
    layout.index(axis, rank, "cross_entropy class axis")
    local smoothing, validate = options.label_smoothing, options.validate_targets
    if smoothing == nil then smoothing = 0 end
    assert(type(smoothing) == "number" and smoothing >= 0 and smoothing <= 1,
        "cross_entropy label_smoothing must be between 0 and 1")
    assert(validate == nil or type(validate) == "boolean", "cross_entropy validate_targets must be a boolean")
    local normalization = options.normalization
    if normalization == nil then normalization = "weight_sum" end
    assert(normalization == "weight_sum" or normalization == "active_count",
        "cross_entropy normalization must be 'weight_sum' or 'active_count'")
    return reduction, axis, ignore, mask, smoothing, validate, normalization
end

local function validate_probabilities(targets, active, target_dtype)
    capture.require_eager("cross_entropy target validation")
    local tolerance = target_dtype == "bfloat16" and 0.004 or (target_dtype == "float64" and 1e-12 or 1e-5)
    local detached = targets:detach()
    local in_range = (op("le", 0, detached) * op("le", detached, 1)):cast("bool"):all(2)
    local unit_mass = op("le", (detached:sum(2) - 1):abs(), tolerance)
    local valid = op("where", in_range, unit_mass, 0)
    if active then valid = op("where", active, valid, 1) end
    assert(valid:all():get(), "cross_entropy probability targets must be finite, in [0, 1], and sum to one")
end

local function select_weight(weight, targets)
    local classes = weight:shape()[1]
    return op("select_class", weight:expand({ targets:numel(), classes }), targets)
end

local function distribution_losses(logits, targets, dense, smoothing, classes, class_weight, weight_mean)
    -- Track the shift so the winning logit's gradient retains the small tail.
    local shifted = logits - logits:max(2, true)
    local logp = shifted - shifted_log_sum(shifted, 2)
    if dense then
        if smoothing == 1 then
            targets = op("where", 0, targets, 1 / classes)
        elseif smoothing > 0 then
            targets = (1 - smoothing) * targets + smoothing / classes
        end
        if class_weight then targets = targets * class_weight end
        local mass = class_weight and weight_mean and targets:sum(2) or nil
        return -op("weighted_log_probability", targets, logp):sum(2), mass
    end
    local selected = op("select_class", logp, targets)
    if class_weight then
        local uniform = -op("weighted_log_probability", class_weight, logp):mean(2)
        local uniform_mass = weight_mean and class_weight:mean() or nil
        if smoothing == 1 then
            local mass = uniform_mass and uniform_mass:expand({ targets:numel() }) or nil
            return uniform + op("where", 0, selected, 0), mass
        end
        local selected_weight = select_weight(class_weight, targets)
        local mass = weight_mean and ((1 - smoothing) * selected_weight + smoothing * uniform_mass) or nil
        return smoothing * uniform - (1 - smoothing) * op("weighted_log_probability", selected_weight, selected), mass
    end
    local uniform = -logp:sum(2) / classes
    if smoothing == 1 then return uniform + op("where", 0, selected, 0) end
    return smoothing * uniform - (1 - smoothing) * selected
end

local function packed_reshape(value, shape)
    local state = tensor.state(value)
    if layout.same_shape(state.shape, shape) then return value end
    if not layout.is_contiguous(state) then value = value:clone({ memory_format = "contiguous" }) end
    return value:reshape(shape)
end

local function loss_weight(value, shape, device, name)
    if value == nil then return nil end
    local state = tensor.state(value)
    assert(state and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
        or state.buffer.dtype == "bfloat16")
        and state.buffer.device == device and layout.same_shape(state.shape, shape),
        "cross_entropy " .. name .. " must be an FP32, FP64, or BF16 tensor of the expected shape on the logits device")
    value = value:detach()
    return state.buffer.dtype == "bfloat16" and value:cast("float32") or value
end

return function(logits, targets, options)
    local scores, labels = tensor.state(logits), tensor.state(targets)
    assert(scores and #scores.shape >= 1 and scores.count > 0, "cross_entropy expects non-empty logits with a class axis")
    assert(scores.buffer.dtype == "float32" or scores.buffer.dtype == "float64"
        or dtype.is_narrow_float(scores.buffer.dtype),
        "cross_entropy logits must be float32, bfloat16, float16, or float64")
    local rank = #scores.shape
    local reduction, axis, ignore, mask, smoothing, validate, normalization = loss_options(options, rank)
    local weight_mean = (reduction == "mean" or reduction == "parts") and normalization == "weight_sum"
    local target_shape, order = {}, {}
    for dimension, extent in ipairs(scores.shape) do
        if dimension ~= axis then
            target_shape[#target_shape + 1] = extent
            order[#order + 1] = dimension
        end
    end
    assert(labels, "cross_entropy expects a target tensor")
    local label_type = labels.buffer.dtype
    local dense = not dtype.is_integer(label_type) and layout.same_shape(labels.shape, scores.shape)
    if dense then
        assert(label_type == "float32" or label_type == "float64" or label_type == "bfloat16",
            "cross_entropy probability targets must be float32, float64, or bfloat16")
        assert(ignore == nil, "cross_entropy ignore_index applies only to integer targets; use mask for probabilities")
    else
        assert(layout.same_shape(labels.shape, target_shape),
            "cross_entropy expects one target per sample (logits shape without the class axis) or probabilities matching logits")
        assert(dtype.is_integer(label_type), "cross_entropy expects int32 or int64 class targets; use sm.indices")
    end
    assert(not validate or dense, "cross_entropy validate_targets applies only to probability targets")
    assert(labels.buffer.device == scores.buffer.device, "tensor devices must match")
    if mask ~= nil then
        local state = tensor.state(mask)
        assert(state and layout.same_shape(state.shape, target_shape) and state.buffer.device == scores.buffer.device
            and (state.buffer.dtype == "float32" or state.buffer.dtype == "float64"
                or state.buffer.dtype == "bool"),
            "cross_entropy mask must be FP32, FP64, or bool and match the target shape and logits device")
    end

    local classes = scores.shape[axis]
    local samples = scores.count / classes
    local device = scores.buffer.device
    local class_weight = loss_weight(options and options.class_weight, { classes }, device, "class_weight")
    local sample_weight = loss_weight(options and options.sample_weight, target_shape, device, "sample_weight")
    if sample_weight then sample_weight = packed_reshape(sample_weight, { samples }) end
    if axis ~= rank then
        order[rank] = axis
        logits = logits:permute(order)
        if dense then targets = targets:permute(order) end
    end
    local bf16_device = scores.buffer.device == "cuda" and classes <= max_fused_classes
        or scores.buffer.device == "cpu" and classes >= min_cpu_fused_classes
    local bf16_fused = scores.buffer.dtype == "bfloat16" and bf16_device
        and not dense and smoothing == 0 and ignore == nil and mask == nil
        and sample_weight == nil and class_weight == nil
        and not capture.current() and not registry.higher_order()
        and axis == rank and layout.is_contiguous(scores) and layout.is_contiguous(labels)
    if dtype.is_narrow_float(scores.buffer.dtype) and not bf16_fused then logits = logits:cast("float32") end
    logits = packed_reshape(logits, { samples, classes })
    if label_type == "bfloat16" then targets = targets:cast("float32") end
    targets = packed_reshape(targets, dense and { samples, classes } or { samples })
    local active
    if ignore ~= nil or mask ~= nil then
        if mask then mask = packed_reshape(mask, { samples }) end
        if dense then
            if mask:dtype() == "bool" then mask = mask:cast(scores.buffer.dtype) end
            active = 1 - mask:eq(0)
            if active:dtype() ~= tensor.state(targets).buffer.dtype then
                active = active:cast(tensor.state(targets).buffer.dtype)
            end
            targets = op("where", active:reshape({ samples, 1 }), targets, 0)
        else
            active = op("cross_entropy_targets", targets, mask or 1, ignore, true)
            targets = op("cross_entropy_targets", targets, mask or 1, ignore, false)
        end
        local logits_format = tensor.state(logits).buffer.dtype
        if active:dtype() ~= logits_format then active = active:cast(logits_format) end
        -- Remove excluded scores before normalizing so even non-finite padding has zero gradient.
        logits = op("where", active:reshape({ samples, 1 }), logits, 0)
    end
    if validate then validate_probabilities(targets, active, label_type) end

    local distribution = dense or smoothing > 0
    if class_weight and not distribution then
        -- An unsmoothed class ID uses one coefficient for the whole row.
        local selected = select_weight(class_weight, targets)
        sample_weight = sample_weight and sample_weight * selected or selected
        class_weight = nil
    end
    local nonzero_weight
    if sample_weight then
        if active then sample_weight = op("where", active, sample_weight, 0) end
        nonzero_weight = sample_weight:eq(0):eq(0)
        local included = nonzero_weight:reshape({ samples, 1 })
        logits = op("where", included, logits, 0)
        if dense then targets = op("where", included, targets, 0) end
    end

    local losses, mass
    if distribution then
        losses, mass = distribution_losses(logits, targets, dense, smoothing, classes, class_weight, weight_mean)
    else
        losses = row_losses(logits, targets, tensor.state(logits), tensor.state(targets))
    end
    if sample_weight then
        losses = op("where", nonzero_weight, losses * sample_weight, 0)
        if weight_mean then mass = mass and mass * sample_weight or sample_weight end
    end
    if active then losses = op("where", active, losses, 0) end
    if reduction == "none" then return packed_reshape(losses, target_shape) end
    local total = losses:sum()
    if reduction == "sum" then return total end
    if mass and active then mass = op("where", active, mass, 0) end
    local denominator = mass and mass:sum() or (active and active:sum() or samples)
    if reduction == "parts" then
        if type(denominator) == "number" then
            -- Use the loss as the device anchor, including during JIT capture.
            denominator = op("where", total:detach(), denominator, denominator)
        end
        return total, denominator
    end
    if mass then
        local empty = denominator:eq(0)
        return op("where", empty, 0, total / op("where", empty, 1, denominator))
    end
    return total / (active and op("maximum", denominator, 1) or denominator)
end
