-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local dtype = require("snowmoon.core.dtype")
local forward = require("snowmoon.autograd.forward")
local gradients = require("snowmoon.ops.gradients")
local layout = require("snowmoon.core.layout")
local precision = require("snowmoon.core.precision")
local replay = require("snowmoon.core.replay")
local tape = require("snowmoon.autograd.tape")
local tensor = require("snowmoon.core.tensor")

local backward = {}

local function topological_order(graph, result)
    local order, seen, stack = {}, {}, { { value = result } }
    while #stack > 0 do
        local frame = stack[#stack]
        local value = frame.value
        if frame.expanded then
            order[#order + 1] = value
            stack[#stack] = nil
        elseif seen[value] then
            stack[#stack] = nil
        else
            seen[value], frame.expanded = true, true
            local node = tape.backward_node(graph, value)
            if node then
                for index = node.arity, 1, -1 do
                    local parent = node.parents[index]
                    if parent then
                        stack[#stack + 1] = { value = parent }
                    end
                end
            end
        end
    end
    return order
end

local function seed_gradient(value, seed)
    local result = assert(tensor.state(value), "backward expects a tensor result")
    local gradient_dtype = dtype.gradient(result.buffer.dtype)
    if seed == nil then
        assert(result.count == 1, "a result with multiple or zero elements needs an explicit gradient")
        return tensor.full_like(value, 1, gradient_dtype)
    end
    local source = assert(tensor.state(seed), "backward gradient must be a tensor")
    assert(layout.same_shape(source.shape, result.shape), "backward gradient must match the result shape")
    assert(source.buffer.device == result.buffer.device and source.buffer.dtype == gradient_dtype,
        "backward gradient must be " .. gradient_dtype .. " on the result device")
    return seed
end

local function collection_indices(size, fractions)
    local indices = {}
    for _, fraction in ipairs(fractions) do
        assert(fraction > 0 and fraction < 1, "backward collection fraction must be between zero and one")
        indices[size + 1 - math.max(1, math.floor(size * fraction))] = true
    end
    return indices
end

local function run(graph, result, seed, collect, fractions, release, higher_order)
    local order = topological_order(graph, result)
    local accumulated = { [result] = seed_gradient(result, seed) }
    local owned = {}
    local scheduled = collect and fractions and collection_indices(#order, fractions)
    local midpoint = collect and not scheduled and math.floor(#order / 2)
    local single_use = graph.single_use
    if single_use then graph.consumed = true end
    for index = #order, 1, -1 do
        local value = order[index]
        local node, gradient = tape.node(graph, value), accumulated[value]
        if node and gradient then
            -- All consumers have run. Keep the gradient alive only through this rule.
            accumulated[value] = nil
            owned[value] = nil
            local definition = node.definition
            for slot, expected in pairs(node.saved) do
                tape.verify_version(definition.name, "input " .. slot, node.arguments[slot], expected)
            end
            if node.output_version then
                tape.verify_version(definition.name, "output", value, node.output_version)
            end
            local rule = definition.backward
            if higher_order then
                local higher = definition.higher_order
                assert(higher, "higher-order differentiation is unavailable for " .. definition.name)
                if type(higher) == "function" then rule = higher end
            end
            local accumulate = not higher_order and definition.accumulate_gradient
            local input = accumulate and node.parents[1]
            if input and (owned[input] or not accumulated[input]) then
                -- A unary scatter rule can write into a buffer only it has created.
                accumulated[input] = accumulate(gradient, node, accumulated[input])
                owned[input] = true
            else
                local partials = { rule(gradient, node, value) }
                for slot = 1, node.arity do
                    local parent = node.parents[slot]
                    if parent then
                        local partial = partials[slot]
                        if partial ~= nil or not definition.allow_nil_gradient then
                            assert(partial, "missing backward result for " .. definition.name)
                            local parent_state = tensor.state(parent)
                            local target_dtype = dtype.gradient(parent_state.buffer.dtype)
                            partial = gradients.to_shape(partial, parent_state.shape)
                            local partial_dtype = partial:dtype()
                            if partial_dtype ~= target_dtype and (partial_dtype == "float64" or target_dtype == "float64") then
                                partial = partial:cast(target_dtype)
                            end
                            local previous = accumulated[parent]
                            accumulated[parent] = previous and previous + partial or partial
                            owned[parent] = nil
                        end
                    end
                end
            end
        end
        if single_use or (release and node and gradient) then
            if node then tape.discard_node(graph, value) end
            order[index] = nil
        end
        if index == midpoint or (scheduled and scheduled[index]) then collect() end
    end
    return accumulated
end

function backward.run(...)
    if precision.get("autocast") ~= "float32" then
        return precision.scope("autocast", "float32", run, ...)
    end
    return run(...)
end

function backward.publish(graph, accumulated)
    local updates = {}
    for value, gradient in pairs(accumulated) do
        if tape.is_leaf(graph, value) then
            local previous = rawget(value, "grad")
            if previous ~= nil then
                local state = assert(tensor.state(previous), "existing .grad must be a tensor")
                assert(layout.same_shape(state.shape, tensor.state(value).shape), "existing .grad has the wrong shape")
                updates[value] = previous + gradient
            else
                -- Each leaf owns its gradient even when several edges share the seed.
                updates[value] = gradient:to(gradient:device())
            end
        end
    end
    for value, gradient in pairs(updates) do
        rawset(value, "grad", gradient)
    end
end

local function apply(graph, result, seed, collect, fractions, release)
    backward.publish(graph, backward.run(graph, result, seed, collect, fractions, release))
end

function backward.apply_with_collections(result, seed, collect, fractions, release)
    assert(not forward.active(), "backward is unavailable inside jvp; use sm.grad")
    replay.reject("calling backward")
    local graph = tape.graph()
    assert(not graph.consumed, "single-use graph was already consumed")
    assert(tape.requires_grad(result), "backward requires a result that tracks gradients")
    assert(not (graph.single_use and release == false), "a single-use graph cannot be retained")
    tape.scope(graph, false, apply, graph, result, seed, collect, fractions, release)
end

function backward.apply_with_midpoint(result, seed, collect)
    backward.apply_with_collections(result, seed, collect)
end

function backward.apply(result, seed, options)
    local retain = false
    if options ~= nil then
        assert(type(options) == "table", "backward options must be a table")
        for key in pairs(options) do
            assert(key == "retain_graph", "unknown backward option: " .. tostring(key))
        end
        local requested = options.retain_graph
        assert(requested == nil or type(requested) == "boolean", "retain_graph must be a boolean")
        retain = requested == true
    end
    backward.apply_with_collections(result, seed, nil, nil, not retain)
end

return backward
