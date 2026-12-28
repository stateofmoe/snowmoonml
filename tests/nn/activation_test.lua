-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")

local relu = sm.nn.ReLU()
assert(#relu:parameters() == 0)
local input = sm.tensor({ -2, 0, 3 }):requires_grad_()
local output = relu(input)
check.tensor(output, { 3 }, { 0, 0, 3 })
output:sum():backward()
check.tensor(input.grad, { 3 }, { 0, 0, 1 })
check.gradient(function(x) return relu(x) end, { sm.tensor({ -2, 0.5, 3 }) })

local edge = sm.tensor({ -math.huge, -0.0, 0.0, 3, math.huge, 0 / 0 }):requires_grad_()
local edge_output = relu(edge)
for index = 1, 3 do assert(1 / edge_output:get(index) == math.huge) end
assert(edge_output:get(4) == 3 and edge_output:get(5) == math.huge)
assert(edge_output:get(6) ~= edge_output:get(6), "ReLU discarded a NaN input")
edge_output:backward(sm.tensor({ 0 / 0, -math.huge, math.huge, -0.0, math.huge, 2 }))
for index = 1, 3 do assert(1 / edge.grad:get(index) == math.huge) end
assert(1 / edge.grad:get(4) == -math.huge and edge.grad:get(5) == math.huge and edge.grad:get(6) == 2)
