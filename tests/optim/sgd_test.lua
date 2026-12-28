-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local device = arg[1] or "cpu"

local function parameter(values)
    return sm.tensor(values, nil, { device = device }):requires_grad_()
end

local a, b = parameter({ 2 }), parameter({ 10 })
local update = sm.optim.SGD({ a, a, b }, { lr = 0.25 })
local loss = (a * 3):sum()
loss:backward()
update:step()
check.tensor(a, { 1 }, { 1.25 })
assert(a:version() == 1 and b:version() == 0)
update:zero_grad()
assert(a.grad == nil)
update:step()
assert(a:version() == 1)

a.grad = sm.tensor({ 1 }, nil, { device = device })
b.grad = sm.tensor({ 1, 2 }, nil, { device = device })
check.fails("gradient shape", function() update:step() end)
assert(a:version() == 1 and b:version() == 0)
check.fails("finite non-negative", function() sm.optim.SGD({ a }, { lr = -1 }) end)

local target = parameter({ 1.25, -0.1, 500 })
local gradient = sm.tensor({ 0.123, -0.456, -3.789 }, nil, { device = device })
local expected = sm.no_grad(function() return target - 0.137 * gradient end)
sm.optim.SGD({ target }, { lr = 0.137 }):step_with_grads({ gradient })
assert(target:allclose(expected, { atol = 0, rtol = 0 }), "fused SGD changed float32 rounding")

local backing = sm.full({ 16389 }, 1.25, { device = device })
local tiled = backing:narrow(1, 2, 16387):requires_grad_()
local tiled_gradient = sm.full({ 16387 }, -0.456, { device = device })
local tiled_expected = sm.no_grad(function() return tiled - 0.137 * tiled_gradient end)
sm.optim.SGD({ tiled }, { lr = 0.137 }):step_with_grads({ tiled_gradient })
assert(tiled:allclose(tiled_expected, { atol = 0, rtol = 0 }), "tiled SGD changed float32 rounding")
assert(backing:get(1) == 1.25 and backing:get(16389) == 1.25, "SGD wrote outside its parameter view")

local protected = parameter({ 2 })
protected.grad = gradient:narrow(1, 1, 1)
local protected_optimizer = sm.optim.SGD({ protected })
check.fails("unavailable inside jvp", function()
    sm.jvp(function(value)
        protected_optimizer:step()
        return value * 2
    end, { protected }, { protected })
end)
assert(protected:get(1) == 2 and protected:version() == 0)

local left, right = parameter({ 2, 8 }), parameter({ 4, 12 })
left.grad, right.grad = right, left
sm.optim.SGD({ left, right }, { lr = 0.25 }):step()
check.tensor(left, { 2 }, { 1, 5 })
check.tensor(right, { 2 }, { 3.5, 10 })
