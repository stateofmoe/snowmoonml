-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local sm = require("snowmoon")
local check = require("tests.check")
local make_allocator = require("snowmoon.backend.cuda.allocator")
local ffi = require("ffi")

local api = { cudart = {}, check = function(status) assert(status == 0) end }
local live = {}
function api.cudart.cudaMalloc(result, bytes)
    local owner = ffi.new("uint8_t[?]", bytes)
    result[0] = owner
    live[#live + 1] = owner
    return 0
end
local allocator = make_allocator(api)
local format = ffi.typeof("float *")
local kept, missing, label = sm.memory.scope(function(value)
    local temporary = allocator.allocate(64, format)
    local escaping = allocator.allocate(128, format)
    local tensor = sm.tensor({ value, 2, 3, 4 }, { 2, 2 }, { requires_grad = true })
    assert(allocator.stats().allocated_bytes == 512 and temporary ~= nil)
    return { pointer = escaping, result = tensor:transpose(1, 2):sum(), leaf = tensor }, nil, "kept"
end, 1)
assert(kept.pointer ~= nil and missing == nil and label == "kept")
assert(allocator.stats().allocated_bytes == 256 and allocator.stats().cached_bytes == 256)
kept.result:backward()
check.tensor(kept.leaf.grad, { 2, 2 }, { 1, 1, 1, 1 })
check.fails("scope error", function()
    sm.memory.scope(function()
        local temporary = allocator.allocate(64, format)
        assert(temporary ~= nil and allocator.stats().allocated_bytes == 512)
        error("scope error")
    end)
end)
assert(allocator.stats().allocated_bytes == 256)

local scratch_count = 96
local function allocate_scratch()
    for _ = 1, scratch_count do sm.zeros({ 256 * 1024 }, { dtype = "float32" }) end
end

local mib = 1024 * 1024
local pause = collectgarbage("setpause", 10000)
local view = sm.memory.scope(function()
    return sm.tensor({ 1, 2, 3, 4 }, { 2, 2 }):transpose(1, 2)
end)
sm.memory.scope(function()
    local large = sm.zeros({ 16 * 1024 * 1024 }, { dtype = "float32" })
    assert(large:numel() == 16 * 1024 * 1024)
end)
local before_pressure = sm.memory.stats("cpu")
sm.memory.reset_peak("cpu")
allocate_scratch()
local pressure = sm.memory.stats("cpu")
assert(pressure.frees > before_pressure.frees
    and pressure.peak_allocated_bytes - before_pressure.allocated_bytes < 72 * mib,
    "unreachable CPU tensor storage exceeded the collection budget")
check.tensor(view, { 2, 2 }, { 1, 3, 2, 4 })

sm.memory.scope(function() end)
local baseline = sm.memory.stats("cpu").allocated_bytes
collectgarbage("stop")
allocate_scratch()
local stopped = sm.memory.stats("cpu").allocated_bytes
assert(not collectgarbage("isrunning"), "CPU allocation restarted a stopped collector")
collectgarbage("restart")
local next_tensor = sm.zeros({ 256 * 1024 }, { dtype = "float32" })
assert(next_tensor:numel() == 256 * 1024 and sm.memory.stats("cpu").allocated_bytes < stopped,
    "CPU allocation did not reclaim storage after collection restarted")
collectgarbage("setpause", pause)
assert(stopped == baseline + scratch_count * mib, "CPU allocation triggered collection while stopped")
