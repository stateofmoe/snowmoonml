-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local make_allocator = require("snowmoon.backend.cuda.allocator")
local memory = require("snowmoon.core.memory")

local pending, freed, fail_once = {}, 0, false
local synchronizations, synchronized_at_free = 0, 0
local fail_synchronization = false
local api = { cudart = {}, check = function(status) assert(status == 0) end }
function api.cudart.cudaMalloc(result, bytes)
    if fail_once then
        fail_once = false
        return 2
    end
    local owner = ffi.new("uint8_t[?]", bytes)
    local pointer = ffi.cast("void *", owner)
    pending[tostring(pointer)] = owner
    result[0] = pointer
    return 0
end
function api.cudart.cudaFree(pointer)
    local address = tostring(pointer)
    assert(pending[address])
    pending[address], freed = nil, freed + 1
    synchronized_at_free = synchronizations
    return 0
end
function api.cudart.cudaGetLastError() return 2 end
function api.cudart.cudaDeviceSynchronize()
    synchronizations = synchronizations + 1
    return fail_synchronization and 1 or 0
end

local cache = make_allocator(api)
local format = ffi.typeof("float *")
local first = cache.allocate(64, format)
local address = tostring(first)
assert(cache.stats().allocated_bytes == 256 and cache.stats().requested_bytes == 64)
first = nil
collectgarbage("collect")
assert(cache.stats().allocated_bytes == 0 and cache.stats().requested_bytes == 0 and cache.stats().cached_bytes == 256)
local reused = cache.allocate(100, format)
assert(tostring(reused) == address and cache.stats().reserved_bytes == 256)
assert(cache.stats().requested_bytes == 100 and cache.stats().peak_requested_bytes == 100)
reused = nil

fail_once = true
local large = cache.allocate(2000, format)
local stats = cache.stats()
assert(large ~= nil and freed == 1 and stats.pressure_retries == 1)
assert(stats.allocated_bytes == 2048 and stats.reserved_bytes == 2048 and stats.cached_bytes == 0)
assert(stats.requested_bytes == 2000 and stats.peak_requested_bytes == 2000)

-- Moving a collection changes how many blocks overlap even when both
-- iterations request the same sizes and finish with zero live bytes.
local two_bins = make_allocator(api)
local function phase()
    local small = two_bins.allocate(400, format)
    local big = two_bins.allocate(700, format)
    assert(small ~= nil and big ~= nil)
end

local function iteration(collect_between_phases)
    collectgarbage("stop")
    phase()
    if collect_between_phases then
        memory.collect()
        collectgarbage("stop")
    end
    phase()
    memory.collect()
    return two_bins.stats()
end

local early_gc = iteration(true)
assert(early_gc.allocated_bytes == 0 and early_gc.cached_bytes == 1536)
local early_blocks = two_bins.block_stats()
assert(early_blocks[512].fresh_allocations == 1 and early_blocks[1024].fresh_allocations == 1)
assert(early_blocks[512].live_blocks == 0 and early_blocks[512].cached_blocks == 1
    and early_blocks[512].peak_live_blocks == 1)
local late_gc = iteration(false)
assert(late_gc.allocated_bytes == 0 and late_gc.cached_bytes == 3072)
for _ = 1, 4 do
    local repeated = iteration(false)
    assert(repeated.allocated_bytes == 0 and repeated.reserved_bytes == late_gc.reserved_bytes,
        "repeating the same allocation lifetimes grew the cache")
end
local late_blocks = two_bins.block_stats()
for _, bytes in ipairs({ 512, 1024 }) do
    local bin = late_blocks[bytes]
    assert(bin.fresh_allocations == 2 and bin.live_blocks == 0 and bin.cached_blocks == 2
        and bin.peak_live_blocks == 2)
    assert(early_blocks[bytes].fresh_allocations == 1, "old allocation snapshots must stay fixed")
end
collectgarbage("restart")

do
    local peaked = make_allocator(api)
    local first_peak = peaked.allocate(100, format)
    local second_peak = peaked.allocate(100, format)
    assert(first_peak ~= nil and second_peak ~= nil)
    peaked.reset_peak()
    local reset = peaked.stats()
    assert(reset.peak_allocated_bytes == reset.allocated_bytes
        and reset.peak_requested_bytes == reset.requested_bytes
        and reset.peak_reserved_bytes == reset.reserved_bytes)
    assert(peaked.block_stats()[256].peak_live_blocks == 2)
    second_peak = nil
    collectgarbage("collect")
    local partial = peaked.stats()
    assert(partial.peak_allocated_bytes == reset.peak_allocated_bytes
        and partial.peak_requested_bytes == reset.peak_requested_bytes
        and partial.allocated_bytes == 256 and partial.requested_bytes == 100)
    first_peak = nil
    collectgarbage("collect")
    peaked.reset_peak()
    local cleared = peaked.stats()
    assert(cleared.peak_allocated_bytes == 0 and cleared.peak_requested_bytes == 0
        and cleared.peak_reserved_bytes == cleared.reserved_bytes and cleared.allocated_bytes == 0)
    assert(peaked.block_stats()[256].peak_live_blocks == 0)
    peaked.empty_cache()
    peaked.reset_peak()
    local empty = peaked.stats()
    assert(empty.peak_allocated_bytes == 0 and empty.peak_reserved_bytes == 0)
end

local gc_during_miss = make_allocator(api)
local function allocate_then_drop()
    assert(gc_during_miss.allocate(64, format) ~= nil)
end
collectgarbage("stop")
allocate_then_drop()
local ffi_new = ffi.new
ffi.new = function(ctype, ...)
    if ctype == "void *[1]" then memory.collect() end
    return ffi_new(ctype, ...)
end
local ok, pointer = pcall(gc_during_miss.allocate, 64, format)
ffi.new = ffi_new
collectgarbage("restart")
assert(ok and pointer ~= nil, tostring(pointer))
local missed = gc_during_miss.block_stats()[256]
assert(missed.fresh_allocations == missed.peak_live_blocks,
    "cache miss reserved a new block despite collection returning reusable storage")

local function read_result_during_gc(ctype, ...)
    if ctype == "void *[1]" then
        return setmetatable({}, { __index = function(slot)
            memory.collect()
            return rawget(slot, "result")
        end, __newindex = function(slot, _, value)
            rawset(slot, "result", value)
        end })
    end
    return ffi_new(ctype, ...)
end
ffi.new = read_result_during_gc
local read_ok, next_result, gc_during_result = pcall(function()
    local allocator = make_allocator(api)
    local function drop_result()
        assert(allocator.allocate(64, format) ~= nil)
    end
    drop_result()
    collectgarbage("stop")
    return allocator.allocate(64, format), allocator
end)
ffi.new = ffi_new
collectgarbage("restart")
assert(read_ok and next_result ~= nil, tostring(next_result))
local in_flight = gc_during_result.block_stats()[256]
assert(in_flight.fresh_allocations == 2 and in_flight.peak_live_blocks == 2,
    "pool accounting skipped a live block while reading the CUDA result")

local trim = make_allocator(api)
local live = trim.allocate(700, format)
local dropped = trim.allocate(400, format)
live[12] = 42
assert(dropped ~= nil)
collectgarbage("stop")
dropped = nil
local before_sync = synchronizations
trim.empty_cache()
assert(synchronizations == before_sync and trim.stats().allocated_bytes == 1536,
    "trimming an empty pool should neither synchronize nor collect Lua garbage")
memory.collect()
local before = trim.stats()
assert(before.cached_bytes == 512 and before.allocated_bytes == 1024)
assert(before.peak_reserved_bytes == 1536)
local before_freed = freed
fail_synchronization = true
assert(not pcall(trim.empty_cache))
fail_synchronization = false
assert(freed == before_freed and trim.stats().reserved_bytes == before.reserved_bytes,
    "a failed synchronization must leave the cache intact")
before_sync = synchronizations
trim.empty_cache()
local after = trim.stats()
assert(synchronizations == before_sync + 1 and synchronized_at_free == synchronizations)
assert(after.allocated_bytes == before.allocated_bytes and after.reserved_bytes == before.allocated_bytes)
assert(after.cached_bytes == 0 and after.peak_allocated_bytes == before.peak_allocated_bytes)
assert(after.requested_bytes == 700 and after.peak_requested_bytes == before.peak_requested_bytes)
assert(after.peak_reserved_bytes == before.peak_reserved_bytes)
assert(after.pressure_retries == before.pressure_retries and live[12] == 42)
local trim_blocks = trim.block_stats()
assert(trim_blocks[512].fresh_allocations == 1 and trim_blocks[512].cached_blocks == 0
    and trim_blocks[512].peak_live_blocks == 1)
assert(trim_blocks[1024].live_blocks == 1)
trim.empty_cache()
assert(synchronizations == before_sync + 1 and live[12] == 42)
live = nil
memory.collect()
trim.empty_cache()
assert(trim.stats().reserved_bytes == 0 and trim.stats().peak_allocated_bytes == before.peak_allocated_bytes)

local large_bins = make_allocator(api)
local mib = 1024 * 1024
local function recycle_large_block()
    local block = large_bins.allocate(3 * mib, format)
    block[0] = 42
    return tostring(block)
end
local large_address = recycle_large_block()
memory.collect()
local reused_large = large_bins.allocate(3 * mib - 4, format)
local next_large = large_bins.allocate(3 * mib + 4, format)
assert(tostring(reused_large) == large_address and reused_large[0] == 42)
assert(large_bins.stats().allocated_bytes == 6.5 * mib)
assert(large_bins.stats().requested_bytes == 6 * mib)
assert(large_bins.block_stats()[3 * mib].fresh_allocations == 1)
reused_large, next_large = nil, nil
memory.collect()
large_bins.empty_cache()
assert(large_bins.stats().reserved_bytes == 0)

do
    -- Record large device allocations without committing the corresponding host memory.
    local pool = make_allocator({ check = api.check, cudart = {
        cudaMalloc = function(result) return api.cudart.cudaMalloc(result, 1) end,
        cudaFree = api.cudart.cudaFree,
        cudaDeviceSynchronize = api.cudart.cudaDeviceSynchronize,
    } })
    memory.collect()
    local pause = collectgarbage("setpause", 10000)
    local function dropped_block() return tostring(pool.allocate(80 * mib, format)) end
    local address = dropped_block()
    local before_sync = synchronizations
    local reused = pool.allocate(80 * mib, format)
    collectgarbage("setpause", pause)
    local stats = pool.stats()
    assert(tostring(reused) == address and stats.device_allocations == 1 and stats.cache_hits == 1)
    assert(stats.proactive_collections == 1 and stats.reserved_bytes == 80 * mib)
    assert(synchronizations == before_sync, "recycling a block must not synchronize the device")
    reused = nil
    memory.collect()
    pool.empty_cache()
end

local allocations, releases = {}, {}
local observed = make_allocator(api, {
    allocate = function(bytes, capacity, requested, allocated, reserved)
        allocations[#allocations + 1] = { bytes, capacity, requested, allocated, reserved }
        return #allocations
    end,
    release = function(origin, bytes, capacity)
        releases[#releases + 1] = { origin, bytes, capacity }
    end,
})
local function observe_request(bytes)
    return tostring(observed.allocate(bytes, format))
end
local original_address = observe_request(64)
memory.collect()
assert(observe_request(100) == original_address)
memory.collect()
assert(#allocations == 2 and #releases == 2)
assert(table.concat(allocations[1], ",") == "64,256,64,256,256")
assert(table.concat(allocations[2], ",") == "100,256,100,256,256")
assert(table.concat(releases[1], ",") == "1,64,256" and table.concat(releases[2], ",") == "2,100,256")
observed.empty_cache()
assert(observed.stats().reserved_bytes == 0)

local function recover_matching_block(proactive)
    local polls = 0
    if proactive then
        api.memory_info = function()
            polls = polls + 1
            return 256, 4096
        end
    end
    local pool = make_allocator(api)
    collectgarbage("stop")
    local function drop_tensor() return tostring(pool.allocate(64, format)) end
    local original = drop_tensor()
    local before_sync = synchronizations
    fail_once = not proactive
    local block = pool.allocate(60, format)
    collectgarbage("restart")
    local stats = pool.stats()
    assert(tostring(block) == original and stats.device_allocations == 1 and stats.cache_hits == 1)
    assert(synchronizations == before_sync and stats.device_frees == 0)
    assert(stats.pressure_retries == (proactive and 0 or 1))
    assert(stats.pressure_collections == (proactive and 0 or 1))
    assert(stats.proactive_collections == (proactive and 1 or 0) and polls == (proactive and 1 or 0))
    api.memory_info = nil
    block = nil
    memory.collect()
    pool.empty_cache()
end

recover_matching_block(false)
recover_matching_block(true)

local limited = make_allocator(api)
limited.set_limit(1792)
local held = limited.allocate(700, format)
held[0] = 42
local small, medium = limited.allocate(64, format), limited.allocate(400, format)
assert(small and medium)
small, medium = nil, nil
memory.collect()
limited.set_limit(1536) -- Shed the 256-byte block and keep the 512-byte block.
assert(limited.stats().released_bytes == 256 and limited.block_stats()[512].cached_blocks == 1)
local fitting = limited.allocate(400, format)
local before_rejection = limited.stats()
local accepted, reason = pcall(limited.allocate, 4, format)
assert(not accepted and tostring(reason):find("pool limit exceeded", 1, true))
assert(limited.stats().limit_rejections == 1 and limited.stats().device_allocations == before_rejection.device_allocations)
assert(not pcall(limited.set_limit, 0) and limited.stats().limit_bytes == 1536 and held[0] == 42)
assert(fitting ~= nil)
fitting = nil
memory.collect()
small = limited.allocate(64, format) -- A different-size cached block can make room under the cap.
local final = limited.stats()
assert(final.reserved_bytes == 1280 and final.peak_reserved_bytes == 1792 and final.device_frees == 2)
limited.set_limit(nil)
assert(limited.stats().limit_bytes == nil and small ~= nil and held[0] == 42)
small, held = nil, nil
memory.collect()
limited.empty_cache()
assert(limited.stats().reserved_bytes == 0)

print("PASS CUDA allocator reuse, pressure recovery, GC timing, accounting, and synchronized cache trim (mock runtime)")
print("PASS proactive collection, reuse after driver OOM, pool caps, and selective trimming (mock runtime)")

-- A retired legacy block may still be in use on the default stream when
-- the first side stream opens. Later retirements have their own fence.
local streams = require("snowmoon.backend.cuda.stream")
local previous = { streams.multistream, streams.fence, streams.fence_ready, streams.release_fence }
local active, fence_completed, fenced, released_fences = false, 0, 0, 0
streams.multistream = function() return active end
streams.fence = function() fenced = fenced + 1; return fenced end
streams.fence_ready = function(batch) return batch <= fence_completed end
streams.release_fence = function() released_fences = released_fences + 1 end

local mixed = make_allocator(api)
local legacy = mixed.allocate(64, format)
local legacy_address = tostring(legacy)
legacy = nil
memory.collect()
active = true
local side = mixed.allocate(64, format)
assert(tostring(side) ~= legacy_address and mixed.stats().pending_bytes == 256)
local side_address = tostring(side)
side = nil
memory.collect()
assert(mixed.stats().pending_bytes == 512)
fence_completed = 1
local recovered = mixed.allocate(64, format)
assert(tostring(recovered) == legacy_address and mixed.stats().pending_bytes == 256)
local spare = mixed.allocate(64, format)
assert(tostring(spare) ~= side_address and fenced == 2)
fence_completed = 2
side = mixed.allocate(64, format)
assert(tostring(side) == side_address and mixed.stats().pending_bytes == 0 and released_fences == 2)
side, recovered, spare = nil, nil, nil
memory.collect()
mixed.empty_cache()
assert(mixed.stats().pending_bytes == 0 and mixed.stats().reserved_bytes == 0)
local final_side = mixed.allocate(64, format)
local final_address = tostring(final_side)
final_side = nil
memory.collect()
assert(mixed.stats().pending_bytes == 256)
active = false
local default_again = mixed.allocate(64, format)
assert(tostring(default_again) == final_address and mixed.stats().pending_bytes == 0)
assert(fenced == 2, "default-stream reuse still recorded fences after the side stream closed")
default_again = nil
memory.collect()
mixed.empty_cache()

streams.multistream, streams.fence, streams.fence_ready, streams.release_fence = unpack(previous)
print("PASS stream allocator fences cover legacy bins, successive retirements, and cache trim (mock runtime)")
