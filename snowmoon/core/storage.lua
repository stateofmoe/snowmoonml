-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local memory = require("snowmoon.core.memory")
local dtype = require("snowmoon.core.dtype")

local storage = {}
local cpu_stats = { allocated_bytes = 0, peak_allocated_bytes = 0, allocations = 0,
    live_allocations = 0, frees = 0 }
local cpu_gc_min_growth = 48 * 1024 * 1024
local cpu_gc_limit = cpu_gc_min_growth

local function cpu_gc_budget(live_bytes)
    return live_bytes + math.max(cpu_gc_min_growth, live_bytes / 4)
end

-- Construction writes may use the host mapping before a buffer has been submitted.
local function host_visible(buffer)
    return buffer.device == "cpu" or buffer.device == "metal"
end

function storage.new(count, dtype, device)
    local bytes = device == "cpu" and count * dtype.bytes or 0
    -- malloc-backed tensor bytes are outside LuaJIT's GC accounting.
    if bytes > 0 and cpu_stats.allocated_bytes + bytes > cpu_gc_limit and collectgarbage("isrunning") then
        memory.collect()
        cpu_gc_limit = cpu_gc_budget(cpu_stats.allocated_bytes + bytes)
    end
    local data, native = memory.allocate(count, dtype, device)
    local buffer = { data = data, native = native, dtype = dtype.name, device = device, version = 0 }
    if device == "cpu" and count > 0 then
        cpu_stats.allocated_bytes = cpu_stats.allocated_bytes + bytes
        if cpu_stats.allocated_bytes > cpu_stats.peak_allocated_bytes then
            cpu_stats.peak_allocated_bytes = cpu_stats.allocated_bytes
        end
        cpu_stats.allocations = cpu_stats.allocations + 1
        cpu_stats.live_allocations = cpu_stats.live_allocations + 1
        local tracked = bytes
        buffer.tracker = ffi.gc(ffi.new("char[1]"), function()
            cpu_stats.allocated_bytes = cpu_stats.allocated_bytes - tracked
            -- Let the budget shrink when a large live set has been released.
            if cpu_stats.allocated_bytes < cpu_gc_limit / 2 and cpu_gc_limit > 2 * cpu_gc_min_growth then
                cpu_gc_limit = cpu_gc_budget(cpu_stats.allocated_bytes)
            end
            cpu_stats.live_allocations = cpu_stats.live_allocations - 1
            cpu_stats.frees = cpu_stats.frees + 1
        end)
    end
    return buffer
end

function storage.cpu_stats()
    return { allocated_bytes = cpu_stats.allocated_bytes, peak_allocated_bytes = cpu_stats.peak_allocated_bytes,
        allocations = cpu_stats.allocations, live_allocations = cpu_stats.live_allocations,
        frees = cpu_stats.frees }
end

function storage.reset_cpu_peak()
    cpu_stats.peak_allocated_bytes = cpu_stats.allocated_bytes
end

function storage.version(buffer)
    local shared = buffer.version_ref
    return shared and shared.value or buffer.version
end

function storage.bump(buffer)
    local shared = buffer.version_ref
    if shared then shared.value = shared.value + 1 else buffer.version = buffer.version + 1 end
end

function storage.share_version(buffer)
    if buffer.version_ref == nil then
        buffer.version_ref = { value = buffer.version }
    end
    return buffer.version_ref
end

function storage.record_index_bounds(buffer, minimum, maximum)
    if minimum >= 0 and maximum < 2^53 then
        buffer.index_limit, buffer.index_version = tonumber(maximum), storage.version(buffer)
        buffer.has_padding = minimum == 0
    end
end

function storage.populate(buffer, count, values)
    if count == 0 then
        return
    end
    local format = dtype.resolve(buffer.dtype)
    local encode = format.encode
    local direct = host_visible(buffer)
    local data = direct and buffer.data or memory.allocate(count, format, "cpu")
    if format.integer then
        local minimum = encode(values[1])
        local maximum = minimum
        data[0] = minimum
        for index = 2, count do
            local value = encode(values[index])
            if value < minimum then minimum = value end
            if value > maximum then maximum = value end
            data[index - 1] = value
        end
        storage.record_index_bounds(buffer, minimum, maximum)
    else
        for index = 1, count do
            data[index - 1] = encode(values[index])
        end
    end
    if not direct then
        memory.copy(buffer.data, buffer.device, data, "cpu", count * format.bytes)
    end
end

function storage.fill(buffer, count, format, value)
    if count == 0 then return end
    local bytes = count * format.bytes
    if value == 0 and (format.integer or 1 / value > 0) then
        memory.zero(buffer.data, buffer.device, bytes, buffer)
        return
    end
    local direct = host_visible(buffer)
    local data = direct and buffer.data or memory.allocate(count, format, "cpu")
    for index = 0, count - 1 do
        data[index] = value
    end
    if not direct then
        memory.copy(buffer.data, buffer.device, data, "cpu", bytes)
    end
end

function storage.sequence(buffer, count, format, value_at, minimum, maximum)
    if count == 0 then return end
    local direct = host_visible(buffer)
    local data = direct and buffer.data or memory.allocate(count, format, "cpu")
    for index = 0, count - 1 do
        data[index] = value_at(index)
    end
    if minimum ~= nil then storage.record_index_bounds(buffer, minimum, maximum) end
    if not direct then
        memory.copy(buffer.data, buffer.device, data, "cpu", count * format.bytes)
    end
end

function storage.indices_valid(buffer, classes, zero_padding)
    return buffer.index_limit ~= nil and buffer.index_version == storage.version(buffer)
        and buffer.index_limit <= classes
        and (zero_padding or not buffer.has_padding)
end

function storage.get(buffer, index)
    local format = dtype.resolve(buffer.dtype)
    if buffer.device == "cpu" then
        return format.decode(buffer.data[index])
    end
    local host = memory.allocate(1, format, "cpu")
    memory.copy(host, "cpu", buffer.data + index, buffer.device, format.bytes)
    return format.decode(host[0])
end

function storage.set(buffer, index, value)
    local format = dtype.resolve(buffer.dtype)
    local encoded = format.encode(value)
    if buffer.device == "cpu" then
        buffer.data[index] = encoded
        return
    end
    local host = memory.allocate(1, format, "cpu")
    host[0] = encoded
    memory.copy(buffer.data + index, buffer.device, host, "cpu", format.bytes)
end

return storage
