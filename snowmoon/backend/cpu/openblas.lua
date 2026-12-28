-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")
local cblas_matmul = require("snowmoon.backend.cpu.cblas_matmul")

ffi.cdef[[
float cblas_sdot(int n, const float *x, int incx, const float *y, int incy);
double cblas_ddot(int n, const double *x, int incx, const double *y, int incy);
float cblas_snrm2(int n, const float *x, int incx);
double cblas_dnrm2(int n, const double *x, int incx);
float cblas_sasum(int n, const float *x, int incx);
double cblas_dasum(int n, const double *x, int incx);
const char *openblas_get_config(void);
]]

local path = os.getenv("SNOWMOON_OPENBLAS")
if not path or path == "" then return false end
local blas = ffi.load(path)
local config = ffi.string(blas.openblas_get_config())
assert(not config:find("USE64BITINT", 1, true), "Snowmoon requires OpenBLAS with a 32-bit BLAS integer ABI")

local function finite_result(value)
    value = tonumber(value)
    if value == value and math.abs(value) < math.huge then return value end
end

local function dot(format, left, left_offset, right, right_offset, count)
    if count > 2147483647 then return nil end
    if count == 0 then return 0 end
    local value
    if format == "float64" then
        value = blas.cblas_ddot(count, left + left_offset, 1, right + right_offset, 1)
    else
        value = blas.cblas_sdot(count, left + left_offset, 1, right + right_offset, 1)
    end
    return finite_result(value)
end

local function nrm2(format, data, offset, count)
    if count > 2147483647 then return nil end
    if count == 0 then return 0 end
    local value
    if format == "float64" then
        value = blas.cblas_dnrm2(count, data + offset, 1)
    else
        value = blas.cblas_snrm2(count, data + offset, 1)
    end
    return finite_result(value)
end

local function asum(format, data, offset, count)
    if count > 2147483647 then return nil end
    if count == 0 then return 0 end
    local value
    if format == "float64" then
        value = blas.cblas_dasum(count, data + offset, 1)
    else
        value = blas.cblas_sasum(count, data + offset, 1)
    end
    return finite_result(value)
end

return { matmul = cblas_matmul(blas), dot = dot, nrm2 = nrm2, asum = asum, library = blas }
