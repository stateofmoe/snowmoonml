-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local ffi = require("ffi")

if ffi.os ~= "OSX" then return false end
local ok, library = pcall(ffi.load, "/System/Library/Frameworks/Accelerate.framework/Accelerate")
return ok and library or false
