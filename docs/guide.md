# Snowmoon engine guide

Run these commands from the engine checkout unless the section says otherwise.

See the [README](../README.md) for the quickstart and [DESIGN.md](../DESIGN.md)
for the architecture and milestones.

[Test workloads](#test-workloads) · [Commands and settings](#command-conventions) ·
[Tensor API](#tensor-api-and-local-packaging) · [Training examples](#training-examples) ·
[CUDA verification](#cuda-verification)

## Test workloads

Run `make test` for the CPU suite and fixed-batch training checks, `make fuzz`
for seeded reference comparisons. `make test-cuda` runs the CUDA suite,
including the bfloat16 arithmetic reference, 64 seeded tensor cases,
Tiny GPT training-step parity, and allocator stability. Set
`FUZZ_START`, `FUZZ_SEEDS`, and `FUZZ_ROUNDS` to replay a reported seed.
Add `FUZZ_DEVICE=cuda` to test on a CUDA device.

Dedicated tests use the library path with a `_test.lua` suffix, such as
`snowmoon/nn/linear.lua` and `tests/nn/linear_test.lua`. Primitive tests
under `tests/ops/` use the public op name. Shared workloads such as Tiny GPT
and fuzzing live directly under `tests/`.

`tests/models.lua` runs a deterministic conformance suite across model
families without downloading datasets: linear regression, an MLP classifier,
a CNN with BatchNorm, an MLP autoencoder, a VAE, LSTM and GRU sequence
classifiers, a non-causal Transformer encoder, and a GAN with alternating
updates. `tests/hf_models.lua` ports HuggingFace-style BERT masked-language and
Llama decoder blocks (tied embeddings, padding masks, ignore_index, GQA, RoPE,
SwiGLU, KV-cache decoding, and ModuleList). `tests/nn/transformer_test.lua`
covers Transformer encoder/decoder layers and containers with masks, dropout,
JIT replay, and training; `tests/nn/recurrent_stacked_test.lua` verifies
stacked and bidirectional LSTM/GRU layers against manually composed layers.
`tests/ops/einsum_test.lua` checks 68 NumPy einsum fixtures plus gradients and
JIT replay, and `tests/ops/linalg_test.lua` checks linear algebra against
PyTorch fixtures, including gradients. All are part of `make test-ml` and
complete in a few seconds on CPU.

`make test-cuda-allocator` runs 1,000 Tiny GPT training steps with two
alternating shapes. It checks post-collection live bytes, steady reserved
bytes after warmup, and reuse of cached blocks. The workload collects at each
step boundary. Pass `cuda 1000 200 auto` to `tests/gpt_allocator.lua` with
the pinned LuaJIT to also allow automatic collections during steps.
Teardown checks live bytes with native LuaJIT traces still in place.
`make test-cuda-lifetime` checks 50 model replacements in one process.
`make test-cuda-slow` starts with 300 replacements without trimming, then
runs the automatic-GC training check. The replacement workload keeps two
fixed input/target pairs alive in four 256-byte CUDA blocks and checks
that every model returns to that 1 KiB baseline.
`make test-cuda-soak` checks 10,000 training steps with automatic collection
and no forced collection during training. It reports fresh CUDA allocations
by block size, verifies they match per-size live peaks, and limits reserved
memory growth to 1% over the final 2,500 steps. Teardown checks that live
bytes return to baseline and that the remaining cache can be released.
`make test-cuda-trim` compares 50 replacements with and without cache
trimming and measures the first two steps after a trim.
A shared module forward function that reads tensors from `self` avoids
capturing them in the forward closure.

`make milestones` trains and evaluates all four examples and runs the CPU
stability checks. Set `GPT_DEVICE=cuda KWS_DEVICE=cuda ASR_DEVICE=cuda` on
a compatible host to train those models on CUDA.

`make -s performance` reports warmed-up median wall-clock milliseconds for
matmul, softmax, and one Tiny GPT training update. Set `PERF_DEVICE=cuda`
for synchronized CUDA timings. Save the output as a baseline for the same
machine and backend and pass its path with `PERF_BASELINE`. The check fails
if both the first and repeat measurements exceed the baseline by 20%.
Use `--verify-performance IMAGE_ID` with the Modal launcher to record and
replay the CUDA baseline and run the standard CUDA suite on the same card.

`make -s bench` checks and times training updates across MNIST, two GPT
context sizes, Speech Commands, a padded speech-to-text batch, and a
recommendation model. Set
`BENCH_DEVICE=cuda` to compare CUDA with CPU. Use `BENCH_CASE` to select
one workload and `BENCH_MODE=check` or `BENCH_MODE=time` to run one phase.
See the [benchmark guide](../benchmarks/README.md).

## Command conventions

- Use `require("snowmoon")` in Lua scripts and notebooks. The project script
  owns its training and evaluation loop.
- Use Make for checkout tasks such as `make quickstart`, `make test`, and
  `make rock`.
- Run `snowmoon help` to list commands, `snowmoon help run` for an example,
  and `snowmoon --version` for the installed engine version.
- Run a Lua file with `snowmoon run [launcher flags] SCRIPT [script flags]`.
  The launcher selects the pinned LuaJIT and locates the installed modules.
  It forwards arguments after `SCRIPT` unchanged. From the checkout, use
  `bin/snowmoon`. Run `make install` to put the launcher in `$HOME/.local/bin`.
  Use `make check-install` to check prerequisites or `make install PREFIX=/path/to/prefix`
  for a custom install location. The `./install` helper selects GNU Make on systems
  where it is named `gmake`. Prebuilt releases use `sh snowmoon-install.sh`
  and accept `--prefix DIR` or `--version TAG`.
- Run `snowmoon doctor` to check LuaJIT, CPU execution, and CUDA when available.
  JSON output includes the installed `build` identity (`id`, `source_revision`,
  `source_checksum`, `luajit_revision`, `package_version`, `platform`,
  `docs_revision`); release rocks generate this manifest during `make rock`
  and bind provenance's default engine revision to `source_revision`.
  `--require-cuda` makes CUDA readiness mandatory. Add `--json` for one
  machine-readable report with `format = 1` and a status for each check.
  Exit codes are `0` for ready, `1` for core failure, `2` when required CUDA
  is unusable, and `64` for invalid arguments. Set `--cuda-lib-dir DIR` before
  the script or on `doctor` to select a CUDA library directory on Linux.
- Install Notebook independently. `snowmoon notebook` delegates to
  `snowmoon-notebook` when that executable is on `PATH`. Extensions own their
  own flags and help.
- Use kebab-case flags for example options. `--help` describes their defaults,
  `--steps` is a total update target, `--checkpoint` specifies the output,
  and `--resume` specifies the input when the example supports resuming.
  Shakespeare and Speech Commands use these conventions.
- Use environment variables for runtime and benchmark controls. Example scripts
  report usage errors to stderr and return exit status 2.

### Replay a Shakespeare training run

The Shakespeare example embeds the resolved recipe in `run.chk` and exports a
readable copy to `run.chk.settings.lua`. Resume reads the embedded settings.
Flags override settings, and settings override defaults. Pass output paths
explicitly. With both `--resume` and `--config`, the config must match the
embedded settings. Use flags for intentional changes such as `--steps`.

```sh
bin/snowmoon run examples/tiny_gpt/shakespeare_char.lua --steps 100 --checkpoint run.chk
bin/snowmoon run examples/tiny_gpt/shakespeare_char.lua \
  --resume run.chk --steps 200 --checkpoint next.chk
bin/snowmoon run examples/tiny_gpt/shakespeare_char.lua --export-settings next.chk
```

The settings file is a single `return { ... }` table with `format = 1`.
It accepts comma-separated named fields or lists, nested tables, quoted strings,
booleans, finite decimal numbers such as `-0.5` and `6e-4`, and `--` line comments.
Fields use identifiers or bracketed quoted keys. Each table uses either named
fields or list entries. The reader rejects duplicate keys, expressions, and
trailing code. The saved recipe records a path relative to the checkpoint or
checkout when available, and uses the full corpus fingerprint to check identity.
Use `--data` to locate an external or relocated corpus.

Snowmoon syncs the temporary checkpoint, publishes it atomically, and syncs its
directory before writing the export. If interrupted between the two writes,
resume still works from the checkpoint. Regenerate the export with
`--export-settings`. Use `--overwrite` to replace an existing training output,
including when intentionally saving back to the resume path. Resume validates
the corpus, recipe, tensor layouts, and optimizer state before applying it.
Saved settings include runtime segments and record effective flag changes at
resume boundaries.

## Tensor API and local packaging

From the repository root, run `make test-ml` with Git, GNU Make, and a C
compiler on a 64-bit macOS or Linux host. This builds the pinned upstream
LuaJIT with GC64, prints its version, and runs the Lua tests. The checkout
and installation live under `build/luajit/`. From the repo root the pinned
interpreter can load the tensor API. Pass flat values in row-major order and
an optional shape. Tensor indices and dimension numbers start at one.

The [quickstart](../examples/quickstart.lua) uses the same public API in scripts
and in a Snowmoon Notebook cell. From the checkout, `make quickstart` runs
it with the pinned LuaJIT. To try the same script on a GPU, run it with that
LuaJIT and pass `cuda`.

With LuaRocks installed, `make rock` builds the local package at
`build/rocks/snowmoon-0.1.0-1.<platform>.rock`. The package contains Snowmoon's
Lua modules and its native DLPack deleters and uses the pinned LuaJIT already
built by this repository.
`make test-rock` installs it into an empty LuaRocks tree and runs the
quickstart and a standalone training project outside the checkout. The
training project registers a custom activation, uses seeded dropout, and
checks that restarting in a fresh process reproduces an uninterrupted run.
On a CUDA Linux host with the CUDA runtime libraries available, use
`make test-rock ROCK_DEVICE=cuda`.

`make test-release` records the rock's SHA-256 and runs a clean install,
a real Tiny Shakespeare restart check, the large-vocabulary embedding
check, and performance measurements. Set `RELEASE_DEVICE=cuda` on a CUDA
host and `RELEASE_BASELINE` to the saved timings for that same host. Set
`RELEASE_ROCK` to rehearse an existing archive. The default Tiny Shakespeare
input is checksum-pinned and fetched when missing. Use `RELEASE_CORPUS` to
point at an existing copy.

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local xt = x:transpose(1, 2)
xt:set_(42, 3, 2)
print(x:get(2, 3), x:version()) -- 42  1
```

The CPU ops work as functions such as `sm.add(x, y)` and tensor methods
such as `x:add(y)`. Arithmetic also supports Lua operators. Elementwise
ops broadcast shapes from the right and accept Lua numbers as float32
scalars. Comparisons return floating masks with values `0` and `1`;
floating operands keep their floating dtype, while integer and boolean
operands are promoted to float64 on CPU/CUDA (float32 on Metal/ROCm) before
comparison. Integer tensors can be cast to floating dtypes with `cast`.

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local bias = sm.tensor({10, 20, 30})
local totals = (x + bias):sum(2)
print(totals:get(1), totals:get(2)) -- 66  75
```

`matmul` accepts vectors, matrices, and broadcastable batches. Use explicit extents
with `reshape` on contiguous data. `slice(axis, first, last, step)` uses
one-based inclusive bounds and a positive step. Views share storage.
In-place arithmetic such as `add_` preserves the destination shape and
rejects writes through overlapping expanded views.
`destination:copy_(source)` replaces values between tensors of the same
shape and dtype. It supports different devices and snapshots aliased inputs.

`x:clone()` creates an independent copy and passes gradients back to `x`.
It preserves strides for dense, non-overlapping views and packs other views
into contiguous storage. Use `x:clone({ memory_format = "contiguous" })`
to request a contiguous result.

`x:detach()` returns a new tensor with gradient tracking disabled and the
same storage and version counter as `x`. Use `x:detach():clone()` when
you need an independent snapshot of the values.

`x:to_table()` reads values into nested Lua tables in logical axis order.
Scalars return a single value. Pass `{ flat = true }` for a row-major list,
including a one-element list for scalars. CUDA readback uses one bulk transfer
for a nonempty tensor. `int64` values retain their exact LuaJIT representation.

`sm.indices(values, shape, options)` creates an `int64` tensor by default.
Use `{ dtype = "int32" }` for compact indices that fit. Use signed LuaJIT `LL`
literals for integers outside Lua's safe numeric range. Reading an `int64` element
returns a LuaJIT `int64_t` value, preserving all its bits.

```lua
local x = sm.tensor({10, 20, 30})
local picked = x:gather(1, sm.indices({3, 1, 3})) -- {30, 10, 30}
```

`gather(x, axis, indices)` returns the index shape. The source and indices
must share a device and have the same rank. Outside the selected axis, the
index shape must fit inside the source shape. Index values outside `1..N`
raise an error. Repeated reads add their gradients, using atomic accumulation
on CUDA, where floating-point addition order can vary.

`take_along_axis(x, axis, indices)` uses the same indexing rule and broadcasts
the source and index tensors on the other axes. For example, a `{32, 128}`
source and `{1, 2}` indices at axis `2` produce a `{32, 2}` result.

`sm.nonzero(x)` returns an int64 tensor with shape `{matches, rank}` on the
input device. Each row is a one-based coordinate in logical row-major order.
Boolean true and numeric nonzero values are selected. On CUDA, the exact-size
form reads back the count before it allocates the indices. Use it in eager code.

```lua
local mask = sm.tensor({false, true, false, true}, nil, { dtype = "bool" })
local indices = sm.nonzero(mask):select(2, 1) -- {2, 4}
local positions, count = sm.nonzero(mask, { capacity = 3 })
-- positions has shape {3, 1} and values {2, 4, 0}. count is an int64 scalar tensor with value 2.
```

With `capacity`, the shape is `{capacity, rank}` and the first
`min(count, capacity)` rows contain matches. The full match count stays on
the input device and can exceed capacity. Remaining rows are padded with
zero. Use only valid rows when passing indices to `gather`. The capacity is
a fixed integer when tracing with `sm.jit`.

`scatter(x, axis, indices, source)` returns a copy of `x` with the indexed
elements replaced. `scatter_add` adds each source value to its destination.
The source and index tensors must have the same shape. They follow the
same rank, device, and bounds rules as `gather`, with `x` providing the
destination shape. `x` and `source` must share a dtype.

`scatter` raises if two writes target the same output element. `scatter_add`
accepts repeats and supports `float32` and `bfloat16`. For `bfloat16`, additions
accumulate in `float32` before rounding the result back to `bfloat16`. CUDA
uses atomic additions, so floating-point accumulation order can vary.

`sm.concat({a, b}, axis)` joins tensors along an existing axis. Their ranks,
devices, and other extents must match. Equal dtypes stay unchanged.
`sm.stack({a, b}, axis)` adds an axis to equally shaped tensors and
defaults to axis 1. Both operations promote automatically. `bfloat16` with
`float32` produces `float32`, `int32` with `int64` produces `int64`, and
integer and floating inputs use the floating dtype.

Set `casting = "safe"` to require a lossless conversion. An explicit
`dtype` uses safe casting by default. Set
`casting = "unsafe"` to allow a conversion that may lose precision.
Float-to-integer conversion truncates toward zero. Integer outputs reject
out-of-range values and do not track gradients.

`sm.pad(x, widths, options)` or `x:pad(widths, options)` adds constant padding.
Give one `{before, after}` pair per axis in tensor order. Widths are
non-negative integers. The default fill is zero. Set `value` to another
constant of the input dtype. The result keeps the input's device and dtype.

```lua
local padded = x:pad({ {0, 0}, {2, 4} })
```

`x:split(size, axis)` returns a list of views of the requested size, with
a shorter final view when needed. Pass a size list such as `{2, 1, 3}`
to choose every section explicitly. The sizes must sum to the axis extent.
`x:chunk(count, axis)` always returns `count` views. Earlier views get one
extra element when the division is uneven, and the last views can be empty.
Both operations default to axis 1. Their views share storage and version
counters with the input and work with autograd.

### Check tensors for nonfinite values

`isfinite`, `isnan`, and `isinf` return tensors with dtype `bool`.
`all(axis, keepdim)` and `any(axis, keepdim)` reduce boolean or numeric
tensors, treating nonzero numeric values as true. Omit the axis to reduce
the whole tensor. An empty reduction returns true for `all` and false
for `any`. Reading a boolean element with `get` returns a Lua boolean.

```lua
local all_finite = activations:isfinite():all():get()
local cleaned = sm.where(activations:isfinite(), activations, 0)
```

`sm.tensor` accepts boolean values with `dtype = "bool"`. Use a boolean
tensor as a condition in `where` or as a mask in `sm.nn.cross_entropy`.
Comparisons `eq`, `ne`, `gt`, `ge`, `lt`, and `le` accept floating, integer,
and boolean operands and return floating masks. `ne` returns 1 for unordered
pairs such as `NaN` compared with `NaN`.

### Apply sigmoid or softplus

`sm.sigmoid(x)` maps each value to a probability. `sm.softplus(x)` computes
`log(1 + exp(x))` with a stable formula for large logits. Both take FP32
tensors, preserve shape, and support backward and JIT on CPU and CUDA.
The same operators are available as `x:sigmoid()` and `x:softplus()`.
Use `x:sigmoid_()` or `x:softplus_()` to write in place under the usual
autograd mutation rules.

### Clamp, square, and reciprocal square root

`sm.clamp(x, minimum, maximum)` and its `clip` alias limit values to a lower
and/or upper bound. Pass `nil` to omit one bound; at least one is required.
Bounds may be numbers or broadcastable tensors, and numeric bounds must not
be reversed or NaN. NaNs in the input propagate. `x:clamp(...)` and
`x:clip(...)` are the tensor-method forms. With numeric bounds, values at or beyond a bound saturate to that bound and
receive zero input gradient at the exact boundary; tensor bounds use
maximum/minimum semantics and split gradients on ties.

`sm.square(x)` returns `x * x`. `sm.rsqrt(x)` returns `1 / sqrt(x)`. Both
have method forms and ordinary autograd behavior. All of these composite
operations work on CPU and CUDA because they are built from registered ops,
and they can be traced by `sm.jit`.

### Common tensor conveniences

Comparison functions `sm.gt`, `sm.ge`, and `sm.ne` complement `lt`, `le`,
and `eq`; they accept floating, integer, or boolean tensors and Lua scalars
with broadcasting. Methods such as `x:gt(0)` and `x:ne(y)` are available.

`sm.zeros_like(x)`, `sm.ones_like(x)`, and `sm.full_like(x, value)` preserve
the input shape, dtype, and device unless `options` overrides them. `options`
accepts `dtype`, `device`, and `requires_grad`. `sm.rand_like(x, source)` and
`sm.randn_like(x, source)` take an explicit generator or key, sample in
float32, and cast to the requested floating dtype.

`sm.linspace(start, stop, steps, options)` produces evenly spaced values with
both endpoints included. `steps` defaults to 100 and may be zero or one.
The dtype must be floating and defaults to `float32`; `requires_grad` and
`device` are accepted. `x:item()` reads the single value of any one-element
tensor, including a scalar created with `sm.full({}, value)`.

`x:contiguous()` returns `x` when it is already contiguous and otherwise a
contiguous copy in logical order. `sm.flatten(x, start_axis, end_axis)` and
`x:flatten(...)` merge an inclusive one-based axis range (defaults: all axes;
negative end axes count from the right), packing non-contiguous inputs first.
`sm.squeeze(x, axis)` removes extent-one axes and `sm.unsqueeze(x, axis)`
inserts one; both are view operations with autograd and JIT support, and
negative axes count from the right. All of these are useful when porting
PyTorch or JAX code that reshapes attention outputs or flattens convolution
features.

### Contract tensors with einsum

`sm.einsum(equation, ...)` evaluates named-index contractions using letters,
repeated-index diagonals, and ellipsis broadcasting. Explicit output labels
follow `->`; without `->`, labels appearing exactly once are emitted in
alphabetical order after any ellipsis dimensions.

```lua
local sm = require("snowmoon")
local a = sm.randn({ 2, 3, 4 }, sm.random.generator(1))
local b = sm.randn({ 2, 4, 5 }, sm.random.generator(2))
local c = sm.einsum("bij,bjk->bik", a, b)       -- batched matmul
local t = sm.einsum("...ii->...", sm.linalg.eye(3)) -- trace
local d = sm.einsum("ij->ji", sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3}))
```

Floating `float32` and `float64` tensors are supported. Repeated operands and
indices are handled by diagonal extraction and pairwise tensor contractions;
ordinary matrix-product patterns use batched `matmul`, while outer/elementwise
patterns use broadcasting. Autograd and `sm.jit` replay work through the
underlying tensor operations. Contracted dimensions of size one broadcast,
matching NumPy/PyTorch behavior. Invalid subscripts, duplicate output labels,
missing output labels, mismatched repeated dimensions, and incompatible
dimensions raise errors.

### Linear algebra helpers

`sm.linalg` offers products, diagonals, Cholesky factorization, and 2D linear
solves built from tensor operations:

```lua
local sm = require("snowmoon")
local linalg = sm.linalg
local a = sm.tensor({4, 0, 0, 9}, {2, 2})
local b = sm.tensor({4, 9})
local x = linalg.solve(a, b)                   -- {1, 1}
local l = linalg.cholesky(a)                   -- lower triangular factor
local inv = linalg.inv(a)                      -- inverse
local det = linalg.det(a)                      -- 36
```

- `linalg.eye(rows, columns, options)` or `linalg.eye(size, options)` creates
  a `float32`/`float64` identity matrix (eager construction).
- `linalg.trace(x)` sums the trailing diagonal and supports leading batch
  dimensions. `linalg.diag(x, offset)` embeds a 1D vector (eager,
  differentiable) or extracts a diagonal from a 2D matrix (offset defaults to
  zero and supports rectangular matrices); extraction supports JIT/grad.
- `linalg.polar(x)`, `linalg.vander(x, options)`, and eager `linalg.matrix_exp(x)`
  provide polar decomposition, Vandermonde matrices, and matrix exponential;
  `sm.version` exposes the package version string.
- `sm.version` matches the package/rockspec version (`0.1.0-1`) and `snowmoon --version`.
`linalg.outer(a, b)` and `linalg.dot(a, b)` operate on 1D tensors and inherit
  autograd/JIT support from `einsum`. `linalg.diag_embed(x, { offset })` embeds
  batched vectors into matrices, `linalg.diagonal(x, { offset })` extracts
  batched diagonals, `linalg.cross(a, b, { dim })` computes cross products,
  and `linalg.vector_norm(x, { ord, axis, keepdim })` computes 1/2/inf/-inf
  norms; `linalg.svdvals(x)` returns singular values (with direct CPU
values-only Householder/Jacobi/Gram paths), `linalg.eigvalsh(x)`
  returns symmetric eigenvalues, `linalg.orth(x)` returns a reduced QR
  orthonormal basis, and `linalg.diagflat(x)` flattens then embeds a diagonal.
  `linalg.matrix_norm(x, { ord })` computes trailing-matrix `'fro'`,
  `1`, `-1`, `inf`, and `-inf` norms, and `linalg.cholesky_inverse(L)` forms
  the inverse from a Cholesky factor.
- `linalg.cholesky(x)` reads the lower triangle, supports leading batch
  dimensions, autograd, and JIT, and checks positive definiteness in eager
  mode. Upper-triangle gradients are zero.
- On CPU, contiguous eager `float32`/`float64` `eigh`, `svd`, and `qr` on
  untracked values use direct batched backends: `eigh` uses cyclic Jacobi for
  small matrices and Householder tridiagonalization plus implicit QL for larger
  symmetric matrices; `svd` uses a Gram eigen solve for large well-conditioned
  matrices and one-sided cyclic Jacobi for small, rank-deficient, or poorly
  conditioned matrices; `qr` uses Householder factorization. `eigh`/`svd`
  return sorted eigenvalues/singular values with orthonormal vectors and `qr`
  returns orthonormal/reduced or complete factors. JIT capture/replay, forward/
  higher-order transforms, autograd-tracked inputs, non-contiguous inputs,
  non-finite inputs, and CUDA use the differentiated tensor composition.
  `options.sweeps`/`tol` (eigh/svd) and `qr` `mode` apply to both paths.
- `linalg.eigh(x, options)` computes sorted eigenvalues and an orthonormal
  eigenvector basis for symmetric matrices. Its differentiable tensor fallback
  uses cyclic Jacobi rotations; in the direct CPU large-matrix path an implicit
  QL iteration follows Householder tridiagonalization, and small CPU matrices
  retain cyclic Jacobi. Leading batch dimensions (including rank-4 batched
  inputs), autograd, and JIT are supported; optional `options.sweeps` controls
  the sweep/iteration budget. Eigenvector signs are canonicalized by a
  positive row-index-weighted column sum when nonzero; repeated eigenvalues
  still have non-unique bases. Jacobi rotations use slice/concat row/column
  replacement with precomputed index vectors rather than rebuilding masks each
  rotation.
- `linalg.svd(x, options)` returns the economy decomposition `U, S, Vh` with
  descending singular values. The differentiable composition and direct
  CPU small/fallback paths use one-sided Jacobi rotations; the direct CPU
  large well-conditioned path derives right singular vectors from the Gram
  matrix via the Householder/QL eigen solver. Leading batch dimensions
  (including rank-4 inputs), rank-deficient/zero matrices (orthonormal
  completion of zero singular columns), autograd, and JIT are supported;
  `options.sweeps` controls the sweep/iteration budget.
- `linalg.qr(x, options)` computes a Householder QR factorization. Default
  `mode = "reduced"` returns `Q, R` with `Q` `{..., m, k}` and `R`
  `{..., k, n}`; `mode = "complete"` returns `Q` `{..., m, m}` and `R`
  `{..., m, n}`. Lower-triangular entries of `R` are exactly zero.
- Contiguous eager CPU `float32`/`float64` untracked `cholesky` uses a direct
  batched lower-triangular backend with float32-aligned intermediate rounding;
  `solve`, `inv`, and `det` use a direct batched partial-pivoting
  Gaussian-elimination backend. Also on contiguous untracked CPU inputs,
  `linalg.lu_solve` (including `{ transpose = true }`) solves directly from
  dense `P`/`L`/`U` factors into one result allocation, and
  `linalg.solve(..., { refine = N })` / `linalg.cholesky_solve(..., { refine = N })`
  factor once, apply N residual-correction refinements, and return one result
  allocation. Shared/broadcast right-hand sides on contiguous untracked CPU
  matrices take these direct solve/cholesky-solve paths with one result
  allocation. Tracked inputs, transforms, JIT capture/replay, non-contiguous
  inputs, non-finite values, and CUDA use the differentiated tensor composition.
- `linalg.solve(matrix, rhs)` performs Gaussian elimination with partial
  pivoting for square matrices `{n, n}` or batched matrices `{..., n, n}` and
  matching vector `{..., n}` or matrix `{..., n, k}` right-hand sides.
  `linalg.inv` and `linalg.det` build on the same elimination path and support
  the same leading batch dimensions (`det` returns `{...}` for batched
  matrices). These three functions support autograd, JIT replay, and CPU/CUDA
  execution; eager calls raise on singular `solve`/`inv` matrices, while JIT
  replay leaves singularity checks to the caller and `det` returns zero for a
  singular matrix.

Complex-valued linalg/einsum are not bundled yet. `eigh`, `svd`, and `qr` are
iterative tensor decompositions supporting JIT replay and autograd (with
arbitrary eigenvector/singular-vector signs and an `options.sweeps` knob).
`eigh` and `svd` also accept an eager-only positive finite `options.tol` that
stops Jacobi sweeps once the relative off-diagonal residual (or Gram orthogonality
residual for SVD) reaches the tolerance, or stops the direct large-matrix QL
eigen iteration when its relative subdiagonal is within the tolerance (the
direct large SVD Gram path uses tight internal QL convergence); specifying
`tol` during JIT capture or replay raises explicitly because early stopping
needs a host value read.

### Activations, containers, and encoder attention

`sm.nn.relu`, `leaky_relu`, `elu`, `selu`, `sigmoid`, and `tanh` are
functional activations (BF16 inputs are promoted to FP32 with BF16 outputs and
FP32 gradients); `x:relu()`, `x:leaky_relu(...)`, `x:elu(...)`, and
`x:selu()` are method forms. Parameter-free module wrappers are
`sm.nn.ReLU`, `LeakyReLU`, `ELU`, `SELU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`,
`Softplus`, `LogSigmoid`, `Hardtanh`, `Hardswish`, `Mish`, `PReLU`,
`Softsign`, `Tanhshrink`, `Hardsigmoid`, `GLU`, `Threshold`, `Softshrink`,
`CELU`, `Softmin`, `ReLU6`, `Hardshrink`,
`Softmax`, and `LogSoftmax`. `LeakyReLU` defaults to slope 0.01, `ELU` to
alpha 1, and `GELU` to the tanh approximation; pass `"none"` to `GELU` for
the erf form. All are composed from registry operations and support autograd
and JIT where the primitives do.

`sm.nn.Sequential(...)` accepts layers positionally or as a dense array. It
registers children as `"1"`, `"2"`, and so on, preserves parameter order in
`state_dict` and `named_parameters`, propagates `train()`/`eval()`, works with
`sm.jit` inference, and returns its input when empty. `sm.nn.ModuleList(...)`
provides an array-like registered container (numeric indexing, `#`, `ipairs`)
for stacks of blocks with extra arguments such as masks or caches. Modules
support `apply(fn)`, `zero_grad()`, `add_module(name, child)`, numeric child
indexing, and eager `to(device)` migration of registered parameters/buffers.
`sm.nn.Identity()` returns its input. `sm.nn.Flatten(start_axis, end_axis)`
flattens after the batch axis by default using `flatten`; all axes are
one-based, and negative end axes count from the right.

Contiguous eager float32 last-axis CPU normalization in `LayerNorm` accepts `affine = false` to omit weight/bias parameters and apply
plain normalization. `sm.nn.LayerNorm`,
`GroupNorm`, and `InstanceNorm` uses a fused row backend with float32-aligned
intermediate rounding; JIT capture, forward/higher-order transforms,
noncontiguous inputs, and other dtypes fall back to the differentiable
composition. Contiguous eager float32 CPU `LayerNorm` with both weight and
bias uses fused affine rows (forward, input gradient, and weight/bias gradient
reductions), and bias-less LayerNorm with a contiguous float32 weight uses
fused weighted rows (forward, input gradient, and weight gradient); contiguous
CUDA bias-less float32 LayerNorm similarly uses fused weighted kernels.
CUDA LayerNorm keeps the existing fused affine kernels, and these paths
preserve the same capture/replay/layout/dtype and higher-order fallbacks.
BF16 `LayerNorm` inputs are promoted to FP32 for normalization/affine
computation with BF16 outputs and FP32 gradients across CPU/CUDA eager,
capture/replay, and transformed paths. Contiguous eager float32 CPU `GroupNorm` and
`InstanceNorm` use fused affine group rows for all contiguous channel-axis
layouts (any pre-channel and post-channel extents), with per-channel parameter
mapping and reductions for float32 or BF16 inputs (BF16 promoted to FP32 with
BF16 outputs and FP32 gradients). Contiguous eager CUDA `GroupNorm` and
`InstanceNorm` use fused stats/output and backward-input/weight-bias kernels
across contiguous channel-axis layouts with FP32 inputs or BF16 promotion and
cast-back; affine-free `GroupNorm`/`InstanceNorm` also use fused plain
stats/output and input-gradient kernels on CPU/CUDA (including default
InstanceNorm). Transforms, capture/replay, non-contiguous inputs, and fallback
devices retain the existing normalization fusion plus composition. Contiguous eager CPU `BatchNorm` in evaluation mode with affine
weight/bias and contiguous float32 running statistics uses fused row-inference
forward/backward kernels for float32 or BF16 inputs (BF16 promoted to FP32 with
BF16 outputs and FP32 gradients); CUDA BatchNorm eval with contiguous FP32/BF16
input and FP32 affine or affine-free running statistics uses fused CUDA
forward/backward kernels (including plain affine-free output/input gradient). Transforms, capture/replay, training mode, and non-contiguous inputs
retain the existing composition. Contiguous eager float32 CPU `RMSNorm` with a
contiguous float32 weight uses fused weighted rows (saving input and weight
for fused input and weight gradients), with the same capture/replay/layout/dtype
and higher-order fallbacks. CPU `RMSNorm` and grouped `GroupNorm`/`InstanceNorm`
also support BF16 inputs by promoting to FP32 for fused computation and casting
outputs back to BF16 with FP32 gradients. Contiguous eager float32/BF16 CPU
`BatchNorm` training uses fused row kernels (BF16 promoted to FP32 with BF16
output and FP32 gradients) that write batch statistics and outputs and compute
input/weight/bias gradients. CUDA BatchNorm training with contiguous FP32/BF16
inputs and FP32 affine parameters uses fused stats/output and
backward-input/weight-bias kernels. Affine-free BatchNorm training also uses
fused plain stats/output and input-gradient kernels on CPU/CUDA (BF16 promoted
on CPU, native on CUDA). Recompute-policy, transform, capture/replay,
non-contiguous, and fallback paths retain the existing composition/recompute
implementations. CPU contiguous casts use a direct
indexed conversion loop rather than per-element layout offset calculation, and
BF16 scalar encode/decode reuse a single FFI union scratch cell instead of
allocating a union per value, and contiguous CPU float32<->bfloat16 casts use
bit-level FFI loops matching those rounding/NaN rules; contiguous CPU
same-dtype casts use direct FFI copies, float32<->float64 and
int32->float32/float64 casts use direct typed FFI loops, and contiguous
float32<->float16 casts use bit-level FFI loops with fallbacks matching
float16 rounding/NaN/subnormal rules. CPU `sm.nn.Linear` with
BF16 input and FP32 weight/bias promotes to FP32 and casts outputs back to BF16
with FP32 gradients; CUDA BF16 inputs outside an active autocast scope use the
same promotion fallback, while autocast-scope calls retain the native mixed
matmul path. `Conv1d`/`Conv2d`/`Conv3d` and `ConvTranspose1d`/`ConvTranspose2d` accept
BF16 inputs with FP32 weights through the same FP32-promotion/BF16-output
fallback outside active autocast scopes. `MaxPool*`/`AvgPool*` and adaptive
pooling modules promote BF16 inputs to FP32 and cast outputs back to BF16 with
FP32 input gradients. Contiguous eager float32/BF16 CUDA `RMSNorm` with a contiguous weight of
width `<=512` uses fused warp-row forward/backward kernels (saving per-row
inverse RMS and computing input/weight gradients in two kernels; BF16 inputs
use BF16 I/O with FP32 gradients, and FP32/BF16 weight combinations are
supported); weightless CUDA float32/BF16 rows width `<=512` use a fused weightless
forward/backward path; transforms, capture, non-contiguous or wider inputs,
and other dtypes retain the composition. On CUDA, untracked eager `sm.nn.LayerNorm` inference with a bias
and contiguous float32 rows of width `<=512` fuses normalization and the
gain/bias affine into the existing warp-row kernel (one output allocation).
Tracked CUDA float32 contiguous affine rows width `<=512` also use a fused
normalize+affine forward with saved row statistics, a fused weight/bias
gradient reduction, and a fused input-gradient kernel that multiplies the
upstream gradient by the gain inside the LayerNorm backward reduction.
CUDA BF16 affine LayerNorm with contiguous BF16 input and FP32 weight/bias
(width `<=512`), including bias-free weighted LayerNorm, uses dedicated BF16
I/O warp-row kernels (narrow/wide) for untracked inference and tracked
training, saving FP32 centered/deviation statistics and returning FP32
gradients. Transforms, capture/replay,
non-finite/non-contiguous/wide inputs, bias-less norms, and other dtypes
retain the composition or promotion fallback.

`sm.nn.Attention`, `TransformerEncoderLayer`, `TransformerDecoderLayer`,
`TransformerEncoder`, `TransformerDecoder`, and `Transformer` accept BF16
inputs via FP32 promotion with BF16 outputs and FP32 gradients, and Attention
accepts `causal = false` for bidirectional encoder attention. Non-causal layers use the same projections and mask options with
masked softmax over the whole visible context; `padding_mask` and
`attention_mask` still zero blocked rows and propagate gradients correctly.
KV-cache decoding and the tiled-attention path require causal attention.
`layer.causal` records the selected mode. Full square float32 causal attention
without masks or bias uses the direct causal softmax path for explicit finite
scales, including GPT-Neo's unscaled `scale = 1`; explicit scales multiply the
scores once and normalize with divisor 1, matching the generic path's output
and gradients while avoiding redundant row-mask `where` operations. On CUDA,
contiguous FP32 square causal softmax uses the fused warp-row kernel for widths
`1..1024`, saving its row statistics instead of materializing masked score and
weight intermediates; wider or non-contiguous cases retain the composition.
Single-query causal attention whose `query_offset` reaches the final key (such
as one-token KV-cache decode without masks) routes directly through score
scale/divisor, softmax, and the value product; for an explicit `scale = 1` it
avoids the identity score-scale operation while matching the generic path's
output and gradients. Masks, bias, GQA, non-float32 inputs, and non-full
visibility retain the generic path. Cached causal
chunks accept masks
with zero-dropout, no seed: `padding_mask` has shape `{batch, offset + time}`
(the prefix mask through the current chunk, zero valid/nonzero padded) and
`attention_mask` has shape `{time, offset + time}` or
`{batch, time, offset + time}` for the current query rows against all cached
keys, using zero = allow and nonzero = block. Padded keys remain blocked in
later decode chunks, padded current queries still zero their projected output,
and cached masked chunks match uncached masked attention.

### Reduce over one or more axes

`sum`, `mean`, `min`, `max`, `var`, `std`, `all`, `any`, and `logsumexp`
accept a one-based axis or a list of distinct axes. Omit the axis to
reduce every dimension. An empty list keeps the input shape and treats each
element as its own group. Pass `keepdim = true` to keep reduced dimensions
at size one. `x:mean({1, 3}, true)` keeps axis 2 and reduces axes 1 and 3
together. `var` and `std` apply the correction to the total size of each group.

`x:cumsum(axis, dtype)` returns a running sum and preserves the shape.
Omit the axis for vectors. Multidimensional inputs require one axis.
`int32` values accumulate into `int64` by default, and other input dtypes
are preserved. Pass a dtype to change the output. Integer sums wrap at the
output dtype's limits. Floating-point prefixes accumulate at higher
precision before rounding each result to its output dtype.

### Select or order tensor values

`x:min(axis, keepdim)` and `x:max(axis, keepdim)` return minimum and maximum
values and preserve the input dtype. Their floating-point gradients split
equally across ties. `x:argmin(axis, keepdim, dtype)` and
`x:argmax(axis, keepdim, dtype)` return the first matching one-based index.
Omit `axis` to reduce the whole tensor in logical row-major order. The
index dtype defaults to `int64`. Pass `"int32"` for compact indices.
Floating-point NaNs propagate for value reductions, and the first NaN
wins for index reductions.

`x:topk(k, axis, options)` returns selected values and their one-based indices,
largest first. Set `largest = false` to return the smallest first.
`x:sort(axis, options)` returns all values and their indices, ascending by
default. `x:argsort(axis, options)` returns just the indices. Set
`descending = true` to reverse the value order for `sort` and `argsort`.
All three default to the last axis and `int64` indices. Pass
`{ dtype = "int32" }` for compact indices. Ties keep the original index order
and NaNs come last in either direction. Gradients through returned values
follow the selected input positions.

### Add probabilities in log space

`x:logsumexp(axis, keepdim)` and `sm.logsumexp(x, axis, keepdim)` reduce
the log of a sum of exponentials. Omit `axis` to reduce the whole tensor,
pass one one-based axis, or pass a list such as `{ 1, 3 }`. An empty list
reduces no axes. `keepdim = true` keeps reduced axes at size one. Empty
reductions and slices containing only `-math.huge` return `-math.huge`.
FP32 and BF16 inputs produce FP32 results.

`sm.logaddexp(a, b)` computes the same quantity elementwise over two FP32
tensors or tensor and scalar operands, with broadcasting. For example,
`sm.logaddexp(log_a, log_b)` adds two probabilities given in log space.

`sm.log1p(x)` and `x:log1p()` compute `log(1 + x)`. `sm.expm1(x)` and
`x:expm1()` compute `exp(x) - 1`. Both preserve small FP32 inputs near zero
and support autograd, JIT, and the standard in-place variants.

### Seeded random tensors

`sm.rand` samples uniform float32 values in `[0, 1)`. `sm.randn` samples
standard normal float32 values. Both take a shape, an explicit generator or
key, and optional `{ device = "cuda" }`.

```lua
local rng = sm.random.generator(1337)
local first = sm.randn({2, 3}, rng)
local saved = rng:state_dict()
local expected = sm.rand({4}, rng)

local restored = sm.random.generator(0):load_state_dict(saved)
local repeated = sm.rand({4}, restored) -- matches expected exactly

local epoch_key = sm.random.fold_in(sm.random.key(1337), 5)
local sample_key = sm.random.fold_in(epoch_key, 42)
local noise = sm.randn({2, 3}, sample_key)
```

`sm.randint(low, high, shape, source, options)` draws integers from
`[low, high)`. It defaults to `int64`. Set `dtype = "int32"` for compact indices
and `device` to choose where to sample. Give large signed bounds as LuaJIT
`LL` literals to preserve every bit.

`sm.bernoulli(probabilities, source)` returns a boolean tensor with the
shape and device of `probabilities`. Use a tensor of probabilities in `[0, 1]`.
`sm.categorical(weights, source, options)` draws one one-based `int64` class
index per distribution. Give finite non-negative weights, with at least one
positive weight per distribution. The last axis contains classes by default.
Set `axis` to change it, `samples` to append an axis of independent draws with
replacement, or `dtype = "int32"` for compact indices.

```lua
local rng = sm.random.generator(12)
local dice = sm.randint(1, 7, {32}, rng)
local mask = sm.bernoulli(sm.full({32}, 0.25), rng)
local labels = sm.categorical(sm.tensor({1, 3, 0, 6}), rng, { samples = 32 })
```

Generator state is a plain Lua table containing the algorithm, version, key,
and next counter position. Save that table at your training checkpoint.
Uniform and normal tensor draws reserve one Philox block per four elements,
including a partial final block. Integer, Bernoulli, and categorical draws
reserve one block per element. Empty draws leave the position unchanged.
A key is immutable.
Using the same key repeats the draw, so derive a new key with `fold_in` for
each logical sample or step. Use LuaJIT `ULL` literals for seeds or IDs
above the exact Lua-number range.

Uniform, integer, Bernoulli, and categorical draws match bit for bit on CPU
and CUDA. The categorical sampler uses a 53-bit uniform draw. Normal draws reproduce
exactly on the same tested backend and configuration. CPU and CUDA normal
draws can differ slightly because the transform uses device math.

`sm.jit` accepts immutable keys as arguments. A new key changes the draw
without retracing at the same input metadata. You can derive subkeys with
`fold_in` during replay, or close over a fixed key for repeatable draws.
On the same device, compiled and eager calls give the same bits for an
identical key and inputs. Mutable generators remain eager-only.

```lua
local noisy = sm.jit(function(input, key)
    local noise_key = sm.random.fold_in(key, 1)
    local noise = sm.randn(input:shape(), noise_key, { device = input:device() })
    return input + noise * 0.01
end)

local batch = noisy(inputs, sm.random.fold_in(sm.random.key(1337), step))
```

### Gradients

Set `requires_grad = true` when constructing a leaf tensor or call
`x:requires_grad_()` on an existing leaf. `loss:backward()` adds to its
leaf tensors' `.grad` fields. Call `x:zero_grad()` to clear an accumulated
gradient. A result with zero or multiple elements takes a matching tensor seed
as `result:backward(seed)`.

```lua
local sm = require("snowmoon")
local a = sm.tensor({2}, {}, {requires_grad = true})
local b = sm.tensor({3}, {}, {requires_grad = true})
local function loss(x, y) return x * y + x end

loss(a, b):backward()
print(a.grad:get(), b.grad:get()) -- 4  2

local da, db = sm.grad(loss)(a, b)
print(da:get(), db:get()) -- 4  2

sm.no_grad(function()
    a:add_(-0.1 * a.grad)
end)
```

`sm.grad(f)` computes first-order gradients for a single-element tensor
result and returns them in tensor-argument order. Unused inputs return
zeros. It leaves the input tensors' `.grad` fields alone. Use
`sm.no_grad(fn, ...)` for parameter updates or evaluation. Backward checks
the storage versions of values saved during forward, including writes made
through their views; this applies through JIT replay, custom gradient/operator
callbacks, higher-order transforms, and remat regions. `loss:backward()` releases the backward records it
uses. If you need another backward pass through the same computation, use
`loss:backward(nil, { retain_graph = true })` on the earlier call. Pass an
explicit gradient in place of `nil` for a non-scalar result. A subsequent
backward through a consumed intermediate raises an error. If a backward
rule fails after earlier records were released, rerun the forward before
retrying. Fresh forwards can still accumulate into the same parameter
`.grad` fields across
microbatches. When scalar losses share a forward and you want the sum of
their gradients, use `(loss_a + loss_b):backward()`.

### Get the loss and gradients in one pass

`sm.value_and_grad(f)` runs `f` once and returns its single-element loss
tensor followed by a dense gradient array. Like `sm.grad`, it differentiates
every tensor argument by default, returns zeros for unused inputs, and
leaves `.grad` fields alone.

```lua
local function objective(weight, bias, images, labels)
    local logits = images:matmul(weight) + bias
    return sm.nn.cross_entropy(logits, labels), logits
end

local evaluate = sm.value_and_grad(objective, { argnums = { 1, 2 }, has_aux = true })
local loss, gradients, logits = evaluate(weight, bias, images, labels)
optimizer:step_with_grads(gradients)
```

`argnums` accepts a 1-based integer or a nonempty list of distinct positions.
Gradients follow the selected order, so use the optimizer's parameter order
when calling `step_with_grads`. Arguments outside `argnums` pass through to
`f`, including integer labels or Lua values. With `has_aux = true`, the
second result from `f` comes back as a third return value. Only the loss
contributes to the gradients. At the outermost call, the loss and gradient
tensors are detached from autograd.

### Differentiate a gradient

Nest `sm.grad` to take repeated derivatives of a single-element objective.
An enclosing transform records the inner backward operations, so a gradient
can be combined with another tensor before differentiating it. Inside a
transform, the results of `sm.value_and_grad` can also contribute to
the outer derivative.

```lua
local function loss(x) return (x * x * x):sum() end
local first = sm.grad(loss)
local function hessian_vector_product(x, direction)
    return sm.grad(function(value) return (first(value) * direction):sum() end)(x)
end
```

Higher-order reverse mode covers supported tensor arithmetic, matrix products,
broadcasts and views, and softmax and cross-entropy through their composition
paths. It follows each primitive's derivative convention at ties and kinks.
An opaque backward rule such as a custom callback raises an error when the
enclosing transform would need to differentiate it; explicit remat regions
fall back to the ordinary differentiable graph during higher-order reverse.

### Compute a directional derivative

`sm.jvp(fn, primals, tangents)` evaluates `fn` once and returns its value
and the Jacobian-vector product in the supplied direction. Pass two dense
lists of equal length. Each differentiated input and its tangent must be
FP32 tensors with the same shape and device. Pass `false` for a fixed
input, such as integer labels. For multiple tensor returns, Snowmoon
returns two lists in return order. An independent FP32 result has a zero
tangent. Discrete and other fixed non-FP32 results have a `false` tangent.

```lua
local function loss(w)
    return sm.nn.cross_entropy(inputs:matmul(w), labels)
end

local value, directional_derivative = sm.jvp(loss, { weights }, { direction })
local gradient, hessian_vector = sm.jvp(sm.grad(loss), { weights }, { direction })
```

The transform composes with `sm.grad` in either order when the operations
involved provide the required derivative rules. `sm.no_grad` controls
reverse-mode recording. Use `:detach()` to stop the forward tangent too.
JIT functions use registry replay so their operators can propagate tangents.
Dropout applies the primal mask to the tangent and advances its generator
once. Fused CUDA cross-entropy rows propagate forward tangents and support
higher-order reverse differentiation through their composition rule.
EmbeddingBag sum/mean and per-sample weighted pooling support forward-mode
and higher-order reverse differentiation (including Hessian-vector products);
pooling layout helpers are non-differentiable integer-index mappings.
`Conv1d`, `Conv3d`, transposed convolutions, max/average 2D/3D and adaptive
2D/3D pooling support forward-over-reverse and nested reverse Hessian-vector
products through differentiable unfold/fold, winner gather/scatter, and
separable pooling adjoints; ceil-mode average 2D pooling uses separable
window/divisor matrices. CTC
loss supports forward-mode through its exact logit derivative (the scalar
directional derivative is the gradient/logit dot product); reverse-differentiating
that first-order JVP explicitly raises because the CTC posterior Hessian is not
yet implemented. Recurrent sequence and cell layers support forward-mode with
both explicit initial states and default zero-initialized states. Weighted
binary cross-entropy with logits supports forward-mode and higher-order reverse
through its differentiable elementwise derivative rules. Training-mode
`sm.nn.BatchNorm` supports forward-mode and higher-order reverse while keeping
its non-differentiable running-stat updates (their in-place writes run with
forward tangent recording paused, so output derivatives are unaffected and
statistics advance once per forward). Depthwise `Conv2d`
transparently uses the differentiable grouped composition path under forward
mode and higher-order transforms instead of the inference-oriented CUDA fast
path.
Operators without a forward rule report an error when given a
tangent-bearing input.

The current scope supports one forward transform at a time. Use functional
`sm.grad` for higher derivatives. In-place writes and custom callbacks without
an explicit JVP rule cannot run inside `sm.jvp`; `sm.custom_gradient` and
`sm.register_op` accept an explicit `jvp` callback for forward-mode
differentiation. Explicit `sm.remat` regions support forward-mode `jvp`
directly and compose with `sm.grad` in either order for supported rules,
including Hessian-vector products.

### Batch a function with `sm.vmap`

`sm.vmap(fn, options)` returns a function that applies `fn` across a
batch. Write `fn` for one example. Its shape queries and reductions see
only the example axes. Snowmoon traces it once per invocation and runs
supported operations on the whole batch.

```lua
local function example_loss(x, label, weight)
    return sm.nn.cross_entropy(x:matmul(weight), label)
end

local batch_loss = sm.vmap(example_loss, { in_axes = { 1, 1, false } })
local losses = batch_loss(inputs, labels, weight)
local weight_grad = sm.grad(function(w)
    return batch_loss(inputs, labels, w):mean()
end)(weight)
```

`in_axes` defaults to `1` for each input. Set it to a 1-based axis or give
one entry per argument. Use `false` for a shared tensor or Lua value.
All mapped inputs must have the same batch length. If every input is
shared, provide `axis_size` explicitly.

`out_axes` defaults to `1`. A single axis applies to every tensor return,
or give one entry per return value. Set an entry to `false` for a result
that does not depend on a mapped input. A fixed result with a numeric
output axis is broadcast across the batch.

Maps can nest. Use `sm.jit(sm.vmap(fn, options))` to reuse the lowered
program, `sm.grad` to differentiate a batched objective, or `sm.jvp` to
differentiate along a batched direction. For independent parameter
gradients, map a parameter tensor with one slice per example and
differentiate the sum of those losses with respect to that tensor.

The traced function must return tensors. Data reads into Lua, in-place
writes, and randomness are unsupported. When a mapped operator has no batching
rule, Snowmoon raises an error naming it. If the mapped function invokes an
autograd transform (`sm.vmap(sm.grad(fn))`, `sm.value_and_grad`, or an inline
`sm.grad`), a custom gradient, a non-mutating registered custom operator, an
precompiled `sm.jit` callable, Snowmoon runs the
callback once per example eagerly because symbolic tracing cannot build those
graphs; the outputs are stacked along `out_axes` and compose with an outer
`sm.grad` where supported.
Mutating custom operators remain rejected. This fallback requires a positive
mapped axis; `out_axes = false` is supported when every per-example result
matches (an unmapped/constant output) and rejects varying results. Tensor-only
mapped callbacks continue to use the traced batched path.
Spatial convolution/pooling/unfold/fold primitives (including transposed
convolutions and 3D pooling) have batching rules that flatten the mapped batch
axis with their native batch axis, so tracing `Conv1d`/`Conv2d`/`Conv3d`,
`ConvTranspose*`, and pooling layers over per-example inputs works with
gradients and `sm.jit`; new movement/indexing composites lower through their
primitive rules, while value-dependent eager-only operations such as
`masked_select` and `bincount` report explicit `vmap` errors.

### Recompute activations during backward

`sm.remat(fn)` wraps an eager function. Snowmoon saves the tensor
arguments and reruns the function during backward to recover intermediate
activations. Use it around a region whose intermediate tensors take more
memory than its inputs. Nested reverse-mode differentiation through `remat`
falls back to recording the ordinary differentiable graph (preserving values
and derivatives; rematerialization remains a memory optimization). Forward-mode
`jvp` propagates tangents through explicit remat regions and composes with
`sm.grad` in either order through the same replay guards; when an outer
reverse pass tracks a primal or tangent, forward-mode remat falls back to the
ordinary differentiable graph so outer derivatives remain exact.

```lua
local projection = sm.remat(function(x, weight, seed)
    local activated = sm.nn.gelu(x, "none")
    return sm.nn.dropout(activated:matmul(weight:transpose(1, 2)), 0.2, seed)
end)

local result = projection(inputs, weight, 1337)
result:sum():backward()
```

Pass trainable tensors and all changing inputs as arguments. A region
returns one floating-point tensor and can take tensors, numbers, strings,
booleans, `nil`, and immutable random keys. Pass a seed to dropout and
an immutable key to random tensor draws so replay uses the same draws.
Keep Lua state and captured constants stable between forward and backward.
Remat regions support first-order gradients and forward-mode `jvp`, compose
with `sm.grad` in either order for supported rules, and reject nested remat,
custom operators, custom backward callbacks, and in-place tensor writes.

`sm.nn.gelu_linear(x, weight, bias)` is an exact GELU followed by a
projection. On eligible FP32 training inputs, it recomputes GELU for
backward. CUDA can reuse a temporary activation buffer across projections
in the same scope. Use `sm.remat_scope("off", fn, ...)` to disable this
choice or `sm.remat_scope("gelu", fn, ...)` to enable it for eligible
projections regardless of their size.

`sm.nn.relu_linear(x, weight, bias)` and
`sm.nn.silu_linear(x, weight, bias)` use the same projection convention.
For eligible eager FP32 calls, backward reconstructs the activation for
the weight gradient. It uses the original preactivation for the input
gradient. Each wrapper enables recomputation by default. Use
`sm.remat_scope("relu", fn, ...)` or `sm.remat_scope("silu", fn, ...)`
to target one activation. JIT and higher-order transforms use the ordinary
activation and matrix multiplication.

`sm.remat_scope("auto", fn, ...)` selects eligible activation projections,
CUDA LayerNorm, and BatchNorm regions when the FP32 activation occupies
at least 1 MiB. To change
the threshold or count the regions it selects, pass
`{ mode = "auto", min_bytes = 2^20, report = counts }` as the first
argument. The table receives counts under `gelu`, `relu`, `silu`,
`layer_norm`, `batch_norm`, and `attention`.
The specialized GELU projection uses ordinary eager operations when BF16
activation storage is enabled. Contiguous CPU BF16 tanh-approximation GELU uses
the fused CPU row kernel directly (BF16 output, FP32 gradients), matching the
existing CUDA native BF16 GELU path; exact/non-contiguous/transformed calls
retain the FP32-promotion fallback. `sm.remat_scope("attention", fn, ...)` wraps non-cached eager
feed-forward scaled-dot-product attention calls as explicit replay regions with
the attention mask and bias passed as tensor arguments; its size estimate uses
the score tensor volume and cached/no-grad/higher-order/capture paths fall back
to the ordinary graph.

### Custom backward rules

`sm.custom_gradient(forward, backward, jvp)` returns an eager Lua function.
Forward returns one floating-point tensor with fresh storage relative to
its inputs and an optional flat table of tensors or scalar values for
backward. Pass every differentiable tensor as a positional argument. The
optional `jvp` callback enables `sm.jvp`; when omitted, an active tangent
raises an explicit error.

```lua
local cube = sm.custom_gradient(
    function(x)
        local squared = x * x
        return squared * x, { squared = squared }
    end,
    function(saved, dy)
        return 3 * saved.squared * dy
    end
)

local x = sm.tensor({2}, {}, {requires_grad = true})
cube(x):backward()
print(x.grad:get()) -- 12
```

Backward receives the saved table and the incoming gradient. Return one
value per forward argument, including explicit `nil` slots for arguments
with no contribution. Gradient tensors must be float32 with the matching
input shape and device. Treat the supplied tensors as read-only, including
their views. Snowmoon checks stored tensor versions before running backward.

The optional `jvp(saved, output, tangent1, ..., tangentN)` receives the
saved table, the primal output, and one tangent or `nil` per forward argument,
in argument order. Return one tangent tensor matching the output's shape,
dtype, and device. The forward callback runs without recording tangents;
`saved`, the output, and input tangents must be treated as read-only and are
write-protected. The rule receives a shallow copy of the saved table, so
table-key writes do not change the backward snapshot or the caller's table.
JVP rules written with Snowmoon operations preserve the active reverse tape,
so their tangent output can itself be differentiated by `sm.grad`. Backward
callbacks written with Snowmoon operations likewise compose with higher-order
reverse and forward-over-reverse differentiation; opaque Lua-only computations
inside callbacks behave as constants.

### Register a named operator

`sm.register_op("package::name", specification)` returns a callable operator.
`forward` maps `cpu` or `cuda` to functions invoked as `(context, ...)`.
Snowmoon picks the implementation from the device of the tensor arguments.
An optional `backward(saved, dy)` uses the same saved-table and gradient
rules as `sm.custom_gradient`. An optional `jvp(saved, output, tangent1, ...,
tangentN)` uses the same forward-mode callback contract as `sm.custom_gradient`
and is required when an active tangent reaches the operator. Inputs, saved
values, the output, and input tangents are write-protected during the rule;
the rule receives a shallow copy of the saved table, and mutating operators
are rejected inside `sm.jvp`. JVP rules written with Snowmoon operations keep
the active reverse tape, so `sm.grad` over a forward-mode result differentiates
the rule itself.

```lua
local twice = sm.register_op("example::twice", {
    infer = function(x) return { shape = x:shape(), dtype = x:dtype() } end,
    forward = {
        cpu = function(ctx, x)
            local y = ctx:empty(x:shape(), "float32")
            local input, output = ctx:read(x), ctx:write(y)
            local stride = x:strides()[1]
            for i = 0, x:numel() - 1 do output[i] = 2 * input[i * stride] end
            return y
        end,
    },
    backward = function(_, dy) return 2 * dy end,
    jvp = function(_, _, tangent) return 2 * tangent end,
})
local x = sm.tensor({1, 2, 3}) -- one-dimensional float32 input for this kernel
local y = twice(x) -- {2, 4, 6}
local compiled = sm.jit(function(value) return twice(value) + 1 end)
local z = compiled(x) -- {3, 5, 7}
```

For native implementations, `ctx:read` gives a read-only pointer and
`ctx:write` gives a writable pointer to a context allocation or a declared
mutable argument. Both point at the tensor's first logical element. Your
kernel must honor its shape, strides, and dtype. Keep the context and raw
pointers within the callback. With `cuda_kernels = { name = source }`, a
CUDA callback can call `ctx:launch_cuda(name, count, args)`. `args` is a
one-element FFI struct array matching the CUDA kernel's single by-value
parameter. Launches use the engine's stream and 128 threads per block.

Registered operators are functional by default. `mutates = {1}` permits
writes to argument 1. If the output shares that storage, declare
`aliases = {input = 1, kind = "view"}` or use `kind = "identity"` when
returning the mutated tensor itself. Calls that mutate tracked inputs
require `sm.no_grad`. Snowmoon updates the shared storage version when a
callback takes a writable native pointer to that storage.

### Replay a custom operator with JIT

Provide `infer(...)` to describe the result during capture. It receives
the same positional arguments as `forward`, without the operator context.
Tensor arguments are symbolic. Use their shapes, dtypes, devices, and
strides in the inference function. The selected CPU or CUDA callback runs
only during replay.

`infer` returns either a symbolic tensor or a plain metadata table. The
table requires `shape` and accepts `dtype`, `strides`, and `offset`.
The defaults are the first tensor's dtype, contiguous element strides,
and zero offset. For an alias, the dtype comes from the declared input
and the offset is relative to that input's first logical element.
For a view, a symbolic return such as `return x:slice(1, 2)` can derive
the metadata from the same view operation used by `forward`.
An identity alias can omit `infer` because its output is the declared
input itself.

Replay runs callbacks in program order, including mutations whose
results are unused. The eager mutation, alias, and autograd checks still
apply. Wrap a compiled call in `sm.no_grad` when it updates tracked
parameters. Replay verifies each output's shape, dtype, device, strides,
and offset against the inference result. Keep metadata independent of
tensor values, and declare every input write and returned input alias.
Forward-mode replay uses the operator's `jvp` rule after validating its
output tangent against the primal result.

### Check a custom operator

```lua
local input = sm.tensor({ 0.25, -0.75, 2 })
sm.testing.opcheck(twice, { input })
sm.testing.gradcheck(twice, { input })
```

`opcheck` takes a callable returned by `sm.register_op`. It runs the
eager dispatch on private copies, checks the mutation and alias contract,
and exercises the backward registration when present. Set
`{ backward = false }` for a forward-only case, or `{ backward = true }`
to require a backward rule. Run it with representative inputs on each
supported device, including strided and empty tensors.

`gradcheck` accepts a function with one FP32 tensor result. It compares
each backward Jacobian entry against central finite differences and checks
the zero upstream gradient case. By default all FP32 tensor arguments are
checked. Use `argnums` to select one-based positions. Other arguments
remain fixed. FP32 defaults are `eps = 0.002`, `atol = 0.001`, and
`rtol = 0.003`. Use small inputs, avoid nondifferentiable points, and keep
random draws fixed across probes. Selected inputs need independent,
nonoverlapping storage. Caller-owned input tensors and their gradients
are preserved.

Both return `true` or raise an error. For output values, compare against
a separate reference. Use `sm.jit` with representative inputs to check
the operator's inference metadata and replay behavior.

`sm.testing.profile(fn, ...)` runs an eager function and returns a report
followed by the function's results. The report records CPU-clock call counts
and inclusive/exclusive milliseconds for registered Snowmoon operations,
including nested composites and backward passes, together with tensor-buffer
allocation counts/bytes (total and direct per operation). Nested profiling and
use during capture/replay are rejected. Synchronize asynchronous GPU work before
timing GPU segments. On CUDA, `sm.testing.profile_cuda(fn, ...)` records timing
events around each registered operation and the whole call, synchronizes once,
and reports per-operation counts with `gpu_inclusive_ms`/`gpu_exclusive_ms`
plus `total_gpu_ms`, CPU wall time, tensor-buffer allocation counts/bytes, and
process CPU tensor storage counters before/after/delta. Metadata/view
operations report zero GPU time without recording events to keep the timeline
accurate. Event overhead makes very small kernels look larger, so use it for
relative GPU shares.

### Use bfloat16 matrix inputs

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2}, {1, 2})
local weights = sm.tensor({3, 4}, {2, 1}, {requires_grad = true})
local prediction = x:cast("bfloat16"):matmul(weights:cast("bfloat16"))
prediction:sum():backward()
```

For low-precision model parameters that must remain in `float16` or `bfloat16`
while optimizer state and updates stay FP32, `sm.optim.MasterWeights(parameters, options)`
owns separate FP32 master leaves (`parameters()`), validates and copies source
gradients (`sync_gradients()`), writes updated masters back with
`copy_to_model()`, and checkpoints as a component. It composes with
`sm.optim.GradScaler` by syncing scaled source gradients to master gradients,
running `scaler:step(optimizer)` on the FP32 optimizer parameters, and copying
back afterward. Load masters with
`load_from_model()` initially; `copy_to_model()` after restoring a checkpoint
when the low-precision model should mirror the FP32 masters.

Bfloat16 tensors use two bytes per element and preserve their dtype across
views and device transfers. Casts round to nearest with ties to even.
Matmul accepts two bfloat16 inputs and returns float32. The optimizer
updates float32 master parameters, and gradients flow through the casts
in float32. Use `cast("float32")` before other arithmetic.

### Choose CUDA training precision

Snowmoon defaults to FP32. Use `sm.matmul_precision` to allow eligible
FP32 matmuls to compute internally with BF16 on Ampere or newer NVIDIA
GPUs. The input tensors and results stay FP32. Shapes or layouts that
cannot use the faster path use FP32 arithmetic. An unsupported GPU raises
an error before the callback runs.

```lua
sm.matmul_precision("bfloat16", function()
    local loss = loss_fn(model(inputs), targets)
    loss:backward()
end)
```

Matmul precision applies while the operation runs, including gradient
matmuls when backward runs inside the scope. An inner `"float32"` scope
can restore full-precision arithmetic for a block. Scopes restore the
previous state when they return or raise an error.

Use `sm.autocast` separately to choose which activations use BF16 storage.
The eager CUDA policy stores contiguous exact GELU, contiguous SiLU,
contiguous ReLU/LeakyReLU/ELU/SELU/Sigmoid/Tanh, SwiGLU, and fused causal
attention probabilities in BF16 using fused CUDA kernels where available.
On CPU, contiguous BF16 ReLU/LeakyReLU/ELU/SELU/Sigmoid/Tanh similarly use
native fused BF16 loops with f32-aligned intermediate rounding, BF16 outputs,
and FP32 gradients. Mean returns FP32 inside the scope
unless the caller requests another output dtype. BF16 inputs are widened for built-in
operations that require FP32. In-place operations and custom operator
dispatch follow their usual dtype contracts. Forward
matmul widens a BF16 activation for an FP32 weight by default. With BF16
matmul precision also enabled, it uses a temporary BF16 operand and
recreates its rounded values if backward needs them. Eligible matrix
products in backward can reuse BF16 activation storage when that matmul
mode is active. Backward returns FP32 gradients, and optimizers keep FP32
parameters and state.

```lua
sm.matmul_precision("bfloat16", function()
    local loss = sm.autocast("bfloat16", function()
        return loss_fn(model(inputs), targets)
    end)
    loss:backward()
end)
```

An inner `sm.autocast("float32", fn, ...)` disables automatic storage and
operand casts for that block. Use an explicit FP32 cast if the block takes
an existing BF16 activation and needs an FP32 input. The BF16 activation
policy currently requires Ampere or newer and eager execution.

### Require deterministic CUDA updates

```lua
local loss = sm.cuda.deterministic(function()
    optimizer:zero_grad()
    local objective = loss_fn(model(inputs), targets)
    objective:backward()
    optimizer:step()
    return objective
end)
```

The scope applies to the current Lua coroutine and restores its prior
setting on return or error. `sm.cuda.is_deterministic()` reports whether
the scope is active. Wrap forward and backward together. A cached JIT
function uses the active mode on replay. Activation recomputation
preserves strict execution if it was active at capture or during backward.

CUDA `scatter_add` and `gather` backward accumulate repeated destinations
in input order in this scope. The ordered path uses temporary storage
proportional to the number of updates and destination elements. Custom
operator and custom gradient callbacks on CUDA raise an error naming the
operation. Outside the scope CUDA uses its usual kernel selection.

To reproduce a training run, restore its random generators, model, optimizer,
and data position. Use the same Snowmoon build, GPU configuration, CUDA
toolkit, and precision settings. Snowmoon submits to a single CUDA stream.
Record the mode with the run settings and enter the scope again after
loading a checkpoint.

### Embedding padding

```lua
local sm = require("snowmoon")
local embedding = sm.nn.Embedding(100, 16, 1729, "cpu", { padding_index = 0 })
local pooled = embedding(sm.indices({1, 3, 0, 0}, {2, 2})):sum(2)
```

Embedding takes `int32` or `int64` tensors with IDs 1 through `classes`. The optional fifth argument
above reserves ID 0 for padding. It yields a zero vector and contributes
zero to the weight gradient. The second pooled row in this example is zero.
Other out-of-range IDs raise an error. CUDA excludes padded IDs before
grouping gradients and accumulates repeated real IDs in their input order.

### Pool variable-length embeddings

```lua
local pool = sm.nn.EmbeddingBag(100, 16, { mode = "sum", seed = 1729 })
local ids = sm.indices({ 1, 3, 3, 8 })
local offsets = sm.indices({ 0, 2, 2, 3, 4 })
local pooled = pool(ids, offsets) -- {4, 16}, with an empty second bag
```

IDs select rows numbered 1 through `classes`. Offsets count how many IDs
precede each bag, so they start at 0 and end at the total ID count. Use
one flat `int32` or `int64` tensor for each. Repeating an offset makes an
empty bag, which produces zeros. Repeating an ID contributes once per
occurrence. With `padding_index = 0`, zero IDs are skipped and excluded
from the mean denominator.

`mode = "mean"` is the default. In `"sum"` mode an optional third argument
is a flat FP32 tensor with one weight per ID. Backward computes dense
gradients for the embedding table and gradients for the per-sample weights.
Use `sm.nn.embedding_bag(weight, ids, offsets, options)` with a caller-owned
table and `options.per_sample_weights`. Pooling supports strided inputs,
CPU, CUDA, and JIT, and writes pooled rows directly. Forward-mode and
higher-order reverse differentiation cover both the table and per-sample
weights, including padded and empty bags.

### Initialize weights

```lua
local init = sm.nn.init
local weight = init.xavier_uniform({ 32, 64 }, { seed = 17, requires_grad = true })
local layer = sm.nn.Linear(64, 32, { weight = weight })
-- Linear/Bias parameters may also use dtype = "bfloat16" (or infer it from
-- supplied weights); BF16 parameters are cast to FP32 for matmul/bias math and
-- receive FP32 gradients while BF16 activation inputs return BF16 outputs.
init.kaiming_normal_(layer.weight, { seed = 23, mode = "fan_in" })

local rng = sm.random.generator(41)
local recurrent_weight = init.orthogonal({ 64, 64 }, { source = rng })
```

Use `xavier_uniform`, `xavier_normal`, `kaiming_uniform`, `kaiming_normal`,
or `orthogonal` to create a tensor. Set `device`, `dtype`, or `requires_grad`
to change the default CPU FP32 tensor with gradient recording disabled.
Use the suffix `_` to fill an existing tensor under `no_grad`. This preserves
its identity and gradient setting and increments the storage version.
Layer constructors use their own initializers when no weight is supplied.

Use `seed` or an immutable random key as `source` (or `generator`) to
reproduce a draw. Pass a mutable generator to advance a reusable stream across
layers. Save the generator state alongside a checkpoint to resume that
stream.

`uniform_`, `normal_`, `constant_`, `zeros_`, `ones_`, and `trunc_normal_`
provide PyTorch/HuggingFace-style in-place initialization on floating tensors.
`uniform_` accepts `low`/`high`, `normal_` accepts `mean`/`std`, and
`trunc_normal_` accepts `mean`, `std`, `a`, and `b`; all accept `seed`,
`source`, or the `generator` alias for deterministic draws.

Xavier and Kaiming infer fans from the weight layout `{out, in, ...}`.
Use `out_axis` and `in_axis` for other layouts. For example, a Snowmoon
`Conv2d` weight uses `{out_channels, kernel_h, kernel_w, in_channels_per_group}`,
so pass `{ out_axis = 1, in_axis = 4 }`. Use `fan_in` and `fan_out` to specify
effective per-group fans directly. Kaiming uses ReLU gain by default.
Choose `mode = "fan_out"` to scale by the output fan, or pass `gain` directly.
`init.calculate_gain("leaky_relu", slope)` computes a gain from the activation.

Orthogonal initialization flattens every axis except `row_axis`, which
defaults to 1. It returns scaled orthonormal columns for a tall matrix and
scaled orthonormal rows for a wide matrix. QR runs on the CPU, using
OpenBLAS LAPACK when configured and available. CUDA placement transfers the
initialized weights to the device.

### Capture a tensor function

```lua
local sm = require("snowmoon")
local loss = sm.jit(function(x, weights)
    return (x:matmul(weights) ^ 2):sum()
end)
local x = sm.tensor({1, 2}, {1, 2})
local weights = sm.tensor({3, 4}, {2, 1}, {requires_grad = true})
loss(x, weights):backward()
```

Use tensor arguments and tensor returns. The callable specializes on the
input metadata and reuses the captured graph on subsequent calls with
matching inputs. Pass each tensor dependency explicitly. Keep Lua constants
fixed, use out-of-place operations, and use tensor operators such as
`sm.where` for decisions driven by tensor values.

Inference replay fuses eligible pointwise chains into one CPU loop or CUDA
kernel. Replay uses the ordinary operators when the tape is recording and a
tensor argument tracks gradients. Use `sm.no_grad(compiled, ...)` to run
inference with tracked arguments.

`sm.nn.softmax(x, axis)` also uses a fused CPU or CUDA kernel for inference,
in both eager and JIT calls; BF16 inputs are promoted to FP32 and results cast
back to BF16 with FP32 gradients, except contiguous CPU BF16 last-axis rows
(width `>=8`) use the fused CPU BF16 row kernel (BF16 output, FP32 gradients),
and contiguous CUDA BF16 last-axis rows (width `<=256`) under explicit
`sm.autocast({ activations = "bfloat16" })` decode directly in the fused
row/wide kernels and write BF16 outputs with FP32 input gradients. The default axis is the last dimension. Softmax
now has explicit gradient, JVP, and higher-order rules using tail-preserving
output-dot formulas; tracked CPU calls with row width at least 8 use the fused
operator path, while smaller CPU rows keep the reference composition to preserve
exact small-model training trajectories. The CPU row kernel keeps its
intermediate float32 rounding in a reusable FFI float scratch cell instead of
calling the non-JIT-rounded scalar helper per element, preserving bitwise
outputs/gradients while making the row loop traceable. Contiguous eager float32 CPU
`log_softmax` on the last axis also uses a fused log-softmax row kernel with
saved-input version checks (small tracked rows and transforms/capture use the
composition). On CUDA, contiguous eager float32 `log_softmax` on the last axis
width `<=1024` uses fused warp-row forward/backward kernels saving only output
values; the internal CUDA op also has probability-based JVP/higher-order rules.
Transforms, capture/replay, wider or non-contiguous inputs, and other dtypes
use the composition.

### Two-dimensional convolution

`sm.nn.Conv2d(in_channels, out_channels, kernel, options)` accepts float32
images shaped `[batch, height, width, channels]` and returns channels-last
output. The kernel, `stride`, `padding`, and `dilation` can each be an integer
or a `{height, width}` pair. Stride and dilation default to 1. Padding adds zeros to both
sides of each spatial axis and defaults to 0. Set `bias = false` to omit
bias. `seed` controls initialization and `device` places the parameters.

```lua
local conv = sm.nn.Conv2d(1, 4, {3, 5}, {stride = 2, padding = {1, 2}})
local features = conv(images) -- [batch, 14, 14, 4] for 28 × 28 input
```

`groups` defaults to 1 and must divide both channel counts. Each group reads
and writes only its own channels. Weights are shaped
`[out_channels, kernel_height, kernel_width, in_channels / groups]`. Set
`groups` to the input channel count for depthwise convolution and choose an
output channel count that is a multiple of it. Dilation spaces the kernel
taps apart. `Conv1d` accepts the same option as one positive integer.
Convolution propagates gradients through the input, weight, and optional
bias. CUDA uses a direct path for contiguous float32 depthwise tensors
with a `3×3` kernel, stride 1, padding 1, and multiplier 1. For dense `1×1`
convolution with stride 1 and no padding, contiguous input goes directly
to matmul as a view. If backward needs that view for the weight gradient,
keep the input and its aliases unmodified until backward completes.

### Temporal convolution

`sm.nn.Conv1d(in_channels, out_channels, kernel, options)` accepts
`[batch, time, channels]`. Its `stride`, `padding`, and `dilation` are
single integers. `groups` defaults to 1 and must divide both channel
counts. Weights are shaped `[out_channels, kernel, in_channels / groups]`.
Set `groups = in_channels` for depthwise convolution and choose an output
channel count that is a multiple of the input channel count. Set
`bias = false` to omit the bias parameter.

### Learned upsampling

`sm.nn.ConvTranspose1d(in_channels, out_channels, kernel, options)` upsamples
`[batch, time, channels]` tensors. `sm.nn.ConvTranspose2d` takes the same
arguments for `[batch, height, width, channels]` tensors. Both return
channels-last tensors with gradients for inputs, weights, and bias.

`stride` and `dilation` default to 1. `padding` and `output_padding` default
to 0. The 2D layer accepts integers or `{height, width}` pairs for the kernel
and spatial options. `groups` defaults to 1 and must divide both channel
counts. Pass `bias = false` to omit bias.

```lua
local upsample = sm.nn.ConvTranspose1d(8, 4, 16, { stride = 8, padding = 4 })
local waveform_features = upsample(temporal_features)
local upsample_image = sm.nn.ConvTranspose2d(8, 4, 3, { stride = 2, padding = 1 })
local larger = upsample_image(image_features, {31, 42}) -- for a 16 × 21 input
```

Each output axis has size `(input - 1) * stride - 2 * padding + dilation * (kernel - 1) + 1 + output_padding`.
On each axis, `output_padding` must be smaller than stride or dilation.
At call time, an explicit length or `{height, width}` overrides
`output_padding`. Each requested extent can range from the size at zero
output padding through that size plus `stride - 1`.

Weights are shaped `[in_channels, kernel, out_channels / groups]` for 1D
and `[in_channels, kernel_height, kernel_width, out_channels / groups]` for 2D.

### Resize spatial tensors

`sm.nn.resize2d(input, { height, width }, options)` accepts HWC and NHWC
tensors on CPU and CUDA and propagates gradients for floating inputs.
Bilinear mode uses half-pixel coordinates with edge clamping by default,
accepts float32/float64/bfloat16 inputs, and preserves float64 output and
gradient dtype. Set `align_corners = true` for corner-aligned bilinear
sampling. `mode = "nearest"` selects the nearest source pixel by its center
and preserves integer labels and boolean masks. Resize composes with
`sm.jit`, `sm.vmap`, and ONNX export.

### Spatial pooling

`sm.nn.MaxPool2d(kernel, options)` and `sm.nn.AvgPool2d(kernel, options)`
pool float32 images shaped `[batch, height, width, channels]` on CPU and
CUDA. The kernel, stride, and padding each take an integer or a
`{height, width}` pair. The stride defaults to the kernel size and the
padding defaults to zero. Padding on each axis can be at most half of that
axis's kernel size.

Max pooling ignores pad positions and routes the gradient to the first
maximum in row-major order. Average pooling includes padded zeros in its
divisor by default. Set `count_include_pad = false` to divide by the number
of valid pixels. Gradients add together when pooling windows overlap.

### Volumetric convolution and pooling

`sm.nn.Conv3d(in_channels, out_channels, kernel, options)` accepts float32
volumes shaped `[batch, depth, height, width, channels]`. Use the depth axis
for time when passing video clips. The kernel, `stride`, `padding`, and
`dilation` each accept an integer or a `{depth, height, width}` triple.
Stride and dilation default to 1, and padding defaults to 0. `groups` defaults
to 1 and must divide both channel counts. The weight shape is
`[out_channels, kernel_depth, kernel_height, kernel_width, in_channels / groups]`.
Set `bias = false` to omit bias.

`sm.nn.MaxPool3d(kernel, options)` and `sm.nn.AvgPool3d(kernel, options)`
preserve channels and use the same spatial ordering. They default to the
kernel size for stride. Set `ceil_mode = true` to include a final partial
window. Max pooling accepts `dilation` and routes gradients to the first
maximum. Average pooling accepts `count_include_pad = false` to divide by
the valid input count, or `divisor_override` to supply the denominator.

```lua
local stem = sm.nn.Conv3d(3, 16, {3, 7, 7}, {
    stride = {1, 2, 2}, padding = {1, 3, 3}, bias = false,
})
local features = stem(clips)
local clip_summary = sm.nn.AdaptiveAvgPool3d(1)(features)
```

### Pool to a fixed output size

`AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `AdaptiveAvgPool3d`, and
`AdaptiveMaxPool3d` take an output size as a scalar, pair, or triple.
A scalar applies the same size to every spatial axis. Leave an axis unset
in the size table to preserve its input extent. For example,
`sm.nn.AdaptiveAvgPool2d({ [2] = 7 })` preserves the height and returns width 7.
Inputs and outputs use the same batched channels-last layouts as ordinary pooling.
Uneven bins can overlap. Backward adds every contributing bin gradient.
All four layers support CPU, CUDA, and JIT replay.

### Run an LSTM or GRU

```lua
local lstm = sm.nn.LSTM(8, 16, { seed = 17 })
local first, hidden, cell = lstm(first_chunk)
local second, next_hidden, next_cell = lstm(second_chunk, hidden, cell)

local gru = sm.nn.GRU(8, 16, { seed = 17, bias = false })
local sequence, final_hidden = gru(input)

local deep = sm.nn.LSTM(8, 16, {
    seed = 17, num_layers = 2, bidirectional = true, dropout = 0.1,
})
local deep_output, deep_hidden, deep_cell = deep(input)
```

Both sequence layers default to a single forward direction. Inputs are FP32
tensors shaped `{batch, time, input_features}`. Outputs are shaped
`{batch, time, hidden_features * directions}`, where `directions` is 2 for a
bidirectional layer. With the default single-layer unidirectional configuration
each state is shaped `{batch, hidden_features}` on the input device. Stacked or
bidirectional layers use state shape
`{num_layers * directions, batch, hidden_features}`, ordered forward then
reverse for each layer. The default state is zero. Pass both states to an LSTM
to continue from an earlier chunk. A GRU takes only its hidden state. Recurrent
modules promote BF16 inputs/states to FP32 and cast returned states/outputs back
to BF16 with FP32 gradients. An empty
time axis returns an empty sequence and preserves the initial state values.
Call `:detach()` on state at a chunk boundary to stop gradients from crossing
it. Unidirectional stacks can be split across time chunks exactly; carrying
states across chunks of a bidirectional layer is not equivalent to processing
the entire sequence at once.

`num_layers` defaults to `1`, `bidirectional` to `false`, and `dropout` to
`0`. Dropout applies between stacked layers (never after the last layer) in
training mode and has no effect for a single layer. Stacked and bidirectional
layers register children named `layer1`, `layer1_reverse`, `layer2`, and so on,
so their state dictionaries use paths such as `layer1.weight_ih`.

`LSTMCell(input_features, hidden_features, options)` and
`GRUCell(input_features, hidden_features, options)` take one
`{batch, input_features}` step and return only the updated state. All four
constructors accept `seed`, `device`, and `bias`; the sequence layers also
accept the stacking options above. The bias defaults to enabled. State is owned
by the caller.

Weights are stored as `weight_ih` and `weight_hh`, in rows of hidden units per
gate. Bias vectors use `bias_ih` and `bias_hh`. The gate order is input, forget,
candidate, output for LSTM and reset, update, candidate for GRU. The GRU applies
reset after the recurrent affine transform. The parameter layout matches
PyTorch's cells and the first forward layer of its sequence modules.

### Compose Transformer encoder and decoder stacks

`sm.nn.TransformerEncoderLayer(d_model, nhead, options)` and
`sm.nn.TransformerDecoderLayer(d_model, nhead, options)` implement
batch-first pre-norm or post-norm Transformer blocks. They accept
`dim_feedforward` (default `4 * d_model`), `dropout` (default `0.1`),
`activation` (`"relu"`, `"gelu"`, or `"silu"`), `norm_first`,
`layer_norm_eps`, `bias`, `seed`, `device`, and `causal`. Encoder layers are
bidirectional by default; decoder layers default to causal self-attention and
always use bidirectional cross-attention.

```lua
local sm = require("snowmoon")
local nn = sm.nn
local encoder = nn.TransformerEncoder(
    nn.TransformerEncoderLayer(32, 4, { seed = 17, dropout = 0.1, activation = "gelu" }),
    3, { norm = nn.LayerNorm(32) })
local decoder = nn.TransformerDecoder(
    nn.TransformerDecoderLayer(32, 4, { seed = 18, dropout = 0.1 }), 3)

local source = sm.randn({ 2, 8, 32 }, sm.random.generator(1))
local target = sm.randn({ 2, 5, 32 }, sm.random.generator(2))
local memory = encoder(source)
local output = decoder(target, memory)
```

Masks use Snowmoon's 0 = allow, nonzero = block convention and may be float32
or bool. Attention masks accept `{queries, keys}`, `{batch, queries, keys}`, or
broadcastable `{batch, heads, queries, keys}` tensors. Padding masks are
`{batch, time}` tensors with zero for valid tokens and nonzero for padded
tokens; padded tokens are blocked as keys. Masks can be passed positionally or
through an options table (`mask`/`src_mask`,
`padding_mask`/`src_key_padding_mask` for encoders; `self_mask`/`mask`/
`tgt_mask`, `memory_mask`/`cross_mask`, `self_padding_mask`/`padding_mask`/
`tgt_key_padding_mask`, and `memory_padding_mask`/`memory_key_padding_mask`/
`cross_padding_mask` for decoders).

`TransformerEncoder(layer, num_layers, options)` and
`TransformerDecoder(layer, num_layers, options)` clone their template layer
into an independently parameterized `layers` ModuleList (state paths such as
`layers.1.self_attn.q_proj.weight`) and accept an optional output norm via
`options.norm` or a positional module. A factory function
`function(index) ... end` can be passed instead of a template to initialize
each layer independently. Arbitrary sequence lengths are supported without a
fixed context limit. For `sm.jit` replay with nonzero dropout, run the layer in
eval mode or set `dropout = 0`; masked and padded forward calls replay exactly
when dropout is disabled or inactive.

`sm.nn.Transformer(d_model, nhead, options)` provides the fused encoder-decoder
wrapper. It builds an encoder and decoder stack with final LayerNorms and runs
both in one call. Defaults match the layer constructors: `num_encoder_layers = 6`,
`num_decoder_layers = 6`, `dim_feedforward = 4 * d_model`, `dropout = 0.1`,
`activation = "relu"`, `encoder_causal = false`, `decoder_causal = true`, and
`norm_first = false`; pass `decoder_causal = false` for unmasked PyTorch-style
decoder behavior. `custom_encoder` and `custom_decoder` replace the default
stacks without adding final norms. Like PyTorch `nn.Transformer`, construction
Xavier-initializes all rank > 1 parameters (including custom modules) and
leaves rank-1 parameters unchanged; load state after construction to restore
custom weights. The wrapper always uses batch-first `{batch, time, d_model}`
tensors and accepts either an options table
(`src_mask`/`tgt_mask`/`memory_mask`,
`src_key_padding_mask`/`src_padding_mask`,
`tgt_key_padding_mask`/`tgt_padding_mask`,
`memory_key_padding_mask`/`memory_padding_mask`/`cross_padding_mask`) or
positional masks in PyTorch order (`src_mask`, `tgt_mask`, `memory_mask`,
`src_key_padding_mask`, `tgt_key_padding_mask`, `memory_key_padding_mask`).
Masks keep Snowmoon's zero-allow/nonzero-block convention; additive float masks
and per-call `is_causal` hints are not accepted. State keys include
`encoder.layers.1...`, `encoder.norm.weight`, `decoder.layers.1...`, and
`decoder.norm.weight`.

```lua
local model = nn.Transformer(32, 4, {
    num_encoder_layers = 3, num_decoder_layers = 3, dropout = 0, seed = 19,
})
local output = model(source, target, { tgt_key_padding_mask = nil })
assert(output:shape()[3] == 32)
```

### Register module buffers

Use buffers for named tensors the module owns outside its parameter list.
For example, running statistics are persistent by default. Set
`persistent = false` for tensors the module can reconstruct from its
configuration, such as generated position IDs.

```lua
layer:register_buffer("running_mean", running_mean)
layer:register_buffer("position_ids", ids, { persistent = false })

for name, tensor, persistent in layer:named_buffers() do
    print(name, tensor:dtype(), persistent)
end
```

`named_buffers()` includes both kinds of buffer and walks registered children.
`parameters()` supplies the separate parameter list for optimizers.
Module state includes the parameters and persistent buffers.

### Set the module training mode

`model:train()` and `model:eval()` set the stored mode recursively on the
model and its registered children. Use `model:call(options, ...)` to select
a mode for one forward pass. Nested layers inherit an explicit mode from
the enclosing call and can override it for their own subtree. The stored
mode applies when there is no explicit mode in scope.

```lua
model:train()
local logits = model(train_images)
local predictions = sm.no_grad(function()
    return model:call({ training = false }, validation_images)
end)
local next_logits = model(next_train_images)
```

Custom layers can read the resolved mode with `self:training_mode()`.
It returns `true`, `false`, or `nil` if no mode was set. Gradient recording
is controlled independently with `sm.no_grad`. Set the desired mode after
loading a checkpoint.

### Compile a module

Pass a module directly to `sm.jit`. The compiled function specializes
for the active modes of the model and its registered children. It reads
the current parameters and buffers on every call, including after an
optimizer step or state restore.

```lua
local forward = sm.jit(model)
model:train()
local logits = forward(train_images)

model:eval()
local predictions = sm.no_grad(forward, validation_images)
```

Use `sm.jit(model, { training = false })` for a compiled entry point with
an explicit mode. Like `model:call`, it leaves the stored mode alone.
Register each child, parameter, and buffer the compiled forward uses.
Keep other Lua configuration fixed for the lifetime of the compiled function.

In a custom module, `self:update_buffer("name", value)` writes a
registered buffer with gradient recording disabled. During capture it
records the update, which runs in program order on each replay. Ordinary
in-place operators remain unavailable during capture. Mode-dependent
layers remain unavailable inside `sm.remat`. Pass an immutable random
key as a forward argument to compile a module that uses Dropout.

### Drop activations during training

```lua
local drop = sm.nn.Dropout(0.2, { seed = 17 })
local masked = drop(activations)
local saved = drop.generator:state_dict()
local predictions = drop:call({ training = false }, activations)

local restored = sm.nn.Dropout(0.2)
restored.generator:load_state_dict(saved)
local next_masked = restored(activations) -- matches the next call to drop
```

`Dropout(probability, options)` defaults to probability 0.5 and starts in
training mode. A training call zeroes selected elements and scales the
survivors by `1 / (1 - probability)`. Evaluation returns the input tensor
directly. Evaluation, zero probability, and empty inputs leave the generator
unchanged. The module accepts FP32 and BF16 on CPU and CUDA.

Each module has a Philox generator. Provide `{ seed = ... }` to reproduce
its stream, or `{ generator = rng }` to share a caller-owned stream. Save
the generator state separately from the module's tensor state for exact
training resume. You can also call `drop(x, key)` or `drop(x, rng)` to use a
different stream for one training forward. Reusing an immutable key repeats
the mask. Use `sm.random.fold_in` with a step or sample ID for a new mask.
Backward reuses the forward mask and leaves the generator unchanged.

For a fixed-mode JIT or remat region, write `sm.nn.dropout(x, probability, key)`.
For module Dropout, `sm.jit(drop)(x, key)` follows the module's mode,
uses the explicit key in training, and passes the input through in evaluation.
The functional form always applies dropout and also accepts an explicit
generator in eager mode. When passing an unsigned 32-bit integer seed, it
uses the original seeded FP32 mask.

### Normalize channels with BatchNorm

`sm.nn.BatchNorm(channels, options)` normalizes the final axis of a tensor
with at least two dimensions, such as `{ batch, height, width, channels }`.
Training uses the current batch and requires at least two values per
channel. Evaluation uses the saved running statistics. Select the mode
on the layer, the enclosing model, or the forward call before using it.

The options are `device`, `dtype` (`float32`, `float64`, or `bfloat16`),
`epsilon` (default `1e-5`), `momentum` (default `0.1`), and `affine` (default
`true`). Momentum is the weight of the new
batch statistics in the running averages. Training normalizes using the
population variance and updates the running variance using the sample
variance. Each training forward updates the averages, including each
microbatch in an accumulated optimizer update. A momentum of zero keeps
the running statistics fixed.

The running mean starts at zero and the running variance starts at one.
Both are persistent FP32 buffers for float32/BF16 layers and FP64 buffers for
float64 layers. The affine parameters and output preserve the layer dtype;
float64 BatchNorm uses the differentiable composition path on CPU/CUDA while
BF16 keeps FP32 gradients. BatchNorm updates its buffers once per compiled
training forward. Evaluation reads the latest buffers without writing them.

Use `sm.remat_scope("batch_norm", fn, ...)` to reduce saved activation
memory for first-order BatchNorm training, in eager code or with
`sm.jit(model)`. Backward reconstructs the normalized activation from
the input and two per-channel tensors saved by that forward. Later
batches and mode switches leave those saved statistics intact. Running
statistics are updated by the original training forward only.

```lua
local forward = sm.jit(model:train())
local logits = sm.remat_scope("batch_norm", forward, images)
sm.nn.cross_entropy(logits, labels):backward()
```

### Normalize each sample with GroupNorm or InstanceNorm

`sm.nn.GroupNorm(channels, { groups = n })` normalizes each sample over the
spatial positions and channels in each group. The group count must divide the
channel count. `sm.nn.InstanceNorm(channels)` uses one group per channel.
GroupNorm accepts batched inputs with at least two dimensions. InstanceNorm
expects batched spatial inputs such as `{ batch, time, channels }` or
`{ batch, height, width, channels }` with at least two spatial values.

The channel axis defaults to the last axis. Use `axis = 2` for channels-first
input. Both layers use the current sample's population variance in training
and evaluation. Statistics and affine arithmetic use FP32, then the output
returns to the input dtype. The default `epsilon` is `1e-5`.

GroupNorm defaults to affine scale and bias. InstanceNorm defaults to no
affine parameters and accepts `affine = true`. With affine enabled, use
`bias = false` for scale only. The modules name their per-channel parameters
`weight` and `bias` and accept provided tensors with those names. `device`
and `dtype` control the parameter device and dtype.

```lua
local norm = sm.nn.GroupNorm(32, { groups = 8 })
local normalized = norm(features)

local channels_first = sm.nn.InstanceNorm(32, { axis = 2, affine = true })
local from_weights = sm.nn.group_norm(features, { groups = 8, weight = weight, bias = bias })
```

The functional forms are `sm.nn.group_norm(x, options)` and
`sm.nn.instance_norm(x, options)`. They apply only the affine tensors
supplied in `options`. Pass those tensors as arguments to the function
you compile with `sm.jit`.

### Capture and restore module state

`model:state_dict()` returns a plain table of independent tensors keyed by
dotted name. Keep this table to restore the model later with
`model:load_state_dict(saved)`. Loading checks all keys, shapes, and dtypes
before updating the existing tensors in place.

`model:state_view()` returns the same keys with detached tensors that share
the model's storage. Later updates are visible through those tensors, and
in-place writes through them also change the model. Both methods use the
first parameter name for a tied tensor, or the first persistent buffer name
if the tensor has no parameter name. Register distinct state tensors on
separate storage so their values can be restored independently.

## Training examples

### Tokenize text with BPE or WordPiece

`sm.tokenizer` provides eager host-side text tokenizers that return one-based
token IDs compatible with `sm.nn.Embedding` and `cross_entropy`.
`Embedding`/`EmbeddingBag` accept `dtype = "float64"` and `dtype = "bfloat16"` weights (or infer it
from a supplied BF16 weight); BF16 weights are cast to FP32 for lookup/pooling,
returned as BF16, and receive FP32 gradients.
Functional helpers `sm.nn.linear`, `sm.nn.layer_norm`, `sm.nn.conv1d`,
`sm.nn.conv2d`, `sm.nn.conv3d`, `sm.nn.conv_transpose1d`,
`sm.nn.conv_transpose2d`, and `sm.nn.embedding` provide module-free forward
calls over supplied tensors. `sm.nn.smooth_l1_loss` and `sm.nn.SmoothL1Loss`
provide beta-configured smooth L1 regression loss. `sm.nn.PixelShuffle`,
`sm.nn.PixelUnshuffle`, `sm.nn.ChannelShuffle`, `sm.nn.Unflatten`,
`sm.nn.ZeroPad2d`, and `sm.nn.ConstantPad2d` provide channels-last spatial,
channel-reordering, padding, and reshaped-axis modules. `sm.nn.MaxPool1d`,
`sm.nn.AvgPool1d`, `sm.nn.AdaptiveMaxPool1d`, and `sm.nn.AdaptiveAvgPool1d`
provide one-dimensional pooling. `sm.nn.margin_ranking_loss` and
`sm.nn.MarginRankingLoss` add pairwise margin ranking loss, while
`sm.linalg.tensorinv` inverts tensors reshaped into square matrices.
`sm.nn.Bilinear` and `sm.nn.bilinear` implement bilinear feature mixing;
`sm.nn.Permute` and `sm.nn.Reshape` provide module-level layout transforms.
`sm.nn.cosine_similarity`, `sm.nn.CosineSimilarity`,
`sm.nn.cosine_embedding_loss`, and `sm.nn.CosineEmbeddingLoss` provide cosine
similarity and embedding losses; `sm.nn.soft_margin_loss`,
`sm.nn.SoftMarginLoss`, `sm.nn.hinge_embedding_loss`, and
`sm.nn.HingeEmbeddingLoss` add margin-based binary objectives.
`sm.nn.ZeroPad1d`/`ConstantPad1d`, `ZeroPad2d`/`ConstantPad2d`, and
`ZeroPad3d`/`ConstantPad3d` provide channels-last padding for sequence, image,
and volumetric tensors; `sm.nn.Dropout1d`/`Dropout2d`/`Dropout3d` add channel-wise spatial dropout,
`sm.nn.RNN`/`RNNCell` add vanilla recurrent layers,
`sm.nn.Upsample` wraps `resize2d`, `sm.nn.LocalResponseNorm`/
`local_response_norm` provide channel-wise local response normalization,
`sm.nn.SwiGLU` wraps the two-input SwiGLU activation, `sm.nn.swish`/`Swish` alias SiLU, `sm.addcmul`/`addcdiv`/`lerp`/`hypot`/
`logaddexp2` add numeric helpers, and `sm.diff`/`sm.tile`/`sm.unbind`/`sm.cumprod`/`sm.logcumsumexp`/`sm.cat`/`sm.sign`/`sm.nan_to_num`/`sm.isposinf`/`sm.isneginf`/`sm.nansum`/`sm.nanmean`/`sm.nanmax`/`sm.nanmin`/`sm.nanvar`/`sm.nanstd`
add difference, tiling, axis-splitting, cumulative-product, concat-alias, and sign helpers, `sm.nn.normalize`/`Normalize` normalize along an axis,
`sm.nn.triplet_margin_loss`/`TripletMarginLoss` add triplet ranking loss,
`sm.nn.multi_margin_loss`/`MultiMarginLoss` add multiclass margin loss,
`sm.nn.binary_cross_entropy`/`BCELoss` and `hinge_loss`/`HingeLoss` add
binary objectives, `sm.masked_fill` selects masked replacements, `sm.count_nonzero` counts
nonzero elements, `sm.nn.max_pool1d`/`avg_pool1d`/`max_pool2d`/`avg_pool2d`/`max_pool3d`/
`avg_pool3d` and adaptive variants provide functional pooling;
`sm.nn.interpolate`/`upsample` alias `resize2d`, `sm.fliplr`/`flipud` mirror spatial axes, and `sm.nn.Softmax2d`/`LogSoftmax2d`
apply channel-axis normalization over spatial tensors. Top-level
`sm.shape`/`size`, `sm.numel`, `sm.view`/`ravel`, `sm.broadcast_to`, `sm.device`, `sm.dtype`, `sm.item`, `sm.dim`/`ndim`,
`sm.stride`,
`sm.contiguous`, `sm.strides`, `sm.offset`, `sm.is_contiguous`, `sm.is_floating_point`,
`sm.is_integer`, `sm.is_bool`, `sm.is_cpu`, `sm.is_cuda`, `sm.finfo`/`sm.iinfo`, and
`sm.requires_grad`/`requires_grad_` inspect or manipulate tensor metadata;
Rank-specific `BatchNorm1d/2d/3d` and `InstanceNorm1d/2d/3d` validate input
rank before normalization; `sm.nn.ModuleDict` stores named child modules with update/lookup/removal;
`sm.nn.Parameter` constructs leaf parameters; `sm.nn.ParameterList`/`ParameterDict` hold parameter collections
(ParameterDict supports `update`/`has`/`set`/`setdefault`/`swap`/`pop`/`clear`/`remove`; ModuleDict mirrors these), Module exposes `cpu`/`cuda`, and
Sequential/ModuleList/ParameterList support dynamic `append`/`extend`/`insert`/`replace`/`swap`/`remove`/`pop`/`clear` (with
ParameterDict `keys`/`values`/`items`/`get`); modules expose `num_parameters`,
`trainable_parameters`, `freeze`/`unfreeze`/`is_training`,
`has_parameter`/`has_buffer`/`has_submodule`, `buffers`/`num_buffers`/`num_modules`,
`named_trainable_parameters`/`num_trainable_parameters`, `has_module`,
`remove_parameter`/`remove_buffer`/`remove_module`,
and top-level `sm.nn.count_parameters`; containers expose `clear`/`remove`.
`sm.logspace` constructs logarithmic sequences. Llama and TinyStories
generation CLIs accept `--top-p`, `--min-p`, `--repetition-penalty`,
`--frequency-penalty`, `--presence-penalty`, `--eos-token-id`,
`--no-repeat-ngram-size`, `--stop-token-ids`, and `--min-new-tokens` controls. Module helpers
`children`/`named_children`/`modules`, `requires_grad_`, `get_parameter`,
`get_buffer`, and `get_submodule` support traversal and freezing. Movement helpers
`sm.movedim`/`moveaxis` move dimensions and `sm.swapaxes`/`swapdims` swap axes,
while `sm.linalg.multi_dot` performs optimal matrix-chain multiplication.
`sm.data.cycle` repeats a checkpointable source a fixed positive number of
times, `sm.json` exposes strict `encode`/`decode`; `sm.data.json` opens JSON array files, `sm.data.chain`/`concat` concatenate sources,
`sm.data.limit` aliases `sm.data.take`, `sm.data.zip` tuples sources,
`sm.data.interleave` round-robins sources, `sm.data.repeat_each` repeats each record,
`sm.data.window` yields sliding/stride windows,
`sm.data.flat_map` expands each record into zero or more outputs, `sm.data.enumerate` wraps records
with one-based indices,
`sm.data.take` limits prefixes,
`sm.data.skip` drops leading records,
`sm.data.filter_map` combines filtering and mapping, and `sm.data.tsv` opens tab-delimited records; `sm.checkpoint.read_config`,
`write_config`, `tensor_names`, `tensor_count`, `metadata`, `has_tensor`, `read_tensor`, `tensor_info`, and `write_tensor`
read/write strict JSON configs and inspect/read Safetensors names/metadata (`snowmoon.core.json.encode`
handles strict JSON encoding). Numeric helpers `clamp_min`/`clamp_max`,
`clip_min`/`clip_max`, `reciprocal`/`rcp`, `log2`, and `log10` are also available. `sm.optim.schedules.constant`, `exponential_decay`, `polynomial_decay`,
`warmup_exponential`, `warmup_step`, `warmup_constant`, `cosine_restarts`,
`warmup_cosine_restarts`, `warmup_polynomial`, `multistep_decay`,
`warmup_multistep`, `inverse_sqrt`, and `warmup_inverse_sqrt` add closed-form
schedules; `sm.optim.zero_grad` clears leaf gradients and
`sm.optim.grad_norm` reads their total L2 norm; `sm.nn.nll_loss`/`NLLLoss`,
`poisson_nll_loss`/`PoissonNLLLoss`, and `gaussian_nll_loss`/`GaussianNLLLoss`
add likelihood losses; `sm.nn.multilabel_soft_margin_loss`/`MultiLabelSoftMarginLoss`
adds multilabel soft-margin loss; and `sm.eye`/`sm.diag`/`sm.trace`/`sm.outer`/
`sm.dot`/`sm.cross`/`sm.diag_embed` expose top-level linear-algebra aliases.
`Linear`, `Embedding`, `EmbeddingBag`, `Bilinear`, `Conv1d`/`Conv2d`/`Conv3d`,
`ConvTranspose1d`/`ConvTranspose2d`/`ConvTranspose3d`, `LSTM`/`GRU`/`RNN` and
their cells, `LayerNorm`, `RMSNorm`, `GroupNorm`/`InstanceNorm`, and
`BatchNorm` accept `dtype = "float64"` (or infer it from supplied weights)
and preserve FP64 outputs, parameters, running statistics where applicable,
and gradients on CPU/CUDA; pooling, LP pooling, and spatial
unfold/fold primitives also preserve float64. `Dropout`/`Dropout1d`/`2d`/`3d`,
`Attention` and `KVCache`, `TransformerEncoderLayer`/`TransformerDecoderLayer`/
`Transformer`/`TransformerEncoder`/`TransformerDecoder`, `LoRA` adapters,
`nn.init` initializers, `RoPE` tables/application, `LogSumExp`, `cross_entropy`
(including probability targets and filters), `nll_loss`, regression,
distribution, margin, triplet, and BCE losses, and `ctc_loss`/`ctc_decode`
support `float64` with FP64 outputs/gradients (BF16 keeps FP32 compute/gradients);
Transformer and Attention masks accept matching FP64 tensors or bool masks. `Linear`, `LayerNorm`, and
`BatchNorm` also accept `dtype = "bfloat16"` parameters (or infer from
supplied weights); BF16 parameters are cast to FP32 for kernel math and receive
FP32 gradients, while BF16 activation storage / matmul behavior preserves the
module’s existing output dtype rules.
`BatchNorm` accepts supplied `weight`/`bias` parameters (requiring
affine=true). `Conv1d`/`Conv2d`/`Conv3d`/`ConvTranspose1d`/`ConvTranspose2d`
also accept supplied `weight` and tensor `bias` construction options.
`LSTM`/`GRU`/`LSTMCell`/`GRUCell`, `Attention`, `Transformer`
layers/wrappers, LoRA adapters, and the convolution modules accept
`dtype = "bfloat16"` parameters with the same FP32-compute/FP32-gradient
fallback semantics; LoRA adapter checkpoints preserve BF16 parameter dtype.

```lua
local sm = require("snowmoon")
local tokenizer = sm.tokenizer.train_bpe(
    { "low lower lowest", "newer wider", "low lower" },
    { vocab_size = 266, min_frequency = 2, lowercase = true,
      special_tokens = { "<|endoftext|>" } })
local ids = tokenizer:encode("Low lower widest")
local text = tokenizer:decode(ids)
assert(text == "low lower widest")
```

`sm.tokenizer.BPE(options)` supports byte-level GPT-2 style pre-tokenization
(default) or UTF-8 codepoint BPE, explicit `vocab` arrays/maps and ordered
`merges` (each merged token must exist in the vocabulary), `special_tokens`,
`added_tokens`, optional BOS/EOS wrapping, lowercase/add-prefix-space options,
and `max_length` truncation. `sm.tokenizer.train_bpe(texts, options)` trains
deterministically from an array or iterator; special tokens come first, then the
byte alphabet (or sorted observed symbols), then merges in order.
`sm.tokenizer.WordPiece(options)` implements BERT-style basic tokenization
(control/whitespace cleanup, optional lowercase and Latin/Greek/Cyrillic accent
stripping, CJK splitting, punctuation splitting) and greedy longest-match
WordPiece with `##` continuations, `[CLS]`/`[SEP]` wrapping by default,
`never_split`, `added_tokens`, and `max_input_chars_per_word`.
`sm.tokenizer.train_wordpiece(texts, options)` deterministically trains a
WordPiece tokenizer from an array or iterator using HuggingFace
`tokenizers`-style weighted `##` pair merges, with `min_frequency`,
`initial_alphabet`, `limit_alphabet`, reserved special/`never_split` exclusion,
named-token defaults, and sorted deterministic alphabet/continuation/tie
ordering. It rejects a target smaller than the initial vocabulary and documents
its differences from HuggingFace hash-order ties and the TensorFlow
Text/KerasHub threshold learner.

Added tokens can be strings or tables with `content`, `special`, `normalized`,
`lstrip`, `rstrip`, and `single_word` flags. They match atomically before
normalization/merging, consume strip whitespace, respect word boundaries, and
preserve their flags in `state_dict` checkpoints. Constructor IDs are assigned
from base `vocab`, missing `special_tokens`, then missing `added_tokens`; file
loaders preserve declared zero-based file IDs as dense one-based Snowmoon IDs.

`sm.tokenizer.load_bpe(vocab_path, merges_path, options)` loads GPT-2 style
`vocab.json` plus `merges.txt` (LF/CRLF, optional BOM, `#version` headers, strict
two-token lines), and `sm.tokenizer.load_wordpiece(vocab_path, options)` loads
BERT `vocab.txt`. `sm.tokenizer.from_pretrained(directory, options)` loads local
classic directories (`vocab.json` + `merges.txt`, or `vocab.txt`) or
SentencePiece directories (`tokenizer.model`, `spiece.model`,
`sentencepiece.bpe.model`, `spm.model`, or `vocabulary.spm`) together with
`tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`, and
`added_tokens_decoder` metadata; layout conflicts, configuration conflicts,
non-consecutive added IDs, unknown active config keys, and `tokenizer.json`-only
directories are rejected explicitly. For SentencePiece directories, config
`add_bos_token`/`add_eos_token` flags configure wrappers (default false),
named/additional roles and added-token entries must match existing model pieces
and IDs, `legacy`/`use_default_system_prompt` booleans are accepted as ignored
metadata, and non-empty `sp_model_kwargs`, `extra_ids > 0`, runtime added tokens,
or other unsupported config keys fail; `tokenizer.json` is ignored when a native layout is
present. Metadata keys are ignored as documented in the tokenizer API page.
`sm.tokenizer.load_sentencepiece(model_path, options)` directly loads existing
SentencePiece `.model` protobuf files for UNIGRAM, BPE, WORD, and CHAR model
types (SentencePiece 0.2.3 fixtures include identity, byte-fallback, `nmt_nfkc`
precompiled-charsmap, user-defined/control-symbol, custom `unk_surface`,
whitespace-suffix, BPE with user-defined/byte fallback, WORD, CHAR, and
denormalizer-rule models):
normalization runs the Darts charsmap pipeline and user-defined-prefix
protection; Unigram uses Viterbi scoring over normal/user-defined/unknown costs;
BPE uses deterministic prefix symbolization with frozen user-defined symbols,
piece-score priority merging and UNUSED resegmentation; WORD splits
`▁`-prefixed words; CHAR prefers longest user-defined symbols; unknown runs
merge or expand through 256 `<0xXX>` byte pieces; and decoding handles control
skipping, unknown surfaces, byte queues, dummy whitespace, and optional
`DenormalizerSpec` charsmap normalization on the final decoded text. SentencePiece
tokenizers expose `piece_score`, type predicates, special IDs, `normalize`,
one-based IDs, and state/checkpoint restore via
`sm.tokenizer.SentencePiece(state)`; `load_sentencepiece` accepts
`add_bos_token`/`add_eos_token` wrappers. `tokenize(text, { unk_piece = true })`
emits the model's configured `unk_piece` string once per contiguous unknown run
(byte-fallback models keep emitting `<0xXX>` byte pieces); `encode` accepts the
same boolean while leaving IDs unchanged. `reverse = true` reverses encoded
content before BOS/EOS wrappers and `max_length` truncation (and reverses
`tokenize` piece strings). SentencePiece `encode_batch` supports
legacy ID arrays and structured padding/truncation/masks/tensors through the
shared batch encoder (`snowmoon/data/batch_encoding.lua`, also used by
BPE/WordPiece), requiring an explicit `pad_token_id` when the model has no
`<pad>` control piece. `sm.tokenizer.train_sentencepiece(texts, options)` trains Unigram/BPE/WORD/CHAR
models with SentencePiece v0.2.3 trainer semantics (identity or custom
`normalization_rule_tsv` compiled to a Darts-clone precompiled charsmap blob)
(options, meta pieces, required-char coverage, suffix-array Unigram seeds,
discrete-pruning Digamma EM with worker-order float accumulation, N-best and
Viterbi-shadow pruning, deterministic merge/word/char learning,
state/checkpoint output, plus protobuf `.model`/`.vocab` serialization through
`serialized_model_proto()`, `save_model(path, options)`, `save_vocab(path,
options)`, training `model_prefix`, TSV weighted corpora (`input_format="tsv"`),
`seed_sentencepieces_file`, and `pretokenization_delimiter`); built-in
NFKC/NMT normalization tables, BPE global-search and Unigram sparse
`auto_character_coverage` pruning (continuous L1 primal-dual quantile pruning
with post-Lasso debiased refit), and large-corpus chunked suffix-array seed
extraction (500 MB chunks with per-sentence NUL boundaries) are implemented. `sample_encode(text, options)` performs explicit-RNG
SentencePiece v0.2.3 sampling: BPE dropout via `alpha` (0 deterministic, >=1
drops all merges), Unigram lattice sampling for negative `nbest_size`, N-best
sampling for `nbest_size > 1`, Viterbi for 0/1; it returns `{ ids, tokens }`,
accepts the encode wrappers/reverse/truncation/unk_piece options, requires a
Snowmoon random key or generator only for stochastic branches (deterministic
branches ignore it without consuming draws), and supports generator state
checkpoint resume. `from_pretrained` detects SentencePiece directories
(`tokenizer.model`, `spiece.model`, `sentencepiece.bpe.model`, `spm.model`, or
`vocabulary.spm`), validates optional config wrappers/roles/added-token IDs
against model pieces, and rejects ambiguous layouts or unsupported metadata.

All tokenizers expose `encode`, `encode_batch`, `decode`, `decode_batch`,
`tokenize`, `convert_tokens_to_ids`, `convert_ids_to_tokens`, `token_to_id`,
`id_to_token`, `vocab_size`, `get_vocab`, and state dictionaries compatible with
`sm.checkpoint.save`/`load`; `sm.tokenizer.BPE(state)` and
`sm.tokenizer.WordPiece(state)` rebuild from saved state. Pass
`{ skip_special_tokens = true }` to `decode` to omit special tokens.
`encode_batch(texts, options)` (BPE/WordPiece/SentencePiece) preserves the
legacy array-of-ID-arrays return when only legacy single-sequence options are
used, and returns a structured
`{ input_ids, attention_mask, token_type_ids }` batch when batch options such as
`padding`, `truncation`, `return_attention_mask`, or `return_tensors` are
provided. It supports longest/max-length and left/right padding, left/right
truncation preserving wrapper specials, one-based pad IDs, and `int64` Snowmoon
tensors on CPU/CUDA/Metal/ROCm via `return_tensors = "tensor", device = ...`.
`tokenizer.json` pipelines, TF-Text threshold-style WordPiece learner options,
sentence-pair/overflowing-window batch helpers, and custom WordPiece
continuation prefixes/end-of-word suffixes are not bundled; token tensors are
created only when requested.

### Load an indexed dataset

`sm.data.batches(source, options)` makes one pass over a finite source.
The source supplies `size` and `get_batch(indices)`. Snowmoon passes a dense
array of one-based indices to `get_batch`, which returns the batch values
in the requested order. The source owns decoding, padding, and device placement.

```lua
local loader = sm.data.batches(training, { batch_size = 128, seed = 9138 })
for inputs, targets in loader do
    train_step(inputs, targets)
end
```

By default, the loader reads one sample per batch in sequential order and
keeps a partial final batch. A `seed` from 1 through 2147483646 enables a
deterministic shuffle without replacement. Use `drop_last = true` for full
batches only. For a new epoch, construct a new iterator with that epoch's
seed. The shuffled iterator keeps an index permutation in memory.

To resume mid-epoch, implement `source:fingerprint()` and return a stable
nonempty string identifying the dataset contents, sample order, and decoding
recipe. Save the loader alongside the model and optimizer after a completed
update. Reopen an equivalent source and construct the loader with the same
settings before loading. Restoring the cursor calls no batch readers. A
failed batch read leaves the iterator at that batch.

### Resume a sequential data stream

```lua
local source = sm.data.lines("records.txt")
local loader = sm.data.stream(source, { batch_size = 64 })
local lines = loader()
sm.checkpoint.save("run.chk", { model = model, optimizer = optimizer, data = loader })
source:close()
```

For resume, open the equivalent source, build the loader with matching
options, and load it alongside the model and optimizer. The next batch
starts at the saved cursor. `drop_last = true` omits a partial final
batch. Specify `collate = function(records) ... end` and a stable
`collate_id` to decode, pad, or place tensors on a device. Specify a pure
record transform `map = function(record) ... end` and a stable `map_id` to
transform each record before collation; mapping participates in rollback and
saved fingerprints, and must return a non-nil item.

A custom sequential source implements `initial_cursor()`, `read(cursor)`,
and `fingerprint()`. Give each function a `self` argument. `read` returns
one record and the next cursor, or `nil` at EOF. A cursor contains plain
checkpoint data. Include any decoder or ordering state needed to reproduce
the next record. An optional `validate_cursor(cursor)` raises on invalid
state during restore. The source must be able to read again from a supplied
cursor, since errors leave the loader at the previous batch boundary.

`sm.data.range(first, stop, step)` yields a checkpointable numeric range with
exclusive `stop` and optional nonzero `step` (default `1`); bounds/cursors are
validated and the fingerprint records first/stop/step/count.

`sm.data.map(source, { map_id = "transform-v1", map = function(record) ... end })`
wraps any checkpointable record source with a pure transform; transforms must
return non-nil records, errors leave the previous cursor position intact, and
`map_id` participates in fingerprints.
`sm.data.filter(source, { filter_id, predicate })` keeps records for which the
boolean predicate returns true and preserves wrapped cursor/resume semantics.
`sm.data.array(values, { fingerprint = stable_id })` exposes a copied dense
in-memory array as a checkpointable source; omitting `fingerprint` derives an
automatic digest for plain string/number/boolean/table data (pass an explicit
fingerprint for arbitrary values).

`sm.data.tokenized(source, { tokenizer = tokenizer, max_length = nil, dtype = "int64",
    bos_id = nil, eos_id = nil, skip_long = false })` wraps a checkpointable
string-record source and emits 1D token-id tensors from
`tokenizer:encode(record)` with optional `bos_id`/`eos_id` token insertion,
int32/int64 dtype, and optional positive `max_length` truncation (applied after
special tokens); `skip_long = true` requires `max_length` and skips records
whose token count exceeds it. `truncation_side = "left"` keeps the final
`max_length` tokens instead of the default right-truncation prefix;
`skip_empty = true` skips records that encode to zero tokens after special-token
insertion. Its cursor delegates to
the wrapped source cursor, and its fingerprint includes the tokenizer state
digest, dtype, max length, special IDs, and wrapped source fingerprint so
checkpoints detect tokenizer/data changes.

`sm.data.slice(source, { offset = 0, limit = nil })` wraps any checkpointable
record source to skip `offset` leading records and emit at most `limit` records
(`nil` means all remaining). Its cursor tracks the wrapped cursor plus skipped
and emitted counters, validation rejects inconsistent counters, and its
fingerprint includes offset/limit so checkpoints resume exactly.

`sm.data.shuffle(source, { capacity = 1024, seed = 1 })` wraps any
checkpointable record source in a bounded deterministic shuffle buffer. Its
cursor carries the pending buffered records, source cursor, and PRNG state, so
streams and checkpoints resume exact ordering; `capacity = 1` preserves source
order. Buffered records and cursors must be plain checkpoint data, and
`capacity`/`seed` participate in the derived fingerprint.

`sm.data.lines`, `sm.data.jsonl`, and `sm.data.csv` accept `comment = "#"` to
skip lines starting with a single non-newline character (CSV only before a
record starts, preserving quoted multiline fields). They also accept
`skip_blank = true` to skip empty records/lines (CSV preserves blank lines
inside multiline quoted fields) and `max_line_bytes` to reject overlong
physical lines; CSV accepts `max_columns` and `trim_whitespace = true` (trimming
spaces/tabs around unquoted fields while preserving quoted fields); line
sources accept `strip_cr = true` to remove trailing carriage returns. Their
fingerprints include these options.

The local line reader saves a byte offset and reads forward from there.
By default it fingerprints the entire file with bounded memory when opened,
so identical content can move paths and edited content is rejected on restore.
For a source whose content identity is verified externally, pass
`{ fingerprint = stable_id }` to skip that scan. Keep source files immutable
while reading. The default fingerprint detects accidental content changes.
`sm.data.webdataset(shards, options)` streams local `.tar` WebDataset shards
(one path or a dense path list, with brace range/alternative expansion) as
keyed field tables, validates ustar headers, supports PAX path/size and GNU
long-name records, hashes all shard bytes for resumable relocation-safe
fingerprints, and composes with `sm.data.stream`.
`sm.data.jsonl(path, options)` layers strict one-JSON-value-per-line decoding
onto that line source, validates `max_depth` (default 64), includes the JSONL
decoder/depth in its fingerprint, and reports malformed records with their
byte offset while preserving stream rollback semantics. `sm.data.csv(path,
options)` similarly decodes RFC 4180 CSV records (quoted fields may span
physical lines and preserve CRLF inside quoted fields) with configurable
single-character delimiter/quote, optional
header skipping/access
(`header = true`), quote-aware record-boundary cursor validation (including
multiline quoted fields, after the header), malformed-offset errors, and
checkpoint-compatible fingerprints. `sm.data.shard(source, {
index = i, count = n })` deterministically keeps every `n`-th record for one
shard, wraps the source cursor/fingerprint in checkpoint state, validates
restores, and composes with `sm.data.stream` or prefetch loaders.
`sm.data.pad_sequence(sequences, { padding_value = 0, padding_side = "right",
return_lengths = false, return_mask = false })` pads a dense array of
same-rank/device/dtype tensors on their first dimension into a batch-first
detached tensor (left padding supported) and can return int64 sequence lengths
and/or a bool valid-token mask.
`sm.data.pack_sequences(sequences, { length = n, separator = nil,
padding_value = 0, drop_last = false, return_lengths = false, return_mask = false,
return_document_ids = false, return_position_ids = false })`
concatenates dense 1D tensors into fixed-length packed rows with optional
separators, final-row padding, dropped partial rows, valid-token counts per
row, a bool valid-token mask, one-based document IDs, and/or per-document
positions. Separators belong to the preceding document (EOS-style boundary);
for causal LM training build labels from `targets = packed:slice(2, 2, context)`
and mask cross-document, padding, and (unless intentionally supervised)
separator targets, for example using `ignore_index` with `cross_entropy`; the
packed-LM gate verifies loss, gradient, and AdamW parity against unpacked
documents with reset position IDs (`tests/nn/packed_documents_test.lua`,
`benchmarks/stage4/packed_lm.lua`).

### Prefetch input batches

```lua
local loader = sm.data.prefetch(descriptors, {
    map = "project.load_batch",
    map_id = "training-decode-v1",
    workers = 2,
})
for inputs, targets in loader do
    train_step(inputs:to(device), targets:to(device))
end
loader:close()
```

The source is a checkpointable loader such as `sm.data.batches` or
`sm.data.stream`. Have it produce lightweight descriptors, such as paths,
record IDs, or source records. The module named by `map` must return a
function. Each worker calls that function on one source batch, so file
reads and CPU decoding in the mapping function can overlap training.
Stock prefetch workers run separate LuaJIT processes on macOS and Linux.
Move returned CPU tensors to CUDA in the training process.

Each worker can have one batch outstanding. Results are yielded in source
order. Save the prefetch loader as the data component after an optimizer
update. Its checkpoint records the source state at the last delivered
batch. Restart regenerates pending work and can use a different worker count.
Keep the mapping reproducible from its inputs and update `map_id` when
changing the decoding or augmentation recipe. For randomized transforms,
derive keys from stable sample or batch IDs.

After a worker error, retry restarts from the last delivered batch. Call
`close()` if leaving the loop early. The loader stops workers at EOF.
The source loader is owned by the prefetch loader while it is in use.

### Train an MNIST MLP on the CPU

Run `make mnist` from the repository root. It downloads the four checksum-verified
[MNIST archives from the CVDF mirror](https://github.com/cvdfoundation/mnist),
extracts them into `build/mnist/`, and trains a 784 → 64 → 10 MLP for three
epochs with SGD. The example normalizes pixels to `[0, 1]`, maps digit labels
`0–9` to class indices `1–10`, and reports accuracy on the 10,000-image test
split after training.

```sh
make mnist
make mnist MNIST_EPOCHS=1 MNIST_OPTIMIZER=adamw
```

[The example](../examples/mnist/mlp_mnist.lua) composes `sm.nn.Module`, `Linear`, and
`ReLU`. `model:parameters()` collects the leaf tensors it owns, including
those of its child modules. `sm.nn.cross_entropy(logits, targets)` returns the
mean loss from `[batch, classes]` logits and an `int32` or `int64` vector of
one-based class indices. Create the targets with `sm.indices`. Both optimizers
expose `zero_grad()` and `step()`.
`step(rate)` overrides the learning rate for one update. Use
`optimizer:state_dict()` to snapshot its kind, settings, and an ordered state
entry for each tensor in `optimizer:parameters()`. For AdamW, each initialized
entry contains `step`, `first`, and `second`. Restore the snapshot with
`optimizer:load_state_dict(state)` on an optimizer built with the same
parameter order and settings. Save the model weights and training progress
alongside the optimizer state when writing your own checkpoint.

SGD, Adam, AdamW, Adamax, NAdam, Adadelta, Adafactor, Shampoo, Muon, RMSprop,
and Adagrad accept an array of parameter groups. Every group has a `params` array and can override
the constructor settings. LBFGS instead takes a single flat array of unique
leaf tensors. The script decides which tensors belong to each group.

```lua
local optimizer = sm.optim.AdamW({
    { params = { layer.weight } },
    { params = { layer.bias }, weight_decay = 0 },
}, { lr = 1e-3, weight_decay = 0.1 })
```

`step(rate)` overrides the rate for groups that inherit `lr`. A group with an
explicit `lr` keeps its configured rate. Save the optimizer and its model
together with `sm.checkpoint.save`. The loader matches state by model
parameter path and checks group membership, settings, and learning rate
inheritance. When saving an optimizer by itself, recreate its parameter order
before loading.

### Train with adaptive optimizers or LBFGS

```lua
local optimizer = sm.optim.RMSprop(model:parameters(), {
    lr = 0.001, alpha = 0.95, momentum = 0.9, centered = true,
})
optimizer:zero_grad()
loss:backward()
optimizer:step()
```

`sm.optim.Adam` provides PyTorch-style Adam with coupled L2 weight decay
(default `weight_decay = 0`) alongside `AdamW` (default `0.01`). Both share
parameter groups, state dictionaries, rate overrides, and named checkpoint
integration. They support dense FP32/FP64 parameters and gradients and run on
CPU and CUDA. A parameter without a gradient keeps its state and step count.
For both optimizers, `weight_decay` adds a scaled parameter to the gradient
before updating the accumulator. `maximize = true` reverses the objective
gradient before adding that penalty (where supported by the selected
optimizer).

PyTorch-compatible `sm.optim.Adamax`, `sm.optim.NAdam`, and
`sm.optim.Adadelta` provide the remaining classic adaptive update rules:

- `Adamax` defaults to `lr = 0.002, beta1 = 0.9, beta2 = 0.999, eps = 1e-8`;
  it maintains a first moment and an exponentially weighted infinity norm
  `max(beta2 * inf, |g| + eps)` with `1 - beta1^step` bias correction.
- `NAdam` defaults to `lr = 0.002, beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
  momentum_decay = 0.004`; set `decoupled_weight_decay = true` for AdamW-style
  decay. Its scalar `mu_product` state is serialized in state dictionaries and
  checkpoints.
- `Adadelta` defaults to `lr = 1.0, rho = 0.9, eps = 1e-6`; it tracks
  `square_avg` and `acc_delta` buffers and uses the previous accumulated update
  in the step numerator.

All three accept `maximize`, parameter groups, `step(rate)`, and
`step_with_grads`, and their updates match PyTorch's reference formulas.

`sm.optim.Adafactor` implements PyTorch 2.16 `torch.optim.Adafactor` by default
with options `lr = 0.01`, `beta2_decay = -0.8`, `eps = { false, 1e-3 }`, `d = 1`,
`weight_decay = 0`, and `maximize = false`. `eps` is a two-element array
`{ epsilon1, epsilon2 }`; `epsilon1 = false` selects the parameter dtype
epsilon (`2^-23` for FP32, `2^-52` for FP64), matching PyTorch's `None`.
Rank > 1 parameters store factored `row_var` and `col_var` moments (parameter
shape with the last or penultimate axis set to 1), while vectors and scalars
store a full-shape `variance` moment, matching PyTorch's memory-saving
factorization. The update uses `rho_t = min(lr, 1 / sqrt(step))`, parameter
RMS scaling floored by `epsilon2`, update RMS clipping by `d`, and decoupled
weight decay `1 - lr * weight_decay`; `maximize` negates the gradient.
Explicitly passing HuggingFace Adafactor options (`relative_step`,
`scale_parameter`, `warmup_init`, `beta1`, `clip_threshold`, or the `decay_rate`
alias) or setting `compat = "huggingface"` selects HuggingFace
`transformers.optimization.Adafactor` semantics and defaults, including
`lr = false` for relative-step mode, HuggingFace epsilon defaults, optional
`exp_avg` first-moment state, effective-learning-rate weight decay, and
warmup/relative step schedules; `maximize` remains available as a Snowmoon
extension. Default PyTorch behavior is unchanged.

`sm.optim.Shampoo` implements classic single-device root-inverse Shampoo
following Meta `DistributedShampoo` (`RootInvShampoo` with unpacked factors,
`target_parameter_dimensionality` disabled by default): Kronecker factor
matrices are accumulated per parameter dimension with `beta2` (default `1`,
AdaGrad-style accumulation), filtered gradient EMA with `beta1` (default
`0.9`) and `beta3` (`-1` follows `beta1`), bias correction, and inverse-root
preconditioners computed on block factors via symmetric eigendecomposition and
cached according to `precondition_frequency` and
`start_preconditioning_step`. Defaults are `lr = 0.01`, `epsilon = 1e-12`,
`weight_decay = 0`, `weight_decay_type = "decoupled"`, and
`max_preconditioner_dim = 1024`; dimensions larger than the limit are split
into blocks along every dimension. Set `use_bias_correction = false` for
unadjusted EMA updates, `inverse_exponent` to a positive scalar, or
`inverse_exponent_override` (per-order exponent numbers or one-based dimension
tables, with `0` skipping that dimension) to override the classic
`1 / (2 * order)` exponent. Set `use_dimension_normalization = true` to divide
factor updates by the product of contracted dimensions, or
`use_trace_scaling = true` with `trace_scaling_exponent` (default `0.5`,
range `(0, 1]`) to normalize each bias-corrected factor by
`max(trace, epsilon)^(-exponent)` before inverse-root computation.
`target_parameter_dimensionality` optionally merges small dimensions using
Meta's reverse-order `merge_small_dims` rule up to `max_preconditioner_dim`.
Weight decay supports `"l2"`, `"decoupled"`, `"corrected"` (alpha scaled by
`lr / peak_lr`), and `"independent"` (alpha divided by `peak_lr`), where
`peak_lr` defaults to the optimizer's initial `lr`. Use
`grafting = "sgd" | "adagrad" | "rmsprop" | "adam"` with
`grafting_epsilon`/`grafting_beta2` for norm-grafted directions (grafting is
used before `start_preconditioning_step` and rescales Shampoo per block
afterward). `epsilon` should be chosen relative to the parameter dtype; very
small values can be lost in FP32 on rank-deficient factors. Distributed
Shampoo, SOAP/eigenvalue correction, KL/spectral/sign variants, iterate
averaging (classic momentum/GPA/schedule-free), packed symmetric factors, and
alternative root solvers (Newton/Newton-Schulz/QR) are not bundled.

`sm.optim.Muon` implements PyTorch 2.16.0 `torch.optim.Muon` for 2D hidden
weight matrices (non-2D parameters are rejected at construction). Defaults are
`lr = 0.001`, `weight_decay = 0.1`, `momentum = 0.95`, `nesterov = true`,
`ns_coefficients = { 3.4445, -4.7750, 2.0315 }`, `eps = 1e-7`, `ns_steps = 5`,
and `adjust_lr_fn = "original"` (PyTorch `None`). The momentum buffer uses
PyTorch's normalized `lerp` EMA `B = momentum * B + (1 - momentum) * grad`,
Nesterov direction `(1 - momentum) * grad + momentum * B` when enabled, BF16
quintic Newton–Schulz orthogonalization (transposing tall matrices, clamping
the Frobenius norm from below by `eps`, and emulating BF16 output rounding via
cast windows around FP32 arithmetic), decoupled weight decay
`p * (1 - lr * weight_decay)`, and original/match_rms_adamw/spectral_unclamped
shape-based learning-rate adjustment. State stores `step` and
`momentum_buffer`; parameter groups, `step(rate)`, `step_with_grads`, state
dictionaries, and checkpoints follow the shared optimizer protocol. Tests compare
actual PyTorch Muon trajectories and momentum buffers against the fixture for
square/tall/wide matrices, custom coefficients/steps, groups, and alternatives;
Optax's unnormalized momentum/bias correction, >2D dimension reshapes,
preconditioning choices, adaptive scaling, and coefficient schedules are not
included, nor are `foreach`, `maximize`, sparse/complex parameters, or
FP16/BF16 parameter states.

For small deterministic optimization problems, `sm.optim.LBFGS` implements
limited-memory BFGS with a closure-based `step`:

```lua
local optimizer = sm.optim.LBFGS(model:parameters(), {
    lr = 0.5, max_iter = 20, history_size = 50, line_search_fn = "strong_wolfe",
})
optimizer:step(function()
    local loss = objective(model)
    loss:backward()
    return loss
end)
```

The closure computes the scalar loss and gradients; `LBFGS` clears parameter
gradients before each evaluation. Pass `line_search_fn = "strong_wolfe"` for
cubic-interpolated strong Wolfe line search, or omit it for fixed steps.
Options include `max_eval`, `tolerance_grad`, `tolerance_change`, `history_size`,
and `maximize`. The closure may return a scalar tensor or number; `step`
returns the initial closure result. LBFGS accepts only a flat list of unique
same-device/same-dtype leaf parameters (no parameter groups) and is eager-only
because it reads scalar loss and pivot values during line search. Its global
history state (`d`, `t`, `old_dirs`, `old_stps`, `ro`, `H_diag`,
`prev_flat_grad`, `prev_loss`, `func_evals`, `n_iter`) is preserved by
`state_dict`, `load_state_dict`, and named model checkpoints. Tests compare
Adamax, NAdam, Adadelta, Adafactor (PyTorch and HuggingFace modes), and LBFGS
trajectories against PyTorch/HuggingFace fixtures, including Adafactor's
factored moments, first moment, float64 state, and parameter
groups, Shampoo parameters/factors against Meta DistributedShampoo
trajectories including blocking, grafting, and float64 state, and Muon
parameters/momentum buffers against PyTorch 2.16.0 `torch.optim.Muon`.

RMSprop keeps a moving squared-gradient average with smoothing factor
`alpha` (default 0.99). Centering adds a mean-gradient buffer and uses
the gradient variance. Roundoff below zero is clamped to zero before
taking the square root. Momentum adds a buffer of normalized updates.
The current learning rate scales this buffer after the momentum update.

Adagrad keeps a cumulative sum of squared gradients. Its optional
`lr_decay` divides the current rate by `1 + completed_parameter_updates * lr_decay`.
The first update uses the full rate.

Both default to `lr = 0.01` and `initial_accumulator_value = 0`.
RMSprop defaults to `eps = 1e-8` and Adagrad to `1e-10`. Their default
denominator is `sqrt(v) + eps`, as in PyTorch. Use `eps_in_sqrt = true` for
`sqrt(v + eps)`, as in Keras and Optax defaults. When matching another
recipe, also compare its starting accumulator, learning rate, weight decay,
and RMSprop momentum convention.

Save the optimizer alongside the model in a checkpoint to restore per-parameter
counters and accumulator tensors. Recreate matching settings and group
membership before loading.

### Classify tokens or pixels

`sm.nn.cross_entropy(logits, targets, options)` interprets the last axis
as classes. Set `axis` to a different one-based class axis for a
channels-first layout. Contiguous eager float32 and BF16 CPU rows with unsmoothed
integer IDs and at least 16 classes use a fused forward/backward kernel with
tail-preserving gradient arithmetic and saved-input version checks (BF16 scores
decode directly in-kernel). On CUDA, contiguous eager float32 and BF16 scores
with unsmoothed integer IDs use fused row/forward/backward kernels up to 1024
classes (BF16 scores are decoded directly in-kernel, producing FP32 loss and
FP32 score gradients); smaller class counts, probability targets, smoothing,
masks/weights, transforms/JIT, and other layouts/dtypes fall back to the
differentiable composition. Integer class IDs match the logits shape with that
axis removed. Floating-point probability targets match the full logits
shape, with a distribution over classes per token or pixel. Gradients flow
to floating-point targets when they track gradients. Use `targets:detach()`
for a fixed target distribution from a second model.

`label_smoothing` in `[0, 1]` mixes either target representation with a
uniform distribution. Boolean and FP32 masks have the logits shape with
the class axis removed. `ignore_index` applies to integer IDs. The default
mean excludes masked or ignored entries and returns zero when all entries
are excluded. `reduction = "none"` returns one loss per token or pixel.
FP32 and BF16 inputs both produce an FP32 loss. Use `validate_targets = true`
in eager mode to check active probability targets for finite values in
`[0, 1]` and unit row sums. On CUDA the check synchronizes to report errors.

`class_weight` takes one coefficient per class. `sample_weight` takes one
coefficient per token, pixel, or example, with the same shape as the mask.
Supply finite, nonnegative FP32 or BF16 weights on the logits device. Both
are treated as fixed coefficients.

Class weights scale the corresponding terms in the target distribution
after label smoothing. Sample weights scale the resulting loss for each
example. With `reduction = "mean"`, the default
`normalization = "weight_sum"` divides by the total effective weight.
For each example, its effective weight is the sample coefficient times the
target-weighted sum of class coefficients. With no class weights, the class
factor is one. A zero denominator returns zero.

`normalization = "active_count"` divides by the number of examples that
pass the mask and `ignore_index`, including examples with zero weight.
Both modes omit masked and ignored examples. The normalization option
controls the divisor for `"mean"` and `"parts"`. `"sum"` and `"none"`
return the weighted sum or per-example values. `reduction = "parts"`
returns two FP32 scalar tensors on the input device. They hold the loss
sum and the divisor before any zero-denominator handling.

```lua
local loss = sm.nn.cross_entropy(logits, targets, {
    class_weight = class_weight,
    normalization = "active_count",
})
```

### Regress values and match distributions

`sm.nn.mse_loss(predictions, targets, options)` computes squared error.
`sm.nn.l1_loss(predictions, targets, options)` computes absolute error.
`sm.nn.huber_loss(predictions, targets, options)` uses half the squared
error up to `delta` and grows linearly with slope `delta` past that point.
Set `delta` for Huber to change the transition from its default of `1`.
These functions require matching input shapes and compute in FP32 from
FP32 or BF16 inputs. Use `expand` to make intentional broadcasting explicit.

```lua
local loss = sm.nn.huber_loss(predictions, targets, { delta = 0.5 })
loss:backward()
```

`sm.nn.kl_div(log_predictions, targets, options)` computes the KL divergence
from the target distribution to the predicted distribution. Supply normalized
log probabilities for predictions and probabilities for targets. Set
`log_target = true` if the targets are also log probabilities. Classes occupy
the last axis by default. Use `axis` to set a different one-based class axis.
Classes with zero target mass contribute zero and receive zero gradient.

```lua
local log_predictions = sm.nn.log_softmax(student_logits)
local loss = sm.nn.kl_div(log_predictions, teacher_probabilities:detach())
```

These losses default to `reduction = "mean"`. Regression averages over
elements and KL averages over distributions after summing along the class axis.
Use `"none"` for each element or distribution, `"sum"` for a scalar total,
or `"parts"` for the scalar sum and count used by `accumulate_gradients`.

### Measure accuracy, IoU, precision, recall, and F1 across batches

Use `sm.metrics.accuracy{ top_k = 3 }` for top-k accuracy,
`sm.metrics.iou{ num_classes = 4 }` for macro intersection over union, or
`sm.metrics.precision`, `sm.metrics.recall`, and `sm.metrics.f1` with
`num_classes` for per-class classification scores. Precision and recall also
accept `top_k` with logits, counting each sample's stable top-k class IDs as
predicted positives and its one target as truth (TorchMetrics multiclass one-hot
top-k precision/recall; micro precision is hits/(samples*k), micro recall is
top-k accuracy); IoU and F1 retain top-1 behavior and reject `top_k`. Call
`metric:update(logits, targets)` for each batch and `metric:compute()` to
read the result. `metric:reset()` clears the accumulated counts. Logits
use the last class axis unless `axis` is supplied. For precomputed integer
predictions, supply `num_classes` and use top-1. `ignore_index` is a constructor
option. An update can also take `{ mask = mask }` with a target-shaped bool
or FP32 tensor.

IoU, precision, recall, and F1 support `average = "macro"`, `"micro"`, and
`"none"`. Macro averages classes with truth or predicted samples (a nonempty
union). Micro precision, recall, and F1 equal single-label accuracy. `"none"`
returns a list in class order with zero for absent classes. An empty metric
returns zero, or a list of zeros for per-class metrics. Precision uses
`matched / predicted` per class, recall uses `matched / truth`, and F1 uses
`2 * matched / (truth + predicted)`. A CUDA update reads back counts, which
synchronizes once per batch.

### Confusion matrices, ROC AUC, and average precision

`sm.metrics.confusion_matrix{ num_classes = 3 }` accumulates exact counts from
integer IDs or floating logits with a class axis. Rows are true classes and
columns are predicted classes; `normalize` accepts `"none"`, `"true"` (row
sums), `"pred"` (column sums), or `"all"` (total), with zero denominators
producing zero. `compute()` returns nested Lua rows `matrix[true][pred]`.
Optional `axis` and `ignore_index` match the other classifiers, and
`{ mask = mask }` excludes samples before class-range validation. This matches
scikit-learn and TorchMetrics confusion-matrix orientation/normalization and
Keras's raw row/column convention, using one-based labels and Lua tables.

`sm.metrics.roc_auc(options)` and `sm.metrics.average_precision(options)`
accumulate exact threshold-sweep rankings. Binary scores have the target shape
and targets must be class IDs 1 or 2 (`positive_label` defaults to 2).
Multiclass scores have one extra class axis; each class is evaluated one-vs-rest
and reduced with `average = "macro"` (default), `"weighted"` by support, or
`"none"` (one-based list). `from_logits = true` applies softmax over classes,
`false` uses raw scores, and the default auto-applies softmax when any active
multiclass score falls outside `[0, 1]` (following TorchMetrics; Snowmoon's
`from_logits` flag is explicit like Keras). `roc_auc` also accepts `max_fpr` in
`(0, 1]` for binary standardized partial AUC using McClish correction; other
multiclass values are rejected. Average precision is the non-interpolated step
AP of scikit-learn and TorchMetrics, not Keras's fixed-threshold Riemann
approx or interpolated PR-AUC. `average = "none"` returns zero for undefined
classes, and macro/weighted averages skip classes lacking positives (and, for
ROC AUC, negatives). Metrics return `0` when empty; binary/multiclass updates
store scores for exact sorting, using `O(samples)` or `O(samples × classes)`
memory until `reset()`. Masks use the same nonzero-includes convention as the
other metrics. CPU and CUDA updates copy values to the host accumulators.

```lua
local matrix_metric = sm.metrics.confusion_matrix{ num_classes = 3, normalize = "true" }
matrix_metric:update(sm.indices({ 1, 3, 2, 2 }), sm.indices({ 1, 1, 2, 3 }))

local auc = sm.metrics.roc_auc()
local ap = sm.metrics.average_precision()
local scores = sm.tensor({ 0.1, 0.4, 0.35, 0.8 }, { 4 })
local targets = sm.indices({ 1, 1, 2, 2 }, { 4 })
auc:update(scores, targets)
ap:update(scores, targets)
assert(math.abs(auc:compute() - 0.75) < 1e-12)
assert(math.abs(ap:compute() - 5 / 6) < 1e-12)
```

`sm.metrics.roc_curve(options)` and `sm.metrics.precision_recall_curve(options)`
compute exact non-binned threshold curves from the same binary/multiclass OVR
scores as `roc_auc`/`average_precision`. Binary `compute()` returns
`{ false_positive_rate, true_positive_rate, thresholds }` (ROC) or
`{ precision, recall, thresholds }` (PR); multiclass returns a per-class array
of these tables. ROC thresholds start at `math.huge` and use scikit-learn's
`drop_intermediate = true` default; PR uses `drop_intermediate = false` by
default and ends with `(precision=1, recall=0)`. `drop_intermediate` can be
toggled; empty accumulators return empty arrays and undefined denominators are
finite `0` (PR recall is `1` with no positive targets). `average`, binned
threshold curves, trapezoidal PR-AUC, and curve averaging remain out of scope.

`sm.metrics.balanced_accuracy(options)` streams mean per-class recall over
classes with truth samples; `adjusted = true` applies scikit-learn chance
correction over the observed truth classes (single observed class returns `0`
instead of NaN). `sm.metrics.mcc(options)`/`sm.metrics.matthews_corrcoef(options)`
computes binary/multiclass Matthews correlation from streaming truth,
prediction, and diagonal counts, returning `0` on a zero denominator following
scikit-learn (TorchMetrics binary degenerate special cases are not copied).
`sm.metrics.calibration_error(options)` computes top-label ECE/MCE/RMSE
calibration error with `n_bins = 15`, `norm = "l1" | "l2" | "max"`, automatic
or explicit `from_logits`, class-axis multiclass scores (confidence=max
probability, argmax correctness) or scalar binary scores with
`positive_label = 1 | 2`; `ignore_index`, masks, and CPU/CUDA updates match the
other metrics. `sm.metrics.calibration_curve(options)` computes binary
reliability curves (`prob_true`, `prob_pred`) with `n_bins = 5`,
`strategy = "uniform" | "quantile"`, the same auto/explicit logits and
`positive_label` rules, scikit-learn left-boundary binning and linear quantile
edges, omitting empty bins; it stores active samples for exact quantiles until
`reset()`. Empty accumulators return `0` for calibration error and empty arrays
for curves, and probability inputs in `[0, 1]` are used directly without
requiring row normalization, matching TorchMetrics binned calibration (without
TorchMetrics's l2 debiasing or classwise variants).
`sm.metrics.perplexity(options)` streams `exp(mean NLL)` from floating logits
and one-based integer targets with optional `axis`, `ignore_index`, and masks
(empty returns `0`). `sm.metrics.bleu(options)` streams corpus BLEU (0–100
scale) using whitespace tokenization (`tokenizer = "none"`), SacreBLEU 2.6.0
smoothing (`exp` default, `none`, `floor`, `add-k`), `smooth_value`,
`max_ngram_order`, `effective_order`, multi-reference closest-length/clipped
n-gram handling, and lowercase; `compute()` returns `score`, `precisions`, `bp`,
lengths, `counts`, and `totals`. `sm.metrics.rouge(options)` streams segment-mean
ROUGE-1/2/L/Lsum following `rouge-score` 0.1.2 tokenization/scoring
(Porter stemming, configurable `split_summaries` sentence splitting,
multi-reference best-F1 target selection), returns per-type
`{precision, recall, fmeasure}`, and offers deterministic `ROUGE:bootstrap_ci`
low/mid/high percentile intervals over stored segment scores.
`sm.metrics.classwise_calibration_error(options)` computes per-class
probability calibration over the same uniform right-boundary bins and returns
either the macro mean or a one-based per-class list for `norm = "l1" | "l2" |
"max"`, with `num_classes`, `axis`, `ignore_index`, auto/explicit `from_logits`,
masks, and atomic rollback; each class component matches binary
`calibration_error` on indicator targets. Non-whitespace BLEU tokenizers remain
pending. Classification metrics and `confusion_matrix` accept
`update(..., { sample_weight = weights })` with a target-shaped finite
non-negative numeric tensor: weights scale accuracy, IoU, per-class/macro/micro/
none precision/recall/F1, top-k precision/recall, and confusion entries
(zero-weight samples are skipped before label validation; masks/ignore_index
combine; `weight` is rejected). Weighted ranking metrics/curves (`roc_auc`, `average_precision`,
`roc_curve`, `precision_recall_curve`) and weighted standard/calibration metrics
(`balanced_accuracy`, `mcc`, `calibration_error`, `calibration_curve`,
`classwise_calibration_error`) accept the same `sample_weight` option; weighted
counts feed class supports, partial AUC, curve sweeps, calibration bins, and
threshold sweeps, with zero-weight samples skipped before validation. Ranking
metrics also support `multi_class = "ovr" | "ovo"` and `average = "micro"`:
OVO implements Hand & Till pairwise ROC AUC (macro or pair-prevalence
weighted, target-present classes only, scalar `roc_auc` only, no sample
weights/none/micro), and OVR micro flattens sample-class decisions with
repeated sample weights for `roc_auc`/`average_precision`. `roc_curve` and
`precision_recall_curve` accept `thresholds = nil | integer>=2 | strictly
increasing list in [0,1]` for bounded-memory threshold-binned curves using
`score >= threshold` confusion counts per threshold (`O(thresholds)` binary,
`O(classes*thresholds)` multiclass), with sample weights/masks/ignore/logits;
binned ROC returns thresholds descending without a sentinel/drop_intermediate and
binned PR returns supplied order plus the `(1,0)` sentinel, recall `0` when
there are no positives. Exact default curves remain `O(samples)` and preserve
drop_intermediate/sentinel behavior. Weighted text metrics, other fixed
threshold bins, and separate curve outputs are not bundled. `sm.metrics.classification_report(options)` streams a
per-class report table (accuracy, classes with precision/recall/F1/support, and
macro/weighted/micro summaries) using the same confusion counts, masks,
`sample_weight`, logits/axis, `ignore_index`, and optional `labels` selection as
other classification metrics; zero denominators return finite zero.
`sm.metrics.multilabel_accuracy/precision/recall/f1/iou(options)` stream
multilabel indicator metrics over a trailing label axis (`[..., num_labels]`):
integer/bool 0/1 indicators or floating scores with strict `> threshold`
(logits auto-sigmoid when any active score is outside `[0, 1]`, or via
`from_logits`), micro/macro/weighted/samples/none reductions (accuracy excludes
samples), target-shaped bool/FP32 masks, elementwise `ignore_index`, and
prefix-shaped finite non-negative per-sample `sample_weight` (shape without
the label axis; zero-weight samples skipped before validation). Accuracy is
elementwise `(tp+tn)/(tp+tn+fp+fn)` like TorchMetrics/Keras (not scikit-learn
subset accuracy); macro includes all labels and `samples` averages per-sample
scores weighted by sample weights. Weighted text metrics remain an explicit
limitation.

### Schedule learning rates

Use `sm.optim.schedules.warmup_cosine`, `warmup_linear`, `cosine_decay`,
`linear_decay`, or `step_decay` to create a function that takes the number of
completed optimizer updates.
Call it once per update, after any gradient accumulation. Save the schedule
settings and completed update count with the run to reproduce its rates.

```lua
local rate = sm.optim.schedules.warmup_cosine{
    peak_lr = 1e-3,
    min_lr = 1e-4,
    warmup_steps = 100,
    total_steps = 5000,
}

optimizer:step(rate(completed_updates))
```

`total_steps` includes warmup. The curve reaches `peak_lr` at
`warmup_steps` and holds `min_lr` from `total_steps` onward. A zero-length
warmup starts at the peak. For `cosine_decay`, use `initial_lr`, `min_lr`,
and `decay_steps`. For `step_decay`, use `initial_lr`, `step_size`, and
an optional `gamma` (default `0.1`). A custom Lua function can be used in
the same way.

### Train on binary or multilabel targets

Use `sm.nn.binary_cross_entropy_with_logits(logits, targets, options)` with
raw logits and same-shaped floating-point targets in `[0, 1]`. This works
for both hard labels and target probabilities. `weight` scales the whole
element loss and `pos_weight` scales its positive term. Each may broadcast
to the logits shape. The default `mean` divides by the element count. For
uneven microbatches, request `reduction = "sum"` and divide each microbatch
loss by the total number of elements in the effective batch. [DLRM comparison](../benchmarks/dlrm/README.md)

### Clip gradients and step

Use `sm.optim.accumulate_gradients(parameters, batches, objective)` for
one update across uneven microbatches. Supply a function that returns the
next batch or `nil` at the update boundary. The objective receives that
batch and returns its scalar loss sum and a nonnegative weight. The weight
may be a number or an FP32 scalar tensor independent of gradients.

```lua
local mean, gradients = sm.optim.accumulate_gradients(optimizer:parameters(), next_batch, function(batch)
    return sm.nn.cross_entropy(model(batch.inputs), batch.targets, {
        ignore_index = -100,
        reduction = "parts",
    })
end)
if gradients then
    local clipped = sm.optim.clip_by_global_norm(gradients, 1)
    optimizer:step_with_grads(clipped)
end
```

The helper backpropagates each loss sum in its own graph, then divides the
combined gradients by the total weight. It returns the mean loss, a
gradient array in parameter order, and the total weight. The array uses
`false` for unused parameters. A zero total weight returns `0, nil, 0`
so the caller can skip the update. Parameters and loss sums share one
device, and existing `.grad` values are independent of the result.
The objective must decompose into microbatch loss sums. BatchNorm and
objectives that compare examples across a batch still need their own
batching rules.

After the final backward call for an update, use one parameter list to set
the scope of the global L2 norm. Clipping returns the norm before scaling.

```lua
local norm = sm.optim.clip_grad_norm_(optimizer:parameters(), 1)
optimizer:step()
```

The in-place form ignores missing gradients and counts repeated parameter
objects once. It requires separate storage for each active gradient and
validates all inputs before changing any gradient. `max_norm` is finite
and non-negative. A non-finite gradient norm raises an error.
`sm.optim.clip_grad_value_` similarly clips FP32 gradients in place to
`[-clip_value, clip_value]` (preserving NaN values and supporting FP32/BF16
leaf parameters); `sm.optim.clip_by_global_value` returns a functional clipped
array without mutating input gradients.

For explicit gradients, use a dense array in `optimizer:parameters()` order.
Use `false` to skip a parameter. Both optimizer forms allow an optional
learning rate override and use the same optimizer state.

```lua
local gradients = { sm.grad(loss)(unpack(optimizer:parameters())) }
local clipped, norm = sm.optim.clip_by_global_norm(gradients, 1)
optimizer:step_with_grads(clipped)
```

The functional form returns a new array and reuses unchanged tensors. It
creates detached tensors for scaled gradients. `step_with_grads` sources its
gradients from the array and leaves the parameter `.grad` fields untouched.
Clipping is an eager operation. On CUDA its returned norm is read back as a
Lua number.

### Save and resume a training run

Bind stable names to modules, tensors, optimizers, random generators, batch
iterators, and script-owned state. Save after a completed update and pass the same names
when loading into a newly constructed run.

```lua
local progress = { update = 0, next_sample = 1 }

function progress:state_dict()
    return { update = self.update, next_sample = self.next_sample }
end

function progress:prepare_load_state_dict(saved)
    local update, next_sample = saved.update, saved.next_sample
    assert(type(update) == "number" and update >= 0 and update % 1 == 0)
    assert(type(next_sample) == "number" and next_sample >= 1 and next_sample % 1 == 0)
    return function() self.update, self.next_sample = update, next_sample end
end

local components = { model = model, optimizer = optimizer, rng = rng, progress = progress }
sm.checkpoint.save("run.chk", components)
-- In a fresh process, recreate the bindings and load before the first update.
sm.checkpoint.load("run.chk", components)
```

The checkpoint stores plain tables, strings, finite Lua numbers, booleans,
and tensors. Loading checks component names and tensor shapes and dtypes.
The synchronous writer reads a module's tensors directly and stages CUDA
data for disk as it writes. Save between updates so the values stay stable
until the write finishes.
Custom components validate and stage their state in
`prepare_load_state_dict` without changing live state. The returned function
should only apply the prepared state. Snowmoon runs those functions after
all components pass validation. For a custom sampler, check the dataset
identity and sampler settings during preparation.

Each checkpoint is published atomically. Pass `{ overwrite = true }` as
the third argument to `save` to replace an existing file. Tensor destinations
can be on CPU or CUDA. Exact continuation depends on the training recipe and
runtime configuration. The named checkpoint format uses little-endian tensor
bytes. The Shakespeare CLI saves its embedded settings, recipe, and validation
score alongside the named model and optimizer components.

Use `sm.checkpoint.load_weights("run.chk", model)` to initialize a model from
the `model` component of a full checkpoint or a model-only file. Loading
requires matching names, shapes, and dtypes. Construct a fresh optimizer for
the new run.

Use `sm.checkpoint.save_weights("model.safetensors", model)` to export weights
and `sm.checkpoint.load_weights("model.safetensors", model)` to import them.
Safetensors supports F32, BF16, I32, I64, and BOOL. Pass
`{ float16 = "float32" }` when importing F16 tensors into an FP32 model. For explicit renaming
or layout conversion, read the named tensors with `sm.checkpoint.read_tensors`
and pass the converted state to `model:load_state_dict`.

For a sharded model, pass `"model.safetensors.index.json"` to `load_weights`,
`read_tensors`, or `with_tensors`. Keep the shards at the paths listed in the
index, relative to the index file. Snowmoon validates each shard header
against the index before reading that shard's tensors. `read_tensors` and
`with_tensors` validate the complete checkpoint and return its index
metadata. `read_tensor` validates the full index and opens only the selected
tensor's shard. `tensor_info` and `tensor_shape` use the header and report
the requested dtype and device from the read options. Export sharded
weights by passing a `.safetensors.index.json` path to `save_weights` or
`write_tensors`; `max_shard_size` is a positive exact byte limit (default
`10 GiB`) and tensors are grouped in deterministic sorted-name order without
splitting individual tensors. New writes use `stem-00001-of-NNNNN.safetensors`
names. Overwriting uses a fresh set of shard paths and then replaces the index.
Prior shards remain available to readers holding the earlier index. The index
records `weight_map` and numeric `metadata.total_size`. Write to a new index
with a different `max_shard_size` to reshard existing tensors.

A write error before index publication removes the shards created by that
attempt. If the final directory sync fails after publication, the new index
can already be visible and its shards remain available. Reopen the index
to confirm the active generation before retrying. A later write to the same
index recovers shards from interrupted attempts that had yet to reach index
publication. It keeps public shards when the process stopped at the final
publication step and readers may already have seen the index. Use
`overwrite = true` to write a fresh generation if retained shards block a
retry. Shards from older published indexes remain available to their readers.

Pretrained model adapters publish `config.json` and the weights together.
Their `save_pretrained` functions use `model.safetensors` by default and
`model.safetensors.index.json` when you supply `max_shard_size`. Use
`overwrite = true` to switch an existing directory between these layouts.
Publication retires the previous canonical file or index during the same
directory swap. Prior shard files and other sidecars remain available.
To save or load another weight file alongside the canonical layout, use the
`weights` option with its relative path.

If a process stops during an export, the next save to that directory checks
the recorded transaction against the model and staging directory identities.
It reclaims the abandoned staging copy or retired directory when those
identities match. Check the active directory before retrying a save that
reported a filesystem sync error, since the atomic swap can already be visible.

Pass `mmap = true` to `read_tensors`, `read_tensor`, or `with_tensors` for
single-file or sharded reads. Aligned native CPU payloads return read-only
views that retain their mappings after the reader closes. Keep mapped contents
immutable and clone the tensors when training requires writable storage.

To build a model directly from Safetensors, let its constructor accept
a tensor reader. `with_tensors` reads only the named tensors requested by the
constructor. `Linear`, `Embedding`, `LayerNorm`, and `RMSNorm` can register
supplied weights directly. The tensors retain their gradient tracking.

```lua
local function build(read)
    local weight = read and read("tokens.weight", { shape = { 256, 64 }, dtype = "float32" })
    if weight then weight:requires_grad_() end
    local tokens = sm.nn.Embedding(256, 64, { weight = weight })
    local head = sm.nn.Linear(64, 256, { weight = tokens.weight, bias = false })
    return sm.nn.Module(function(self, ids) return self.head(self.tokens(ids)) end)
        :register_module("tokens", tokens):register_module("head", head)
end

local model = sm.checkpoint.with_tensors("model.safetensors", build)
local optimizer = sm.optim.AdamW(model:parameters())
```

`build()` also initializes this model from scratch. Both paths tie the
embedding to the output projection through one tensor object, so the
optimizer updates it once.

Stage 4 workload logs can be guarded with
`benchmarks/stage4/regression.lua check ACCEPTED.log CANDIDATE.log ALLOWANCE`
(correctness fields, error/tolerance checks, and lower-is-better timing /
higher-is-better throughput comparisons) or accepted into a new baseline path
only with `accept CANDIDATE.log NEW_ACCEPTED.log --confirm-accepted-change`.

### Decode with a KV cache

Create one `sm.nn.KVCache` per attention layer and decoding batch. It allocates
space up to `capacity` and accepts projected keys and values in
`[batch, heads, time, depth]` order. `heads` counts KV heads, so grouped-query
attention can use fewer KV heads than query heads. `value_depth` defaults to
`key_depth`, and `dtype` defaults to `"float32"`.

```lua
local cache = sm.nn.KVCache({ batch = 1, heads = 2, key_depth = 64, capacity = 512 })
local y = sm.no_grad(function()
    local offset = cache:length()
    local q = sm.nn.rope(query, { position_offset = offset })
    local k = sm.nn.rope(key, { position_offset = offset })
    return sm.nn.scaled_dot_product_attention(q, k, value, { cache = cache })
end)
```

Pass the current token chunk on each call, starting with the prompt. Cached
attention applies causal masking automatically. The queries, keys, and values
must contain the same number of new tokens. The optional `attention_mask` and
`bias` use the current queries and the full populated key prefix. Cache length
advances after a successful call. Use `cache:truncate(n)` to keep the first
`n` tokens or `cache:reset()` to start another prompt using the same buffers.
Each row of a batch advances by the same number of tokens. Keep the cache with
the model and sequence that produced its keys and values.

For Llama-style rotary embeddings, the internal fused CUDA operator provides
orthogonal tangent/adjoint rules (JVP and higher-order reverse) through the
same rotation formula. Contiguous float32 or BF16 CUDA inputs with
precomputed FP32 rotation tables covering the full head width use a fused RoPE
apply kernel for both forward and backward (supporting strided query/key views,
half-split and interleaved layouts, and per-batch tables; BF16 uses BF16 I/O
with FP32 gradients); transforms, capture/replay, explicit positions/offsets,
non-contiguous tables, and partial rotary widths use the composition.

For the built-in causal `sm.nn.Attention` layer, call
`layer(input, { cache = cache })` inside `sm.no_grad`. That shortcut accepts
dense chunks. Use the projected-tensor API above for explicit masks or RoPE.

### Sample tokens from logits

`sm.sample_token(logits)` picks the highest-scoring token. Pass a generator
or random key as `source` to sample. Each vocabulary row produces one 1-based
token ID, with the vocabulary axis removed. The axis defaults to the last
dimension and the output dtype defaults to `"int64"`. Pass `dtype = "int32"`
to use narrower indices.

```lua
local rng = sm.random.generator(1337)
local options = { source = rng, temperature = 0.8, top_k = 40, top_p = 0.9 }
local token = sm.sample_token(last_logits, options)
```

Sampling scales the logits by inverse temperature, keeps the `top_k` highest
scores, then keeps the smallest sorted prefix whose probability reaches
`top_p` within those candidates. Ties favor lower token IDs. `top_k = 0` and
`top_p = 1` disable their filters. Sampling defaults to temperature `1` when
you supply a source or request filtering. `temperature = 0` or `top_k = 1`
selects greedily and leaves the generator's position unchanged. Stochastic
sampling consumes one draw per vocabulary row. Use `-math.huge` to mask a
token and keep at least one finite logit in each row.

### Generate token sequences

`sm.generation.generate(forward, input_ids, options)` runs eager autoregressive
generation over a logits callback. `input_ids` is an `{batch, time}` `int32` or
`int64` tensor with one-based token IDs; `forward(ids, context)` returns
`{rows, vocab}` or `{rows, time, vocab}` `float32`/`bfloat16` logits on the
input device and runs under `sm.no_grad`. The result contains a `sequences`
tensor with the same dtype and device, per-step `scores` when
`output_scores = true`, and `sequences_scores` for beam search.

```lua
local sm = require("snowmoon")
local next_tokens = { 2, 3, 1, 2 }
local function forward(ids, context)
    local shape = ids:shape()
    local target = next_tokens[context.step]
    local values = {}
    for row = 1, shape[1] do
        for token = 1, 3 do values[(row - 1) * 3 + token] = token == target and 5 or 0 end
    end
    return sm.tensor(values, { shape[1], 3 }, { dtype = "float32" })
end
local prompt = sm.indices({ 1 }, { 1, 1 }, { dtype = "int64" })
local output = sm.generation.generate(forward, prompt, { max_new_tokens = 4 })
assert(output.sequences:get(1, 5) == 2)
```

Greedy decoding is the default. Set `do_sample = true` with a random generator
or key in `source` for multinomial sampling; `temperature`, `top_k`, and `top_p`
follow `sm.sample_token` semantics, and `temperature = 0` or `top_k = 1` is
greedy without consuming randomness. `num_return_sequences` repeats batch rows
for sampling. Set `num_beams > 1` for deterministic beam search with
`length_penalty`, `early_stopping` (`true`, `false`, or `"never"`), and up to
`num_beams` returned hypotheses; beam modes require full-sequence callbacks
(`use_cache = false`).

Combine `num_beams > 1` with `do_sample = true` (and `num_beam_groups = 1`) for
stochastic beam sampling. Sampling warpers (`temperature`, `top_k`, `top_p`)
apply to per-row log-probabilities, then `2 * num_beams` distinct
beam-vocabulary candidates are sampled without replacement per prompt row and
scored with cumulative beam scores; top hypotheses follow the same EOS,
`early_stopping`, `length_penalty`, and padding rules as beam search.
`temperature = 0` or `top_k = 1` selects deterministic beam search without
consuming randomness. Set `num_beam_groups > 1` (dividing `num_beams`,
`do_sample = false`) for HF-v4.30-style diverse group beam search: groups are
processed in order with an automatic one-step Hamming `diversity_penalty`
against tokens chosen by earlier groups. Group logits processors receive
group-local rows and `context.beam_group`; group search supports `diversity_penalty >= 0`.
Snowmoon keeps its single-search top-hypothesis beam scorer, full-sequence
`length_penalty`, and EOS layout rather than the differing beam-sampling
layouts of HuggingFace Transformers v4.30/v5 or Fairseq's cumulative group
penalty.

`max_new_tokens` defaults to 20 when neither length option is supplied and takes
precedence over `max_length` (total prompt plus generated tokens).
`min_new_tokens` and `min_length` suppress EOS until both constraints are met.
`eos_token_id` accepts one ID or an array; finished rows append `pad_token_id`
(default first EOS ID) until all rows finish or generation stops.
`repetition_penalty` follows HuggingFace sign semantics over the full
prompt+generated sequence, and `no_repeat_ngram_size` bans repeated n-grams over
the full sequence. `frequency_penalty` and `presence_penalty` (both in `[-2, 2]`)
add vLLM/OpenAI-style additive penalties counted over **generated tokens only**:
frequency penalizes proportionally to occurrence count and presence once per
present token; negative values reward repetition. `bad_words_ids` bans dynamic
token sequences (single-token EOS entries are ignored): length-one entries are
always banned and longer entries ban their final token when their prefix matches
a sequence suffix.

Forced decoding options are applied after bad-word/min-length/prefix masks:
`forced_bos_token_id` forces the first generated token (Snowmoon applies it at
step 1 regardless of prompt length, unlike HF's input-length-1 convention),
`forced_eos_token_id` forces configured token(s) on the final budget step, and
`forced_tokens` maps one-based generated steps to positive token IDs or `false`.
Conflicting forced options for the same step raise an error. `prefix_allowed_tokens_fn(batch_id, input_ids, context)`
receives the original one-based prompt batch ID (even for repeated/beam/group
rows), a 1-D token tensor for the full current sequence, and the context table;
it must return a non-empty array of positive one-based token IDs. In group beam
search callbacks see group-local rows and `context.beam_group`. Custom
`logits_processor` / `stopping_criteria` callbacks still run last (after forced
processors) for custom masks and stopping rules. A processor chain that leaves
no finite token raises a finite-maximum error unless a later forced processor
restores a token.

`force_words_ids` enables deterministic constrained beam search (requiring
`num_beams > 1`, `do_sample = false`, `num_beam_groups = 1`): each entry is a
phrasal token sequence or a disjunctive array of alternative phrases that must
occur contiguously in the full prompt+generated sequence. A HuggingFace-v4.30
style constraint state machine tracks bank progress and injects constraint-
advancing tokens, and EOS hypotheses only complete when all constraints hold.
If fewer than `num_return_sequences` complete hypotheses are found by the budget
limit, remaining slots fall back to the best unsatisfied beams. Constrained beam
scores record processed log-probabilities using Snowmoon's beam convention.

Set `use_cache = true` to pass only the newest token
after the first call so a callback-owned `sm.nn.KVCache` can be reused. Inspect
`context.first` to reset caches:

```lua
local caches
local function cached_forward(ids, context)
    if context.first then
        caches = { sm.nn.KVCache({ batch = context.rows, heads = 2, key_depth = 4, capacity = 64,
            device = context.device }) }
    end
    return model(ids, caches[1]) -- model returns {rows, vocab} logits
end
```

Optional `attention_mask` uses Snowmoon's zero-valid convention and is extended
with zero columns and moved with expanded/reordered rows in
`context.attention_mask`; encoder-decoder models capture encoder memory in a
closure and receive decoder prefix tokens. Optional `streamer` tables with
`put(value, context)` and `["end"](context)` provide synchronous HuggingFace-
style token streaming for greedy/sampling modes: the prompt tensor is emitted
first (`context.prompt = true`, step `0`), then each generated column
`{rows, 1}` is emitted after it is appended (including pad tokens for finished
rows), and `end` runs once after normal completion (including zero budget).
Beam search rejects `streamer`, matching HuggingFace v4.30/v5.27; streaming
passes device token tensors and an extra context argument. `output_beam_indices =
true` adds `result.beam_indices`, an `int64` tensor shaped like `sequences`
with `0` at prompt/padding/synthetic positions and one-based source beam row
IDs at generated token columns across beam search, beam sampling, diverse
group beam search, and constrained beam search; cached beam modes require
`{ logits, cache }` with `reorder(sources)` and reorder cache rows after each
beam-selection step; cached beam reordering is supported. For greedy/sampling,
`row_stopping_criteria` accepts a function or dense array of
`(input_ids, context) -> dense boolean array` callbacks (one entry per output
row); true entries mark rows finished independently, later steps pad those rows
with `pad_token_id`, all-row completion stops even without EOS, and beam modes
reject it. Generation is eager (unavailable inside `sm.jit`) and does not bundle
arbitrary grammar/structured-output constraints (JSON-schema/regex/FSM
backends), custom constraint state machines, contrastive/assisted decoding,
beam-search streaming or multi-GPU
synchronization.

### Exchange tensors through DLPack

Use `sm.to_dlpack` and `sm.from_dlpack` with a native library in the same
process. The default ABI is `DLManagedTensorVersioned`. Pass `legacy = true`
for a library that uses `DLManagedTensor`. DLPack supports Snowmoon's FP32,
FP64, FP16, BF16, INT32, INT64, and boolean tensors with nonnegative element
strides.

```lua
local handle = sm.to_dlpack(sm.tensor({ 1, 2, 3 }))
local tensor = sm.from_dlpack(handle)
```

For a native consumer, pass `handle:take()` to its importer and let it call
the deleter. An untransferred handle releases its allocation when collected
or when you call `handle:close()`. For a native producer, cast its managed
tensor pointer to `void *` using LuaJIT FFI and pass it to `sm.from_dlpack`.
Specify `legacy = true` for an untyped pointer to the legacy ABI. A successful
import consumes the pointer. An import that raises leaves it with the caller.

Exports produce independent CPU snapshots by default (`flags = IS_COPIED`),
including when the Snowmoon tensor is on CUDA. Pass `copy = false` to export a
zero-copy CPU or CUDA view preserving shape, strides, and byte offset; the
handle or returned pointer retains the source tensor until its deleter runs.
`read_only = true` sets the versioned `READ_ONLY` flag (with either copied or
zero-copy export; legacy export rejects it). A read-only source preserved
through zero-copy automatically keeps `READ_ONLY` on every versioned re-export;
legacy zero-copy cannot represent read-only ownership and raises, while legacy
copies remain independent snapshots. Imports copy by default to the producer's
device. Pass `device = "cpu"` or `device = "cuda"` to choose the
destination, or `copy = false` for a zero-copy CPU/CUDA view whose source
flags (`READ_ONLY`, `IS_COPIED`, sub-byte rejection) are validated. CUDA
transfers verifies the active device and synchronize before releasing the
producer; zero-copy aliases keep shared storage alive until the last view is
released.

`make install` includes the native export bridge. From a checkout, `make
dlpack-native` builds it for `bin/snowmoon run`. Copied CPU imports widen
signed 8/16-bit and unsigned 8/16/32-bit integer DLPack dtypes to `int32`/
`int64`; zero-copy widening is rejected. Zero-copy exports reuse one
shared native deleter per ABI (so repeated export/release cycles do not allocate
unbounded FFI callbacks). Zero-copy Snowmoon aliases re-imported from the same
managed pointer/handle share storage version tracking: writes through either
alias bump the shared version and invalidate tensors saved for backward rather
than silently returning stale-gradient results. Writes performed directly by
foreign code or through third-party wrapper pointers are outside Snowmoon's
version tracking; do not mutate storage saved by a live graph, and use
`read_only = true` when sharing with read-only consumers. The default copied
export remains independently owned.

### Export an inference graph to ONNX

Load the weights and set your model to evaluation mode before export. Give
`sm.export_onnx` a forward function or callable module and one example tensor
per input, in argument order. The opset-18 export covers FP32/FP64/FP16/BF16
floating and integer/bool storage for elementwise ops, comparisons/where,
views/indexing, reductions, softmax, Pad/CumSum, and composite C2 movement
ops such as tril/triu, roll, flip, repeat_interleave, index_select,
searchsorted, and one_hot; host-dependent masked_select/bincount fail with
explicit eager-only capture errors. The export stores weights in the `.onnx` file
and uses ONNX opset 18.

```lua
model:eval()
sm.export_onnx("classifier.onnx", model, { sm.zeros({ 1, 784 }) }, {
    input_names = { "images" },
    output_names = { "logits" },
})
```

The file specializes to the example input shapes and dtypes. Use a forward
function with supported tensor operations, fixed shapes, and valid 1-based
indices for embedding or gather inputs. The exporter covers FP32 arithmetic,
matmul, common activations, reductions, views, embedding and gather, plus the
operations used by SmolLM2's full-sequence forward. Pure Lua decisions on
shapes and other static configuration are resolved during capture. Constants
explicitly constructed inside the exported function (`sm.tensor`, `sm.full`,
`sm.arange`, `sm.linalg.eye`) become static initializers. Export through the
default FP32 precision policy. An unsupported operation or a branch that reads
tensor values fails before the file is published.

Pass `{ overwrite = true }` to replace an existing file. `make
test-onnx-external` exports every fixture graph and validates each file with
`onnx.checker.check_model(..., full_check=True)` and
`onnx.reference.ReferenceEvaluator` (requires Python `onnx` and `numpy`; the
engine runtime remains Python-free). The fixture suite currently validates all
112 graphs (including loss-target, var/std, covariance, functional embedding,
document/position mask, Llama, GPT-Neo/GPT-2, float64 normalization/SDPA/resize,
float64 Linear/Bilinear/Embedding/EmbeddingBag/Conv/ConvTranspose/pooling/
unfold/fold/RNN/GRU/LSTM, float64 Attention/Transformer layers/RoPE/losses/LoRA,
static CTC loss, cdist, take_along_axis, and functional fold/unfold lowerings)
with maximum floating error about
`3.8e-6`. The [SmolLM2 ONNX
check](../benchmarks/smollm2/README.md#onnx-export) shows how to verify a model
in ONNX Runtime using its C++ SDK.

### Fine-tune with LoRA

Load the pretrained weights into the base model, then attach adapters before
creating an optimizer or compiling the model. LoRA-adapted linear layers
promote BF16 inputs to FP32 and cast outputs back to BF16 with FP32 gradients. `targets` accepts exact module
paths from `model:named_modules()` or `"all-linear"`, which includes every
`sm.nn.Linear` in the model. For a single `sm.nn.Linear`, omit `targets`.

```lua
sm.nn.lora.attach(model, {
    targets = { "encoder.query", "encoder.value" },
    rank = 4,
    alpha = 8,
    dropout = 0.05,
    seed = 1337,
})
local optimizer = sm.optim.AdamW(sm.nn.lora.parameters(model), { lr = 3e-4 })
```

Each adapter adds `(input × Aᵀ) × Bᵀ` scaled by `alpha / rank` to the
projection. Alpha defaults to the rank. `B` starts at zero, so the initial
forward pass has the base model's output. Dropout defaults to zero and follows
the model's training mode. `attach` freezes the base parameters in place and
keeps shared weight objects intact. The adapter tensors are FP32.

Use `sm.checkpoint.save_adapter("adapter.safetensors", model)` to save the
two factors for each target and the adapter settings in one file. Load the
same base weights into a fresh model and call
`sm.checkpoint.load_adapter("adapter.safetensors", model)` to recreate the
adapters. Loading also updates a matching set of already attached adapters
in place. The file uses Snowmoon's adapter layout and carries only the adapter
weights and configuration. For training continuation, save the optimizer and
training state in a full checkpoint. With dropout, pass an explicit
`generator = sm.random.generator(seed)` to `attach` and include that generator
as a checkpoint component to restore its position.

### Train tiny GPT

`make tiny-gpt` trains an 18,017-parameter byte-level decoder on the
[Tiny Shakespeare corpus](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
It uses one pre-normalized Transformer block, four causal attention heads,
and a 32-character context. The loader learns its vocabulary from the first
90% of the corpus and takes validation windows from the remaining 10%.
Training reports held-out loss in nats per character and perplexity on the
same seeded validation windows at each checkpoint. It also scores a
Laplace-smoothed bigram trained on the same training split. The default
`GPT_VALIDATION_BATCHES=32` scores 4,096 target positions. Set it to `8` to
replay the original milestone's validation windows.

```sh
make tiny-gpt
make tiny-gpt GPT_DEVICE=cuda
```

Set `GPT_CHECKPOINT=build/gpt.checkpoint` to save model weights, AdamW
moments, and the completed step. Set `GPT_RESUME` to that path and set
`GPT_STEPS` to the new total step count. Use the same corpus and optimizer
settings when resuming.

The example uses `sm.nn.Embedding`, `LayerNorm`, causal `Attention`, `gelu`,
and AdamW. Set `causal = false` on `sm.nn.Attention` for a bidirectional
encoder; `tests/nn/attention_encoder_test.lua` covers masked non-causal
attention, gradients, JIT, and an encoder classification task. Set `GPT_STEPS`
for a shorter check.

Pass an optional options table with a `KVCache` to run cached causal chunks in
`sm.no_grad`, for example `model(input, { cache = cache })`. The model offsets
position IDs from the cache length, rejects sequences beyond its context, and
matches full-sequence logits across prefill and decode chunks. Reset or truncate
the cache to reuse it. Tiny GPT forwards also accept `padding_mask` and
`attention_mask`, forwarding them to its causal `Attention` layer: uncached
masks use `{batch, time}`/`{batch, time, time}`, while cached calls use the
growing prefix shapes described for `sm.nn.Attention`. Trailing-padded valid
prefix logits match unpadded sequences, and masked cached chunks match full
masked forward.

The larger Stage 4 workload at `benchmarks/stage4/workload.lua` exercises
context 24 training and three-process checkpoint resume parity, plus batch-2
context-32 prefill decode with cache parity against both full forward and the
independent Lua GPT reference, trailing-padding mask parity, and valid-prefix
parity against unpadded sequences. On CUDA it also runs a native BF16
`sm.autocast("bfloat16")` + `sm.matmul_precision("bfloat16")` training and
three-process resume pass with FP32 master weights, plus a native FP16
`sm.autocast("float16")` pass using `sm.optim.GradScaler` (saving and restoring
scaler scale/growth-tracker state across fresh-process resume), checks loss
decrease and dtype invariants, and reports timing and CUDA memory. A
`bfloat16_activations` mode runs the same training/resume parity with BF16
activation storage (exercising BF16 LayerNorm/attention/loss paths) and
FP32 master weights. GradScaler
updates match plain optimizer updates, reject non-finite gradients atomically,
revalidate edited/replaced/clipped gradients between `unscale_` and `step`, and
back off the scale across SGD, Adam, AdamW, Adamax, NAdam, Adadelta,
Adafactor, Shampoo, Muon, and SOAP on CPU and L4 CUDA; gradient clipping uses
max-scaled stable p-norms and rejects NaN/infinite values for every norm
including `math.huge`. Run
`luajit benchmarks/stage4/workload.lua all cpu` or
`MODAL_PROFILE=default luajit scripts/modal_benchmark.lua stage4`. The Lua
launcher also accepts `phase0b`, `llama [PRECISION]`, `pretrained`,
`pretrained-finetune`, and `pretrained-long`. Its `--dry-run` option
checks archive inputs and prints the command locally. The remote transport
uses Modal's Node SDK. The separate `examples/modal_cuda.cjs` workflow accepts
`--plan-gpt`, `--prepare-gpt`, and `--run-gpt`. Its CPU image downloads and
verifies the corpus before the GPU sandbox starts. Set
`SNOWMOON_GPT_VERIFY_STEPS` with `--verify-gpt IMAGE_ID` to run a longer
experiment on the prepared image.

A real pretrained GPT-Neo workload uses the pinned HuggingFace
`roneneldan/TinyStories-1M` checkpoint

GPT-Neo supports `torch_dtype`/`dtype` BF16 parameter storage with config/export/from_pretrained dtype preservation, optional token-ID metadata, `architectures`/`initializer_range`, and `overwrite` saves.
The GPT-Neo example supports HF `activation_function` values `gelu_new`
(default tanh GELU), `gelu_pytorch_tanh` (alias of `gelu_new`), `gelu` (exact
erf GELU), `relu`, and `silu`, plus custom
`intermediate_size` (default `4 * hidden_size`), while preserving the same HF
state-dict keys and saving/restoring these config fields.
(`77f1b168e219585646439073245fe87e56b3023e`) through
`examples/tinystories/gpt_neo.lua`; `gpt_neo.hf_tensors(model)` exports
HuggingFace-compatible keys (omitting tied `lm_head.weight`),
`gpt_neo.save_pretrained(model, directory, options)` writes Safetensors or
sharded Safetensors plus `config.json`, and
`gpt_neo.from_pretrained(directory, options)` reads `config.json` and loads `model.safetensors`, a sharded
`model.safetensors.index.json`, `engine.safetensors`, or its sharded index with
device/context/seed/weights overrides, and the loader also accepts a tied
HuggingFace Safetensors file that omits `lm_head.weight` by using the token
embedding matrix. Prepare the local benchmark artifact with
`benchmarks/stage4/prepare_tinystories.py` (development-time Python helper) and
run `luajit benchmarks/stage4/pretrained.lua cpu` or
`MODAL_PROFILE=default luajit scripts/modal_benchmark.lua pretrained`; the
committed `benchmarks/stage4/tinystories_reference.json` fixture contains
independent PyTorch 2.16.0/Transformers 5.27.1 sampled logits and greedy tokens.
The model uses GPT-Neo's unscaled attention (`scale=1`) and implements
sliding-window local-attention masks so it supports contexts up to
`max_position_embeddings` (synthetic tests verify window-2 causality and cached
parity; `benchmarks/stage4/pretrained_long.lua` verifies a real 260-token
TinyStories sequence beyond its 256-token local window with a 200+60 cached
split against `tinystories_long_reference.json`, reporting cold and warmed
forward timings because the first CUDA call includes kernel compilation), with
tokenizer ID parity,
full/cached/chunked prefill parity, and greedy decode parity verified on CPU
and Modal L4. Forward options also accept `padding_mask` shaped
`[batch, offset + time]` with zero valid and nonzero padded positions and
explicit per-row `position_ids` shaped `[batch, time]`; batched trailing-padded
prefill and cached chunks are checked against unpadded row forwards, and local
layers combine padding with any sliding-window mask. A cached callback passes
`sm.generation.generate` parity against the independent greedy tokens, and
left-padded batched generation with explicit positions matches cached vs
uncached full-sequence generation and both rows' independent greedy reference
tokens. A per-layer cache-group wrapper implements `reorder(sources)` for
cached beam search, and real-model cached beam sequences/scores match uncached
beam search, including left-padded batches with attention masks and explicit
positions. `config_from_hf`/`from_pretrained` default `tie_word_embeddings`
to true (matching HuggingFace GPT-Neo) so `lm_head.weight` shares the token
embedding parameter; `benchmarks/stage4/pretrained_finetune.lua` checks real
causal-LM loss and selected tied-embedding/attention/MLP/norm gradients against
`tinystories_finetune_reference.json` from an independent PyTorch backward,
then applies an AdamW step, saves/restores the model+optimizer through
`sm.checkpoint`, and verifies tied weights and logits remain identical.

On macOS, CPU matmul uses Apple Accelerate for compatible FP32 and FP64
layouts. Setting `SNOWMOON_OPENBLAS` selects the specified 32-bit-integer
OpenBLAS library instead. CPU matmul falls back to a blocked implementation
for other layouts. Narrow dtypes use the rounded scalar kernel. BLAS libraries
can round results differently from the fallback implementation.

CPU `where` uses a row-wise mask fast path when one branch is a contiguous
tensor and the other is a scalar, including masks broadcast over leading
axes; other broadcasts and layouts use the generic elementwise path. A
broadcast attention-mask microbenchmark median moved from `1.345 ms` to
`0.958 ms` (allocation-inclusive call timing), and an eager GPT-Neo forward
profile reduced `where` exclusive time from `13.07 ms` to `4.66 ms` in a
single run (profiling timings are diagnostic, not regression thresholds).

`sm.nn.gelu(x)` uses the tanh approximation. On CPU, contiguous eager
float32 tanh-approximation GELU uses a fused elementwise backend with analytic
derivative backward; JIT capture, forward/higher-order transforms,
noncontiguous inputs, and other dtypes fall back to the composition. On CUDA,
contiguous eager float32 tanh-approximation GELU uses fused forward/backward
kernels (with a composition backward fallback for strided gradients and
composition fallback for capture/forward/higher-order transforms). Under
explicit BF16 activation storage (`sm.autocast({ activations = "bfloat16" })`),
contiguous BF16 CUDA tanh GELU uses the same fused kernels with FP32 gradients;
other BF16 configurations promote to FP32 and cast the result back to BF16
(e.g. CPU eager BF16 and non-activation-scope CUDA BF16) with FP32 gradients.
Pass `"none"` as the second argument for the erf-based form; contiguous float32
CUDA eager forward and backward can each use a single kernel.

`sm.nn.resize2d` now lowers its coordinate lookup tables through internal
`resize_axis_lookup` ops so nearest and bilinear resizing work inside
`sm.jit` capture/replay and `sm.vmap` (lookup tables are shared per batch and
indexed/spatial rules lift them), while remaining differentiable; eager
coordinate generation keeps the same index/weight conventions.

`sm.nn.silu(input)` promotes BF16 inputs to FP32 and casts back with FP32
gradients except contiguous CPU BF16 inputs, which decode directly in the CPU
BF16 SiLU kernel with BF16 output and FP32 gradients (exhaustive finite BF16
parity covered by tests); non-contiguous and transformed calls retain the
promotion fallback. `sm.nn.swiglu(gate, up)` computes SwiGLU (`silu(gate) * up`); contiguous eager
float32 CPU/CUDA inputs (and CUDA BF16 inputs under explicit BF16 activation
storage) use fused forward and two-gradient backward kernels with FP32
gradients, with composition fallback elsewhere. Other BF16 input pairs promote
to FP32 and cast results back to BF16 while preserving FP32 gradients;
contiguous CPU BF16 inputs also use the fused CPU BF16 kernel directly with
BF16 output and FP32 gradients. The internal fused `swiglu`
operator also provides broadcast-aware JVP tangents and higher-order reverse
adjoints through the SiLU/SiLU-backward rules.

CUDA inference for `examples/tinystories/gpt_neo.lua` also fuses the attention
output projection bias with the residual add, and the MLP output projection bias
with the next residual add, through internal `add3` pointwise kernels; internal
`add3` supports broadcast-aware JVP tangents and higher-order reverse
differentiation (linear adjoints). Tracked training, non-CUDA paths, and
masks/caches retain the ordinary composition.

`examples/llama/generate.lua` provides cached greedy/sampling generation for a
local Llama directory and tokenizer (`--model`, `--tokenizer-dir`, `--prompt`,
`--context`, `--max-new-tokens`, `--temperature`, `--top-k`, `--seed`,
`--device`, `--precision`). `--precision float64` loads FP64 model/cache on CPU
or CUDA. CUDA also supports `float32`, `bfloat16` (autocast + matmul
precision), and `bfloat16_activations` (BF16 activation storage, matmul
precision, and BF16 KV caches); non-float32 precision with CPU is rejected.

`benchmarks/stage4/llama.lua` (and `llama_modal.cjs [precision]`) runs a deterministic
Llama-style GQA/RoPE/RMSNorm/SwiGLU decoder workload with training,
model+optimizer checkpoint/resume parity, and chunked/decode KV-cache parity
on CPU and CUDA; an optional second argument on CUDA selects `bfloat16`
(BF16 autocast + matmul precision) or `bfloat16_activations` (BF16 activation
storage + matmul precision for training and cached/decode inference, exercising
the fused BF16 RMSNorm/RoPE/SwiGLU kernels) while keeping FP32
parameters/optimizer state.

`examples/tinystories/generate.lua` provides cached greedy/sampling generation
for a local TinyStories/HF GPT-Neo directory (`--model`, `--prompt`, `--context`,
`--max-new-tokens`, `--temperature`, `--top-k`, `--seed`, `--device`,
`--precision`, `--tokenizer-dir`), loading tokenizer and weights from the model
directory. `--precision float64` loads FP64 model/cache on CPU or CUDA. CUDA
also supports `float32`, `bfloat16`, and `bfloat16_activations` (with BF16 KV
caches); non-float64 non-float32 CPU precision is rejected.

Coverage/provenance build manifests are generated into the rock at package
time (`snowmoon/build_identity.lua`), checked by `make test-rock`, and exposed
by `snowmoon doctor --json` and diagnostics provenance so installed artifacts
are distinguishable even when the API version remains `0.1.0-1`.

`examples/opt/opt_model.lua` provides an OPT adapter (`config_from_hf`, `new`,
`load_hf_weights`, `hf_tensors`, `save_pretrained`, `from_pretrained`) with
learned positional embeddings using the OPT offset, `word_embed_proj_dim`
input/output projections, pre- and post-LayerNorm decoder layers, tied/untied LM heads,
padding masks, KV-cache prefill/decode, compiled forwards, and Safetensors/
sharded persistence. F16 weights widen on import. OPT forward masks mark
valid keys with zero or `false`. A chunk-only mask during cached decoding
assumes valid cached keys. Pass a full key mask to retain cached padding.
`examples/opt/generate.lua` and `examples/opt/train.lua` provide cached
generation and dropout-free, identity-pinned deterministic training/resume
CLIs (exact uint64 sampler v2, model/tokenizer/data/precision identity, FP32/
FP64 resume parity, and context-preserving export).

`examples/gpt_neox/gpt_neox_model.lua` provides a GPT-NeoX adapter
(`config_from_hf`, `new`, `load_hf_weights`, `hf_tensors`, `save_pretrained`,
`from_pretrained`) with interleaved biased QKV projections, split-half partial
rotary embeddings, parallel or sequential residual LayerNorm blocks,
ReLU/GELU/GELU-new/SiLU/tanh/SELU MLPs, tied/untied heads, padding masks, and
cached prefill/decode. HF derived buffers (`attention.bias`,
`attention.masked_bias`, `rotary_emb.inv_freq`) are validated and accepted on
import. `examples/gpt_neox/generate.lua` and `examples/gpt_neox/train.lua`
provide cached generation and deterministic next-token training/resume with
exact sampler v2 identity, precision pinning, relocation, and context-preserving
export.

`examples/t5/t5_model.lua` provides a T5 encoder-decoder adapter
(`config_from_hf`, `new`, `load_hf_weights`, `hf_tensors`, `save_pretrained`,
`from_pretrained`, `new_caches`) with shared embeddings, relative-position
bucket biases, RMSNorm, pre-norm encoder/decoder blocks and cross-attention,
ReLU/gated-GELU FFNs, tied/untied heads, padding masks, and cached
prefill/decode parity. `examples/t5/generate.lua` and `examples/t5/train.lua`
provide cached generation and deterministic `source<TAB>target` seq2seq
training/resume with exact sampler v2, model/tokenizer/data/precision identity
pinning, relocation, and context-preserving export. All model `save_pretrained`
exporters stage files in a sibling directory and atomically replace the target
directory while preserving unrelated files and leaving the previous directory
unchanged on failure.

`examples/gpt2/train.lua` trains or resumes an HF-style GPT-2 decoder
(`--model`, `--data`, `--steps`, `--context`, `--batch-size`, `--lr`, `--seed`,
`--checkpoint`, `--resume`, `--output`, `--device`, `--precision
float32|float64`) with deterministic exact uint64 sampler-v2 next-token windows
(minimum `context + 1` corpus supported), device-placed batch tensors, AdamW,
atomic component checkpointing, and `save_pretrained` model export. Training
checkpoints pin model-config, tokenizer-state, raw-corpus/encoded-token stream,
sampler identity, and precision (relocation allowed when identities match;
changed corpus/tokenizer/model/precision or legacy unversioned checkpoints
rejected). `save_pretrained` preflights the full output set before writing and
publishes config atomically after weights. `examples/bert/bert_model.lua` adds
BERT encoder/BertForMaskedLM/BertForSequenceClassification/
BertForTokenClassification/BertForQuestionAnswering adapters with HF
config/state-dict mapping, key-padding/pairwise masks, pooler, tied MLM head,
classifier/QA heads, Safetensors persistence, and float64 support.
`examples/bert/train_mlm.lua` provides deterministic masked-LM training and
fresh-process resume with model/tokenizer/data/precision/mask-probability
identity and context-preserving export.

The reusable `examples/llama/llama_model.lua` example builds a Llama-style GQA/RoPE/RMSNorm/SwiGLU decoder from
HuggingFace Llama, Qwen2, and Mistral configs (`config_from_hf`). Mistral applies
the configured `sliding_window` in causal attention and supports explicit
head dimensions. The adapter supports `torch_dtype`/`dtype`
BF16 parameter storage and export/from_pretrained dtype overrides, preserves
optional `bos_token_id`/`eos_token_id`/`pad_token_id`, `architectures`, and
`initializer_range` metadata plus `save_pretrained { overwrite = true }`, optional
`attention_bias`/`mlp_bias` parameters, `partial_rotary_factor`, no-RoPE layer
schedules (`no_rope_layers` or `no_rope_layer_interval`), and RoPE scaling
configuration (`linear` or Hugging Face-style `yarn` with
`original_max_position_embeddings`, `attention_factor`, `beta_fast`,
`beta_slow`, `truncate`, `mscale`, `mscale_all_dim`; ABF uses `rope_theta`
directly), all exported/restored by `save_pretrained`/`from_pretrained` (also
supports explicit `position_ids` and `attention_mask` forward options), maps HF
state-dict keys via `load_hf_weights` (including tied embedding heads), exports
matching HF keys via `hf_tensors`, supports `save_pretrained(model, directory,
options)` and `from_pretrained(directory, options)` for final or sharded
Safetensors files with cached forward parity. The Stage 4 Llama benchmark
builds its model through this example module; `benchmarks/stage4/context_extension.lua`
prototypes staged short-context → ABF → YaRN/partial/NoPE training with a fresh
optimizer/learning-rate schedule and mid-stage checkpoint/resume per stage.
`examples/llama/train.lua` provides deterministic Llama next-token training and
fresh-process resume (`--checkpoint`/`--resume`/`--output`/`--precision
float32|float64`) pinning model config, tokenizer state, corpus token stream,
sampler version, and precision; checkpoints allow directory relocation when
identities match, and `save_pretrained` preserves the training context.

For sequence-sharded context-parallel training, create `local cp =
group:context_parallel({ mode = "ring" })` (or `mode = "all_gather"`), keep the
full model replicated with `local replica = group:replicate(model)`, pass each
rank's contiguous local token slice with `model(local_ids, { context_parallel =
cp })`, compute a local cross-entropy loss, call `loss:backward()` and
`replica:sync_gradients()`, then step the optimizer. The module applies the
rank's global RoPE position offset automatically (or use explicit local
`position_ids`) and supports GQA on CUDA float32/float64 ring/all-gather
tensors. It accepts local `document_ids` and a global `attention_mask`
(`[time, time]`, `[batch, time, time]`, or `[batch, head_dim, time, time]`
with `head_dim = 1` or the query-head count, matching the input dtype; zero
allowed and nonzero blocked), composable with causal/window/sink and document
masks and GQA. Global `attention_bias` (alias `bias`) tensors with the same
broadcastable shapes/dtype are added to scores before masking with
shared/per-head semantics; biases may require gradients, returning rank-local
query-row bias gradients (reduce across broadcast batch/head axes for shared
biases and sum/all-reduce across CP ranks before the optimizer step).
`context_parallel` also accepts deterministic attention-weight dropout via
`dropout` and `seed` options: all-gather mode forwards them to SDPA over local
query rows and full keys, while ring mode applies a deterministic per-block
seed (`seed + block` modulo `2^32`) after each block softmax and recomputes the
same masks in backward. `context_parallel` cannot be combined with KV caches.
The current implementation is eager-only, first-order, contiguous equal-shard
attention; its per-block score tensor is `O(local_time^2)`. Masks are
built in Lua/tensor operations per block. It is verified by
`make test-cuda-context-parallel` on two and four ranks (set
`SNOWMOON_CP_RANKS=4` and expose four devices), including scope, user-mask, and
document-mask cases, Llama training gradient/update parity, and an 8192-token
tiny-model ring benchmark.
Production 128k fused ring kernels and zigzag/head-tail balancing remain future
work.

### Train the Shakespeare-char recipe

The six-layer example uses width 384, six heads, 256-character contexts,
tied token weights, and 20% dropout. It trains in float32 with an effective
batch of 64 and uses microbatches to control activation memory. The
full recipe runs for 5,000 updates and can evaluate 200 batches every 250
updates. The direct command defaults to one CPU update and one validation
batch. It expects the local Tiny Shakespeare corpus.

```sh
make luajit
sh examples/tiny_gpt/fetch_shakespeare.sh build/tiny-shakespeare.txt
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
"$runner" examples/tiny_gpt/shakespeare_char.lua --help
"$runner" examples/tiny_gpt/shakespeare_char.lua --device cuda --steps 32 \
  --microbatch 8 --validation-batches 2 --checkpoint build/shakespeare.chk
```

The pilot uses eight examples per microbatch and two validation batches.
Pass `--resume build/shakespeare.chk` and increase `--steps` to continue to
a new total. Pass `--checkpoint` to save subsequent progress. Use
`--overwrite` if you intentionally save back to the resume path. Keep the
corpus, device, and microbatch size fixed for exact replay. Use
`--checkpoint-every` for the save interval and `--best-checkpoint` with a
separate path to track the best validation loss.

Use `--init-from build/shakespeare.chk` to reuse its weights for a new run.
The example starts at update zero with a fresh optimizer, data cursor, and
dropout RNG. A Shakespeare training checkpoint must use the same character
vocabulary as the new corpus. `--init-from` also accepts a Safetensors file or shard index.
When using a portable weights file, use the character-to-token mapping that
was used for training.

The original positional Shakespeare command continues to serve the benchmark
launchers.

On Ampere or newer, set `SNOWMOON_CHAR_ATTENTION=tiled` and
`SNOWMOON_CHAR_MATMUL=bfloat16` to train this recipe with native tiled
attention. Validation uses the eager FP32 path. Resume with the same
attention setting so the checkpoint recipe matches.

Use `--remat gelu` for selective GELU projection replay or `--remat auto`
for the size-based policy. The default is `--remat off`. If you resume a
saved run, keep its remat mode.

See the [six-layer benchmark](../benchmarks/shakespeare_char/README.md) for the
matched LibTorch run, GPU profiling commands, and acceptance criteria.

### Train a keyword spotter

The Speech Commands v0.02 example trains a temporal Conv1d classifier on
one-second clips. It builds log-mel features on the CPU once and keeps the
archives, WAVs, and features under `build/speech-commands/`. Each split writes
a `<split>.manifest.json` pinning ordered relative source paths, source and
feature-file fingerprints, record counts, label order, and the log-mel recipe.
Preparation writes the feature files under content-specific names and replaces
the manifest after every file is ready. Use `make kws-features` to rebuild
earlier cache formats. Readers verify the feature files before iteration.
Older files can remain in the cache directory until no active run needs them.
KWS checkpoints use the named Snowmoon component format
(model, AdamW optimizer, step, feature/data identity, and Park–Miller sampler
state), support `--resume`/`--checkpoint`/`--overwrite` with exact
fresh-process resume parity, and still read published legacy weights-only
checkpoints (fresh optimizer, sampler reconstructed from step). Exact resume
from an earlier named checkpoint requires the cache format and runner that
produced its feature identity. `--logits-out`
writes `<path>.json` metadata with model identity, split, feature identity,
class/clip counts, and logits layout; CPU/GPU replay requires matching metadata
before comparing logits.

```sh
make kws-features
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
"$runner" examples/kws/kws.lua --help
"$runner" examples/kws/kws.lua --device cpu --steps 1
"$runner" examples/kws/kws.lua --device cuda --steps 128
```

Training uses class-balanced sampling. Validation reports top-1 and mean
per-class accuracy. Run a fixed training recipe with `--eval-split test` to
score all 4,890 official test clips against the published 88.2% top-1
baseline. [Speech Commands evaluation protocol](https://arxiv.org/html/1804.03209#S7.SS1)

Use `--checkpoint` for named recoverable training state, `--resume` for named
state or published legacy weights, and `--logits-out` for the ordered
evaluation logits plus the `.json` metadata sidecar required by CPU/GPU replay.
`make kws` is the checkout shortcut and accepts the existing `KWS_DEVICE`,
`KWS_STEPS`, and `KWS_EVAL` overrides.

On macOS, compatible CPU matrix products use Apple Accelerate automatically.
Set `SNOWMOON_OPENBLAS` to the path of a shared OpenBLAS library with
32-bit BLAS integers to select that library on macOS or Linux. The Modal
launcher accepts `--plan-kws`, `--prepare-kws`, and `--run-kws`. The
90-second GPU pilot runs the CUDA tests and a short validation run after
CPU feature preparation finishes. Reuse the image ID printed by
`--prepare-kws` or `--run-kws` for the official test benchmark.

```sh
node examples/modal_cuda.cjs --run-kws-benchmark "$IMAGE_ID"
```

The benchmark trains for 3,072 steps on one L4, evaluates the official test
set, and caps the sandbox lifetime at 120 seconds. The verified run reached
88.69% top-1 accuracy (4,337 of 4,890 clips) in 52 seconds of training and
evaluation.

### Train and evaluate speech recognition

The speech example trains a temporal convolution and framewise classifier
with character CTC on Libri-Light's one-hour LibriSpeech subset. It uses
greedy decoding and reports word error rate over the complete official
`test-clean` split. [Libri-Light training data](https://github.com/facebookresearch/libri-light/blob/main/data_preparation/README.md#2-get-the-limited-supervision-train-data) · [LibriSpeech test data](https://www.openslr.org/12/)

```sh
make asr-features
make asr-train
make asr-evaluate
```

Feature preparation uses FFmpeg to decode FLAC and LuaJIT to compute
normalized log-mel features. The archives, feature caches, and checkpoint
live under `build/librispeech/`. Training defaults to 512 updates and writes
`asr-1h.weights`. Set `ASR_STEPS` to change the run length. Set
`SNOWMOON_OPENBLAS` to the path to OpenBLAS for faster CPU matrix products.
`ASR_DEVICE=cuda` selects CUDA for the encoder. CTC alignment and greedy
decoding run on the host by default.

To use the optional C aligner on macOS or Linux, build it with
`make ctc-native` and set `SNOWMOON_CTC_LIB` to the absolute path to
`build/libsnowmoon_ctc.so` when running Snowmoon. LuaJIT loads the library
through FFI. The default installation uses the Lua aligner.
Set `SNOWMOON_CTC_THREADS` to a worker count such as `4` to align independent
utterances concurrently with the native library. The default is one worker.
This also applies to CUDA training, where CTC runs on the host.
For opt-in device alignment, run `SNOWMOON_CTC_CUDA=1 ASR_DEVICE=cuda make asr-train`.
The CUDA path uses NVRTC and keeps logits and logit gradients on the device.
Add `SNOWMOON_CTC_CUDA_SPLIT=1` to compute the forward and reverse trellises in
parallel during training. This uses a second trellis on the GPU.
Add `SNOWMOON_CTC_CUDA_PACKED=1` to try storing only the reachable state range
and its guard entries for each trellis row. Packing is experimental. See the
[LibriSpeech replay results](../benchmarks/asr/README.md#pack-the-reachable-cuda-ctc-states)
for the memory and throughput trade-off.

Set `ASR_RESUME` to a training checkpoint and `ASR_STEPS` to the new total
step count. Older speech weight files still load for evaluation. Set
`ASR_VALIDATION_CACHE` to a speaker-disjoint development feature cache to
report CTC loss and WER before and after training and every
`SNOWMOON_ASR_VALIDATE_EVERY` updates (default `128`). Reserve the official
`test-clean` split for final evaluation.
Optional environment settings pin training identity: `SNOWMOON_ASR_LR`
(default `0.001`), `SNOWMOON_ASR_CLIP` (default `0`, disabled),
`SNOWMOON_ASR_SCHEDULE=constant|warmup_cosine`,
`SNOWMOON_ASR_WARMUP`, `SNOWMOON_ASR_DECAY_STEPS`, and
`SNOWMOON_ASR_MIN_LR`. `SNOWMOON_ASR_SEED` sets the batch shuffle seed
(default `10213`) and must match on resume. `SNOWMOON_ASR_LOG_EVERY` sets
the training log interval (default `50`). Set `SNOWMOON_ASR_ACCUM` to the number of microbatches
per optimizer update. New accumulated runs weight each microbatch by its
utterance count, including the shorter final batch of an epoch. Resumed
checkpoints created with equal microbatch weighting retain that policy.

Set `SNOWMOON_ASR_BEST` to a separate checkpoint path and select the
lowest validation `wer`, `cer`, or `loss` with `SNOWMOON_ASR_BEST_METRIC`
(default `wer`). Set `SNOWMOON_ASR_BEST_MIN_DELTA` to the minimum decrease
that counts as an improvement. The default requires a strictly lower score.
On resume, selection continues from the saved score when the validation
cache, metric, minimum decrease, and decoder settings match. Use a fresh best
path when changing those settings or resuming from older artifacts that
lack selection metadata. Optional deterministic SpecAugment masking uses
`SNOWMOON_ASR_TIME_MASKS`, `SNOWMOON_ASR_FREQ_MASKS` (default `0`),
`SNOWMOON_ASR_TIME_WIDTH` (default `8`), `SNOWMOON_ASR_FREQ_WIDTH`
(default `4`), and `SNOWMOON_ASR_AUGMENT_SEED` (default `10213`). Masks
apply within valid utterance lengths. New accumulated runs derive the mask
draws from the microbatch position, and resume restores that position.

The 512-update CPU baseline scored 99.94% WER on all 2,620 test utterances.
Evaluation prints five reference and hypothesis pairs and reports WER, CER
including normalized spaces, mean decoded character count, and the blank
share of unpadded frames. `make asr-diagnose` compares a saved checkpoint
with a fresh model on the same speaker-disjoint development cache. Set
`ASR_TRAIN_CACHE`, `ASR_VALIDATION_CACHE`, and `ASR_CHECKPOINT` to the split
and weights used for the run. `make asr-overfit` trains a fixed batch of ten training
utterances and reports CTC loss and WER every 50 steps, up to
`ASR_OVERFIT_STEPS`. It reports the same transcript metrics and stops when
the batch reaches zero word and character errors.

`sm.nn.ctc_loss(logits, targets, lengths, blank)` takes float32 logits
shaped `[batch, time, classes]`, one array of one-based labels per sample,
and optional valid frame counts for padded batches. The blank defaults to
class 1. The loss averages the negative log likelihood across the batch,
dividing each sample's loss by its target length or one for an empty target.
Eager higher-order CTC transforms (`sm.jvp`, reverse-over-JVP, Hessian-vector
products) use a differentiable log-space trellis fallback with finite guards
for unreachable states; ordinary first-order and ONNX static-target paths keep
the alignment kernels/composition. `sm.nn.ctc_decode(logits, lengths, blank)`
returns greedy token sequences.
Pass `true` as the fourth argument to also receive a second array with the
number of blank frames for each sample.
`sm.data.word_errors(reference, hypothesis)` returns the edit count and
reference word count so callers can compute corpus-level WER.

## Comparison with PyTorch and JAX

Snowmoon matches the common eager training surface used by PyTorch and JAX
programs: dense tensors and views, broadcasting, reverse-mode autograd and
selected higher-order/forward-mode transforms, `vmap`, custom gradients and
operators, `Module` state management, convolution/pooling/normalization,
stacked and bidirectional recurrent layers, causal and bidirectional
attention, Transformer encoder/decoder layers, containers, and the fused
`nn.Transformer` wrapper, criterion
modules, losses, `einsum` contractions, linear solves and Cholesky
factorization, optimizers with parameter groups and schedules, factored Adafactor,
Shampoo, Muon, closure-based LBFGS, gradient clipping/accumulation, mixed precision, checkpointing, DLPack, ONNX
export, JIT replay, confusion matrices, ROC AUC, average precision,
BPE/WordPiece tokenization, and greedy/sampling/beam/beam-sampling/diverse-group/constrained token generation. `tests/models.lua`, `tests/hf_models.lua`, and the dedicated
layer tests exercise simple through composite training loops on CPU, and the
existing reference tests compare numerical gradients and full model
forward/backward results with LibTorch where available.

Important conventions when porting code:

- Indices, axes, and class labels are one-based. Image and sequence tensors
  are channels/last-axis oriented (`{batch, height, width, channels}` and
  `{batch, time, features}`), while convolution weights keep output-first
  shapes and recurrent cell weights match PyTorch's gate layout.
- Devices can be selected at construction time or migrated eagerly with
  `model:to("cuda")` before creating optimizers; random draws require an
  explicit `sm.random.generator` or immutable key; use `fold_in` for
  reproducible logical subkeys.
- Attention masks use 0 = allow and nonzero = block. Convert HuggingFace
  additive `-inf` or `1 = keep` masks with `mask:eq(0)` and equivalents.
- Optimizers use Snowmoon's documented defaults; save named state with
  `sm.checkpoint` and validate tensor names, shapes, and dtypes on load.
- `sm.jit` is a replay compiler over eager operations, not a Python-level
  source translator. Keep Lua control flow driven by shapes or static values
  and use `sm.where` for tensor-driven choices.
- Snowmoon bundles BPE/WordPiece tokenizers (`sm.tokenizer`), GPT-2/BERT
  file/directory loading with added-token metadata, deterministic
  BPE/WordPiece training, batch padding/truncation/mask/type-ID/tensor encoding,
  SentencePiece UNIGRAM/BPE/WORD/CHAR `.model` loading/encoding/decoding/normalization/byte fallback,
  and `sm.generation.generate` for greedy, sampling, beam search, stochastic
  beam sampling, diverse group beam search, and constrained beam search with
  bad-word bans, forced tokens/prefix masking, weighted repetition penalties,
  logits processors, stopping criteria, EOS/padding, scores, and KV-cache
  callbacks; SentencePiece `.model`/`.vocab` output,
  `tokenizer.json` pipelines, custom WordPiece prefix/suffix and TF-Text
  threshold trainers, arbitrary grammar/structured-output constraints,
  contrastive or assisted generation, and dataset hub integrations are not
  bundled.

Deliberate gaps still worth knowing when choosing Snowmoon for a new project:
`sm.einsum` covers floating named-index contractions but complex tensors and
complex einsum are not supported; `sm.linalg` provides `eye`, `trace`, `diag`,
`outer`, `dot`, batched `cholesky`, `eigh`, `svd`, `qr`, and batched/2D
`solve`/`inv`/`det` with autograd and JIT replay, while complex linear algebra
is not bundled; a fused single-call encoder-decoder
`Transformer` wrapper is bundled for batch-first tensors and boolean/block
masks but does not accept unbatched 2D inputs, additive float masks, or
PyTorch's per-call `is_causal` hints; standard optimizers cover SGD, Adam,
AdamW, Adamax, NAdam, Adadelta, Adafactor, RMSprop, Adagrad, 2D Muon, plus
closure-based LBFGS, and classic single-device Shampoo; distributed/advanced
Shampoo variants (small-dim merging, SOAP/KL/spectral, iterate averaging,
packed factors, alternative root solvers), HuggingFace `AdafactorSchedule`/
half-precision casting, and `foreach` kernels are not bundled;
classification metrics cover accuracy/top-k, IoU, precision, recall, F1,
confusion matrices (raw or normalized), exact binary/multiclass one-vs-rest ROC
AUC with optional binary partial AUC, exact step average precision, exact
non-binned ROC and precision-recall curves, balanced accuracy (with adjusted
chance), binary/multiclass MCC, top-k precision/recall, and top-label
calibration error/ECE/MCE/RMSE calibration, binary reliability curves
(uniform/quantile), classwise calibration error, perplexity, corpus BLEU, ROUGE,
weighted confusion matrices/classification metrics, weighted
ranking/standard/calibration metrics, multiclass OVO ROC AUC and OVR micro
averaging, per-class `classification_report`, multilabel indicator
accuracy/precision/recall/F1/IoU metrics, and threshold-binned ROC/PR curves;
weighted text metrics, averaged or classwise calibration curves, other
threshold-binned approximations, interpolated PR AUC, full Punkt model loading for ROUGE sentence splitting,
non-whitespace BLEU tokenizers, sparse multilabel indicators, subset accuracy,
classwise reliability curves, and other metric families are not bundled; distributed execution targets
data-parallel/sharded single-host training rather than multi-node
tensor/pipeline parallelism; and text generation does not include arbitrary
grammar/structured-output constraints, contrastive/assisted decoding,
beam-search streaming or multi-GPU
synchronized generation (greedy/sampling `streamer` `put`/`end` callbacks and
`row_stopping_criteria` are supported). These are documented scope
choices and
candidates for follow-up work, not silent failures. New layers and helpers
such as `TransformerEncoderLayer`/`TransformerEncoder`,
`TransformerDecoderLayer`/`TransformerDecoder`/`Transformer`, stacked/bidirectional LSTM and
GRU, coupled `Adam`/`AdamW`, `Adamax`, `NAdam`, `Adadelta`, closure-based
`LBFGS`, criterion modules, `ModuleList`, `Module:to`, activation
modules, `sm.optim.Adafactor`, `sm.einsum`, `sm.linalg`, `clamp`, shape views,
`sm.tokenizer`, `sm.generation.generate`, `sm.nn.Transformer`, and the new
confusion/ranking/standard classification and calibration metrics are covered
by tests in `make test-ml`.

## Apple Metal

On an Apple silicon Mac, select `device = "metal"` for FP32 training with
supported operations. An installed macOS LuaRock includes the native bridge.
`sm.metal.is_available()` checks whether the bridge can open a GPU.

```lua
local sm = require("snowmoon")
local available, reason = sm.metal.is_available()
assert(available, reason)
local x = sm.tensor({ 2, 3 }, nil, { device = "metal", requires_grad = true })
local loss = (x * x):sum()
loss:backward()
print(x.grad:get(2))
```

The verified training path includes Linear, ReLU, indexed cross-entropy,
and AdamW. Supported tensor operations include FP32 elementwise math,
matmul, views, reductions, and transfers. Use `to("cpu")` for work that
needs operations or dtypes outside the Metal subset. CPU reads wait for
pending GPU work. Use `sm.metal.synchronize()` before stopping a timer
and `sm.metal.stats()` to inspect the driver's memory footprint.

From the checkout, run `MTL_DEBUG_LAYER=1 make test-metal` to build the
bridge and run the GPU suite with Metal API Validation. See the
[Metal validation notes](../DESIGN.md#metal-runtime-validation) for
the memory budget and MNIST results.

## AMD ROCm preview

The ROCm implementation selects the first GPU visible to HIP on x86-64
Linux. It loads HIP, HIPRTC, and rocBLAS from the system loader. Set
`SNOWMOON_ROCM_LIB_DIR` to the directory containing all three libraries
when they are outside the loader's search path.

Use `device = "rocm"` for tensors. `sm.rocm.is_available()` checks the
runtime and libraries, `sm.rocm.info()` reports the GPU and HIP runtime
version, and `sm.rocm.synchronize()` waits for queued work.

The preview implements FP32 tensor arithmetic, reductions, matmul, and
indexed cross-entropy for a Linear and ReLU classifier with AdamW. It uses
integer tensors for labels and exposes FP32 training through the ordinary
Snowmoon APIs. Hardware validation is pending.

```sh
make test-rocm
make test-rocm-compile ROCM_ARCH=gfx942
sh examples/mnist/fetch_mnist.sh
make test-rocm-mnist
```

`test-rocm` needs a supported AMD GPU. The compile check needs HIPRTC
and AMD's device libraries. It compiles for the named architecture
without opening a GPU.

`test-rocm-mnist` runs the device suite before training LeNet-300-100 for
one epoch on ROCm and CPU. Both runs use the same seed and evaluate all
10,000 test examples. The limits are 0.01 for test loss and 0.30 percentage
points for accuracy. GNU `timeout` allows 60 seconds for device parity
and 180 seconds per training run. Set `MNIST_DATA` to use a different
dataset directory. On a slow host, set `SNOWMOON_OPENBLAS` to the path
of a shared OpenBLAS library to speed up the single-threaded CPU reference.

## CUDA verification

On a Linux machine with an NVIDIA GPU of compute capability 7.5 or newer, a compatible driver,
and CUDA 12.x or 13.x libraries, run `make test-cuda`. Snowmoon selects the
newest complete set of CUDA runtime, NVRTC, and cuBLAS libraries supported
by the driver. To select a specific installation with the launcher, use
`snowmoon doctor --cuda-lib-dir DIR --require-cuda`. The CUDA suite runs the same op and
autograd suites on CUDA and checks host transfers, pointwise fusion, and
allocator accounting.
NVRTC selects a target for the active GPU. Bfloat16 matmul uses the CUDA
fallback kernel on Turing and can use cuBLAS on Ampere and newer cards.
`make test-cuda-compile` checks that NVRTC can compile the kernels on a Linux
CPU machine with CUDA 12.x or 13.x NVRTC installed.

Context-parallel attention validates rank-local arguments before any ring or
all-gather work and exchanges a validation status first, so one rank's invalid
options or tensor arguments fail every rank explicitly instead of hanging in
collectives. Sharded modules provide `global_state_dict()` and accept that
global format in `prepare_load_state_dict`/`load_state_dict`, gathering full
state with deterministic all-gather and slicing rank-local shards for a new
sharded replica; per-rank `state_dict()` checkpoints retain their strict
rank/world-size checks.

For replicated training, see [CUDA data parallel training](../DESIGN.md#cuda-data-parallel-training).
For rank-local weights, gradients, and optimizer state, see [CUDA sharded training](../DESIGN.md#cuda-sharded-training).
Run `make test-cuda-distributed` on Linux with two visible NVIDIA GPUs and
NCCL 2.19 or newer. The suite compares replicated and sharded AdamW updates
with single-GPU references, checks sharded checkpoint restore, and measures
live bytes held by each rank between updates. With unequal active targets per
rank, `replica:sync_gradients()` averages rank gradients, so scale each rank's
local mean loss by `world_size * local_active_denominator / global_denominator`
(or accumulate unnormalized numerator losses and scale after synchronization);
a rank with zero active targets still participates in the same collectives, and
an all-masked update skips without changing parameters by common agreement.

For causal attention with head width 64, set `tiled_attention = true` in
the options passed to `sm.nn.Attention`. CUDA BF16 Tensor Cores handle the
tiled training path on Ampere and newer. Use a probability and a seed for
attention dropout. Inference under `sm.no_grad`, JIT capture, and custom
dropout functions use eager attention.

```lua
local sm = require("snowmoon")
local available, reason = sm.cuda.is_available()
assert(available, reason)
local x = sm.tensor({1, 2, 3}, nil, {device = "cuda"})
print((x * 2):to("cpu"):get(3)) -- 6
print(sm.memory.stats().allocated_bytes)
```

`to(device)` copies tensor values and keeps the gradient path across the
transfer. `sm.memory.stats()` reports allocated, cached, and reserved CUDA
bytes, peak allocated and reserved bytes, and allocation-pressure retries.
`requested_bytes` counts bytes in outstanding requests before block-size
rounding, and `peak_requested_bytes` records its high-water mark.
The difference between current allocated and requested bytes is the rounding
overhead. Reserved bytes include cached free blocks.

```lua
sm.memory.set_limit(12 * 2^30) -- Optional 12 GiB cap on Snowmoon's CUDA pool
local report = sm.memory.snapshot()
print(report.pool.reserved_bytes, report.device.free_bytes)
sm.memory.set_limit(nil) -- Remove the cap
```

The cap includes live allocations, rounding, and cached blocks. Lowering
it trims unused blocks as needed and raises an error if live allocations
cannot fit. CUDA context memory, cuBLAS workspaces, and other allocations
outside Snowmoon's pool are accounted for separately by the driver.
`snapshot()` reports pool counters, cached and live block counts by size,
and device-wide available and total bytes. `stats()` reads the pool
counters without a driver query. Both report cache hits, device allocations
and frees, bytes returned to the driver, pressure collections and retries,
and requests rejected by the pool cap.

Snowmoon reuses compatible cached blocks before requesting device memory.
On a miss, it estimates headroom from a driver sample refreshed after
256 MiB of pool growth or shrinkage. If the request would exceed that
estimate or the pool cap, Snowmoon collects Lua garbage, checks for a
matching block again, and trims cached blocks as needed. The driver may
still reject an allocation, in which case Snowmoon can reclaim and retry.

`sm.memory.empty_cache()` synchronizes CUDA and returns cached blocks to
the driver. Each block backs one allocation, so a live view keeps its
entire backing block allocated. Live bytes, peak values, and the
retry count are preserved. The call is a no-op before CUDA allocation.
For manual cleanup, complete the model's `sm.memory.scope(...)` before
trimming, or run `collectgarbage("collect")` twice after dropping its Lua
references so weak tensor entries and their backing storage are collected.

### Modal one-shot check

`node examples/modal_cuda.cjs --plan` builds the local test bundle and runs the
CPU tests. It needs no Modal credentials. For the remote steps, use Node 22+
and a configured [Modal SDK profile](https://modal.com/docs/sdk/js/latest#configuration).
Set `MODAL_PROFILE=default` to select a profile named `[default]` explicitly.
`--verify-clean IMAGE_ID` uses the prepared image's toolchain to rebuild
the pinned LuaJIT in a fresh source tree, run the CPU and CUDA suites,
and run the quickstart with only the library on the module path.

```sh
node examples/modal_cuda.cjs --plan
npm install --no-save --prefix build/modal modal@0.12.0
node examples/modal_cuda.cjs --prepare
```

`--prepare` builds the CUDA 12.6.3 image on CPU, builds the pinned LuaJIT,
and runs the CPU tests and NVRTC compile check in that image. When ready to
allocate a GPU, `node examples/modal_cuda.cjs --run` reuses the prepared image
and starts one L4 sandbox. The test command has a 75-second timeout and the
sandbox has a 90-second maximum lifetime. The sandbox exits with the suite,
and the launcher terminates it if the invocation is interrupted.
Pass a prepared image ID to `node examples/modal_cuda.cjs --verify-cuda "$IMAGE_ID"`
to run the current source bundle with that image's existing LuaJIT and CUDA
libraries.


Tensor movement composites `sm.roll`, `sm.flip`, `sm.index_select`,
`sm.repeat_interleave`, and `sm.meshgrid` (plus Tensor methods) are implemented
over slice/concat/reshape/expand/gather with NumPy-reference fixtures and
CPU/CUDA/JIT/gradient coverage.


`sm.multinomial` aliases categorical sampling, and `sm.allclose`/`sm.testing.allclose`
compare tensors with `rtol`/`atol` tolerances. Text metrics include `sm.metrics.exact_match`, `word_error_rate`, and
`character_error_rate` (`wer`/`cer` aliases) streaming accumulators;
classification metrics include `specificity`, `negative_predictive_value`,
`false_positive_rate`, `false_negative_rate`, and aliases `top_k_accuracy_score`,
`accuracy_score`, `precision_score`, `sensitivity`, `tpr`, `specificity_score`,
`npv`, `fpr`, `fnr`, `ppv`, `tnr`,
`recall_score`, `f1_score`, `iou_score`, `balanced_accuracy_score`,
`roc_auc_score`, and `average_precision_score` and
`sm.nn.LogSumExp` provides an axis-selectable log-sum-exp module. Top-level linear-algebra aliases
include `sm.qr`, `sm.cholesky`, `sm.solve`, `sm.inv`, `sm.det`, `sm.pinv`,
`sm.svd`, `sm.eigh`, `sm.lstsq`, `sm.matrix_rank`, `sm.cond`, `sm.svdvals`, `sm.eigvalsh`, `sm.orth`, `sm.matrix_power`, `sm.matrix_exp`,
`sm.matrix_norm`, `sm.vector_norm`, `sm.cholesky_solve`, `sm.solve_triangular`,
`sm.cholesky_inverse`, `sm.slogdet`, `sm.vander`, `sm.polar`, `sm.tensorinv`,
`sm.multi_dot`, `sm.diagonal`, and `sm.diagflat`.


Logical helpers `sm.logical_not`, `sm.logical_and`, `sm.logical_or`,
`sm.logical_xor` return boolean tensors; `sm.isclose` compares tensors with
tolerances and optional NaN equality. Reduction aliases `sm.amax`/`sm.amin`
mirror `sm.max`/`sm.min`; text metric aliases include `bleu_score`,
`rouge_score`, and `perplexity_score`.


Reduction helpers include `sm.var_mean`/`sm.std_mean`/`sm.aminmax` and
comparison aliases `sm.greater`/`sm.greater_equal`/`sm.less`/`sm.less_equal`.


Tensor method bindings are available for `masked_fill`, `isclose`, `sign`,
`nan_to_num`, logical operations, and `isposinf`/`isneginf`.


Tensor method bindings also cover `addcmul`/`addcdiv`/`lerp`/`hypot`/
`logaddexp2`, NaN reductions, `tile`/`unbind`/`movedim`/`swapaxes`/`diff`.


Tensor methods mirror algebraic helpers: `diag`, `trace`, `outer`, `dot`,
`cross`, `diag_embed`, `diagonal`, `diagflat`, `matrix_norm`, `vector_norm`,
`det`, `inv`, `solve`, `cholesky`, `qr`, `pinv`, `lstsq`, `matrix_rank`, `cond`,
and `slogdet`.


Tensor methods also include `clamp_min`/`clamp_max`/`clip_min`/`clip_max`,
`reciprocal`, `log2`, `log10`, `count_nonzero`, and `normalize`; `sm.normalize`
is the top-level normalization alias.


Tensor linear-algebra methods also include `tensorinv`, `matrix_power`,
`matrix_exp`, `polar`, `vander`, `solve_triangular`, `cholesky_solve`,
`cholesky_inverse`, `svd`, and `eigh`.


Additional aliases include `sm.equal`/`sm.not_equal`, `sm.multiply`/`sm.subtract`,
and Tensor methods `aminmax`/`var_mean`/`std_mean`/`svdvals`/`eigvalsh`/`orth`.


Additional aliases: `sm.negative`, `sm.divide`/`true_divide`, `sm.power`,
`sm.absolute`, `Tensor:allclose`; checkpoint `save_config`/`load_config`/
`tensor_shape`; `ModuleDict:swap`.


Additional aliases: `sm.argwhere`/`Tensor:argwhere` for coordinates, `sm.concatenate`,
and `_score`/TPR/TNR metric aliases.


Metrics include `fbeta`/`fbeta_score`, `false_discovery_rate`/`fdr`/`fdr_score`,
and `false_omission_rate`/`fom`. `sm.data.pad_sequence` supports
`pad_to_multiple_of`; `sm.vstack`/`sm.hstack` provide stacking aliases.


Added `sm.cummax`/`sm.cummin` (with Tensor methods), `ConvTranspose3d`,
`sm.nn.conv_transpose3d`, `Unfold2d`/`Fold2d`, and functional
`sm.nn.unfold2d`/`fold2d`.


Added `sm.addmm`/`sm.addmv`/`sm.addbmm`, `sm.cdist`, and `sm.tensordot`
with matching Tensor methods and BF16 fallback.


Added `masked_scatter`, `bucketize`, `addr`, `kron`, and `logit` with
matching Tensor methods, BF16 handling, and gradients where supported.


Added `sm.floor`, `sm.ceil`, `sm.trunc`, `sm.round` (half-to-even), and
`sm.remainder` with Tensor methods, BF16 fallback, and gradients.


Added `fmod`, `frac`, `rot90`, `tril_indices`, `triu_indices`,
`cartesian_prod`, and `block_diag` with Tensor methods where applicable.


Added `deg2rad`, `rad2deg`, `xlogy`, `heaviside`, and `copysign` with
Tensor methods, BF16 fallback, and gradients.


Added `sm.prod`/`Tensor:prod`, `CircularPad1d/2d/3d` and functional
circular padding, `nn.CTCLoss`, and `sm.randperm`.


Added `floor_divide`, `trunc_divide`, `norm`, `nanprod`, and `nanargmax`
with matching Tensor methods and BF16 fallback.


Added `nanargmin`, `narrow`, `view_as`, `reshape_as`, and `expand_as` with
Tensor method bindings.


Added `element_size`, `storage_offset`, `nbytes`, `fill_`, and `zero_` with
Tensor method bindings.


Added in-place `nan_to_num_`, `clamp_`, `remainder_`, and `fmod_` plus
Tensor methods, and the streaming `metrics.cohen_kappa`/`cohen_kappa_score`
agreement metric.


Added `data.take_while`/`data.drop_while`, `isin`, `row_stack`,
`column_stack`, `nn.pad`, and `atleast_1d`/`atleast_2d` Tensor helpers.


Added Tensor method aliases `isin`, `amin`, `amax`, `absolute`, `multiply`,
`subtract`, `divide`, `true_divide`, `negative`, and `power`.


Added Tensor comparison aliases, `rcp`, `broadcast_to`, and `cat`/
`concatenate` methods.


Added `typical_p` typical sampling to `sm.sample_token`, `sm.generation.generate`,
and both generation CLIs, plus metadata Tensor predicate methods.


Added Tensor metadata/bernoulli methods and in-place `clamp_min_`/`clamp_max_`
operations; BF16 `clamp` now promotes to FP32 and rounds back.


Added in-place `masked_fill_`, `masked_scatter_`, `logical_not_`, `square_`,
and `rsqrt_` operations and BF16 fallback for `square`/`rsqrt`.


Added `sm.sin`, `sm.cos`, `sm.tan`, `sm.asin`, and `sm.acos` with Tensor methods;
CPU verified, CUDA elementwise code implemented (L4 probe blocked by expired Modal token).


Added `sm.atan`, `sm.sinh`, `sm.cosh`, `sm.asinh`, and `sm.acosh` with Tensor
methods and in-place variants; CPU verified, CUDA probe still blocked by expired Modal auth.


Added `atan2`, `erfc`, `cbrt`, `exp2`, and `sinc` with Tensor methods and
in-place variants; CPU verified, CUDA probe remains blocked by expired Modal auth.


Added `median`, `kthvalue`, `trapezoid`, `cumulative_trapezoid` with Tensor
methods, and `data.collect`/`data.count` sinks.


Added `unflatten`, `take`, `atanh`, and `nn.Unfold`/`nn.Fold` plus
`nn.unfold`/`nn.fold` aliases.


Added in-place rounding operations `floor_`, `ceil_`, `trunc_`, `round_`, and
`frac_` with Tensor methods.


Added in-place `log2_`, `log10_`, `reciprocal_`, `deg2rad_`, and `rad2deg_`
operations with Tensor methods.


Added in-place `copysign_`, `heaviside_`, `xlogy_`, `logical_and_`, and
`logical_or_` operations with Tensor methods.


Added in-place `logical_xor_`, `hypot_`, `lerp_`, `addcmul_`, and `addcdiv_`
operations with Tensor methods; `hypot` gained BF16 fallback.


CUDA verification for trig/math ops (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
`sinh`, `cosh`, `asinh`, `acosh`, `atanh`, `atan2`, `erfc`, `cbrt`, `exp2`,
`sinc`) passed on NVIDIA L4 / driver 620.70.10 after Modal token renewal.


Full CPU checkpoint passed (`make test-ml`, `make test-rock`, docs); CUDA math
ops verified on L4/driver 620.70.10 after Modal token renewal; release suite
(`make test-release RELEASE_DEVICE=cpu`) passed.


Added `index_add`, `index_add_`, `index_copy`, `index_copy_`, and `index_fill`
operations plus Tensor methods.


Added in-place `index_fill_`, `sign_`, `normalize_`, `tril_`, and `triu_`
operations plus Tensor methods.


Added `min_p` minimum relative probability filtering to `sm.sample_token`,
`sm.generation.generate`, and beam sampling warpers.


Added `typical_p` support to stochastic beam sampling (previously rejected).


Added streaming `brier_score`/`brier_score_loss` and `log_loss`/`log_loss_score`
probabilistic metrics.


Added `atleast_3d`, `itemsize`, `is_same_size`, and NaN-ignoring `fmax`/`fmin`
(plus in-place variants) with Tensor methods.


Added streaming regression metrics `mean_absolute_error`/`mae`,
`mean_squared_error`/`mse`, `root_mean_squared_error`/`rmse`, `r2_score`/`r2`,
and `mean_absolute_percentage_error`/`mape`.


Added extended regression metrics `explained_variance_score`/`evs`,
`median_absolute_error`/`medae`, `mean_squared_log_error`/`msle`,
`root_mean_squared_log_error`/`rmsle`, and `max_error`/`maxerr`.


Added `inner`, `ger`, `mm`, `mv`, and `bmm` operations with Tensor methods.


Second full CPU/release checkpoint passed after batches 81–89 (`make test-ml`,
`make test-rock`, docs checks, `make test-release RELEASE_DEVICE=cpu`).


Added transform-composability and saved-version tests for trig/math and
fmax/fmin operations (JVP, higher-order, JIT replay, vmap).


Added top-level activation exports `relu`, `leaky_relu`, `elu`, `selu`,
`gelu`, `silu`, `swish`, `mish`, `hardswish`, `softsign` and Tensor methods.


Added top-level activation exports and Tensor methods for `hardsigmoid`,
`hardtanh`, `tanhshrink`, `log_sigmoid`, `threshold`, `softshrink`,
`hardshrink`, `relu6`, `celu`, and `softmin`.


Added top-level `softmax`, `log_softmax`, `glu`, `swiglu`, and `prelu`
exports and Tensor methods, plus BF16 fallback for `log_softmax`.


Added top-level `layer_norm`, `group_norm`, `instance_norm`, `rms_norm`, and
`local_response_norm` exports and Tensor methods.


Exposed the PyTorch-style `sm.nn.functional` namespace with all functional
helpers.


Expanded `sm.nn.functional` with loss functions, dropout, softmax/log_softmax,
and activation helpers in addition to the existing 33 helpers.


Added `sm.nn.pairwise_distance`/`Tensor:pairwise_distance` and completed more
`sm.nn.functional` entries: `embedding_bag`, `cosine_similarity`,
`cosine_embedding_loss`, `triplet_margin_loss`, `multi_margin_loss`,
`scaled_dot_product_attention`, `pixel_shuffle`, `pixel_unshuffle`, and
`pairwise_distance`.


Added top-level `dropout`, `channel_shuffle`, `pixel_shuffle`,
`pixel_unshuffle`, `cosine_similarity`, `cosine_embedding_loss`,
`triplet_margin_loss`, `multi_margin_loss`, `scaled_dot_product_attention`,
and `embedding_bag` exports plus Tensor methods.


Third full CPU/release checkpoint passed after batches 90–98 (`make test-ml`,
`make test-rock`, docs checks, `make test-release RELEASE_DEVICE=cpu`).


Added classification error-rate aliases `hamming_loss`, `hamming_error`,
`error_rate`, `misclassification_rate`, and `zero_one_loss`.


Extended `hamming_loss` to dispatch to multi-label indicators/probabilities via
`num_labels`, with `multilabel_hamming` alias.


Added `sm.nn.one_hot`/`sm.nn.cdist` and functional `one_hot`/`cdist`, plus
`dice`/`jaccard` metric aliases.


Expanded `sm.nn.functional` with `group_norm`, `instance_norm`, `rms_norm`,
`channel_shuffle`, and `dropout1d`/`dropout2d`/`dropout3d`.


Added `RReLU` module/functional/top-level/Tensor method with deterministic
seeded training slopes and evaluation averaging.


Fourth full CPU/release checkpoint passed after batches 99–103 (`make test-ml`,
`make test-rock`, docs checks, `make test-release RELEASE_DEVICE=cpu`).


Added top-level `dropout1d`/`dropout2d`/`dropout3d`, flattened `sm.nn.*`
aliases, and Tensor methods.


Expanded `sm.nn.functional` with `resize2d`, `rope`, `rope_tables`,
`gelu_linear`, `relu_linear`, `silu_linear`, `ctc_decode`, `quantize_linear`,
and `count_parameters`.


Added `sm.optim.schedules.warmup_stable_decay` with linear, cosine, and sqrt
decay phases.


Fifth full CPU/release checkpoint passed after batches 104–106.


Added top-level `gelu_linear`, `relu_linear`, `silu_linear`, `resize2d`,
`rope`, `rope_tables`, `ctc_decode`, `quantize_linear`, `count_parameters`,
and `Tensor:resize2d`.


Added `sm.metrics.precision_recall_fscore_support` with per-class arrays,
micro/macro/weighted summaries, label selection, logits, and masks/weights.


Added `sm.linalg.cg`/`sm.cg`/`Tensor:cg` eager symmetric positive-definite
conjugate gradient solver with iterations/residual reporting. Batched matrices,
broadcast vector/matrix right-hand sides, shared warm starts, and per-system
Jacobi/callable preconditioning are supported with maximum iteration/residual
reporting.


Added optimizer `register_step_pre_hook`/`register_step_post_hook` with
removable handles and step context.


Sixth full CPU/release checkpoint passed after batches 107–110.


Added optimizer `state_dict`/`load_state_dict` pre/post hooks with removable
handles.


Added `data.first`, `data.each`, and `data.reduce` streaming sinks.


Added `batch_norm` to `sm.nn.functional`/`sm.nn`/top-level with eval/training
parity, running-stat updates, BF16, and validation.


Seventh full CPU/release checkpoint passed after batches 111–113.


CUDA L4 probe passed for `linalg.cg`, functional `batch_norm`, `RReLU`, and
functional `dropout2d` (NVIDIA L4 / driver 620.70.10).


Extended ONNX lowering with trig/inverse/hyperbolic ops, erfc (Erf+Sub), and
exp2 (Pow).


Extended ONNX lowerings with NaN-aware `fmax`/`fmin` using `IsNaN`, `Max`/`Min`, and `Where`.


Eighth full CPU/release checkpoint passed after batches 111–115.


Added optimizer `add_param_group` and `Tensor:batch_norm` method binding.


Added repeatable `--stop-string TEXT` to Llama/TinyStories generation CLIs with
decoded-stop truncation.


Batch 33 additions: `sm.linalg.bicgstab`/`sm.bicgstab`/`Tensor:bicgstab` eager
non-symmetric iterative solver; JSONL `skip_rows`; float64 gradient clipping and
zeroing (`sm.optim.*`) on CPU/CUDA; differentiable context-parallel
`attention_bias` gradients; ONNX `masked_scatter` lowering (114/114 externally
validated graphs); max/adaptive pooling JVP/higher-order and ceil-mode average
`pool2d` higher-order; ROUGE `split_summaries=true` and `ROUGE:bootstrap_ci`;
GPT-2 trainer `--precision float32|float64` with checkpoint precision pinning;
and `BertForSequenceClassification` HF adapter with persistence and classifier
parity.


Batch 39 additions: ONNX deterministic seeded/keyed dropout static-mask
lowerings; `encode_batch` overflowing windows/stride with one-based
`overflow_to_sample_mapping`; GPT-J decoder adapter, cached generation CLI,
and deterministic training/resume CLI with independent NumPy fixture;
QR-reusing direct CPU least-squares refinement; broadcast/shared-RHS direct CPU
right triangular solves; ONNX average pool3d `divisor_override` lowering;
CUDA graph `unfold3d`/`fold3d` support; and CPU `sm.memory.stats("cpu")`/
`snapshot("cpu")` accounting.

Batch 38 additions: direct CPU right-side `solve_triangular(left=false)`
substitution with one result allocation; activation-storage support for
`normalize`/`Normalize` and pixel shuffle/unshuffle/channel-shuffle; CUDA graph
support for 2D/3D max/avg/adaptive pooling kernels; CPU peak reset via
`sm.memory.reset_peak("cpu")`; DistilBERT sequence-classification training in
the BERT classifier CLI; Qwen2/Mistral KV-cache prefill/decode parity and
training/generation CLI integration; expanded externally validated ONNX
fixtures (126/126 graphs) for scan, movement, NaN transforms, and linalg
decompositions/solves/matrix functions; and per-example `sm.vmap` fallback for
automatic-scaling `linalg.matrix_exp`.

Batch 38 additions: direct CPU right-side `solve_triangular(left=false)`
substitution with one result allocation; activation-storage support for
`normalize`/`Normalize` and pixel shuffle/unshuffle/channel-shuffle; CUDA graph
support for 2D/3D max/avg/adaptive pooling kernels; CPU peak reset via
`sm.memory.reset_peak("cpu")`; DistilBERT sequence-classification training in
the BERT classifier CLI; Qwen2/Mistral KV-cache prefill/decode parity and
training/generation CLI integration; expanded externally validated ONNX
fixtures (126/126 graphs) for scan, movement, NaN transforms, and linalg
decompositions/solves/matrix functions; and per-example `sm.vmap` fallback for
automatic-scaling `linalg.matrix_exp`.

Batch 37 additions: sharded Safetensors `mmap = true` reads and mmap support in
`with_tensors`/`read_tensor`; one-allocation direct CPU upper/refined
`linalg.cholesky_solve`; JIT trace serialization for compiled modules with
read-only constants and captured immutable random keys; Qwen2/Mistral
config/projection-bias support in the Llama-family adapter with independent
NumPy fixtures; expanded ONNX conv1d/conv_transpose1d option parity and
constant triangular-index fixtures (121/121 externally validated graphs);
explicit positive-output validation for 1D pooling modules; and a deterministic
BERT sequence-classification training/resume CLI with checkpoint identity and
FP64 parity.

Batch 36 additions: linalg `matrix_rank`/`cond`/`matrix_norm(ord="nuc")` now
route through values-only `svdvals` when possible and export to ONNX; expanded
ONNX export fixtures for values-only linalg, reflection/replication/circular
padding, `masked_fill`, `outer`, and `meshgrid`; `sm.vmap` coverage tests for
gather/scatter/indexing/tile/normalize/layer_norm; JSONL nested dot-path
`fields` projection; DistilBERT encoder/sequence-classifier adapter; GPT-Neo
training/resume CLI; CPU tensor storage accounting in
`sm.diagnostics.memory("cpu")`; read-only zero-copy Safetensors `mmap = true`
reads; JIT trace serialization with `sm.jit_export`/`sm.jit_import`; and
widened/nonzero-byte-offset DLPack import coverage. External ONNX validation
passes 117/117 graphs.

Batch 35 additions: `MasterWeights` float64 master dtype option; autocast
activation storage for scaled dot-product attention; copied DLPack import
widening for signed/unsigned 8/16/32-bit integers; `BertForQuestionAnswering`
head with start/end logits; deterministic BERT MLM training CLI with
checkpoint identity and FP64 parity (plus float64 `cross_entropy` ignore-index
dtype fix); `ShardedModule:publish_global_checkpoint`/
`load_global_checkpoint`; `sm.vmap` support for `masked_scatter`; compiled
`sm.jit` coverage for Llama/GPT-Neo/BERT classifier/token/QA heads; and direct
CPU values-only `svdvals`/`eigvalsh` paths.

Batch 34 additions: context-parallel attention dropout (`dropout`/`seed`, with
deterministic ring block seeds and all-gather SDPA parity); sharded global
optimizer-state resharding (`global_optimizer_state_dict`/
`prepare_load_optimizer_state_dict`/`load_optimizer_state_dict`); GMRES
(`sm.linalg.gmres`/`sm.gmres`/`Tensor:gmres`); Llama next-token training CLI
with checkpoint identity and FP64 parity; `BertForTokenClassification` adapter;
CSV `columns` and JSONL `fields` projection; BatchNorm CUDA activation storage
under autocast; `GradScaler:step_with_grads`; profiling Lua-heap and CUDA
allocator memory snapshots; and explicit `layer_norm` remat policy mode.


Batch 44 additions: T5 encoder-decoder adapter with independent NumPy logits
fixture, cached generation CLI, and deterministic paired-TSV training/resume
CLI; WebDataset `.tar` shard source with PAX/GNU long-name parsing and
resumable content fingerprints; transactional model-directory publication
wrapping all adapter exporters; batched/broadcast preconditioned
`linalg.cg`; differentiable higher-order CTC trellis fallback (including
Hessian-vector products); six new externally validated ONNX fixtures covering
T5 forward, einsum, multi_dot/orth, 1D/adaptive pooling, and geometric padding
(140/140 graphs); CPU tensor storage counters in `profile_cuda`; and a
matched active-token packing-budget workload probe.


Batch 46 additions: GPT-NeoX causal adapter with independent NumPy fixture and
cached generation/training CLIs; batched and broadcast-right-hand-side
`linalg.bicgstab`/`linalg.gmres`; direct one-allocation CPU broadcast/shared-RHS
`linalg.lu_solve`; WebDataset brace-range/alternative shard expansion;
`attention` remat policy mode; expanded ONNX fixtures for tensorinv,
normalize, 1D geometric padding, and GPT-NeoX forward (143/143 externally
validated graphs); and CPU/CUDA DLPack native byte-offset, bool, read-only-copy,
and rank-limit coverage.

Batch 47 additions: BLOOM causal adapter with ALiBi attention, interleaved
fused QKV projections, tied/untied heads, padding masks, local KV cache,
compiled forwards, independent NumPy parity fixtures, cached generation CLI,
and deterministic training/resume CLI; zigzag context-parallel ring
partitioning (`partition = "zigzag"`, even local time, ring-only) with
`ContextParallel:partition()`, document-ID global reorder, causal/window/sink,
user-mask, bias-gradient, and dropout parity, plus automatic two-half Llama
RoPE positions; `sm.vmap` per-example fallback for random sampling and keyed
dropout; direct one-allocation CPU shared/broadcast-RHS left
`solve_triangular`; CUDA autocast activation storage for
`Embedding`/`EmbeddingBag`; per-call profile `events` and validated Chrome
Trace JSON via `sm.testing.profile_trace`/`sm.profile_trace`; WebDataset
`fields` projection with strict missing-field validation and fingerprint
identity; and multi-output `chunk`/`split`/`unbind` ONNX fixtures
(144/144 externally validated graphs).

Batch 48 additions: Falcon causal adapter with rotary/ALiBi attention,
multi-query/GQA/new-decoder QKV layouts, parallel/sequential blocks, optional
biases, exact-GELU MLP, tied/untied heads, padding masks, local KV cache,
compiled forwards, independent NumPy fixtures, cached generation CLI, and
deterministic training/resume CLI; all-gather zigzag context-parallel
partitioning with global-order gathers, full SDPA, local row selection, and
reordered reduce-scatter gradients (2/4-rank parity); `MasterWeights`
CPU offload via `device = "cpu"` with GradScaler/state restore parity;
`rms_norm` remat policy mode; CUDA activation-storage support for
RNN/GRU/LSTM/cells and bilinear outputs with FP32 internals/gradients;
streaming gzip WebDataset shards through system zlib; and ONNX fixtures for
`remainder`/`fmod`/`floor_divide`, inf/NaN transforms, `cumprod`/`diff`, and
`hypot` (148/148 externally validated graphs).

Batch 49 additions: ViT base/image-classification adapter with NCHW patch
projection mapping, pooler/classifier heads, dropout modes, compiled forwards,
persistence, and independent NumPy fixtures (plus ONNX export fixtures);
`MasterWeights:step` optimizer/GradScaler integration; CSV `types` parsing
with exact integer/dtype checks and fingerprint identity; direct CPU
broadcast/shared-RHS one-allocation `linalg.lstsq`; memory counter events in
`profile_trace`; byte-level BPE `tokenizer.json` loader with explicit
unsupported-component errors; ASR cache fingerprints and identity-pinned
training checkpoints with legacy weights reading; Stage4 zigzag context-parallel
benchmark support; refreshed backend feature matrix; and ONNX forward fixtures
for ViT, BLOOM, and Falcon rotary/ALiBi (153/153 externally validated graphs).

Batch 50 additions: matrix-free operator support for `sm.linalg.cg`,
`sm.linalg.bicgstab`, and `sm.linalg.gmres` (callable vector operator with
validated shape/dtype/device, single-vector/2D-RHS restriction, callable
preconditioners, and gradients); `sm.data.npy.read`/`sm.data.npy.write` for
little-endian NumPy arrays with dtype widening, scalar/empty shapes, strict
validation, and atomic overwrite semantics; BERT WordPiece `tokenizer.json`
loading (BertNormalizer, BertPreTokenizer, WordPiece decoder, standard
CLS/SEP TemplateProcessing, `kind="wordpiece"`, explicit unsupported errors);
real `EleutherAI/pythia-14m` GPT-NeoX checkpoint verification via
`SNOWMOON_PYTHIA14M_DIR` and an independent NumPy logit fixture; per-operation
mean/max timing and allocation statistics in `profile`/`profile_cuda` reports;
Stage4 context-parallel benchmark `SNOWMOON_CP_MODE=all_gather` support;
deterministic ASR training CLI identity resume/mismatch/diagnose regression
test; FP16 activation-storage support and fixes (FP32 matmul internals in
activation-only scopes, FP16 SiLU storage casting, wide internal SDPA arithmetic
under activation storage) with expanded CUDA FP16/BF16 tests; and validated
ONNX `median`/`quantile` fixtures (154/154 externally validated graphs).

Batch 64 additions: packing comparison benchmark/report completion with
cropped/padded/packed parity, counterbalanced execution order, matched-design
and complete held-out validation (`benchmarks/stage4/packing_scale_report.lua`
and release contract test); `softmax` built-in remat policy mode wrapping
eligible tracked CUDA `sm.nn.softmax`/`sm.nn.log_softmax` and tensor/module
wrappers; transparent gzip-compressed line sources with cursor/fingerprint
validation automatically composing with JSONL and CSV sources; zero-copy
read-only `mmap = true` `.npy` reads for aligned native arrays; lazy backing
growth for dense one-inference KV caches (`KVCache:allocated_capacity()`);
extended diverse TinyStories retrieval suite with separate dataset identity
and `SNOWMOON_RETRIEVAL_SUITE=extended`; ONNX masked/GQA/window-scaled SDPA
fixture (155/155 externally validated graphs); opt-in ASR learning-rate
scheduling/gradient clipping (`SNOWMOON_ASR_LR`, `SNOWMOON_ASR_CLIP`,
`SNOWMOON_ASR_SCHEDULE`, `SNOWMOON_ASR_WARMUP`, `SNOWMOON_ASR_DECAY_STEPS`,
`SNOWMOON_ASR_MIN_LR`) and best-validation checkpoint saving
(`SNOWMOON_ASR_BEST`) with identity pinning and deterministic CLI tests; and
fresh two-rank L4 context-parallel release sweep evidence across ring and
all-gather with contiguous and zigzag partitions at 1,024 and 2,048 tokens
including collective waits and allocator peaks.

Batch 65 additions: optional OpenBLAS LAPACK acceleration for CPU
`linalg.solve`/`inv`/`det`/`slogdet`, `cholesky`/`cholesky_solve`, and `qr`
(float32/float64 with Lua fallback); SDPA internal softmax routed through the
remat-aware `nn.softmax` wrapper; transparent gzip support for `sm.data.bytes`;
ONNX `tile` fixture (156/156 externally validated graphs); multi-seed
context-extension summary reporting with paired wins/losses and uncertainty
statistics; extracted sentence splitter module with abbreviation/initial/
dotted-acronym/ellipsis handling; deterministic optional ASR SpecAugment
time/frequency masks (`SNOWMOON_ASR_TIME_MASKS`/`FREQ_MASKS`, widths, seed)
pinned in checkpoint identity; and public `ProcessGroup:all_reduce`
(sum/average/max/min) plus `ProcessGroup:broadcast` CUDA collectives with
two-rank L4 validation.

Batch 66 additions: optional OpenBLAS LAPACK acceleration extended to CPU
`linalg.svd`/`svdvals`, `linalg.eigh`/`eigvalsh`, `linalg.lstsq` (full-rank
zero-refinement direct path), and `linalg.lu` factorization with deterministic
QR sign convention and Lua fallback parity; `group_norm` built-in remat policy
mode for eligible tracked CUDA GroupNorm/InstanceNorm calls; public
`ProcessGroup:all_gather(value)` producing rank-major tensors; ONNX NaN
reduction fixtures (`nanprod`/`nanmean`/`nansum`, 157/157 externally validated
graphs); NPY v2.0 large-header writer support; CPU CTC prefix beam decoder
(`sm.nn.ctc_beam_decode`, `sm.ctc_beam_decode`, `sm.nn.functional.ctc_beam_decode`)
with configurable beam size and brute-force implemented reference tests; and
refreshed 20-entry backend feature matrix covering OpenBLAS LAPACK, gzip
sources, ProcessGroup collectives, softmax/group-norm remat, and lazy KV-cache
growth.

Batch 67 additions: `normalize` built-in remat policy mode for eligible tracked
CUDA Lp-normalization calls; public `ProcessGroup:reduce_scatter` (sum/average),
`ProcessGroup:barrier`, and `all_reduce` `product` operation with two-rank L4
validation; optional OpenBLAS LAPACK triangular-solve acceleration for
`linalg.solve_triangular`; ONNX external validation expanded to 160/160 graphs
with `softmin`/`softshrink`, `local_response_norm`, `matrix_rank`, and QR
fixtures; optional beam decoding for ASR metrics and CLI evaluation
(`SNOWMOON_ASR_DECODER=beam`, `SNOWMOON_ASR_BEAM_SIZE`); and transparent gzip
support for `sm.data.json` sources with `json-gzip-v1:` fingerprints.

Batch 68 additions: transparent gzip reading and `gzip = true` atomic writing for
`sm.data.npy`, plus gzip output options for the JSON, JSONL, lines, bytes, CSV,
and TSV writers (all corresponding readers auto-detect gzip); public
`ProcessGroup:all_to_all` chunk exchange; `sm.vmap` per-example fallback for
dynamic-target CTC loss; ONNX external validation expanded to 163/163 graphs
with extra activation, resize/interpolate, and solve-variant fixtures; optional
OpenBLAS LAPACK `lu_solve` acceleration; and `SNOWMOON_ASR_BEST_METRIC=wer|cer|loss`
checkpoint selection for the ASR training CLI.

Batch 69 additions: big-endian and Fortran-order NPY reading; stored-ZIP NPZ
archive reader/writer (`sm.data.npy.read_npz`/`write_npz`) with CRC32 and
central-directory validation; optional OpenBLAS LAPACK `getri` inverse and
`potri` Cholesky-inverse acceleration; public `ProcessGroup:gather` and
`reduce_scatter` product reduction; ONNX normalize p=1/infinity/negative-axis
fixture (164/164 externally validated graphs); and ASR gradient accumulation
(`SNOWMOON_ASR_ACCUM`) pinned in training checkpoint identity.

Batch 70 additions: raw-deflate compressed NPZ reading and `compressed = true`
writing through system zlib; public `ProcessGroup:send`/`recv` point-to-point
CUDA transfers; WAVE_FORMAT_EXTENSIBLE PCM/float decoding and 64-bit IEEE float
WAV encode/decode/info support; ONNX fixtures for CTC lengths/blank, flat
constant padding, fused GELU-linear projection, and softmax/log-softmax axes
(168/168 externally validated graphs); and ASR validation cadence
(`SNOWMOON_ASR_VALIDATE_EVERY`) pinned in checkpoint identity.

Batch 84 additions: `sm.data.npy.write` options `fortran_order` and
`byte_order = "little" | "big"` with matching NumPy headers/payload transforms;
`sm.data.npy.write_npz` `compression_level` (0–9) and matching member
layout/endianness options; WAV `extensible = true` output for PCM/float encode
and save; `sm.nn.functional.gumbel_softmax` (temperature, axis, hard
straight-through, generator/key), `pdist`, and `baddbmm`; ONNX fixture for
`pdist`/`baddbmm` (169/169 externally validated graphs); and ASR training seed
control (`SNOWMOON_ASR_SEED`) pinned in checkpoint identity.

Batch 85 additions: negative-axis normalization for `sm.nn.softmax`/`log_softmax`
and `cosine_similarity`; optional OpenBLAS CBLAS level-1 acceleration for
`linalg.dot` and full-tensor `linalg.vector_norm(ord=2)`; WAV extensible
`valid_bits`/`channel_mask` output options and matching `wav.info` metadata;
ASR `SNOWMOON_ASR_BEST_MIN_DELTA` checkpoint selection threshold; NPY gzip
`compression_level` (0–9); `sm.nn.functional` linear helpers (`mm`, `mv`, `bmm`,
`addmm`, `addmv`, `addbmm`, `inner`, `ger`, `addr`); and ONNX vecdot/inner/ger/mm
fixture (170/170 externally validated graphs).

Batch 86 additions: NPZ optional ZIP archive comments; `sm.argwhere`/Tensor
argwhere; in-place activation (`relu_`, `sigmoid_`, `tanh_`) and pointwise math
(`exp_`, `log_`, `sqrt_`, `abs_`, `neg_`) ops; OpenBLAS CBLAS `dot`/`nrm2`/`asum`
fast paths for `vecdot` and full/axis-last `vector_norm`; WAV float `fact` chunk
output option; gzip writer `compression_level` 0–9 across JSON/JSONL/lines/
bytes/CSV/TSV writers; and an ONNX functional linear-alias fixture (171/171
externally validated graphs).

Batch 87 additions: WAV `fact_frames` metadata in `wav.info`; negative-axis
normalization for `logsumexp` and `softmin` plus normalized softmax node axes
for ONNX export; OpenBLAS Frobenius `matrix_norm` acceleration; ASR logging
cadence (`SNOWMOON_ASR_LOG_EVERY`); NPZ reader `with_comment` option; and ONNX
fixtures for matrix norm modes, sort/argsort, negative-axis softmin/logsumexp,
and negative-axis softmax/log_softmax (175/175 externally validated graphs).

Batch 88 additions: negative-axis normalization across reductions, sort/argsort/topk, concat/stack, split/chunk, roll/flip/repeat_interleave, select/slice/transpose/permute, and tensor get/set indexing; CPU direct `matrix_norm` ord 1/infinity fast paths; ONNX-safe validation guards for hinge-embedding and Poisson NLL losses; and ONNX fixtures for activation options and extra ranking/Poisson losses (177/177 externally validated graphs).

Batch 89 additions: negative-axis support for cumsum, indexing operations (`index_add`/`index_copy`/`index_fill`), primitive gather/scatter/scatter_add/take_along_axis, and index_select; functional aliases for expm1/log1p/exp2/sinc/cbrt/erf/erfc; and ONNX fixtures for negative indexing, negative ordering/cumsum, and functional math aliases (180/180 externally validated graphs).

Batch 90 additions: `sm.nn.functional` aliases for logaddexp, logaddexp2, hypot, copysign, heaviside, xlogy, lerp, and logit; ONNX functional math alias fixture and regression losses fixture (182/182 externally validated graphs).

Batch 91 additions: `sm.nn.functional` trigonometric, hyperbolic, atan2, reciprocal, log2, and log10 aliases; ONNX fixtures for trig, hyperbolic, and log aliases (185/185 externally validated graphs).

Batch 92 additions: `sm.nn.functional.logsumexp`/`logcumsumexp` aliases; ONNX-safe eager RReLU evaluation; ONNX fixtures for kron/tensordot, cross, multi-margin loss, hinge loss, logsumexp/logcumsumexp scan, RReLU eval, and diagflat (199/199 externally validated graphs).
