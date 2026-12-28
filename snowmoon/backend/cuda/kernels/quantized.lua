-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

return [==[template <int Bits>
__device__ void quantized_linear(const sm_quantized_linear &args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    const int lane = threadIdx.x % 32;
    const sm_index warp = ((sm_index)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const sm_index warp_count = (sm_index)gridDim.x * blockDim.x / 32;
    constexpr int per_word = 32 / Bits, codes = 1 << Bits;
    for (sm_index i = warp; i < args.count; i += warp_count) {
        const sm_index row = i % args.outputs;
        const sm_index base = position(i / args.outputs, shape, shape + args.rank, args.rank);
        const unsigned int *words = args.packed + row * args.words;
        const float *scales = args.scales + row * args.groups;
        float sum = 0;
        for (sm_index group = 0; group < args.groups; ++group) {
            const sm_index first = group * args.group_size;
            const sm_index stop = args.features < first + args.group_size ? args.features : first + args.group_size;
            const float scale = scales[group];
            for (sm_index k = first + lane; k < stop; k += 32) {
                const unsigned int word = words[k / per_word];
                const int code = (word >> ((k % per_word) * Bits)) & (codes - 1);
                const int weight = code >= codes / 2 ? code - codes : code;
                sum = fmaf(args.input[base + k * args.input_stride], (float)weight * scale, sum);
            }
        }
        for (int step = 16; step > 0; step /= 2) sum += __shfl_down_sync(0xffffffffu, sum, step);
        if (lane == 0) args.output[i] = sum;
    }
}

extern "C" __global__ void sm_linear_int4(const __grid_constant__ sm_quantized_linear args)
{
    quantized_linear<4>(args);
}

extern "C" __global__ void sm_linear_int8(const __grid_constant__ sm_quantized_linear args)
{
    quantized_linear<8>(args);
}

extern "C" __global__ void sm_unscale_grad_kernel(const __grid_constant__ sm_grad_scale args)
{
    const sm_index *shape = args.metadata ? args.metadata : args.inline_metadata;
    bool invalid = false;
    SM_GRID_LOOP(i, args.count) {
        const sm_index from = position(i, shape, shape + args.rank, args.rank);
        const float value = args.input[from] * args.reciprocal;
        args.output[i] = value;
        invalid |= !isfinite(value);
    }
    if (__syncthreads_or(invalid) && threadIdx.x == 0) atomicExch(args.invalid, 1);
}

extern "C" __global__ void sm_sgd_kernel(sm_sgd args)
{
    SM_GRID_LOOP(i, args.count) {
        args.parameter[i] = __fsub_rn(args.parameter[i], __fmul_rn(args.rate, args.gradient[i]));
    }
}

extern "C" __global__ void sm_adamw_kernel(sm_adamw args)
{
    SM_GRID_LOOP(i, args.count) {
        const float weight = args.parameter[i];
        const float gradient = args.gradient[i];
        float first = args.one_minus_beta1 * gradient;
        float second = args.one_minus_beta2 * (gradient * gradient);
        if (!args.initialize) {
            first = args.beta1 * args.first[i] + first;
            second = args.beta2 * args.second[i] + second;
        }
        const float corrected_first = first / args.first_correction;
        const float corrected_second = second / args.second_correction;
        const float direction = corrected_first / (sqrtf(corrected_second) + args.eps);
        const float delta = args.lr * direction + args.decay * weight;
        args.parameter[i] = weight - delta;
        args.first[i] = first;
        args.second[i] = second;
    }
}

]==]
