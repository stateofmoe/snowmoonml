-- SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
-- SPDX-License-Identifier: Apache-2.0

local operations = { "identity", "add", "sub", "mul", "div", "pow", "maximum", "minimum",
    "neg", "exp", "log", "sqrt", "abs", "tanh", "eq", "lt", "le", "where", "erf", "silu", "silu_backward",
    "log1p", "logaddexp", "weighted_log_probability", "expm1", "sigmoid", "sigmoid_backward", "softplus", "add3",
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "asinh", "acosh",
    "erfc", "cbrt", "exp2", "sinc", "atan2", "atanh", "fmax", "fmin" }
local codes, names = {}, {}
for index, name in ipairs(operations) do
    codes[name], names[index] = index - 1, "op_" .. name
end

-- The driver copies this struct by value. LuaJIT and NVRTC use these same declarations.
local max_fused_inputs = 25
local declarations = ([[
typedef unsigned long long sm_index;
typedef struct { const float *data; sm_index offset; float scalar; } sm_input;
typedef struct {
    void *output;
    const sm_index *metadata;
    sm_index count, rank;
    sm_input a, b, c;
    int operation, boolean_mask, output_bfloat16, output_float16;
    sm_index inline_metadata[32];
} sm_pointwise;
typedef struct { const void *data; sm_index offset; double scalar; } sm_double_input;
typedef struct {
    double *output;
    const sm_index *metadata;
    sm_index count, rank;
    sm_double_input a, b, c;
    int operation, boolean_mask;
    sm_index inline_metadata[32];
} sm_double_pointwise;
typedef struct {
    float *output;
    sm_index count;
    sm_input a, b, c;
    int operation;
} sm_flat_pointwise;
typedef struct {
    sm_input value;
    sm_index row_stride, column_stride;
} sm_matrix_input;
typedef struct {
    float *output;
    sm_index count, width;
    sm_matrix_input a, b, c;
    int operation;
} sm_matrix_pointwise;
typedef struct {
    void *output;
    const void *input;
    const float *gradient;
    sm_index count;
    int input_bfloat16, output_bfloat16;
} sm_activation;
typedef struct {
    sm_input value;
    sm_index strides[4];
} sm_strided_input;
typedef struct {
    float *output;
    sm_index count, shape[4];
    sm_strided_input a, b, c;
    int operation;
} sm_tensor_pointwise;
typedef struct {
    float *destination;
    const float *source;
    sm_index count, rank;
    sm_index shape[4], destination_strides[4], source_strides[4];
} sm_gradient_slice;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    int *invalid;
    sm_index count, rank;
    float reciprocal;
    sm_index inline_metadata[16];
} sm_grad_scale;
typedef struct {
    float *output;
    const float *input, *scales;
    const unsigned int *packed;
    const sm_index *metadata;
    sm_index count, rank, features, outputs, words, groups, group_size, input_stride;
    sm_index inline_metadata[16];
} sm_quantized_linear;
typedef struct {
    float *output;
    const sm_index *metadata;
    sm_index count, rank;
    sm_input inputs[%d];
} sm_fused_pointwise;
typedef struct {
    float *parameter;
    const float *gradient;
    sm_index count;
    float rate;
} sm_sgd;
typedef struct {
    float *parameter, *first, *second;
    const float *gradient;
    sm_index count;
    float beta1, beta2, one_minus_beta1, one_minus_beta2;
    float first_correction, second_correction, eps, lr, decay;
    int initialize;
} sm_adamw;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index count, rank, reduction_rank, reduction_count, offset;
    int maximum;
    sm_index inline_metadata[16];
} sm_reduction;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank, reduction_rank, reduction_count, offset;
    int input_type, output_type;
    int minimum, indices;
    sm_index inline_metadata[16];
} sm_typed_reduction;
typedef struct {
    sm_typed_reduction reduction;
    const void *gradient;
    sm_index inner;
    double divisor;
    int standard_deviation;
} sm_statistical_reduction;
typedef struct {
    sm_typed_reduction reduction;
    sm_index inner;
    int reverse;
} sm_cumulative_sum;
typedef struct {
    float *output;
    const float *input;
    sm_index count, reduction_count, output_stride, reduction_stride;
    int maximum;
} sm_contiguous_reduction;
typedef struct {
    void *output;
    const void *patches;
    sm_index count, height, width, channels, in_h, in_w, kernel_h, kernel_w;
    sm_index stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, patch_strides[6];
    int input_type, float64;
} sm_fold2d;
typedef struct {
    float *output;
    const float *input;
    double *partials;
    sm_index count, blocks;
} sm_sum_all;
typedef struct {
    const void *input;
    void *output;
    double *partials;
    const sm_index *metadata;
    sm_index count, rank;
    double factor;
    int inplace;
    int float64;
    sm_index inline_metadata[16];
} sm_grad_clip;
typedef struct {
    const double *partials;
    double *result;
    sm_index count;
} sm_grad_norm_finish;
typedef struct {
    float *loss, *logits_gradient, *targets_gradient;
    const sm_index *metadata;
    sm_index count, rank;
    sm_input inputs[5];
    sm_index inline_metadata[48];
} sm_binary_cross_entropy;
typedef struct {
    float *output;
    const float *gradient, *operand;
    sm_index count, extent;
    sm_index gradient_output_stride, gradient_reduce_stride;
    sm_index operand_output_stride, operand_reduce_stride;
} sm_mul_sum;
typedef struct {
    float *output;
    const float *input;
    double *partials;
    sm_index rows, columns, row_tiles, column_tiles, tile_rows;
} sm_column_sum;
typedef struct {
    float *output, *centered, *deviation, *mean, *dbias;
    const float *input, *original, *weight, *bias;
    sm_index rows, width, row_stride, column_stride;
    float epsilon;
} sm_layer_norm;
typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const float *gradient;
    float *centered, *deviation, *dweight, *dbias;
    sm_index rows, width, row_stride, column_stride;
    float epsilon;
} sm_layer_norm_bf16;
typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const float *mean, *variance, *gradient;
    float *input_gradient, *weight_gradient, *bias_gradient;
    sm_index rows, width;
    float epsilon;
    int input_bfloat16, output_bfloat16;
} sm_batch_norm_eval;
typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const float *gradient, *mean, *variance;
    float *mean_output, *variance_output, *input_gradient, *weight_gradient, *bias_gradient;
    sm_index rows, width;
    float epsilon;
    int input_bfloat16, output_bfloat16;
} sm_batch_norm_train;
typedef struct {
    float *output;
    const float *input, *weight, *bias;
    const float *gradient;
    float *input_gradient, *weight_gradient, *bias_gradient;
    sm_index batch, groups, channels, channels_per_group, before, after;
    float epsilon;
} sm_group_norm_affine;
typedef struct {
    void *output;
    float *inv, *dweight;
    const void *input, *weight;
    const float *gradient;
    sm_index rows, width;
    float epsilon;
    int input_bfloat16, weight_bfloat16, output_bfloat16;
} sm_rms_norm;
typedef struct {
    void *output;
    const void *input;
    const float *gradient, *tables;
    sm_index count, time, width, half, heads, batch;
    sm_index input_offset, input_batch_stride, input_head_stride, input_time_stride, input_depth_stride;
    sm_index table_offset, table_batch_stride, table_time_stride;
    int explicit_table, interleaved, backward, input_bfloat16, output_bfloat16;
} sm_rope_apply;
typedef struct {
    void *output;
    float *up_gradient;
    const void *gate, *up;
    const float *gradient;
    sm_index count;
    int input_bfloat16, output_bfloat16;
} sm_swiglu;
typedef struct {
    void *output;
    const void *input;
    const float *gradient;
    float *input_gradient;
    sm_index count;
    float alpha;
    int kind, input_bfloat16, output_bfloat16;
} sm_fused_activation;
typedef struct {
    float *output, *stats;
    const void *scores;
    const float *upstream;
    const void *labels;
    sm_index rows, classes, upstream_stride;
    int index64, scores_bfloat16;
    int *invalid;
} sm_cross_entropy;
typedef struct {
    void *output;
    const void *labels;
    const void *mask;
    sm_index rows, label_stride, mask_stride;
    long long ignore_index;
    int has_ignore, index64, flags, mask_bool;
} sm_cross_entropy_targets;
typedef struct {
    float *output;
    const float *input;
    const sm_index *metadata;
    sm_index rows, rank, width, input_stride, output_stride, offset;
} sm_softmax;
typedef struct {
    void *output;
    float *weights, *stats;
    const void *input;
    const float *gradient;
    sm_index rows, width, rank;
    sm_index shape[4], strides[4];
    float divisor;
    unsigned int dropout_seed, dropout_threshold;
    float dropout_scale;
    int output_bfloat16, input_bfloat16;
} sm_softmax_rows;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank;
    int source_type, target_type, scatter;
    int *invalid;
    sm_index inline_metadata[16];
} sm_copy;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank;
    unsigned int threshold, seed;
    double scale;
    sm_index random_offset;
    unsigned int key_low, key_high;
    int float64;
    sm_index inline_metadata[16];
} sm_dropout;
typedef struct {
    float *output;
    sm_index count, offset;
    unsigned int key_low, key_high;
} sm_random;
typedef struct {
    void *output;
    sm_index count, offset, first, width, threshold;
    unsigned int key_low, key_high;
    int index64;
} sm_random_integer;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, offset, rank, width, stride, samples;
    unsigned int key_low, key_high;
    int input_type, index64;
    int *invalid;
    sm_index inline_metadata[16];
} sm_random_distribution;
typedef struct {
    void *output;
    const void *positions;
    sm_index count, width, time, input_offset, batch_stride, time_stride;
    long long position_offset;
    float base, scaling;
    double attention_factor, yarn_factor, yarn_low, yarn_high;
    int index64, yarn, float64;
} sm_rope_tables;
typedef struct {
    void *output;
    const void *left, *right;
    const sm_index *metadata;
    sm_index count, rank, rows, inner, columns;
    sm_index left_offset, left_row_stride, left_inner_stride;
    sm_index right_offset, right_inner_stride, right_column_stride;
    int bfloat16, float64, float16;
} sm_matmul;
typedef struct {
    void *output;
    const void *values;
    const void *indices;
    const sm_index *metadata;
    sm_index count, rank, width, classes, columns;
    sm_index index_offset, value_offset, row_stride, column_stride;
    int by_row, zero_padding, index64, float64;
    int *invalid;
    sm_index *heads, *links;
    const sm_index *token_bags;
    const float *token_scales;
    sm_index inline_metadata[25];
} sm_indexed;
typedef struct {
    void *output, *sample_gradient;
    float *token_scales;
    sm_index *token_bags;
    const void *weight, *samples, *gradient;
    const void *ids, *offsets;
    int *invalid;
    sm_index bags, tokens, width, classes, id_stride, offset_stride, sample_stride;
    sm_index weight_row_stride, weight_column_stride, grad_row_stride, grad_column_stride;
    int id64, offset64, mean, zero_padding, one_based, float64;
} sm_embedding_bag;
typedef struct {
    void *output;
    const void *values, *indices;
    const sm_index *metadata;
    sm_index count, rank, extent, axis_stride;
    int index64, value_bytes;
    int *status;
    unsigned int *written;
    sm_index *heads, *links;
    sm_index output_count;
    sm_index inline_metadata[32];
} sm_axis_index;
typedef struct {
    void *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank;
    int source_type, target_type;
    int *invalid;
    sm_index inline_metadata[24];
} sm_concat_copy;
typedef struct {
    unsigned char *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank;
    int input_type, operation;
    sm_index inline_metadata[16];
} sm_predicate;
typedef struct {
    unsigned char *output;
    const void *input;
    const sm_index *metadata;
    sm_index count, rank, reduction_count, reduction_rank;
    int input_type, all;
    sm_index inline_metadata[32];
} sm_boolean_reduce;
]]):format(max_fused_inputs)

return {
    declarations = declarations,
    codes = codes,
    names = names,
    max_fused_inputs = max_fused_inputs,
}
