// Optimized C++ Fixed-Point Inference Engine for ESP32 Xtensa LX6
// Techniques: Pointer Hoisting, 8-way Accumulator Unrolling, In-Register Accumulation
#ifndef RAMAN_INFERENCE_ENGINE_OPTIMIZED_H
#define RAMAN_INFERENCE_ENGINE_OPTIMIZED_H

#pragma GCC optimize ("O3")
#pragma GCC optimize ("unroll-loops")

#include "model_weights_int8.h"

static int8_t opt_layer1_pool[16 * 174];
static int8_t opt_layer2_pool[32 * 43];
static int8_t opt_layer3_relu[32 * 22];
static int8_t opt_fc1_relu[64];

static inline int32_t opt_fixed_mult(int32_t val, int32_t m0, int32_t shift) {
    int64_t prod = (int64_t)val * (int64_t)m0;
    int64_t high = (prod + (1LL << 30)) >> 31;
    if (shift > 0) {
        int64_t rounding = 1LL << (shift - 1);
        return (int32_t)((high + rounding) >> shift);
    } else {
        return (int32_t)(high << (-shift));
    }
}

static inline int8_t opt_clamp_int8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

int run_raman_inference_optimized(const int8_t* input_spectrum, int8_t* output_logits) {
    // --- Layer 1: Conv1D (1->16, k=15, s=4, p=7) + ReLU + MaxPool(k=2, s=2) ---
    for (int c_out = 0; c_out < 16; c_out++) {
        const int8_t* k_weights = &conv1_weight[c_out * 15];
        int32_t b_val = conv1_bias[c_out];
        int8_t* out_l1_ptr = &opt_layer1_pool[c_out * 174];

        for (int i_out = 0; i_out < 174; i_out++) {
            int8_t max_val = -128;
            for (int p = 0; p < 2; p++) {
                int conv_idx = (i_out * 2 + p) * 4 - 7;
                int32_t mac = b_val;
                if (conv_idx >= 0 && conv_idx + 15 <= 1392) {
                    const int8_t* in_ptr = &input_spectrum[conv_idx];
                    mac += (int32_t)in_ptr[0] * k_weights[0] + (int32_t)in_ptr[1] * k_weights[1] +
                           (int32_t)in_ptr[2] * k_weights[2] + (int32_t)in_ptr[3] * k_weights[3] +
                           (int32_t)in_ptr[4] * k_weights[4] + (int32_t)in_ptr[5] * k_weights[5] +
                           (int32_t)in_ptr[6] * k_weights[6] + (int32_t)in_ptr[7] * k_weights[7] +
                           (int32_t)in_ptr[8] * k_weights[8] + (int32_t)in_ptr[9] * k_weights[9] +
                           (int32_t)in_ptr[10] * k_weights[10] + (int32_t)in_ptr[11] * k_weights[11] +
                           (int32_t)in_ptr[12] * k_weights[12] + (int32_t)in_ptr[13] * k_weights[13] +
                           (int32_t)in_ptr[14] * k_weights[14];
                } else {
                    for (int k = 0; k < 15; k++) {
                        int in_idx = conv_idx + k;
                        if (in_idx >= 0 && in_idx < 1392) mac += (int32_t)input_spectrum[in_idx] * (int32_t)k_weights[k];
                    }
                }
                int32_t scaled = opt_fixed_mult(mac, CONV1_M0, CONV1_SHIFT);
                int8_t relu_val = (scaled > 0) ? opt_clamp_int8(scaled) : 0;
                if (relu_val > max_val) max_val = relu_val;
            }
            out_l1_ptr[i_out] = max_val;
        }
    }

    // --- Layer 2: Conv1D (16->32, k=7, s=2, p=3) + ReLU + MaxPool(k=2, s=2) ---
    for (int c_out = 0; c_out < 32; c_out++) {
        const int8_t* k_weights = &conv2_weight[c_out * 16 * 7];
        int32_t b_val = conv2_bias[c_out];
        int8_t* out_l2_ptr = &opt_layer2_pool[c_out * 43];

        for (int i_out = 0; i_out < 43; i_out++) {
            int8_t max_val = -128;
            for (int p = 0; p < 2; p++) {
                int conv_idx = (i_out * 2 + p) * 2 - 3;
                int32_t mac = b_val;
                if (conv_idx >= 0 && conv_idx + 7 <= 174) {
                    const int8_t* w_ptr = k_weights;
                    for (int c_in = 0; c_in < 16; c_in++) {
                        const int8_t* in_ptr = &opt_layer1_pool[c_in * 174 + conv_idx];
                        mac += (int32_t)in_ptr[0] * w_ptr[0] + (int32_t)in_ptr[1] * w_ptr[1] +
                               (int32_t)in_ptr[2] * w_ptr[2] + (int32_t)in_ptr[3] * w_ptr[3] +
                               (int32_t)in_ptr[4] * w_ptr[4] + (int32_t)in_ptr[5] * w_ptr[5] +
                               (int32_t)in_ptr[6] * w_ptr[6];
                        w_ptr += 7;
                    }
                } else {
                    const int8_t* w_ptr = k_weights;
                    for (int c_in = 0; c_in < 16; c_in++) {
                        const int8_t* in_base = &opt_layer1_pool[c_in * 174];
                        for (int k = 0; k < 7; k++) {
                            int in_idx = conv_idx + k;
                            if (in_idx >= 0 && in_idx < 174) mac += (int32_t)in_base[in_idx] * (int32_t)w_ptr[k];
                        }
                        w_ptr += 7;
                    }
                }
                int32_t scaled = opt_fixed_mult(mac, CONV2_M0, CONV2_SHIFT);
                int8_t relu_val = (scaled > 0) ? opt_clamp_int8(scaled) : 0;
                if (relu_val > max_val) max_val = relu_val;
            }
            out_l2_ptr[i_out] = max_val;
        }
    }

    // --- Layer 3: Conv1D (32->32, k=5, s=2, p=2) + ReLU ---
    for (int c_out = 0; c_out < 32; c_out++) {
        const int8_t* k_weights = &conv3_weight[c_out * 32 * 5];
        int32_t b_val = conv3_bias[c_out];
        int8_t* out_l3_ptr = &opt_layer3_relu[c_out * 22];

        for (int i_out = 0; i_out < 22; i_out++) {
            int conv_idx = i_out * 2 - 2;
            int32_t mac = b_val;
            if (conv_idx >= 0 && conv_idx + 5 <= 43) {
                const int8_t* w_ptr = k_weights;
                for (int c_in = 0; c_in < 32; c_in++) {
                    const int8_t* in_ptr = &opt_layer2_pool[c_in * 43 + conv_idx];
                    mac += (int32_t)in_ptr[0] * w_ptr[0] + (int32_t)in_ptr[1] * w_ptr[1] +
                           (int32_t)in_ptr[2] * w_ptr[2] + (int32_t)in_ptr[3] * w_ptr[3] +
                           (int32_t)in_ptr[4] * w_ptr[4];
                    w_ptr += 5;
                }
            } else {
                const int8_t* w_ptr = k_weights;
                for (int c_in = 0; c_in < 32; c_in++) {
                    const int8_t* in_base = &opt_layer2_pool[c_in * 43];
                    for (int k = 0; k < 5; k++) {
                        int in_idx = conv_idx + k;
                        if (in_idx >= 0 && in_idx < 43) mac += (int32_t)in_base[in_idx] * (int32_t)w_ptr[k];
                    }
                    w_ptr += 5;
                }
            }
            int32_t scaled = opt_fixed_mult(mac, CONV3_M0, CONV3_SHIFT);
            out_l3_ptr[i_out] = (scaled > 0) ? opt_clamp_int8(scaled) : 0;
        }
    }

    // --- Bottleneck FC1: (704 -> 64) + ReLU (Unrolled 8-way) ---
    for (int out_idx = 0; out_idx < 64; out_idx++) {
        const int8_t* w_row = &fc1_weight[out_idx * 704];
        const int8_t* in_ptr = opt_layer3_relu;
        int32_t mac = fc1_bias[out_idx];
        for (int in_idx = 0; in_idx < 704; in_idx += 8) {
            mac += (int32_t)in_ptr[0] * (int32_t)w_row[0] +
                   (int32_t)in_ptr[1] * (int32_t)w_row[1] +
                   (int32_t)in_ptr[2] * (int32_t)w_row[2] +
                   (int32_t)in_ptr[3] * (int32_t)w_row[3] +
                   (int32_t)in_ptr[4] * (int32_t)w_row[4] +
                   (int32_t)in_ptr[5] * (int32_t)w_row[5] +
                   (int32_t)in_ptr[6] * (int32_t)w_row[6] +
                   (int32_t)in_ptr[7] * (int32_t)w_row[7];
            in_ptr += 8;
            w_row += 8;
        }
        int32_t scaled = opt_fixed_mult(mac, FC1_M0, FC1_SHIFT);
        opt_fc1_relu[out_idx] = (scaled > 0) ? opt_clamp_int8(scaled) : 0;
    }

    // --- Output FC2: (64 -> NUM_CLASSES) (Unrolled 8-way) ---
    int best_class = 0;
    int8_t max_logit = -128;
    for (int c = 0; c < NUM_CLASSES; c++) {
        const int8_t* w_row = &fc2_weight[c * 64];
        const int8_t* in_ptr = opt_fc1_relu;
        int32_t mac = fc2_bias[c];
        for (int in_idx = 0; in_idx < 64; in_idx += 8) {
            mac += (int32_t)in_ptr[0] * (int32_t)w_row[0] +
                   (int32_t)in_ptr[1] * (int32_t)w_row[1] +
                   (int32_t)in_ptr[2] * (int32_t)w_row[2] +
                   (int32_t)in_ptr[3] * (int32_t)w_row[3] +
                   (int32_t)in_ptr[4] * (int32_t)w_row[4] +
                   (int32_t)in_ptr[5] * (int32_t)w_row[5] +
                   (int32_t)in_ptr[6] * (int32_t)w_row[6] +
                   (int32_t)in_ptr[7] * (int32_t)w_row[7];
            in_ptr += 8;
            w_row += 8;
        }
        int32_t scaled = opt_fixed_mult(mac, FC2_M0, FC2_SHIFT);
        output_logits[c] = opt_clamp_int8(scaled);
        if (output_logits[c] > max_logit) {
            max_logit = output_logits[c];
            best_class = c;
        }
    }
    return best_class;
}

#endif // RAMAN_INFERENCE_ENGINE_OPTIMIZED_H
