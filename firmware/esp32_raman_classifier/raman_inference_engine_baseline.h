// Baseline Scalar C++ Fixed-Point Inference Engine for ESP32 Xtensa LX6
// Portable, unoptimized reference implementation (Inference Latency: ~71.35 ms)
#ifndef RAMAN_INFERENCE_ENGINE_BASELINE_H
#define RAMAN_INFERENCE_ENGINE_BASELINE_H

#include "model_weights_int8.h"

static int8_t b_layer1_pool[16 * 174];
static int8_t b_layer2_pool[32 * 43];
static int8_t b_layer3_relu[32 * 22];
static int8_t b_fc1_relu[64];

static inline int32_t b_fixed_mult(int32_t val, int32_t m0, int32_t shift) {
    int64_t prod = (int64_t)val * (int64_t)m0;
    int64_t high = (prod + (1LL << 30)) >> 31;
    if (shift > 0) {
        int64_t rounding = 1LL << (shift - 1);
        return (int32_t)((high + rounding) >> shift);
    } else {
        return (int32_t)(high << (-shift));
    }
}

static inline int8_t b_clamp_int8(int32_t v) {
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

int run_raman_inference_baseline(const int8_t* input_spectrum, int8_t* output_logits) {
    // --- Layer 1: Conv1D (1->16, k=15, s=4, p=7) + ReLU + MaxPool(k=2, s=2) ---
    for (int c_out = 0; c_out < 16; c_out++) {
        const int8_t* k_weights = &conv1_weight[c_out * 15];
        int32_t b_val = conv1_bias[c_out];

        for (int i_out = 0; i_out < 174; i_out++) {
            int8_t max_val = -128;
            for (int p = 0; p < 2; p++) {
                int conv_idx = (i_out * 2 + p) * 4 - 7;
                int32_t mac = b_val;
                for (int k = 0; k < 15; k++) {
                    int in_idx = conv_idx + k;
                    if (in_idx >= 0 && in_idx < 1392) {
                        mac += (int32_t)input_spectrum[in_idx] * (int32_t)k_weights[k];
                    }
                }
                int32_t scaled = b_fixed_mult(mac, CONV1_M0, CONV1_SHIFT);
                int8_t relu_val = (scaled > 0) ? b_clamp_int8(scaled) : 0;
                if (relu_val > max_val) max_val = relu_val;
            }
            b_layer1_pool[c_out * 174 + i_out] = max_val;
        }
    }

    // --- Layer 2: Conv1D (16->32, k=7, s=2, p=3) + ReLU + MaxPool(k=2, s=2) ---
    for (int c_out = 0; c_out < 32; c_out++) {
        const int8_t* k_weights = &conv2_weight[c_out * 16 * 7];
        int32_t b_val = conv2_bias[c_out];

        for (int i_out = 0; i_out < 43; i_out++) {
            int8_t max_val = -128;
            for (int p = 0; p < 2; p++) {
                int conv_idx = (i_out * 2 + p) * 2 - 3;
                int32_t mac = b_val;
                for (int c_in = 0; c_in < 16; c_in++) {
                    for (int k = 0; k < 7; k++) {
                        int in_idx = conv_idx + k;
                        if (in_idx >= 0 && in_idx < 174) {
                            mac += (int32_t)b_layer1_pool[c_in * 174 + in_idx] * (int32_t)k_weights[c_in * 7 + k];
                        }
                    }
                }
                int32_t scaled = b_fixed_mult(mac, CONV2_M0, CONV2_SHIFT);
                int8_t relu_val = (scaled > 0) ? b_clamp_int8(scaled) : 0;
                if (relu_val > max_val) max_val = relu_val;
            }
            b_layer2_pool[c_out * 43 + i_out] = max_val;
        }
    }

    // --- Layer 3: Conv1D (32->32, k=5, s=2, p=2) + ReLU ---
    for (int c_out = 0; c_out < 32; c_out++) {
        const int8_t* k_weights = &conv3_weight[c_out * 32 * 5];
        int32_t b_val = conv3_bias[c_out];

        for (int i_out = 0; i_out < 22; i_out++) {
            int conv_idx = i_out * 2 - 2;
            int32_t mac = b_val;
            for (int c_in = 0; c_in < 32; c_in++) {
                for (int k = 0; k < 5; k++) {
                    int in_idx = conv_idx + k;
                    if (in_idx >= 0 && in_idx < 43) {
                        mac += (int32_t)b_layer2_pool[c_in * 43 + in_idx] * (int32_t)k_weights[c_in * 5 + k];
                    }
                }
            }
            int32_t scaled = b_fixed_mult(mac, CONV3_M0, CONV3_SHIFT);
            b_layer3_relu[c_out * 22 + i_out] = (scaled > 0) ? b_clamp_int8(scaled) : 0;
        }
    }

    // --- Bottleneck FC1: (704 -> 64) + ReLU ---
    for (int out_idx = 0; out_idx < 64; out_idx++) {
        const int8_t* w_row = &fc1_weight[out_idx * 704];
        int32_t mac = fc1_bias[out_idx];
        for (int in_idx = 0; in_idx < 704; in_idx++) {
            mac += (int32_t)b_layer3_relu[in_idx] * (int32_t)w_row[in_idx];
        }
        int32_t scaled = b_fixed_mult(mac, FC1_M0, FC1_SHIFT);
        b_fc1_relu[out_idx] = (scaled > 0) ? b_clamp_int8(scaled) : 0;
    }

    // --- Output FC2: (64 -> NUM_CLASSES) ---
    int best_class = 0;
    int8_t max_logit = -128;
    for (int c = 0; c < NUM_CLASSES; c++) {
        const int8_t* w_row = &fc2_weight[c * 64];
        int32_t mac = fc2_bias[c];
        for (int in_idx = 0; in_idx < 64; in_idx++) {
            mac += (int32_t)b_fc1_relu[in_idx] * (int32_t)w_row[in_idx];
        }
        int32_t scaled = b_fixed_mult(mac, FC2_M0, FC2_SHIFT);
        output_logits[c] = b_clamp_int8(scaled);
        if (output_logits[c] > max_logit) {
            max_logit = output_logits[c];
            best_class = c;
        }
    }
    return best_class;
}

#endif // RAMAN_INFERENCE_ENGINE_BASELINE_H
