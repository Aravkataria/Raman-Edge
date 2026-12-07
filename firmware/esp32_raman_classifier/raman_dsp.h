// On-Device Raman Preprocessing Pipeline (100% C/C++, Zero Cloud Computing)
// Architecture: ESP32 Xtensa LX6 / LX7
// Algorithms:
// 1. Cosmic Ray Spike Despiking (Whitaker & Hayes Modified Z-Score with Quickselect)
// 2. ModPoly (Modified Polynomial Fit, Order 5, Iterative)
// 3. Savitzky-Golay Denoising (Order 3, Window 11, Mirror Padding)
// 4. Min-Max Intensity Scaling to [-128, 127] INT8
#ifndef RAMAN_DSP_H
#define RAMAN_DSP_H

#include <stdint.h>
#include <math.h>

#define RAMAN_SPECTRUM_LENGTH 1392

// Static work buffers in BSS to prevent FreeRTOS task stack overflow
static float s_dsp_work_buf[RAMAN_SPECTRUM_LENGTH];
static float s_dsp_diff_buf[RAMAN_SPECTRUM_LENGTH];

// In-place Quickselect for O(N) median computation
static inline float quickselect_float(float* arr, int n, int k) {
    int left = 0;
    int right = n - 1;
    while (left < right) {
        float pivot = arr[right];
        int i = left;
        for (int j = left; j < right; j++) {
            if (arr[j] <= pivot) {
                float tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
                i++;
            }
        }
        arr[right] = arr[i];
        arr[i] = pivot;
        if (i == k) return arr[i];
        else if (i < k) left = i + 1;
        else right = i - 1;
    }
    return arr[left];
}

// 1. Cosmic Ray Spike Removal (Whitaker & Hayes Modified Z-score with Quickselect)
static inline void despike_spectrum(float* signal, int length, float threshold) {
    if (length < 3) return;
    int diff_len = length - 1;

    // First differences
    for (int i = 0; i < diff_len; i++) {
        s_dsp_diff_buf[i] = signal[i + 1] - signal[i];
        s_dsp_work_buf[i] = s_dsp_diff_buf[i];
    }

    // Median of first differences
    float median_diff = quickselect_float(s_dsp_work_buf, diff_len, diff_len / 2);

    // Median Absolute Deviation (MAD)
    for (int i = 0; i < diff_len; i++) {
        s_dsp_work_buf[i] = fabsf(s_dsp_diff_buf[i] - median_diff);
    }
    float mad = quickselect_float(s_dsp_work_buf, diff_len, diff_len / 2);
    if (mad < 1e-6f) mad = 1e-6f;

    // Detect and interpolate spikes
    const float norm_factor = 0.6745f / mad;
    for (int i = 0; i < diff_len; i++) {
        float mod_z = fabsf(s_dsp_diff_buf[i] - median_diff) * norm_factor;
        if (mod_z > threshold) {
            int spike_idx = i + 1;
            if (spike_idx > 0 && spike_idx < length - 1) {
                signal[spike_idx] = (signal[spike_idx - 1] + signal[spike_idx + 1]) * 0.5f;
            }
        }
    }
}

// 2. ModPoly (Modified Polynomial Fit, Order 5)
// Precomputed (A^T A)^(-1) for d=5, N=1392 on x in [-1, 1]
// Matrix is strictly symmetric and zero on odd-sum entries.
static const float G_INV_EVEN[3][3] = {
    {+2.5255987551e-03f, -1.1769250131e-02f, +1.0577149938e-02f}, // row 0: v0, v2, v4
    {-1.1769250131e-02f, +9.8720066087e-02f, -1.0561989230e-01f}, // row 2: v0, v2, v4
    {+1.0577149938e-02f, -1.0561989230e-01f, +1.2304650162e-01f}  // row 4: v0, v2, v4
};

static const float G_INV_ODD[3][3] = {
    {+4.1192503014e-02f, -1.4808086336e-01f, +1.1618272098e-01f}, // row 1: v1, v3, v5
    {-1.4808086336e-01f, +6.3372393263e-01f, -5.4140963659e-01f}, // row 3: v1, v3, v5
    {+1.1618272098e-01f, -5.4140963659e-01f, +4.8657058352e-01f}  // row 5: v1, v3, v5
};

static inline void baseline_subtract(float* signal, int length, int niter) {
    if (length != RAMAN_SPECTRUM_LENGTH) return;
    const float denom = 1.0f / (float)(length - 1);

    // Initialize baseline copy in work buffer
    for (int i = 0; i < length; i++) {
        s_dsp_work_buf[i] = signal[i];
    }

    float c[6];
    for (int iter = 0; iter < niter; iter++) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;
        for (int i = 0; i < length; i++) {
            float xi = -1.0f + 2.0f * (float)i * denom;
            float x2 = xi * xi;
            float x3 = x2 * xi;
            float x4 = x2 * x2;
            float x5 = x4 * xi;
            float bi = s_dsp_work_buf[i];

            v0 += bi;
            v1 += bi * xi;
            v2 += bi * x2;
            v3 += bi * x3;
            v4 += bi * x4;
            v5 += bi * x5;
        }

        // Multiply by inverse Gram matrix
        c[0] = G_INV_EVEN[0][0]*v0 + G_INV_EVEN[0][1]*v2 + G_INV_EVEN[0][2]*v4;
        c[2] = G_INV_EVEN[1][0]*v0 + G_INV_EVEN[1][1]*v2 + G_INV_EVEN[1][2]*v4;
        c[4] = G_INV_EVEN[2][0]*v0 + G_INV_EVEN[2][1]*v2 + G_INV_EVEN[2][2]*v4;

        c[1] = G_INV_ODD[0][0]*v1 + G_INV_ODD[0][1]*v3 + G_INV_ODD[0][2]*v5;
        c[3] = G_INV_ODD[1][0]*v1 + G_INV_ODD[1][1]*v3 + G_INV_ODD[1][2]*v5;
        c[5] = G_INV_ODD[2][0]*v1 + G_INV_ODD[2][1]*v3 + G_INV_ODD[2][2]*v5;

        // Update baseline: b[i] = min(b[i], p(x_i))
        for (int i = 0; i < length; i++) {
            float xi = -1.0f + 2.0f * (float)i * denom;
            float p_xi = c[0] + xi * (c[1] + xi * (c[2] + xi * (c[3] + xi * (c[4] + xi * c[5]))));
            if (p_xi < s_dsp_work_buf[i]) {
                s_dsp_work_buf[i] = p_xi;
            }
        }
    }

    // Subtract baseline from original signal and clamp to 0
    for (int i = 0; i < length; i++) {
        float xi = -1.0f + 2.0f * (float)i * denom;
        float final_base = c[0] + xi * (c[1] + xi * (c[2] + xi * (c[3] + xi * (c[4] + xi * c[5]))));
        float sub = signal[i] - final_base;
        signal[i] = (sub > 0.0f) ? sub : 0.0f;
    }
}

// 3. Savitzky-Golay Denoising (Window 11, Order 3, Mirror Boundary Padding)
static inline void savgol_filter(float* signal, int length) {
    const float sg_coeffs[11] = {
        -0.08391608f,  0.02097902f,  0.10256410f,  0.16083916f,  0.19580420f,
         0.20745921f,  0.19580420f,  0.16083916f,  0.10256410f,  0.02097902f,
        -0.08391608f
    };

    // Copy to work buffer
    for (int i = 0; i < length; i++) {
        s_dsp_work_buf[i] = signal[i];
    }

    for (int i = 0; i < length; i++) {
        float sum = 0.0f;
        for (int k = -5; k <= 5; k++) {
            int idx = i + k;
            // Mirror reflection at boundaries
            if (idx < 0) idx = -idx;
            else if (idx >= length) idx = 2 * length - 2 - idx;
            sum += s_dsp_work_buf[idx] * sg_coeffs[k + 5];
        }
        signal[i] = (sum > 0.0f) ? sum : 0.0f;
    }
}

// 4. Intensity Normalization to INT8 [0, 127] (scale = 1/127, zero_point = 0)
static inline void normalize_to_int8(const float* in_signal, int8_t* out_q, int length) {
    float min_val = in_signal[0];
    float max_val = in_signal[0];
    for (int i = 1; i < length; i++) {
        if (in_signal[i] < min_val) min_val = in_signal[i];
        if (in_signal[i] > max_val) max_val = in_signal[i];
    }
    float range = max_val - min_val;
    if (range < 1e-8f) range = 1e-8f;
    float scale = 127.0f / range;

    for (int i = 0; i < length; i++) {
        float norm = (in_signal[i] - min_val) * scale; // [0, 127]
        int q = (int)roundf(norm);
        if (q < 0) q = 0;
        if (q > 127) q = 127;
        out_q[i] = (int8_t)q;
    }
}

#endif // RAMAN_DSP_H