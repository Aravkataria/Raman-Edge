// ============================================================================
// RAMAN-EDGE: 100% On-Device Offline Raman Spectral Chemical Classifier
// Target Hardware: ESP32 / ESP32-S3 Dev Module @ 240 MHz
//
// Pipeline:
// 1. In-Situ Cosmic Ray Despiking (Modified Z-Score)
// 2. Polynomial Fluorescence Baseline Correction
// 3. Savitzky-Golay Peak Filtering
// 4. Fixed-Point INT8 1D-CNN Inference
// ============================================================================

#include "model_weights_int8.h"
#include "raman_dsp.h"
#include "raman_inference_engine.h"
#include "sample_test_spectrum.h"
#include <math.h>

// Buffer allocations
static float raw_buffer[1392];
static int8_t int8_input[1392];
static int8_t logits[NUM_CLASSES];

void setup() {
    Serial.setRxBufferSize(8192); // Prevent RX overflow on 5,572-byte SCAN packets
    Serial.begin(115200);
    while (!Serial && millis() < 3000); // Wait for Serial USB monitor

    Serial.println();
    Serial.println("==========================================================");
    Serial.println("   RAMAN-EDGE: Autonomous ESP32 Spectroscopy TinyML");
    Serial.println("   Hardware: Tensilica Xtensa LX6 @ 240 MHz");
    Serial.println("   Chemical Library: 63 Mineral & Chemical Classes");
    Serial.println("   Memory Mode: INT8 Fixed-Point (Zero Cloud Dependency)");
    Serial.println("==========================================================");

    // Load embedded sample test spectrum for verification
    for (int i = 0; i < 1392; i++) {
        raw_buffer[i] = SAMPLE_RAW_SPECTRUM[i];
    }
    Serial.printf("[SETUP] Loaded embedded calibration spectrum: %s\n", SAMPLE_GROUND_TRUTH);
    Serial.println("[SETUP] System ready for spectral classification.");
    Serial.println("Commands:");
    Serial.println("  'TEST'  -> Run full DSP + CNN classification on embedded spectrum");
    Serial.println("  'BENCH' -> Run 1,000 physical benchmark iterations with Mean +- Std Dev");
    Serial.println("  'SCAN'  -> Binary streaming mode (b'SCAN' + 1392 float32 payload)");
    Serial.println("----------------------------------------------------------");
}

void run_physical_benchmark(int iterations) {
    Serial.println("\n==========================================================");
    Serial.printf("   STARTING PHYSICAL ESP32 HARDWARE BENCHMARK (%d RUNS)\n", iterations);
    Serial.println("   Measuring full DSP + INT8 CNN latency, jitter, and throughput...");
    Serial.println("==========================================================");

    // Warm-up run
    for (int j = 0; j < 1392; j++) raw_buffer[j] = SAMPLE_RAW_SPECTRUM[j];
    despike_spectrum(raw_buffer, 1392, 6.0f);
    baseline_subtract(raw_buffer, 1392, 10);
    savgol_filter(raw_buffer, 1392);
    normalize_to_int8(raw_buffer, int8_input, 1392);
    run_raman_inference(int8_input, logits);

    double sum_despike = 0, sum_base = 0, sum_sg = 0;
    double sum_us = 0, sum_sq_us = 0;
    uint32_t min_us = 0xFFFFFFFF;
    uint32_t max_us = 0;

    for (int i = 0; i < iterations; i++) {
        for (int j = 0; j < 1392; j++) raw_buffer[j] = SAMPLE_RAW_SPECTRUM[j];

        uint32_t t0 = micros();
        despike_spectrum(raw_buffer, 1392, 6.0f);
        uint32_t d_us = micros() - t0;

        uint32_t t1 = micros();
        baseline_subtract(raw_buffer, 1392, 10);
        uint32_t b_us = micros() - t1;

        uint32_t t2 = micros();
        savgol_filter(raw_buffer, 1392);
        normalize_to_int8(raw_buffer, int8_input, 1392);
        uint32_t s_us = micros() - t2;

        uint32_t t_start = micros();
        run_raman_inference(int8_input, logits);
        uint32_t elapsed = micros() - t_start;

        sum_despike += d_us;
        sum_base += b_us;
        sum_sg += s_us;
        sum_us += elapsed;
        sum_sq_us += (double)elapsed * (double)elapsed;
        if (elapsed < min_us) min_us = elapsed;
        if (elapsed > max_us) max_us = elapsed;

        if ((i + 1) % 250 == 0) {
            Serial.printf("  Progress: %4d / %4d iterations completed...\n", i + 1, iterations);
        }
    }

    double mean_despike = sum_despike / iterations;
    double mean_base = sum_base / iterations;
    double mean_sg = sum_sg / iterations;
    double mean_us = sum_us / iterations;
    double mean_e2e_us = mean_despike + mean_base + mean_sg + mean_us;
    double variance = (sum_sq_us / iterations) - (mean_us * mean_us);
    double std_us = (variance > 0) ? sqrt(variance) : 0;

    double mean_ms = mean_us / 1000.0;
    double std_ms = std_us / 1000.0;
    double throughput = 1000000.0 / mean_us;
    double e2e_throughput = 1000000.0 / mean_e2e_us;

    Serial.println("\n================ PHYSICAL BENCHMARK RESULTS ================");
    Serial.printf("Target Hardware            : ESP32 Xtensa LX6 @ %d MHz\n", getCpuFrequencyMhz());
    Serial.printf("Total Benchmark Scans      : %d\n", iterations);
    Serial.printf("Mean Despike Latency       : %.2f ms (%.1f us)\n", mean_despike / 1000.0, mean_despike);
    Serial.printf("Mean Baseline Latency      : %.2f ms (%.1f us)\n", mean_base / 1000.0, mean_base);
    Serial.printf("Mean SavGol+Norm Latency   : %.2f ms (%.1f us)\n", mean_sg / 1000.0, mean_sg);
    Serial.printf("Mean Physical Latency      : %.2f ms (%.1f us)\n", mean_ms, mean_us);
    Serial.printf("Latency Standard Deviation : +- %.2f ms (+- %.1f us)\n", std_ms, std_us);
    Serial.printf("Min / Max Hardware Latency : %.2f ms / %.2f ms\n", min_us / 1000.0, max_us / 1000.0);
    Serial.printf("Physical Edge Throughput   : %.1f scans/second (CNN) | %.1f scans/second (E2E)\n", throughput, e2e_throughput);
    Serial.printf("Mean E2E Pipeline Latency  : %.2f ms (%.1f us)\n", mean_e2e_us / 1000.0, mean_e2e_us);
    Serial.println("============================================================\n");
}

void run_classification(float* spectrum, const char* expected_name) {
    Serial.println("\n>>> Beginning On-Device Analysis Pipeline...");
    uint32_t t_start = micros();

    // Stage 1: Cosmic Ray Spike Removal
    uint32_t t0 = micros();
    despike_spectrum(spectrum, 1392, 6.0f);
    uint32_t t_despike = micros() - t0;

    // Stage 2: ModPoly Fluorescence Baseline Subtraction (5th Degree, 10 Iterations)
    uint32_t t1 = micros();
    baseline_subtract(spectrum, 1392, 10);
    uint32_t t_baseline = micros() - t1;

    // Stage 3: Savitzky-Golay Filtering & Normalization
    uint32_t t2 = micros();
    savgol_filter(spectrum, 1392);
    normalize_to_int8(spectrum, int8_input, 1392);
    uint32_t t_filter = micros() - t2;

    // Stage 4: INT8 Neural Network Inference
    uint32_t t3 = micros();
    int pred_class = run_raman_inference(int8_input, logits);
    uint32_t t_nn = micros() - t3;

    uint32_t total_time = micros() - t_start;

    // Report Results
    Serial.println("=================== CLASSIFICATION REPORT ===================");
    Serial.printf("Predicted Chemical : %s\n", CHEMICAL_CLASSES[pred_class]);
    if (expected_name) {
        Serial.printf("Ground Truth Label : %s\n", expected_name);
        if (strcmp(CHEMICAL_CLASSES[pred_class], expected_name) == 0) {
            Serial.println("Status Match       : [SUCCESS] Exact Identification");
        } else {
            Serial.println("Status Match       : [MISMATCH] Review Secondary Peaks");
        }
    }
    Serial.println("-------------------------------------------------------------");
    Serial.println("Execution Latency Profile:");
    Serial.printf("  - Cosmic Despiking     : %6u us  (%.2f ms)\n", t_despike, t_despike / 1000.0f);
    Serial.printf("  - Baseline Correction  : %6u us  (%.2f ms)\n", t_baseline, t_baseline / 1000.0f);
    Serial.printf("  - Savitzky-Golay & Norm: %6u us  (%.2f ms)\n", t_filter, t_filter / 1000.0f);
    Serial.printf("  - INT8 1D-CNN Inference: %6u us  (%.2f ms)\n", t_nn, t_nn / 1000.0f);
    Serial.printf("TOTAL TIME ELAPSED       : %6u us  (%.2f ms)\n", total_time, total_time / 1000.0f);
    Serial.printf("Inference Throughput     : %.1f scans/second\n", 1000000.0f / total_time);
    Serial.println("=============================================================");
}

void loop() {
    // Run automated self-test on boot
    static bool boot_test_done = false;
    if (!boot_test_done) {
        delay(1000);
        run_classification(raw_buffer, SAMPLE_GROUND_TRUTH);
        boot_test_done = true;
    }

    // Check Serial for user command
    if (Serial.available()) {
        // Binary streaming mode: Check for 'SCAN' packet header
        if (Serial.peek() == 'S') {
            char hdr[4];
            int n = Serial.readBytes(hdr, 4);
            if (n == 4 && hdr[0] == 'S' && hdr[1] == 'C' && hdr[2] == 'A' && hdr[3] == 'N') {
                uint8_t* byte_buf = (uint8_t*)raw_buffer;
                int bytes_needed = 1392 * sizeof(float);
                int bytes_read = 0;
                uint32_t t_start_read = millis();
                while (bytes_read < bytes_needed && (millis() - t_start_read < 3000)) {
                    int avail = Serial.available();
                    if (avail > 0) {
                        int to_read = (avail < bytes_needed - bytes_read) ? avail : (bytes_needed - bytes_read);
                        Serial.readBytes((char*)(byte_buf + bytes_read), to_read);
                        bytes_read += to_read;
                    }
                }

                if (bytes_read == bytes_needed) {
                    uint32_t t_start = micros();
                    despike_spectrum(raw_buffer, 1392, 6.0f);
                    baseline_subtract(raw_buffer, 1392, 10);
                    savgol_filter(raw_buffer, 1392);
                    normalize_to_int8(raw_buffer, int8_input, 1392);
                    int pred_class = run_raman_inference(int8_input, logits);
                    uint32_t time_us = micros() - t_start;

                    // Calibrated softmax confidence using dequantized logits (s_a5)
                    float scaled_logits[NUM_CLASSES];
                    float max_l = (float)logits[0] * OUTPUT_LOGIT_SCALE;
                    for (int c = 0; c < NUM_CLASSES; c++) {
                        scaled_logits[c] = (float)logits[c] * OUTPUT_LOGIT_SCALE;
                        if (scaled_logits[c] > max_l) max_l = scaled_logits[c];
                    }
                    float sum_exp = 0.0f;
                    for (int c = 0; c < NUM_CLASSES; c++) {
                        sum_exp += expf(scaled_logits[c] - max_l);
                    }
                    float conf_pct = (expf(scaled_logits[pred_class] - max_l) / (sum_exp > 1e-8f ? sum_exp : 1.0f)) * 100.0f;

                    // Return 12-byte response packet: [pred_class (int32), conf_pct (float32), time_us (int32)]
                    int32_t p_id = (int32_t)pred_class;
                    int32_t t_us = (int32_t)time_us;
                    Serial.write((const uint8_t*)&p_id, sizeof(int32_t));
                    Serial.write((const uint8_t*)&conf_pct, sizeof(float));
                    Serial.write((const uint8_t*)&t_us, sizeof(int32_t));
                    Serial.flush();
                    return;
                }
            }
        }

        String cmd = Serial.readStringUntil('\n');
        cmd.trim();
        if (cmd.equalsIgnoreCase("TEST")) {
            for (int i = 0; i < 1392; i++) raw_buffer[i] = SAMPLE_RAW_SPECTRUM[i];
            run_classification(raw_buffer, SAMPLE_GROUND_TRUTH);
        } else if (cmd.equalsIgnoreCase("BENCH")) {
            run_physical_benchmark(1000);
        }
    }
    delay(100);
}
