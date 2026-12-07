// Master Raman Inference Engine for ESP32 Xtensa LX6
// Select between the baseline scalar engine and the optimized engine:
//   0 = Baseline Scalar C++ (Reference implementation, ~71.35 ms)
//   1 = Optimized Engine (Pointer Hoisting, 8-way Unrolling, O3 Pragmas)
#ifndef RAMAN_INFERENCE_ENGINE_H
#define RAMAN_INFERENCE_ENGINE_H

#define USE_OPTIMIZED_ENGINE 1

#if USE_OPTIMIZED_ENGINE
#include "raman_inference_engine_optimized.h"
static inline int run_raman_inference(const int8_t* input_spectrum, int8_t* output_logits) {
    return run_raman_inference_optimized(input_spectrum, output_logits);
}
#else
#include "raman_inference_engine_baseline.h"
static inline int run_raman_inference(const int8_t* input_spectrum, int8_t* output_logits) {
    return run_raman_inference_baseline(input_spectrum, output_logits);
}
#endif

#endif // RAMAN_INFERENCE_ENGINE_H
