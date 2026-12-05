
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#pragma STDC FP_CONTRACT OFF

void run_vdsp_vgen(float a, float b, float *out, size_t n) {
    vDSP_vgen(&a, &b, out, 1, n);
}

void run_vdsp_vramp(float a, float step, float *out, size_t n) {
    vDSP_vramp(&a, &step, out, 1, n);
}
