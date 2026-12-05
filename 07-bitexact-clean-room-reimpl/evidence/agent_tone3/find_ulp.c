
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static float step_ulp(float x, int d) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if (x == 0.0f) return 0.0f;
    if ((int32_t)u < 0) u = (uint32_t)((int32_t)u - d);
    else u = (uint32_t)((int32_t)u + d);
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static int run1_cmp(float b0, float b1, float b2, float a1, float a2, const float *ref, size_t n) {
    double c4[20];
    for (int ch = 0; ch < 4; ch++) {
        c4[ch*5+0] = b0; c4[ch*5+1] = b1; c4[ch*5+2] = b2; c4[ch*5+3] = a1; c4[ch*5+4] = a2;
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, 1, 4);
    float in0[512] = {0}, o0[512], o1[512], o2[512], o3[512];
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { o0, o1, o2, o3 };
    vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)n);
    vDSP_biquadm_DestroySetup(setup);
    int d = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &o0[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

// Search exact f32 coeffs for 1st-order (b0, b1, 0, a1, 0)
void find_exact_1st(double b0d, double b1d, double a1d, const float *ref, size_t n) {
    float b0_0 = (float)b0d, b1_0 = (float)b1d, a1_0 = (float)a1d;
    // b0 is ALWAYS ref[0]!
    float b0 = ref[0];
    int best = 999999;
    int bi=0, ai=0;
    for (int db1 = -8; db1 <= 8; db1++) {
        for (int da1 = -8; da1 <= 8; da1++) {
            int d = run1_cmp(b0, step_ulp(b1_0, db1), 0.0f, step_ulp(a1_0, da1), 0.0f, ref, n);
            if (d < best) { best = d; bi = db1; ai = da1; }
            if (d == 0) goto done1;
        }
    }
done1:
    {
        int db0 = 0;
        for (int k = -16; k <= 16; k++) if (step_ulp(b0_0, k) == b0) db0 = k;
        float b1 = step_ulp(b1_0, bi), a1 = step_ulp(a1_0, ai);
        printf("  1st-order best diffs=%d: ULP offsets from f64: db0=%+d db1=%+d da1=%+d\n", best, db0, bi, ai);
        printf("    exact f32: b0=%.10f b1=%.10f a1=%.10f\n", b0, b1, a1);
        printf("    f64  vals: b0=%.10f b1=%.10f a1=%.10f\n", b0d, b1d, a1d);
    }
}

// Search exact f32 coeffs for 2nd-order Butter (b0, +-2*b0, b0, a1, a2) or general (b0, b1, b2, a1, a2)
void find_exact_2nd_sym(double b0d, int sgn, double a1d, double a2d, const float *ref, size_t n) {
    float b0_0 = (float)b0d, a1_0 = (float)a1d, a2_0 = (float)a2d;
    float b0 = ref[0];
    int db0 = 0;
    for (int k = -32; k <= 32; k++) if (step_ulp(b0_0, k) == b0) db0 = k;
    int best = 999999;
    int ba1=0, ba2=0, bb1=0, bb2=0;
    // First search assuming b1 = sgn*2*b0, b2 = b0
    for (int da1 = -6; da1 <= 6; da1++) {
        for (int da2 = -6; da2 <= 6; da2++) {
            float a1 = step_ulp(a1_0, da1), a2 = step_ulp(a2_0, da2);
            int d = run1_cmp(b0, (float)(sgn*2)*b0, b0, a1, a2, ref, n);
            if (d < best) { best = d; ba1 = da1; ba2 = da2; }
            if (d == 0) goto done2;
        }
    }
    // If not 0, also allow b1, b2 +-2 ULP
    if (best > 0) {
        for (int da1 = -6; da1 <= 6; da1++) {
            for (int da2 = -6; da2 <= 6; da2++) {
                float a1 = step_ulp(a1_0, da1), a2 = step_ulp(a2_0, da2);
                for (int db1 = -2; db1 <= 2; db1++) {
                    for (int db2 = -2; db2 <= 2; db2++) {
                        int d = run1_cmp(b0, step_ulp((float)(sgn*2)*b0, db1), step_ulp(b0, db2), a1, a2, ref, n);
                        if (d < best) { best = d; ba1 = da1; ba2 = da2; bb1 = db1; bb2 = db2; }
                        if (d == 0) goto done2;
                    }
                }
            }
        }
    }
done2:
    printf("  2nd-order best diffs=%d: ULP offsets from f64: db0=%+d (db1=%+d db2=%+d rel to b0) da1=%+d da2=%+d\n", best, db0, bb1, bb2, ba1, ba2);
    float a1 = step_ulp(a1_0, ba1), a2 = step_ulp(a2_0, ba2);
    printf("    exact f32: b0=%.10f b1=%.10f b2=%.10f a1=%.10f a2=%.10f\n", b0, step_ulp((float)(sgn*2)*b0, bb1), step_ulp(b0, bb2), a1, a2);
    printf("    f64  vals: b0=%.10f b1=%.10f b2=%.10f a1=%.10f a2=%.10f\n", b0d, sgn*2*b0d, b0d, a1d, a2d);
}
