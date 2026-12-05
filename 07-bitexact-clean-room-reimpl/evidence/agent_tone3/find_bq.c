
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if (x == 0.0f) return 0.0f;
    if ((int32_t)u < 0) u = (uint32_t)((int32_t)u - d);
    else u = (uint32_t)((int32_t)u + d);
    float r; memcpy(&r, &u, 4); return r;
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

// Given ref[0..n-1] and initial LS fit (a1_0, a2_0), find EXACT f32 (b0,b1,b2,a1,a2)!
void find_exact_bq(double a1d, double a2d, const float *ref, size_t n, float out5[5]) {
    float b0 = ref[0];
    float a1_0 = (float)a1d, a2_0 = (float)a2d;
    int best = 999999;
    float best5[5] = {0};
    // For each (da1, da2), b1 and b2 are tightly pinned by ref[1] and ref[2]:
    //   ref[1] ~ b1 - a1*b0 => b1 ~ ref[1] + a1*b0
    //   ref[2] ~ b2 - a1*ref[1] - a2*b0 => b2 ~ ref[2] + a1*ref[1] + a2*b0
    for (int da1 = -8; da1 <= 8; da1++) {
        float a1 = step_ulp(a1_0, da1);
        float b1_est = (float)((double)ref[1] + (double)a1 * (double)b0);
        for (int da2 = -8; da2 <= 8; da2++) {
            float a2 = step_ulp(a2_0, da2);
            float b2_est = (float)((double)ref[2] + (double)a1 * (double)ref[1] + (double)a2 * (double)b0);
            for (int db1 = -2; db1 <= 2; db1++) {
                float b1 = step_ulp(b1_est, db1);
                for (int db2 = -2; db2 <= 2; db2++) {
                    float b2 = step_ulp(b2_est, db2);
                    int d = run1_cmp(b0, b1, b2, a1, a2, ref, n);
                    if (d < best) {
                        best = d;
                        best5[0]=b0; best5[1]=b1; best5[2]=b2; best5[3]=a1; best5[4]=a2;
                        if (d == 0) goto done;
                    }
                }
            }
        }
    }
done:
    for (int i = 0; i < 5; i++) out5[i] = best5[i];
    printf("  exact_bq diffs=%d: b0=%.9f b1=%.9f b2=%.9f a1=%.9f a2=%.9f\n", best, best5[0], best5[1], best5[2], best5[3], best5[4]);
}
