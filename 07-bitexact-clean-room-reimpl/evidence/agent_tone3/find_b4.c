
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x == 0.0f) return 0.0f;
    if ((int32_t)u < 0) u = (uint32_t)((int32_t)u - d);
    else u = (uint32_t)((int32_t)u + d);
    float r; memcpy(&r, &u, 4); return r;
}

static int run2_cmp(const double c[10], const float *ref, size_t n) {
    double c4[40];
    for (int s = 0; s < 2; s++)
        for (int ch = 0; ch < 4; ch++)
            for (int j = 0; j < 5; j++) c4[(s*4 + ch)*5 + j] = c[s*5 + j];
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, 2, 4);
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

void find_butter4(float fc, int is_hp, const float *ref) {
    const double PId = 3.14159265358979323846;
    double K = tan(PId * (double)fc / 48000.0);
    double K2 = K * K;
    float a1_0[2], a2_0[2], b0_0[2];
    for (int k = 0; k < 2; k++) {
        double d = 2.0 * sin(PId * (2*k+1) / 8.0);
        double a0 = 1.0 + d*K + K2;
        a1_0[k] = (float)(2.0*(K2-1.0)/a0);
        a2_0[k] = (float)((1.0-d*K+K2)/a0);
        b0_0[k] = (float)((is_hp ? 1.0 : K2)/a0);
    }
    int best = 999999;
    int best_u[6] = {0};
    // Search da1, da2 in [-2, 2], db0 in [-12, 12] for sec0 and sec1 (check h[0] = b0_0*b0_1 first!)
    for (int db0 = -12; db0 <= 12; db0++) {
        float b0 = step_ulp(b0_0[0], db0);
        for (int db1 = -12; db1 <= 12; db1++) {
            float b1 = step_ulp(b0_0[1], db1);
            if (b0 * b1 != ref[0]) continue;
            for (int da10 = -2; da10 <= 2; da10++)
            for (int da20 = -2; da20 <= 2; da20++)
            for (int da11 = -2; da11 <= 2; da11++)
            for (int da21 = -2; da21 <= 2; da21++) {
                double c[10] = {
                    b0, (is_hp?-2.0:2.0)*b0, b0, step_ulp(a1_0[0], da10), step_ulp(a2_0[0], da20),
                    b1, (is_hp?-2.0:2.0)*b1, b1, step_ulp(a1_0[1], da11), step_ulp(a2_0[1], da21)
                };
                int d = run2_cmp(c, ref, 256);
                if (d < best) {
                    best = d;
                    best_u[0]=db0; best_u[1]=da10; best_u[2]=da20;
                    best_u[3]=db1; best_u[4]=da11; best_u[5]=da21;
                    if (d == 0) goto done;
                }
            }
        }
    }
done:
    printf("Butter4 %s @ %.4f: best diffs=%d | sec0(db0=%+d da1=%+d da2=%+d) sec1(db0=%+d da1=%+d da2=%+d)\n",
           is_hp ? "HPF" : "LPF", fc, best, best_u[0], best_u[1], best_u[2], best_u[3], best_u[4], best_u[5]);
}
