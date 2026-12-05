#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if ((int32_t)u < 0) u = (uint32_t)((int32_t)u - d);
    else u = (uint32_t)((int32_t)u + d);
    float r; memcpy(&r, &u, 4); return r;
}

static int run2_1st(float b0a, float b1a, float a1a, float b0b, float b1b, float a1b, const float *ref) {
    double c4[40] = {0};
    for (int ch = 0; ch < 4; ch++) {
        c4[0*20 + ch*5 + 0] = b0a; c4[0*20 + ch*5 + 1] = b1a; c4[0*20 + ch*5 + 3] = a1a;
        c4[1*20 + ch*5 + 0] = b0b; c4[1*20 + ch*5 + 1] = b1b; c4[1*20 + ch*5 + 3] = a1b;
    }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c4, 2, 4);
    float in0[512] = {0}, o0[512], o1[512], o2[512], o3[512];
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { o0, o1, o2, o3 };
    vDSP_biquadm(s, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(s);
    int d = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &o0[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

void crack_s7(const float *ref) {
    double g7 = 1.3668286800384521, f0 = 1539.9212646484375, f1 = 1026.6142578125;
    double G = pow(10.0, g7/20.0), A = sqrt(G);
    double K = tan(M_PI * sqrt(f0*f1) / 48000.0);
    // sec0 = s7_b (pole wp, zero wc), sec1 = s7_a (pole wc, zero wz)
    float b0_0 = (float)((1+K)/(1/A+K)), b1_0 = (float)((K-1)/(1/A+K)), a1_0 = (float)((K-1/A)/(1/A+K));
    float b0_1 = (float)((A+K)/(1+K)),   b1_1 = (float)((K-A)/(1+K)),   a1_1 = (float)((K-1)/(1+K));
    int best = 999;
    int best_d[6] = {0};
    for (int d0 = -2; d0 <= 2; d0++)
    for (int d1 = -2; d1 <= 2; d1++)
    for (int d2 = -2; d2 <= 2; d2++)
    for (int d3 = -2; d3 <= 2; d3++)
    for (int d4 = -2; d4 <= 2; d4++)
    for (int d5 = -2; d5 <= 2; d5++) {
        float x0 = step_ulp(b0_0, d0), x1 = step_ulp(b1_0, d1), x2 = step_ulp(a1_0, d2);
        float y0 = step_ulp(b0_1, d3), y1 = step_ulp(b1_1, d4), y2 = step_ulp(a1_1, d5);
        // Quick filter on h[0] = x0 * y0
        float h0 = x0 * y0;
        uint32_t u0, ur; memcpy(&u0, &h0, 4); memcpy(&ur, &ref[0], 4);
        if (u0 != ur) continue;
        int d = run2_1st(x0, x1, x2, y0, y1, y2, ref);
        if (d < best) {
            best = d;
            best_d[0]=d0; best_d[1]=d1; best_d[2]=d2; best_d[3]=d3; best_d[4]=d4; best_d[5]=d5;
            if (d == 0) goto done;
        }
    }
done:
    printf("crack_s7 (b,a): best diffs=%d/512 deltas=(%d,%d,%d | %d,%d,%d)\n",
        best, best_d[0], best_d[1], best_d[2], best_d[3], best_d[4], best_d[5]);
}
