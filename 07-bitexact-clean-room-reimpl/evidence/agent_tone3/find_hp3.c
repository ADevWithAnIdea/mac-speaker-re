
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static float step(float x, int d) {
    for (int i = 0; i < abs(d); i++) x = nextafterf(x, d > 0 ? 1e30f : -1e30f);
    return x;
}

void find_hp3(const float *ref, size_t n) {
    const double PId = 3.14159265358979323846;
    double K = tan(PId * 90.0 / 48000.0);
    double d2 = 1.0 + K + K * K, d1 = 1.0 + K;
    float a1_2_0 = (float)(2.0 * (K * K - 1.0) / d2);
    float a2_2_0 = (float)((1.0 - K + K * K) / d2);
    float a1_1_0 = (float)((K - 1.0) / d1);
    float b0_2_0 = (float)(1.0 / d2);
    float b0_1_0 = (float)(1.0 / d1);

    float in[2][512]={0}, out[2][512]={0};
    in[0][0] = 1.0f; in[1][0] = 1.0f;
    const float *ins[2] = {in[0], in[1]};
    float *outs[2] = {out[0], out[1]};

    for (int ord = 0; ord < 2; ord++)
    for (int da1_1 = -2; da1_1 <= 2; da1_1++)
    for (int da1_2 = -2; da1_2 <= 2; da1_2++)
    for (int da2_2 = -2; da2_2 <= 2; da2_2++)
    for (int db1 = -2; db1 <= 2; db1++)
    for (int db2 = -2; db2 <= 2; db2++) {
        float a1_1 = step(a1_1_0, da1_1);
        float a1_2 = step(a1_2_0, da1_2);
        float a2_2 = step(a2_2_0, da2_2);
        float b0_1 = step(b0_1_0, db1);
        float b0_2 = step(b0_2_0, db2);
        // quick check h[0] = b0_1 * b0_2
        if (fabsf(b0_1 * b0_2 - ref[0]) > 1e-7f) continue;
        double coeffs[20];
        for (int c=0;c<2;c++) {
            double *p0 = coeffs + (ord==0?0:10) + c*5;
            double *p1 = coeffs + (ord==0?10:0) + c*5;
            p0[0]=b0_2; p0[1]=-2.0f*b0_2; p0[2]=b0_2; p0[3]=a1_2; p0[4]=a2_2;
            p1[0]=b0_1; p1[1]=-b0_1;      p1[2]=0.0;  p1[3]=a1_1; p1[4]=0.0;
        }
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(coeffs, 2, 2);
        vDSP_biquadm(s, ins, 1, outs, 1, n);
        vDSP_biquadm_DestroySetup(s);
        int diffs = 0;
        for (size_t i = 0; i < n; i++) if (memcmp(&out[0][i], &ref[i], 4) != 0) diffs++;
        if (diffs <= 10) {
            printf("EXACT HIT ord=%d da=(%d,%d,%d) db=(%d,%d): diffs=%d/%zu\n",
                   ord, da1_1, da1_2, da2_2, db1, db2, diffs, n);
            printf("  s2: b0=%.9f a1=%.9f a2=%.9f\n", b0_2, a1_2, a2_2);
            printf("  s1: b0=%.9f a1=%.9f\n", b0_1, a1_1);
        }
    }
}
