
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

void search_hp3(const float *ref, size_t n) {
    const double PId = 3.14159265358979323846;
    double K = tan(PId * 90.0 / 48000.0);
    double d2 = 1.0 + K + K * K;
    float a1_2_0 = (float)(2.0 * (K * K - 1.0) / d2);
    float a2_2_0 = (float)((1.0 - K + K * K) / d2);
    double d1 = 1.0 + K;
    float a1_1_0 = (float)((K - 1.0) / d1);
    float b0_1_0 = (float)(1.0 / d1);
    float b0_2_0 = (float)(1.0 / d2);
    printf("base: s2=(%.9f, %.9f, %.9f) s1=(%.9f, %.9f)\n", b0_2_0, a1_2_0, a2_2_0, b0_1_0, a1_1_0);
    printf("norm: s2_b0=%.9f s1_b0=%.9f\n", ((1.0f+a2_2_0)-a1_2_0)*0.25f, (1.0f-a1_1_0)*0.5f);

    float inL[512]={0}, inR[512]={0}, outL[512], outR[512];
    inL[0] = 1.0f; inR[0] = 1.0f;
    const float *ins[2] = {inL, inR};
    float *outs[2] = {outL, outR};

    for (int ord = 0; ord < 2; ord++)
    for (int da1_1 = -2; da1_1 <= 2; da1_1++)
    for (int da1_2 = -2; da1_2 <= 2; da1_2++)
    for (int da2_2 = -2; da2_2 <= 2; da2_2++)
    for (int bm = 0; bm < 2; bm++) {
        float a1_1 = a1_1_0; for (int t=0; t<abs(da1_1); t++) a1_1 = nextafterf(a1_1, da1_1>0?10.0f:-10.0f);
        float a1_2 = a1_2_0; for (int t=0; t<abs(da1_2); t++) a1_2 = nextafterf(a1_2, da1_2>0?10.0f:-10.0f);
        float a2_2 = a2_2_0; for (int t=0; t<abs(da2_2); t++) a2_2 = nextafterf(a2_2, da2_2>0?10.0f:-10.0f);
        float b0_1 = bm ? b0_1_0 : ((1.0f - a1_1) * 0.5f);
        float b0_2 = bm ? b0_2_0 : (((1.0f + a2_2) - a1_2) * 0.25f);
        double coeffs[20];
        for (int ch = 0; ch < 2; ch++) {
            double *p0 = coeffs + (ord==0?0:10) + ch*5;
            double *p1 = coeffs + (ord==0?10:0) + ch*5;
            p0[0]=b0_2; p0[1]=-2.0f*b0_2; p0[2]=b0_2; p0[3]=a1_2; p0[4]=a2_2;
            p1[0]=b0_1; p1[1]=-b0_1;      p1[2]=0.0;  p1[3]=a1_1; p1[4]=0.0;
        }
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(coeffs, 2, 2);
        vDSP_biquadm(s, ins, 1, outs, 1, n);
        vDSP_biquadm_DestroySetup(s);
        int diffs = 0; float mx = 0;
        for (size_t i = 0; i < n; i++) {
            if (memcmp(&outL[i], &ref[i], 4) != 0) diffs++;
            float e = fabsf(outL[i] - ref[i]);
            if (e > mx) mx = e;
        }
        if (diffs <= 5 || mx < 2e-7f) {
            printf("HIT ord=%d bm=%d d=(%d,%d,%d): diffs=%d/%zu max=%.3e\n", ord, bm, da1_1, da1_2, da2_2, diffs, n, mx);
        }
    }
}
