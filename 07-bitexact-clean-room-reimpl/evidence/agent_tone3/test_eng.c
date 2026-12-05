
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

void test_eng(const float *ref, size_t n) {
    const double PId = 3.14159265358979323846;
    double K = tan(PId * 90.0 / 48000.0);
    double d2 = 1.0 + K + K * K, d1 = 1.0 + K;
    float a1_2_0 = (float)(2.0 * (K * K - 1.0) / d2);
    float a2_2_0 = (float)((1.0 - K + K * K) / d2);
    float a1_1_0 = (float)((K - 1.0) / d1);

    for (int eng = 0; eng < 3; eng++) { // 0=biquadm(2), 1=biquadm(4), 2=biquad(1ch)
        int best_d = 9999; float best_mx = 1e9f; int best_p[5]={0};
        for (int ord = 0; ord < 2; ord++)
        for (int da1_1 = -2; da1_1 <= 2; da1_1++)
        for (int da1_2 = -2; da1_2 <= 2; da1_2++)
        for (int da2_2 = -2; da2_2 <= 2; da2_2++) {
            float a1_1 = a1_1_0; for (int t=0; t<abs(da1_1); t++) a1_1 = nextafterf(a1_1, da1_1>0?10.0f:-10.0f);
            float a1_2 = a1_2_0; for (int t=0; t<abs(da1_2); t++) a1_2 = nextafterf(a1_2, da1_2>0?10.0f:-10.0f);
            float a2_2 = a2_2_0; for (int t=0; t<abs(da2_2); t++) a2_2 = nextafterf(a2_2, da2_2>0?10.0f:-10.0f);
            float b0_1 = (1.0f - a1_1) * 0.5f;
            float b0_2 = ((1.0f + a2_2) - a1_2) * 0.25f;
            float in[4][512]={0}, out[4][512]={0};
            for (int c=0;c<4;c++) in[c][0] = 1.0f;
            if (eng == 0 || eng == 1) {
                int nc = (eng==0)?2:4;
                double coeffs[40];
                for (int c=0;c<nc;c++) {
                    double *p0 = coeffs + (ord==0?0:nc*5) + c*5;
                    double *p1 = coeffs + (ord==0?nc*5:0) + c*5;
                    p0[0]=b0_2; p0[1]=-2.0f*b0_2; p0[2]=b0_2; p0[3]=a1_2; p0[4]=a2_2;
                    p1[0]=b0_1; p1[1]=-b0_1;      p1[2]=0.0;  p1[3]=a1_1; p1[4]=0.0;
                }
                vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(coeffs, 2, nc);
                const float *ins[4] = {in[0], in[1], in[2], in[3]};
                float *outs[4] = {out[0], out[1], out[2], out[3]};
                vDSP_biquadm(s, ins, 1, outs, 1, n);
                vDSP_biquadm_DestroySetup(s);
            } else {
                double coeffs[10];
                double *p0 = coeffs + (ord==0?0:5);
                double *p1 = coeffs + (ord==0?5:0);
                p0[0]=b0_2; p0[1]=-2.0f*b0_2; p0[2]=b0_2; p0[3]=a1_2; p0[4]=a2_2;
                p1[0]=b0_1; p1[1]=-b0_1;      p1[2]=0.0;  p1[3]=a1_1; p1[4]=0.0;
                vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(coeffs, 2);
                float dly[2*2+2] = {0};
                vDSP_biquad(s, dly, in[0], 1, out[0], 1, n);
                vDSP_biquad_DestroySetup(s);
            }
            int diffs = 0; float mx = 0;
            for (size_t i = 0; i < n; i++) {
                if (memcmp(&out[0][i], &ref[i], 4) != 0) diffs++;
                float e = fabsf(out[0][i] - ref[i]);
                if (e > mx) mx = e;
            }
            if (diffs < best_d || (diffs == best_d && mx < best_mx)) {
                best_d = diffs; best_mx = mx;
                best_p[0]=ord; best_p[1]=da1_1; best_p[2]=da1_2; best_p[3]=da2_2;
            }
        }
        printf("eng=%d (0=bqm2,1=bqm4,2=bq1): best diffs=%d/%zu max=%.3e ord=%d d=(%d,%d,%d)\n",
               eng, best_d, n, best_mx, best_p[0], best_p[1], best_p[2], best_p[3]);
    }
}
