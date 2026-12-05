
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static int run_bqm_cmp(const double *coeffs, size_t n_sec, const float *ref, size_t n) {
    double *c4 = (double *)malloc(n_sec * 4 * 5 * sizeof(double));
    for (size_t s = 0; s < n_sec; s++)
        for (int ch = 0; ch < 4; ch++)
            for (int j = 0; j < 5; j++) c4[(s*4 + ch)*5 + j] = coeffs[s*5 + j];
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)n_sec, 4);
    float in0[512] = {0}, o0[512], o1[512], o2[512], o3[512];
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { o0, o1, o2, o3 };
    vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)n);
    vDSP_biquadm_DestroySetup(setup);
    free(c4);
    int d = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &o0[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

// Test factored 1st-order shelf s1 * s2 in various f32/f64 forms!
// Also test: what if s1 is a shelf from wz->wc with b0=(1+wz)/(1+wc)*G_half, OR b0=(G_half + K)/(1 + K)?
void test_s1s2(float g, float f0, float f1, const float *ref) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    float fs = 48000.0f;

    // Form 1: f32 tanf, powf, s1 then s2 and s2 then s1
    for (int mode = 0; mode < 4; mode++) {
        double c[10];
        if (mode == 0 || mode == 1) {
            float fc = sqrtf(f0 * f1);
            float K = tanf(PIf * fc / fs);
            float sG = powf(10.0f, g / 40.0f);
            float wp = K * sG, wz = K / sG;
            float s1_0 = (K/wz)*(1.0f+wz)/(1.0f+K), s1_1 = (K/wz)*(wz-1.0f)/(1.0f+K), s1_a = (K-1.0f)/(1.0f+K);
            float s2_0 = (wp/K)*(1.0f+K)/(1.0f+wp), s2_1 = (wp/K)*(K-1.0f)/(1.0f+wp), s2_a = (wp-1.0f)/(1.0f+wp);
            if (mode == 0) {
                c[0]=s1_0; c[1]=s1_1; c[2]=0; c[3]=s1_a; c[4]=0;
                c[5]=s2_0; c[6]=s2_1; c[7]=0; c[8]=s2_a; c[9]=0;
            } else {
                c[0]=s2_0; c[1]=s2_1; c[2]=0; c[3]=s2_a; c[4]=0;
                c[5]=s1_0; c[6]=s1_1; c[7]=0; c[8]=s1_a; c[9]=0;
            }
        } else {
            // Form 2: s1 = (K + sG)/(K + 1) ... wait: (1 + s/wz)/(1 + s/wc) with s = (1-z^-1)/(1+z^-1):
            // = (K + sG - (sG - K)z^-1) / (K + 1 - (1 - K)z^-1)!
            // s2 = (1 + s/wc)/(1 + s/wp) = (K + 1 - (1 - K)z^-1) / (K + 1/sG - (1/sG - K)z^-1)!
            float fc = sqrtf(f0 * f1);
            float K = tanf(PIf * fc / fs);
            float sG = powf(10.0f, g / 40.0f);
            float isG = 1.0f / sG;
            float a0_1 = K + 1.0f;
            float s1_0 = (K + sG)/a0_1, s1_1 = (K - sG)/a0_1, s1_a = (K - 1.0f)/a0_1;
            float a0_2 = K + isG;
            float s2_0 = (K + 1.0f)/a0_2, s2_1 = (K - 1.0f)/a0_2, s2_a = (K - isG)/a0_2;
            if (mode == 2) {
                c[0]=s1_0; c[1]=s1_1; c[2]=0; c[3]=s1_a; c[4]=0;
                c[5]=s2_0; c[6]=s2_1; c[7]=0; c[8]=s2_a; c[9]=0;
            } else {
                c[0]=s2_0; c[1]=s2_1; c[2]=0; c[3]=s2_a; c[4]=0;
                c[5]=s1_0; c[6]=s1_1; c[7]=0; c[8]=s1_a; c[9]=0;
            }
        }
        int d = run_bqm_cmp(c, 2, ref, 200);
        printf("  mode %d: diffs(0..200)=%d\n", mode, d);
    }
    // Form 3: WHAT IF IT IS TWO 1ST-ORDER SECTIONS: ONE AT f0 (HighShelf +g/2?) AND ONE AT f1? No, pole was p1 = K*sG!
    // Form 4: WHAT IF IT IS 1ST-ORDER SHELF WITH b0=1, b1=-p_z, a1=-p_p, CASCADED WITH A PURE GAIN SECTION? No, where would p_wc come from?!
    // Form 5: WAIT A SECOND! What if it is 1st-order HIGH-PASS (pole at wc!) IN PARALLEL? No, vDSP_biquadm is purely SERIES!
    // Form 6: WHAT IF IT IS s_main (pole p1, zero pz) CASCADED WITH s_cancel (pole p_wc, zero p_wc) computed as (1+wz)/(1+wp) with wz=wp=wc?!
    // Wait: if wz = wp = wc, b0 = (1+wc)/(1+wc) = 1.0, b1 = (wc-1)/(1+wc) = a1! Unless wz != wp by 1 ULP (e.g., wc * 1.0f vs wc / 1.0f)!
    // WAIT A SECOND! Check mode 4: s1*s2 in f64!
    {
        double fc = sqrt((double)f0 * (double)f1);
        double K = tan(PId * fc / 48000.0);
        double sG = sqrt(pow(10.0, (double)g / 20.0));
        double isG = 1.0 / sG;
        double a0_1 = K + 1.0;
        double s1[5] = { (K+sG)/a0_1, (K-sG)/a0_1, 0, (K-1.0)/a0_1, 0 };
        double a0_2 = K + isG;
        double s2[5] = { (K+1.0)/a0_2, (K-1.0)/a0_2, 0, (K-isG)/a0_2, 0 };
        double c12[10], c21[10];
        for (int i=0;i<5;i++) { c12[i]=s1[i]; c12[5+i]=s2[i]; c21[i]=s2[i]; c21[5+i]=s1[i]; }
        printf("  f64 s1->s2: diffs(0..200)=%d\n", run_bqm_cmp(c12, 2, ref, 200));
        printf("  f64 s2->s1: diffs(0..200)=%d\n", run_bqm_cmp(c21, 2, ref, 200));
    }
}
