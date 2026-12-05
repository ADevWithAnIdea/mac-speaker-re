/* Test ACTUAL native vDSP_biquadm_CreateSetup(double coeffs[5], 1, 1) across fine Q in [0.640..0.660]
 * at fc = 20.0 Hz (bilinear, RBJ, matched-Z, Bessel/Butterworth/etc.) against our 30-point Oracle curve!
 * Also test what happens when passing float-cast coeffs vs full double coeffs to vDSP_biquadm_CreateSetup!
 */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float vdsp_settle(const double coeffs[5], int bs, float g) {
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(coeffs, 1, 1);
    static float in1[512], out[512], ing[512];
    for (int i = 0; i < 512; i++) { in1[i] = 1.0f; ing[i] = g; }
    for (int pos = 0; pos < 16384; pos += bs) {
        const float *in[1] = {in1}; float *ou[1] = {out};
        vDSP_biquadm(s, in, 1, ou, 1, (vDSP_Length)bs);
    }
    for (int pos = 0; pos < 24576; pos += bs) {
        const float *in[1] = {ing}; float *ou[1] = {out};
        vDSP_biquadm(s, in, 1, ou, 1, (vDSP_Length)bs);
    }
    vDSP_biquadm_DestroySetup(s);
    double sum = 0; for (int k = 0; k < bs; k++) sum += out[k];
    return (float)(sum / bs);
}

int main(void) {
    const double g0[15] = { 0.50, 0.60, 0.62, 0.64, 0.645, 0.650, 0.655, 0.66, 0.68, 0.70, 0.728, 0.75, 0.80, 0.90, 1.00 };
    float g[15];
    for (int j = 0; j < 15; j++) g[j] = powf(10.0f, (float)(20.0*log10(g0[j])) / 20.0f);
    const double t4[15] = { 0.5020238, 0.6021223, 0.6218253, 0.6421207, 0.6475294, 0.6522666, 0.6564878, 0.6629673, 0.6826461, 0.7023564, 0.7304112, 0.7529419, 0.8025777, 0.9014541, 1.0040373 };
    const double t8[15] = { 0.5067646, 0.6098386, 0.6292003, 0.6393085, 0.6429239, 0.6516331, 0.6554557, 0.6587257, 0.6820940, 0.7065138, 0.7371279, 0.7531328, 0.8053480, 0.9113538, 1.0136722 };

    /* 1. Compare full-double coeffs vs float-cast coeffs for fc=20.0, Q=0.651326 */
    double K = tan(M_PI * 20.0 / 48000.0);
    double best = 1e9;
    printf("=== Scanning native vDSP_biquadm (double coeffs) at fc=20.0 Hz, Q in [0.640..0.660] ===\n");
    for (int iq = 0; iq <= 2000; iq++) {
        double Q = 0.6400 + iq * 0.00001;
        double d = 1.0 + K/Q + K*K;
        double b0 = K*K/d, a1 = 2*(K*K-1)/d, a2 = (1 - K/Q + K*K)/d;
        /* Check float32 sum = 114 first */
        float a1f = (float)a1, a2f = (float)a2;
        if (fabs((1.0 + (double)a1f + (double)a2f)*16777216.0 - 114.0) > 0.01) continue;
        double cd[5] = { b0, 2*b0, b0, a1, a2 };
        float y8_14 = vdsp_settle(cd, 8, g[14]);
        if (fabs(y8_14 - t8[14]) > 0.0005) continue;
        float y4_14 = vdsp_settle(cd, 4, g[14]);
        if (fabs(y4_14 - t4[14]) > 0.0005) continue;
        double e4=0, e8=0;
        for (int j=0;j<15;j++) {
            e4 += fabs(vdsp_settle(cd, 4, g[j]) - t4[j]);
            e8 += fabs(vdsp_settle(cd, 8, g[j]) - t8[j]);
        }
        if (e4 + e8 < best) {
            best = e4 + e8;
            printf("  DOUBLE HIT Q=%.5f (a1f=%.9f a2f=%.9f) | e4=%.6f e8=%.6f tot=%.6f\n",
                   Q, a1f, a2f, e4, e8, best);
        }
    }

    /* 2. Also check float-cast coeffs passed to native vDSP_biquadm at our exact winner (b0=1.70999374e-6, a1=-1.995981812, a2=0.995988607)
     *    vs Q=0.651326 double coeffs!
     */
    printf("\n=== Scanning fc in [19.80..20.20] (step 0.01) x Q in [0.648..0.656] (step 0.0001) with DOUBLE coeffs ===\n");
    best = 1e9;
    for (int ifc = 0; ifc <= 40; ifc++) {
        double fc = 19.80 + ifc * 0.01;
        double Kf = tan(M_PI * fc / 48000.0);
        for (int iq = 0; iq <= 80; iq++) {
            double Q = 0.648 + iq * 0.0001;
            double d = 1.0 + Kf/Q + Kf*Kf;
            double b0 = Kf*Kf/d, a1 = 2*(Kf*Kf-1)/d, a2 = (1 - Kf/Q + Kf*Kf)/d;
            float a1f = (float)a1, a2f = (float)a2;
            if (fabs((1.0 + (double)a1f + (double)a2f)*16777216.0 - 114.0) > 0.01) continue;
            double cd[5] = { b0, 2*b0, b0, a1, a2 };
            if (fabs(vdsp_settle(cd, 8, g[14]) - t8[14]) > 0.0005) continue;
            if (fabs(vdsp_settle(cd, 4, g[14]) - t4[14]) > 0.0005) continue;
            double e4=0, e8=0;
            for (int j=0;j<15;j++) {
                e4 += fabs(vdsp_settle(cd, 4, g[j]) - t4[j]);
                e8 += fabs(vdsp_settle(cd, 8, g[j]) - t8[j]);
            }
            if (e4 + e8 < best) {
                best = e4 + e8;
                printf("  FC-Q HIT fc=%.3f Q=%.5f (b0=%.9e a1f=%.9f a2f=%.9f) | e4=%.6f e8=%.6f tot=%.6f\n",
                       fc, Q, b0, a1f, a2f, e4, e8, best);
            }
        }
    }

    /* 3. Test RBJ double coeffs at fc=20.0 Hz, Q in [0.640..0.660] */
    printf("\n=== Scanning native vDSP_biquadm (RBJ double) at fc=20.0 Hz, Q in [0.640..0.660] ===\n");
    best = 1e9;
    double w0 = 2.0 * M_PI * 20.0 / 48000.0, cw = cos(w0), sw = sin(w0);
    for (int iq = 0; iq <= 2000; iq++) {
        double Q = 0.6400 + iq * 0.00001;
        double al = sw / (2.0 * Q), a0 = 1.0 + al;
        double b0 = 0.5*(1-cw)/a0, b1 = (1-cw)/a0, a1 = -2*cw/a0, a2 = (1-al)/a0;
        float a1f = (float)a1, a2f = (float)a2;
        if (fabs((1.0 + (double)a1f + (double)a2f)*16777216.0 - 114.0) > 0.01) continue;
        double cd[5] = { b0, b1, b0, a1, a2 };
        if (fabs(vdsp_settle(cd, 8, g[14]) - t8[14]) > 0.0005) continue;
        if (fabs(vdsp_settle(cd, 4, g[14]) - t4[14]) > 0.0005) continue;
        double e4=0, e8=0;
        for (int j=0;j<15;j++) {
            e4 += fabs(vdsp_settle(cd, 4, g[j]) - t4[j]);
            e8 += fabs(vdsp_settle(cd, 8, g[j]) - t8[j]);
        }
        if (e4 + e8 < best) {
            best = e4 + e8;
            printf("  RBJ HIT Q=%.5f (b0=%.9e a1f=%.9f a2f=%.9f) | e4=%.6f e8=%.6f tot=%.6f\n",
                   Q, b0, a1f, a2f, e4, e8, best);
        }
    }
    return 0;
}
