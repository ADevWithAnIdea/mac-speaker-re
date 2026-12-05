#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double ss_vdsp(const double c[5], float val, int bs, int warm1, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in}; float *outs[1] = {out};
    if (warm1) {
        for (int i = 0; i < bs; i++) in[i] = 1.0f;
        for (int b = 0; b < 4096 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
    }
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = n_samp / bs;
    double acc = 0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    /* Test ALL clean analytical formulas for LP2 at fs=48000, BOTH f64 passed directly AND f32-cast:
     *   1. Bilinear (fc, Q)
     *   2. RBJ (fc, Q)
     *   3. Matched-Z / Impulse-invariant with (1+z^-1)^2
     *   4. SVF (TPT / Cytomic)
     *   5. Proakis / Mitra (beta = 0.5*(1 - sin(w)/(2Q))/(1 + sin(w)/(2Q)))
     *   6. Vicanek LP2 (matched at DC, Nyquist, f0)
     *   7. Linkwitz / 2-pole Butterworth with f_c = 19.5..20.5, Q = 0.63..0.67 (fine grid!)
     * Check against our sharpest 8-wide signature:
     *   g=1.0: bs4=1.0040133, bs7=1.0037178, bs8=1.0136605
     *   g=0.6588590: bs8=0.6541448
     *   g=0.6456542: bs8=0.6397743
     *   g=0.6382635: bs8=0.6321231
     */
    double best = 1e9;
    /* Wait: FIRST check if ANY f32-quantized (a1, a2, b0) in the entire 114*2^-24 plane hits ALL 4 sharp bs8 dips! */
    float a1_0 = -1.996050f;
    for (int da1 = 0; da1 < 1700; da1++) {
        uint32_t u; memcpy(&u, &a1_0, 4); u -= (uint32_t)da1;
        float a1; memcpy(&a1, &u, 4);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        /* Check nominal b0 = 1.710e-6 (and +-0.3%) */
        for (int ib = -6; ib <= 6; ib++) {
            float b0 = 1.710e-6f * (1.0f + ib * 0.0005f);
            double cf[5] = {b0, 2*b0, b0, a1, a2};
            double y_dip = ss_vdsp(cf, 0.6382635f, 8, 1, 12288);
            if (fabs(y_dip - 0.6321231) > 0.0010) continue;
            double y_1 = ss_vdsp(cf, 1.0f, 8, 0, 12288);
            if (fabs(y_1 - 1.0136605) > 0.0010) continue;
            double y_4 = ss_vdsp(cf, 1.0f, 4, 0, 12288);
            double y_0 = ss_vdsp(cf, 0.6588590f, 8, 1, 16384);
            double y_2 = ss_vdsp(cf, 0.6456542f, 8, 1, 16384);
            double e = fabs(y_dip-0.6321231) + fabs(y_1-1.0136605) + fabs(y_4-1.0040133) + fabs(y_0-0.6541448) + fabs(y_2-0.6397743);
            if (e < best) {
                best = e;
                printf("F32 BEST e5=%.6f | a1=%.9f a2=%.9f b0=%.9e | bs4=%.7f bs8=%.7f | d0=%.7f d2=%.7f d5=%.7f\n",
                       e, a1, a2, b0, y_4, y_1, y_0, y_2, y_dip);
            }
        }
    }
    printf("Done f32 scan (best=%.6f). Now checking f64 analytical (fc=19.85..20.15 step 0.005, Q=0.635..0.665 step 0.0002):\n", best);
    double best64 = 1e9;
    for (int ifc = 19850; ifc <= 20150; ifc += 5) {
        double fc = ifc * 0.001;
        double K = tan(M_PI * fc / 48000.0);
        for (int iq = 6350; iq <= 6650; iq += 2) {
            double Q = iq * 0.0001;
            double d = 1.0 + K/Q + K*K;
            double c64[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
            int s_ulp = (int)llround((1.0 + (float)c64[3] + (float)c64[4]) * ldexp(1.0, 24));
            if (s_ulp != 114) continue;
            double y_dip = ss_vdsp(c64, 0.6382635f, 8, 1, 12288);
            if (fabs(y_dip - 0.6321231) > 0.0010) continue;
            double y_1 = ss_vdsp(c64, 1.0f, 8, 0, 12288);
            if (fabs(y_1 - 1.0136605) > 0.0010) continue;
            double y_4 = ss_vdsp(c64, 1.0f, 4, 0, 12288);
            double y_0 = ss_vdsp(c64, 0.6588590f, 8, 1, 16384);
            double y_2 = ss_vdsp(c64, 0.6456542f, 8, 1, 16384);
            double e = fabs(y_dip-0.6321231) + fabs(y_1-1.0136605) + fabs(y_4-1.0040133) + fabs(y_0-0.6541448) + fabs(y_2-0.6397743);
            if (e < best64) {
                best64 = e;
                printf("F64 BEST e5=%.6f | fc=%.3f Q=%.4f | bs4=%.7f bs8=%.7f | d0=%.7f d2=%.7f d5=%.7f\n",
                       e, fc, Q, y_4, y_1, y_0, y_2, y_dip);
            }
        }
    }
    printf("Done f64 scan (best64=%.6f).\n", best64);
    return 0;
}
