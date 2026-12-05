#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x >= 0.0f) u = (uint32_t)((int32_t)u + d);
    else u = (uint32_t)((int32_t)u - d);
    float r; memcpy(&r, &u, 4);
    return r;
}

static double ss_bs1_from1(float b0, float b1, float b2, float a1, float a2, float val) {
    float z1 = 1.0f - b0, z2 = b2 - a2, y = 1.0f;
    double acc = 0.0; int cnt = 0;
    for (int i = 0; i < 24576; i++) {
        y = fmaf(b0, val, z1);
        z1 = fmaf(-a1, y, fmaf(b1, val, z2));
        z2 = fmaf(b2, val, -a2 * y);
        if (i >= 20480) { acc += y; cnt++; }
    }
    return acc / cnt;
}

static double ss_vdsp(const double c[5], float val, int bs) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in};
    float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = 24576 / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk * 5) / 6) {
            for (int i = 0; i < bs; i++) acc += out[i];
            cnt += bs;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    /* Test the 4 numerator patterns at Q=0.642 and Q=0.651, fc=20.0 Hz */
    double K = tan(M_PI*20.0/48000.0), d = 1 + K/0.642 + K*K;
    float a1 = (float)(2*(K*K-1)/d), a2 = (float)((1-K/0.642+K*K)/d);
    float g0 = (float)(4*K*K/d), b0 = (float)(K*K/d);
    const char *names[4] = {"(b0,2b0,b0)", "(4b0,0,0)", "(0,4b0,0)", "(0,0,4b0)"};
    float bs[4][3] = {{b0, 2*b0, b0}, {g0, 0, 0}, {0, g0, 0}, {0, 0, g0}};
    float gs[7] = {0.70794578f, 0.56234133f, 0.50118723f, 0.44668359f, 0.31622777f, 0.25118864f, 0.10000000f};
    double ora[7] = {0.71052778, 0.56140446, 0.50201265, 0.45196554, 0.31578436, 0.25100670, 0.10087647};
    printf("=== Comparing 4 numerator patterns at Q=0.642 20Hz (bs=1) ===\n");
    for (int m = 0; m < 4; m++) {
        double err = 0;
        printf("%-12s: ", names[m]);
        for (int k = 0; k < 7; k++) {
            double y = ss_bs1_from1(bs[m][0], bs[m][1], bs[m][2], a1, a2, gs[k]);
            err += fabs(y - ora[k]);
            printf("%.6f ", y);
        }
        double cf[5] = {bs[m][0], bs[m][1], bs[m][2], a1, a2};
        printf("| err7=%.6f | bs4=%.6f bs8=%.6f\n", err, ss_vdsp(cf, 1.0f, 4), ss_vdsp(cf, 1.0f, 8));
    }
    printf("%-12s: ", "ORACLE");
    for (int k = 0; k < 7; k++) printf("%.6f ", ora[k]);
    printf("|              | bs4=1.004013 bs8=1.013661\n");

    /* WAIT A SECOND!! Check (4b0, 0, 0), (0, 4b0, 0), (0, 0, 4b0), AND (b0, 2b0, b0)
     * across a1 = -1.99600 .. -1.99590 (sum = 114*2^-24)! */
    printf("\n=== Scanning ALL 4 numerator patterns across a1 = -1.99600..-1.99590 (sum=114) ===\n");
    float a1_start = -1.996000f;
    for (int m = 0; m < 4; m++) {
        double best = 1e9;
        float ba1=0, ba2=0, bg0=0;
        for (int da1 = 0; da1 < 850; da1++) {
            float ca1 = step_ulp(a1_start, da1);
            float ca2 = (float)(-1.0 - (double)ca1 + 114.0 * ldexp(1.0, -24));
            if (fabs((1.0 + (double)ca1 + (double)ca2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
            float cb0 = (m == 0) ? b0 : g0;
            float b0v = (m==0)?cb0 : (m==1)?cb0 : 0;
            float b1v = (m==0)?2*cb0 : (m==2)?cb0 : 0;
            float b2v = (m==0)?cb0 : (m==3)?cb0 : 0;
            double err = 0;
            for (int k = 0; k < 7; k++) err += fabs(ss_bs1_from1(b0v, b1v, b2v, ca1, ca2, gs[k]) - ora[k]);
            if (err < best) { best = err; ba1 = ca1; ba2 = ca2; bg0 = cb0; }
        }
        float b0v = (m==0)?bg0 : (m==1)?bg0 : 0;
        float b1v = (m==0)?2*bg0 : (m==2)?bg0 : 0;
        float b2v = (m==0)?bg0 : (m==3)?bg0 : 0;
        double cf[5] = {b0v, b1v, b2v, ba1, ba2};
        printf("  mode %d %-12s BEST err7=%.7f | a1=%.9f a2=%.9f | bs4=%.7f bs8=%.7f | y7=%.7f\n",
               m, names[m], best, ba1, ba2, ss_vdsp(cf, 1.0f, 4), ss_vdsp(cf, 1.0f, 8),
               ss_bs1_from1(b0v, b1v, b2v, ba1, ba2, gs[3]));
    }
    return 0;
}
