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
    const float *ins[1] = {in}; float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = 24576 / bs;
    double acc = 0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    /* Test ALL numerator splits (w0, w1, w2) summing to 4*b0! */
    float gs[7] = {0.70794578f, 0.56234133f, 0.50118723f, 0.44668359f, 0.31622777f, 0.25118864f, 0.10000000f};
    double ora[7] = {0.71052778, 0.56140446, 0.50201265, 0.45196510, 0.31578436, 0.25100670, 0.10087647};
    float b0 = 1.7100e-6f;
    float wts[8][3] = {
        {1, 2, 1}, {2, 2, 0}, {0, 2, 2}, {2, 0, 2}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}, {1, 3, 0}
    };
    const char *names[8] = {"(1,2,1)", "(2,2,0)", "(0,2,2)", "(2,0,2)", "(4,0,0)", "(0,4,0)", "(0,0,4)", "(1,3,0)"};
    float a1_start = -1.996005f;
    for (int m = 0; m < 8; m++) {
        double best = 1e9; float ba1=0, ba2=0;
        for (int da1 = 0; da1 < 850; da1++) {
            float a1 = step_ulp(a1_start, da1);
            float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
            if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
            double e = 0;
            for (int k = 0; k < 7; k++)
                e += fabs(ss_bs1_from1(wts[m][0]*b0, wts[m][1]*b0, wts[m][2]*b0, a1, a2, gs[k]) - ora[k]);
            if (e < best) { best = e; ba1 = a1; ba2 = a2; }
        }
        double cf[5] = {wts[m][0]*b0, wts[m][1]*b0, wts[m][2]*b0, ba1, ba2};
        printf("  %-8s: best err7=%.7f | a1=%.9f a2=%.9f | bs4=%.7f bs8=%.7f\n",
               names[m], best, ba1, ba2, ss_vdsp(cf, 1.0f, 4), ss_vdsp(cf, 1.0f, 8));
    }
    return 0;
}
