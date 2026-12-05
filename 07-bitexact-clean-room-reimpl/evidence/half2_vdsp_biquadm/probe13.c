#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

static void compute_tier3(const double *p, float H[8], float C1[8], float C2[8]) {
    double b0 = p[0], b1 = p[1], b2 = p[2], a1 = p[3], a2 = p[4];
    double hd[8], c1[8], c2[8];
    double z1 = 0.0, z2 = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = b0 * xi + z1;
        z1 = b1 * xi - a1 * out + z2;
        z2 = b2 * xi - a2 * out;
        hd[i] = out;
    }
    c1[0] = 1.0; c1[1] = -a1;
    c2[0] = 0.0; c2[1] = 1.0;
    for (int i = 2; i < 8; i++) {
        c1[i] = -a1 * c1[i - 1] - a2 * c1[i - 2];
        c2[i] = -a1 * c2[i - 1] - a2 * c2[i - 2];
    }
    for (int i = 0; i < 8; i++) { H[i]=(float)hd[i]; C1[i]=(float)c1[i]; C2[i]=(float)c2[i]; }
}

static void tier3_exact(const double *p, float *x1p, float *x2p, float *y1p, float *y2p,
                        const float *x, float *y, size_t n) {
    float b0=(float)p[0], b1=(float)p[1], b2=(float)p[2], a1=(float)p[3], a2=(float)p[4];
    float H[8], C1[8], C2[8];
    compute_tier3(p, H, C1, C2);
    float x1 = *x1p, x2 = *x2p, y1 = *y1p, y2 = *y2p;
    float z1 = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b1, x1, b2 * x2)));
    float z2 = fmaf(-a2, y1, b2 * x1);
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = fmaf(H[k - 1], xb[1], A);
            A = fmaf(H[k - 2], xb[2], A);
            A = fmaf(H[k - 3], xb[3], A);
            A = fmaf(C1[k], z1, A);
            float B = H[k - 4] * xb[4];
            B = fmaf(C2[k], z2, B);
            if (k >= 5) B = fmaf(H[k - 5], xb[5], B);
            if (k >= 6) B = fmaf(H[k - 6], xb[6], B);
            if (k >= 7) B = fmaf(H[k - 7], xb[7], B);
            yb[k] = A + B;
        }
        x1 = xb[7]; x2 = xb[6]; y1 = yb[7]; y2 = yb[6];
        z1 = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b1, x1, b2 * x2)));
        z2 = fmaf(-a2, y1, b2 * x1);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        x1 = xb[3]; x2 = xb[2]; y1 = yb[3]; y2 = yb[2];
        z1 = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b1, x1, b2 * x2)));
        z2 = fmaf(-a2, y1, b2 * x1);
        i += 4;
    }
    /* Scalar tail using TDF2 with z1/z2 carried from 8/4 block, OR DF1 if i==0! */
    if (i == 0) {
        for (; i < n; i++) {
            float xi = x[i];
            float yi = fmaf(b0, xi, fmaf(-a1, y1, fmaf(b1, x1, fmaf(b2, x2, -a2 * y2))));
            x2 = x1; x1 = xi; y2 = y1; y1 = yi;
            y[i] = yi;
        }
    } else {
        for (; i < n; i++) {
            float xi = x[i];
            float yi = fmaf(b0, xi, z1);
            z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
            z2 = fmaf(b2, xi, -a2 * yi);
            x2 = x1; x1 = xi; y2 = y1; y1 = yi;
            y[i] = yi;
        }
    }
    *x1p = x1; *x2p = x2; *y1p = y1; *y2p = y2;
}

int main(void) {
    double cA[5] = { 1.0009, -1.998, 0.9972, -1.998, 0.9981 };
    double cB[5] = { 0.9876, -1.951, 0.9642, -1.949, 0.9531 };
    float x[128], ref[128], my[128];
    gen_audio(x, 128, 7777);

    printf("=== 1. C=1 mid-stream SetCoefficientsDouble (after N1=8, 12, 13) -> bs2=1, 3, 4, 8 ===\n");
    size_t n1s[3] = {8, 12, 13};
    size_t bs2s[4] = {1, 3, 4, 8};
    for (int i1 = 0; i1 < 3; i1++) {
        size_t n1 = n1s[i1];
        for (int i2 = 0; i2 < 4; i2++) {
            size_t bs2 = bs2s[i2];
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(cA, 1, 1);
            const float *p0[1] = {x}; float *o0[1] = {ref};
            vDSP_biquadm(st, p0, 1, o0, 1, n1);
            vDSP_biquadm_SetCoefficientsDouble(st, cB, 0, 0, 1, 1);
            for (size_t off = n1; off < 128; off += bs2) {
                size_t m = (off + bs2 <= 128) ? bs2 : (128 - off);
                const float *pi[1] = {x + off}; float *po[1] = {ref + off};
                vDSP_biquadm(st, pi, 1, po, 1, m);
            }
            vDSP_biquadm_DestroySetup(st);

            float x1=0, x2=0, y1=0, y2=0;
            tier3_exact(cA, &x1, &x2, &y1, &y2, x, my, n1);
            for (size_t off = n1; off < 128; off += bs2) {
                size_t m = (off + bs2 <= 128) ? bs2 : (128 - off);
                tier3_exact(cB, &x1, &x2, &y1, &y2, x + off, my + off, m);
            }
            int d = 0, first = -1;
            for (int i = 0; i < 128; i++) {
                if (f2u(ref[i]) != f2u(my[i])) {
                    d++;
                    if (first < 0) first = i;
                }
            }
            printf("  n1=%2zu bs2=%zu: diffs=%3d first=%d", n1, bs2, d, first);
            if (first >= 0) printf(" (ref=0x%08x my=0x%08x)", f2u(ref[first]), f2u(my[first]));
            printf("\n");
        }
    }

    printf("\n=== 2. Check SetTargets DF-I arithmetic (double vs float, FMA orders) ===\n");
    {
        double a[10] = { 1.0, 0.2, -0.1, -0.5, 0.25,  1.0, 0.2, -0.1, -0.5, 0.25 };
        double b[10] = { 1.5, -0.3, 0.4, -0.8, 0.5,   1.5, -0.3, 0.4, -0.8, 0.5 };
        float rate = 0.8f, thresh = 0.005f;
        float out[2][32];
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(a, 1, 2);
        vDSP_biquadm_SetTargetsDouble(st, b, rate, thresh, 0, 0, 1, 2);
        const float *ins[2] = {x, x};
        float *outs[2] = {out[0], out[1]};
        vDSP_biquadm(st, ins, 1, outs, 1, 32);
        vDSP_biquadm_DestroySetup(st);

        /* Test: maybe DF-I during ramping is computed in DOUBLE, or with a specific float32 FMA tree? */
        for (int fmode = 0; fmode < 6; fmode++) {
            double cur[5];
            for (int k = 0; k < 5; k++) cur[k] = a[k];
            float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            double dx1 = 0, dx2 = 0, dy1 = 0, dy2 = 0;
            int diffs = 0, first = -1;
            for (int i = 0; i < 32; i++) {
                float b0=(float)cur[0], b1=(float)cur[1], b2=(float)cur[2], a1=(float)cur[3], a2=(float)cur[4];
                float y = 0;
                if (fmode == 0) {
                    /* double DF-I */
                    double dy = cur[0]*(double)x[i] + cur[1]*dx1 + cur[2]*dx2 - cur[3]*dy1 - cur[4]*dy2;
                    dx2 = dx1; dx1 = (double)x[i]; dy2 = dy1; dy1 = dy;
                    y = (float)dy;
                } else if (fmode == 1) {
                    /* double DF-I with float state */
                    double dy = cur[0]*(double)x[i] + cur[1]*(double)x1 + cur[2]*(double)x2 - cur[3]*(double)y1 - cur[4]*(double)y2;
                    y = (float)dy;
                    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
                } else if (fmode == 2) {
                    /* float DF-I no-fma */
                    y = b0*x[i] + b1*x1 + b2*x2 - a1*y1 - a2*y2;
                    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
                } else if (fmode == 3) {
                    /* float DF-I: fma(-a2,y2,fma(-a1,y1,fma(b2,x2,fma(b1,x1,b0*x)))) */
                    y = fmaf(-a2, y2, fmaf(-a1, y1, fmaf(b2, x2, fmaf(b1, x1, b0 * x[i]))));
                    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
                } else if (fmode == 4) {
                    /* float DF-I: fma(b0,x,fma(b1,x1,fma(b2,x2,fma(-a1,y1,-a2*y2)))) */
                    y = fmaf(b0, x[i], fmaf(b1, x1, fmaf(b2, x2, fmaf(-a1, y1, -a2 * y2))));
                    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
                } else {
                    /* float DF-I: (fma(b0,x,fma(b1,x1,b2*x2)) + fma(-a1,y1,-a2*y2)) */
                    y = fmaf(b0, x[i], fmaf(b1, x1, b2 * x2)) + fmaf(-a1, y1, -a2 * y2);
                    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
                }
                if (f2u(y) != f2u(out[0][i])) { diffs++; if (first < 0) first = i; }
                for (int k = 0; k < 5; k++) {
                    double next = cur[k] + (1.0 - (double)rate) * (b[k] - cur[k]);
                    cur[k] = (fabs(b[k] - next) < (double)thresh) ? b[k] : next;
                }
            }
            printf("  fmode=%d: diffs=%d first=%d\n", fmode, diffs, first);
        }
    }
    return 0;
}
