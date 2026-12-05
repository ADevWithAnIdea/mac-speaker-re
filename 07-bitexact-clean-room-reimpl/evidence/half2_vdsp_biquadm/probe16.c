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

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
    float x1, x2, y1, y2;
} Sec;

static void sec_set_coeffs(Sec *s, const double p[5]) {
    s->b0 = (float)p[0]; s->b1 = (float)p[1]; s->b2 = (float)p[2];
    s->a1 = (float)p[3]; s->a2 = (float)p[4];
    compute_tier3(p, s->H, s->C1, s->C2);
    /* Recompute TDF2 state (z1, z2) from DF1 state (x1, x2, y1, y2) in double! */
    s->z1 = (float)(p[1] * (double)s->x1 + p[2] * (double)s->x2 - p[3] * (double)s->y1 - p[4] * (double)s->y2);
    s->z2 = (float)(p[2] * (double)s->x1 - p[4] * (double)s->y1);
}

static void sec_run_tier3(Sec *s, const float *x, float *y, size_t n) {
    float b0=s->b0, b1=s->b1, b2=s->b2, a1=s->a1, a2=s->a2;
    const float *H=s->H, *C1=s->C1, *C2=s->C2;
    float z1=s->z1, z2=s->z2, x1=s->x1, x2=s->x2, y1=s->y1, y2=s->y2;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i; float *yb = y + i;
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
        const float *xb = x + i; float *yb = y + i;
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
    for (; i < n; i++) {
        float xi = x[i];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * yi);
        x2 = x1; x1 = xi; y2 = y1; y1 = yi;
        y[i] = yi;
    }
    s->z1=z1; s->z2=z2; s->x1=x1; s->x2=x2; s->y1=y1; s->y2=y2;
}

int main(void) {
    float x[128], ref[128], my[128];
    gen_audio(x, 128, 7777);
    double cA[5] = { 1.0009, -1.998, 0.9972, -1.998, 0.9981 };
    double cB[5] = { 0.9876, -1.951, 0.9642, -1.949, 0.9531 };

    printf("=== 1. C=1 mid-stream SetCoefficientsDouble with dual (DF1+TDF2) state ===\n");
    size_t n1s[] = {1, 2, 3, 4, 7, 8, 12, 13, 15};
    size_t bs2s[] = {1, 2, 3, 4, 7, 8, 16};
    int pass = 0, tot = 0;
    for (int i1 = 0; i1 < 9; i1++) {
        for (int i2 = 0; i2 < 7; i2++) {
            size_t n1 = n1s[i1], bs2 = bs2s[i2];
            tot++;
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

            Sec s = {0};
            sec_set_coeffs(&s, cA);
            sec_run_tier3(&s, x, my, n1);
            sec_set_coeffs(&s, cB);
            for (size_t off = n1; off < 128; off += bs2) {
                size_t m = (off + bs2 <= 128) ? bs2 : (128 - off);
                sec_run_tier3(&s, x + off, my + off, m);
            }
            int d = 0;
            for (int i = 0; i < 128; i++) if (f2u(ref[i]) != f2u(my[i])) d++;
            if (d == 0) pass++;
            else printf("  FAIL n1=%zu bs2=%zu: %d diffs\n", n1, bs2, d);
        }
    }
    printf("C=1 mid-stream SetCoefficientsDouble: %d / %d PASS\n", pass, tot);

    printf("\n=== 2. Test SetTargets + commit-to-fast-path on C=2 (N=128) ===\n");
    {
        double a[10] = { 1.0, 0.2, -0.1, -0.5, 0.25,  1.0, 0.2, -0.1, -0.5, 0.25 };
        double b[10] = { 1.5, -0.3, 0.4, -0.8, 0.5,   1.5, -0.3, 0.4, -0.8, 0.5 };
        float rate = 0.8f, thresh = 0.005f;
        float out[2][128];
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(a, 1, 2);
        vDSP_biquadm_SetTargetsDouble(st, b, rate, thresh, 0, 0, 1, 2);
        const float *ins[2] = {x, x};
        float *outs[2] = {out[0], out[1]};
        vDSP_biquadm(st, ins, 1, outs, 1, 128);
        vDSP_biquadm_DestroySetup(st);

        double cur[5];
        for (int k = 0; k < 5; k++) cur[k] = a[k];
        Sec s = {0};
        sec_set_coeffs(&s, a);
        int ramping = 1;
        int diffs = 0, first = -1;
        for (int i = 0; i < 128; i++) {
            float y;
            if (ramping) {
                double dy = cur[0]*(double)x[i] + cur[1]*(double)s.x1 + cur[2]*(double)s.x2 - cur[3]*(double)s.y1 - cur[4]*(double)s.y2;
                y = (float)dy;
                s.x2 = s.x1; s.x1 = x[i]; s.y2 = s.y1; s.y1 = y;
                int all_done = 1;
                for (int k = 0; k < 5; k++) {
                    double next = cur[k] + (1.0 - (double)rate) * (b[k] - cur[k]);
                    cur[k] = next;
                    if (fabs(b[k] - next) >= (double)thresh) all_done = 0;
                }
                if (all_done) {
                    for (int k = 0; k < 5; k++) cur[k] = b[k];
                    sec_set_coeffs(&s, b);
                    ramping = 0;
                }
            } else {
                y = fmaf(s.b0, x[i], s.z1);
                s.z1 = fmaf(-s.a1, y, fmaf(s.b1, x[i], s.z2));
                s.z2 = fmaf(-s.a2, y, s.b2 * x[i]);
                s.x2 = s.x1; s.x1 = x[i]; s.y2 = s.y1; s.y1 = y;
            }
            if (f2u(y) != f2u(out[0][i])) { diffs++; if (first < 0) first = i; }
        }
        printf("C=2 SetTargets + commit-to-fast-path (N=128): diffs=%d first=%d\n", diffs, first);
    }

    return 0;
}
