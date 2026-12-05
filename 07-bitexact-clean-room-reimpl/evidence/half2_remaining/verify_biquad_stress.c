#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct {
    float b0, b1, b2, na1, na2;
    float H1, H2, H3;
    float C1[4];
    float C2[4];
} BqSec;

static void bq_init_sec(BqSec *s, const double c[5]) {
    double a1 = c[3], a2 = c[4];
    s->b0  = (float)c[0];
    s->b1  = (float)c[1];
    s->b2  = (float)c[2];
    s->na1 = (float)(-a1);
    s->na2 = (float)(-a2);

    double hd[5];
    hd[0] = 1.0;
    hd[1] = -a1;
    hd[2] = -a1 * hd[1] - a2 * hd[0];
    hd[3] = -a1 * hd[2] - a2 * hd[1];
    hd[4] = -a1 * hd[3] - a2 * hd[2];

    s->H1 = (float)hd[1];
    s->H2 = (float)hd[2];
    s->H3 = (float)hd[3];
    for (int k = 0; k < 4; k++) {
        s->C1[k] = (float)hd[k + 1];
        s->C2[k] = (float)(-a2 * hd[k]);
    }
}

static inline float bq_scalar_step(const BqSec *s, float x, float x1, float x2, float y1, float y2) {
    float acc = s->b1 * x1;
    acc = fmaf(s->b0, x, acc);
    acc = fmaf(s->b2, x2, acc);
    acc = fmaf(s->na1, y1, acc);
    acc = fmaf(s->na2, y2, acc);
    return acc;
}

static void bq_run_scalar(const BqSec *secs, size_t M, float *delay,
                          const float *X, ptrdiff_t IX, float *Y, ptrdiff_t IY, size_t N) {
    for (size_t i = 0; i < N; i++) {
        float x = X[(ptrdiff_t)i * IX];
        float x2 = delay[0], x1 = delay[1];
        delay[0] = x1;
        delay[1] = x;
        for (size_t m = 0; m < M; m++) {
            float y2 = delay[2*m + 2], y1 = delay[2*m + 3];
            float y = bq_scalar_step(&secs[m], x, x1, x2, y1, y2);
            delay[2*m + 2] = y1;
            delay[2*m + 3] = y;
            x2 = y2;
            x1 = y1;
            x = y;
        }
        Y[(ptrdiff_t)i * IY] = x;
    }
}

static void bq_run_block4(const BqSec *secs, size_t M, float *delay,
                          const float *X, float *Y, size_t N4) {
    for (size_t i = 0; i < N4; i += 4) {
        float x[4] = {X[i], X[i+1], X[i+2], X[i+3]};
        float xm2 = delay[0], xm1 = delay[1];
        delay[0] = x[2];
        delay[1] = x[3];
        for (size_t m = 0; m < M; m++) {
            const BqSec *s = &secs[m];
            float ym2 = delay[2*m + 2], ym1 = delay[2*m + 3];
            float w0 = (s->b1 * xm1  + s->b2 * xm2)  + s->b0 * x[0];
            float w1 = (s->b1 * x[0] + s->b2 * xm1)  + s->b0 * x[1];
            float w2 = (s->b1 * x[1] + s->b2 * x[0]) + s->b0 * x[2];
            float w3 = (s->b1 * x[2] + s->b2 * x[1]) + s->b0 * x[3];

            float y0 = (w0 + s->C2[0] * ym2) + (s->C1[0] * ym1);
            float y1 = (w1 + s->C1[1] * ym1) + (s->H1 * w0 + s->C2[1] * ym2);
            float y2 = ((w2 + s->H2 * w0) + s->C2[2] * ym2) + (s->H1 * w1 + s->C1[2] * ym1);
            float y3 = ((w3 + s->H2 * w1) + s->C1[3] * ym1) + ((s->H1 * w2 + s->H3 * w0) + s->C2[3] * ym2);

            delay[2*m + 2] = y2;
            delay[2*m + 3] = y3;
            xm2 = ym2; xm1 = ym1;
            x[0] = y0; x[1] = y1; x[2] = y2; x[3] = y3;
        }
        Y[i] = x[0]; Y[i+1] = x[1]; Y[i+2] = x[2]; Y[i+3] = x[3];
    }
}

static void cr_biquad(const BqSec *secs, size_t M, float *delay,
                      const float *X, ptrdiff_t IX, float *Y, ptrdiff_t IY, size_t N) {
    if (N == 0) return;
    if (IX != 1 || IY != 1 || N < 4 || ((uintptr_t)Y & 3u) != 0) {
        bq_run_scalar(secs, M, delay, X, IX, Y, IY, N);
        return;
    }
    size_t pro = (4u - (((uintptr_t)Y >> 2) & 3u)) & 3u;
    if (pro > N) pro = N;
    if (pro > 0) {
        bq_run_scalar(secs, M, delay, X, 1, Y, 1, pro);
        X += pro; Y += pro; N -= pro;
    }
    size_t n4 = N & ~(size_t)3u;
    if (n4 > 0) {
        bq_run_block4(secs, M, delay, X, Y, n4);
        X += n4; Y += n4; N -= n4;
    }
    if (N > 0) {
        bq_run_scalar(secs, M, delay, X, 1, Y, 1, N);
    }
}

static uint32_t rng = 0xfeedfaceu;
static float randf(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng = x;
    return ((float)(int32_t)x) * 0x1.0p-31f;
}

int main(void) {
    /* Generate 8 random stable biquads */
    double coeffs[40];
    for (int s = 0; s < 8; s++) {
        double r = 0.2 + 0.75 * fabs((double)randf());
        double th = 0.1 + 2.9 * fabs((double)randf());
        coeffs[s*5 + 0] = (double)randf() * 1.5;
        coeffs[s*5 + 1] = (double)randf() * 1.5;
        coeffs[s*5 + 2] = (double)randf() * 1.5;
        coeffs[s*5 + 3] = -2.0 * r * cos(th);
        coeffs[s*5 + 4] = r * r;
    }

    float *Xbuf = aligned_alloc(64, 4096 * sizeof(float));
    float *Yref = aligned_alloc(64, 4096 * sizeof(float));
    float *Ycr  = aligned_alloc(64, 4096 * sizeof(float));
    for (int i = 0; i < 4096; i++) Xbuf[i] = randf();

    int total_cases = 0, failed_cases = 0;
    int Ms[] = {1, 2, 3, 4, 5, 8};
    int Ns[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 63, 64, 65, 257, 1024};

    for (int mi = 0; mi < 6; mi++) {
        int M = Ms[mi];
        vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, M);
        BqSec secs[8];
        for (int s = 0; s < M; s++) bq_init_sec(&secs[s], coeffs + s * 5);

        for (int ni = 0; ni < 20; ni++) {
            int N = Ns[ni];
            for (int ox = 0; ox < 4; ox++) {
                for (int oy = 0; oy < 4; oy++) {
                    float dref[32], dcr[32];
                    for (int k = 0; k < 2*M + 2; k++) dref[k] = dcr[k] = randf() * 0.5f;
                    memset(Yref, 0xaa, (N + 8) * 4);
                    memset(Ycr,  0xaa, (N + 8) * 4);
                    vDSP_biquad(st, dref, Xbuf + ox, 1, Yref + oy, 1, N);
                    cr_biquad(secs, M, dcr, Xbuf + ox, 1, Ycr + oy, 1, N);
                    total_cases++;
                    int y_diff = memcmp(Yref + oy, Ycr + oy, N * 4);
                    int d_diff = memcmp(dref, dcr, (2*M + 2) * 4);
                    if (y_diff || d_diff) {
                        if (failed_cases < 10)
                            printf("FAIL M=%d N=%d ox=%d oy=%d: y_diff=%d d_diff=%d\n",
                                   M, N, ox, oy, y_diff != 0, d_diff != 0);
                        failed_cases++;
                    }
                }
            }
        }
        /* Also test non-unit & negative strides and in-place! */
        int strides[][2] = {{2,1},{1,2},{2,3},{-1,1},{1,-1},{-2,-3}};
        for (int si = 0; si < 6; si++) {
            int IX = strides[si][0], IY = strides[si][1];
            float *px = (IX < 0) ? (Xbuf + 1000) : Xbuf;
            float *pyr = (IY < 0) ? (Yref + 1000) : Yref;
            float *pyc = (IY < 0) ? (Ycr  + 1000) : Ycr;
            float dref[32], dcr[32];
            for (int k = 0; k < 2*M + 2; k++) dref[k] = dcr[k] = randf() * 0.5f;
            memset(Yref, 0xaa, 2000 * 4);
            memset(Ycr,  0xaa, 2000 * 4);
            vDSP_biquad(st, dref, px, IX, pyr, IY, 128);
            cr_biquad(secs, M, dcr, px, IX, pyc, IY, 128);
            total_cases++;
            if (memcmp(Yref, Ycr, 2000 * 4) || memcmp(dref, dcr, (2*M + 2) * 4)) {
                if (failed_cases < 10) printf("FAIL stride M=%d IX=%d IY=%d\n", M, IX, IY);
                failed_cases++;
            }
        }
        /* In-place with ox=oy=0..3 */
        for (int o = 0; o < 4; o++) {
            memcpy(Yref, Xbuf, 300 * 4);
            memcpy(Ycr,  Xbuf, 300 * 4);
            float dref[32] = {0}, dcr[32] = {0};
            vDSP_biquad(st, dref, Yref + o, 1, Yref + o, 1, 137);
            cr_biquad(secs, M, dcr, Ycr + o, 1, Ycr + o, 1, 137);
            total_cases++;
            if (memcmp(Yref, Ycr, 300 * 4) || memcmp(dref, dcr, (2*M + 2) * 4)) {
                if (failed_cases < 10) printf("FAIL inplace M=%d o=%d\n", M, o);
                failed_cases++;
            }
        }
        vDSP_biquad_DestroySetup(st);
    }

    printf("vDSP_biquad stress result: %d / %d PASS (failed = %d)\n",
           total_cases - failed_cases, total_cases, failed_cases);
    free(Xbuf); free(Yref); free(Ycr);
    return failed_cases ? 1 : 0;
}
