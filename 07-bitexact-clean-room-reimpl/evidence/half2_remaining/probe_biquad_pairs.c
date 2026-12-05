#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t rng = 0x99887766u;
static float randf(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng = x;
    return ((float)(int32_t)x) * 0x1.0p-31f;
}

int main(void) {
    double coeffs[5] = {
        0.131106439916626,  0.262212879833252,  0.131106439916626, -0.747789178258504,  0.272214937925007
    };
    vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, 1);

    float fb0 = (float)coeffs[0], fb1 = (float)coeffs[1], fb2 = (float)coeffs[2];
    float fa1 = (float)coeffs[3], fa2 = (float)coeffs[4];

    const int T = 1024;
    float xs[1024][4] __attribute__((aligned(16)));
    float ds[1024][4];
    float ys[1024][4] __attribute__((aligned(16)));
    for (int i = 0; i < T; i++) {
        for (int k = 0; k < 4; k++) { xs[i][k] = randf(); ds[i][k] = randf(); }
        float dtmp[4] = {ds[i][0], ds[i][1], 0, 0}; /* y-1=y-2=0 first! */
        vDSP_biquad(st, dtmp, xs[i], 1, ys[i], 1, 4);
    }

    /* Test ALL non-FMA parenthesizations, TDF-II, and double precision on y[0] (when y-1=y-2=0)! */
    int d_nf0=0, d_nf1=0, d_nf2=0, d_f64=0, d_tdf_a=0, d_tdf_b=0, d_tdf_c=0, d_tdf_d=0;
    for (int i = 0; i < T; i++) {
        float x0 = xs[i][0], x1 = ds[i][1], x2 = ds[i][0];
        uint32_t ref = f2u(ys[i][0]);
        float p0 = fb0 * x0, p1 = fb1 * x1, p2 = fb2 * x2;
        if (f2u((p0 + p1) + p2) != ref) d_nf0++;
        if (f2u((p1 + p2) + p0) != ref) d_nf1++;
        if (f2u((p0 + p2) + p1) != ref) d_nf2++;
        if (f2u((float)(coeffs[0]*x0 + coeffs[1]*x1 + coeffs[2]*x2)) != ref) d_f64++;
        /* TDF-II z1 = fmaf(b1, x1, b2*x2), y0 = fmaf(b0, x0, z1) or p0 + z1 */
        float z1a = fmaf(fb1, x1, fb2 * x2);
        float z1b = fmaf(fb2, x2, fb1 * x1);
        if (f2u(p0 + z1a) != ref) d_tdf_a++;
        if (f2u(p0 + z1b) != ref) d_tdf_b++;
        if (f2u(fmaf(fb0, x0, p1 + p2)) != ref) d_tdf_c++;
        /* What if x[1], x[2], x[3] affect y[0]?! (No, impulse was 0!)
         * WAIT: Check if b0 is factored out: b0 * (x0 + (b1/b0)*x1 + (b2/b0)*x2)!! */
        float q1 = (float)(coeffs[1] / coeffs[0]), q2 = (float)(coeffs[2] / coeffs[0]);
        if (f2u(fb0 * fmaf(q2, x2, fmaf(q1, x1, x0))) != ref) d_tdf_d++;
    }
    printf("y[0] (y-1=y-2=0): (p0+p1)+p2=%d (p1+p2)+p0=%d (p0+p2)+p1=%d f64=%d p0+z1a=%d p0+z1b=%d fma(b0,x0,p1+p2)=%d b0_fact=%d\n",
           d_nf0, d_nf1, d_nf2, d_f64, d_tdf_a, d_tdf_b, d_tdf_c, d_tdf_d);

    /* Print first 5 cases where ALL failed! Check with ONLY 2 terms non-zero (x0, x1), (x0, x2), (x1, x2)! */
    printf("\nIsolate 2-term sums for y[0] (only 2 of {x0,x1,x2,y1,y2} non-zero):\n");
    const char *tnames[5] = {"x0", "x1", "x2", "y1", "y2"};
    float c5[5] = {fb0, fb1, fb2, -fa1, -fa2};
    for (int a = 0; a < 5; a++) {
        for (int b = a + 1; b < 5; b++) {
            int d_add = 0, d_fma_ab = 0, d_fma_ba = 0, d_f64_2 = 0;
            double cd5[5] = {coeffs[0], coeffs[1], coeffs[2], -coeffs[3], -coeffs[4]};
            for (int i = 0; i < 256; i++) {
                float dtmp[4] = {0}, xtmp[4] __attribute__((aligned(16))) = {0}, ytmp[4] __attribute__((aligned(16)));
                float va = randf(), vb = randf();
                if (a == 0) xtmp[0] = va; else if (a == 1) dtmp[1] = va; else if (a == 2) dtmp[0] = va;
                else if (a == 3) dtmp[3] = va; else dtmp[2] = va;
                if (b == 0) xtmp[0] = vb; else if (b == 1) dtmp[1] = vb; else if (b == 2) dtmp[0] = vb;
                else if (b == 3) dtmp[3] = vb; else dtmp[2] = vb;
                vDSP_biquad(st, dtmp, xtmp, 1, ytmp, 1, 4);
                uint32_t ref = f2u(ytmp[0]);
                if (f2u(c5[a]*va + c5[b]*vb) != ref) d_add++;
                if (f2u(fmaf(c5[a], va, c5[b]*vb)) != ref) d_fma_ab++;
                if (f2u(fmaf(c5[b], vb, c5[a]*va)) != ref) d_fma_ba++;
                if (f2u((float)(cd5[a]*va + cd5[b]*vb)) != ref) d_f64_2++;
            }
            printf("  (%s,%s): add=%3d  fma(a,b)=%3d  fma(b,a)=%3d  f64=%3d\n",
                   tnames[a], tnames[b], d_add, d_fma_ab, d_fma_ba, d_f64_2);
        }
    }

    vDSP_biquad_DestroySetup(st);
    return 0;
}
