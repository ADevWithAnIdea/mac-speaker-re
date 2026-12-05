#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* 1. Check extreme B values in vDSP_vdbcon */
    float extrem_B[] = {1e-38f, 1e-40f, 1e38f, 3.4e38f, u2f(0x00000001), u2f(0x7f7fffff), 0.0f, -0.0f, INFINITY, -INFINITY, NAN};
    float testA[4] = {1e-38f, 1.0f, 1e38f, 0.0f};
    printf("Extreme B check (F=1, IA=1, IC=1):\n");
    for (int bi = 0; bi < 11; bi++) {
        float B = extrem_B[bi];
        float invB = 1.0f / B;
        float out[4], out_s[4], vv[4], r[4];
        vDSP_vdbcon(testA, 1, &B, out, 1, 4, 1);
        vDSP_vdbcon(testA, 1, &B, out_s, 1, 1, 1); /* check n=1 */
        for (int i = 0; i < 4; i++) r[i] = testA[i] * invB;
        int four = 4;
        vvlog10f(vv, r, &four);
        int diffs = 0;
        for (int i = 0; i < 4; i++) {
            if (f2u(20.0f * vv[i]) != f2u(out[i])) diffs++;
        }
        printf("  B=%a (invB=%a): diffs vs 20*vvlog10(A*(1/B))=%d", B, invB, diffs);
        if (diffs) {
            printf(" -> out=[%x,%x,%x,%x] pred=[%x,%x,%x,%x]",
                   f2u(out[0]), f2u(out[1]), f2u(out[2]), f2u(out[3]),
                   f2u(20*vv[0]), f2u(20*vv[1]), f2u(20*vv[2]), f2u(20*vv[3]));
        }
        printf("\n");
    }

    /* 2. Spectroscopy on vvlog10f */
    printf("\nvvlog10f special values:\n");
    float sp[] = {0.0f, -0.0f, -1.0f, 1.0f, 2.0f, 0.5f, 0.70710678f, 1.41421356f, 10.0f, 100.0f, 0.1f,
                  u2f(0x3f3504f3), u2f(0x3f3504f4), u2f(0x3fb504f3), u2f(0x3fb504f4),
                  u2f(1), u2f(0x007fffff), u2f(0x00800000), u2f(0x7f7fffff), INFINITY, -INFINITY, NAN, u2f(0x7fc01234)};
    int nsp = sizeof(sp)/sizeof(sp[0]);
    float vvsp[32], vv2sp[32], vvesp[32];
    vvlog10f(vvsp, sp, &nsp);
    vvlog2f(vv2sp, sp, &nsp);
    vvlogf(vvesp, sp, &nsp);
    for (int i = 0; i < nsp; i++) {
        printf("  x=%a (0x%08x): vvlog10=%a(0x%08x)  vvlog2=%a(0x%08x)  vvlog=%a(0x%08x)\n",
               sp[i], f2u(sp[i]), vvsp[i], f2u(vvsp[i]), vv2sp[i], f2u(vv2sp[i]), vvesp[i], f2u(vvesp[i]));
    }

    /* Check where vvlog10f has discontinuities / regime transitions around [0.5, 2.0] */
    printf("\nvvlog10f error profile in [0.5, 2.0]:\n");
    float xs[256], ys[256];
    for (int i = 0; i < 256; i++) {
        xs[i] = 0.5f + (float)i * (1.5f / 256.0f);
    }
    int n256 = 256;
    vvlog10f(ys, xs, &n256);
    for (int i = 0; i < 256; i += 8) {
        double exact = log10((double)xs[i]);
        double err = (double)ys[i] - exact;
        float ex_f = (float)exact;
        int ulp = (int)f2u(ys[i]) - (int)f2u(ex_f);
        printf("  x=%9.6f (0x%08x): err=%+.3e  ulp=%+d\n", xs[i], f2u(xs[i]), err, ulp);
    }

    /* Check if vvlog10f(2^k * m) == k * C + vvlog10f(m) or similar, and find the split point! */
    printf("\nCheck exponent split point in [0.5, 1.0]:\n");
    /* Scan around sqrt(2)/2 = 0.70710678 (0x3f3504f3) and 0.75 (0x3f400000) and 2/3 (0x3f2aaaab) */
    uint32_t centers[] = {0x3f2aaaab, 0x3f3504f3, 0x3f400000};
    for (int ci = 0; ci < 3; ci++) {
        uint32_t c = centers[ci];
        float xb[16], yb[16];
        for (int k = 0; k < 16; k++) xb[k] = u2f(c - 8 + k);
        int n16 = 16;
        vvlog10f(yb, xb, &n16);
        int jumps = 0;
        for (int k = 1; k < 16; k++) {
            double e0 = (double)yb[k-1] - log10((double)xb[k-1]);
            double e1 = (double)yb[k] - log10((double)xb[k]);
            if (fabs(e1 - e0) > 1e-8) {
                printf("  Jump near 0x%08x: 0x%08x (err=%+.3e) -> 0x%08x (err=%+.3e)\n",
                       c, f2u(xb[k-1]), e0, f2u(xb[k]), e1);
                jumps++;
            }
        }
        if (!jumps) printf("  No jump near 0x%08x\n", c);
    }

    /* Scan ALL 128 sub-intervals in [0.5, 1.0] for error jumps! */
    printf("\nScanning [0.5, 1.0] (0x3f000000..0x3f800000) for max error / jumps:\n");
    const int CHUNK = 65536;
    float *bx = malloc(CHUNK * 4);
    float *by = malloc(CHUNK * 4);
    double prev_err = 0;
    for (uint32_t base = 0x3f000000u; base < 0x3f800000u; base += CHUNK) {
        for (int i = 0; i < CHUNK; i++) bx[i] = u2f(base + i);
        int ch = CHUNK;
        vvlog10f(by, bx, &ch);
        for (int i = 0; i < CHUNK; i++) {
            double err = (double)by[i] - log10((double)bx[i]);
            if ((base > 0x3f000000u || i > 0) && fabs(err - prev_err) > 5e-8) {
                printf("  JUMP at 0x%08x (%a): prev_err=%+.4e -> err=%+.4e\n",
                       base + i, bx[i], prev_err, err);
            }
            prev_err = err;
        }
    }
    free(bx); free(by);
    return 0;
}
