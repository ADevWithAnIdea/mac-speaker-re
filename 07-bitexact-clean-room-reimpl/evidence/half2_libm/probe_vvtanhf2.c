#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    // 1. Check tiny x from 2^-30 up to 0.01 (powers of 2 and nearby!)
    printf("=== VVTANHF TINY X ===\n");
    for (int e = -25; e <= -5; e++) {
        float xs[4] = { ldexpf(1.0f, e), ldexpf(1.25f, e), ldexpf(1.5f, e), ldexpf(1.75f, e) };
        float ys[4];
        int n = 4;
        vvtanhf(ys, xs, &n);
        printf("  2^%+3d: ", e);
        for (int i = 0; i < 4; i++) {
            int32_t du = (int32_t)f2u(ys[i]) - (int32_t)f2u((float)tanh((double)xs[i]));
            printf("[%+.6g: du=%+d] ", xs[i], du);
        }
        printf("\n");
    }

    // 2. Find smallest x where vvtanhf(x) != x
    printf("\n=== SMALLEST X WHERE VVTANHF(X) != X ===\n");
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *out = malloc(CHUNK * sizeof(float));
    for (uint32_t u = 0x00800000u; u < 0x3f000000u; u += CHUNK) {
        int n = CHUNK;
        for (int i = 0; i < n; i++) in[i] = u2f(u + i);
        vvtanhf(out, in, &n);
        for (int i = 0; i < n; i++) {
            if (f2u(out[i]) != u + i) {
                printf("  first != x: u=0x%08x (%.9g) -> 0x%08x (%.9g) diff=%+d\n",
                       u + i, in[i], f2u(out[i]), out[i], (int32_t)f2u(out[i]) - (int32_t)(u + i));
                goto done_small;
            }
        }
    }
done_small:

    // 3. Fine profile on [0.0001, 1.2] in 80 bins to find EVERY breakpoint!
    printf("\n=== VVTANHF FINE PROFILE [0.00, 1.20] ===\n");
    for (int b = 0; b < 60; b++) {
        double xa = 0.02 * b, xb = xa + 0.02;
        if (b == 0) xa = 0.001;
        uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
        double sum_e = 0, max_e = -100, min_e = 100;
        uint64_t cnt = 0, d1 = 0, d2 = 0;
        for (uint32_t u = ua; u < ub; u += CHUNK) {
            int k = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvtanhf(out, in, &k);
            for (int i = 0; i < k; i++) {
                float x = in[i], y = out[i];
                double ref = tanh((double)x);
                float rf = (float)ref;
                int eb = (int)((f2u(rf) >> 23) & 0xff);
                double ulp = ldexp(1.0, eb - 127 - 23);
                double e = ((double)y - ref) / ulp;
                sum_e += e;
                if (e > max_e) max_e = e;
                if (e < min_e) min_e = e;
                int32_t du = abs((int32_t)f2u(y) - (int32_t)f2u(rf));
                if (du == 1) d1++;
                else if (du >= 2) d2++;
                cnt++;
            }
        }
        printf("  [%5.3f,%5.3f]: mean=%+7.4f min=%+7.4f max=%+7.4f d1=%5.2f%% d2=%5.2f%%\n",
               xa, xb, sum_e/cnt, min_e, max_e, 100.0*d1/cnt, 100.0*d2/cnt);
    }

    // 4. Print 32 consecutive floats around x = 0.01 and x = 0.5 and x = 1.0 to see the quantization pattern!
    double spots[] = {0.01, 0.25, 0.5, 0.8, 1.0, 2.0};
    for (int si = 0; si < 6; si++) {
        printf("\n=== 20 CONSECUTIVE FLOATS AROUND x = %.2f ===\n", spots[si]);
        uint32_t u0 = f2u((float)spots[si]);
        int n = 20;
        for (int i = 0; i < n; i++) in[i] = u2f(u0 + i);
        vvtanhf(out, in, &n);
        for (int i = 0; i < n; i++) {
            float x = in[i], y = out[i];
            double ref = tanh((double)x);
            float rf = (float)ref;
            int eb = (int)((f2u(rf) >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            printf("  0x%08x (%.8g): got=0x%08x ref=0x%08x du=%+d e=%+7.4f\n",
                   u0+i, x, f2u(y), f2u(rf), (int32_t)f2u(y) - (int32_t)f2u(rf), ((double)y - ref)/ulp);
        }
    }
    free(in); free(out);
    return 0;
}
