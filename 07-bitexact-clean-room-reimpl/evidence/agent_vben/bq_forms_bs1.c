
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* form 0: TDF-II LsmBiquad (fma) */
/* form 1: TDF-II non-FMA */
/* form 2: DF-I non-FMA */
/* form 3: DF-I FMA */
/* form 4: DF-II non-FMA */
/* form 5: DF-II FMA */
/* form 6: TDF-II (z1 = b1*x + z2 - a1*y) */
void run_form_bs1(const float *c5, size_t M, const float *in, float *out, size_t N, int form) {
    float *buf = (float *)malloc(N * sizeof(float));
    memcpy(buf, in, N * sizeof(float));
    for (size_t m = 0; m < M; m++) {
        float b0 = c5[5*m+0], b1 = c5[5*m+1], b2 = c5[5*m+2], a1 = c5[5*m+3], a2 = c5[5*m+4];
        float z1 = 0.0f, z2 = 0.0f, x1 = 0.0f, x2 = 0.0f, y1 = 0.0f, y2 = 0.0f;
        for (size_t i = 0; i < N; i++) {
            float x = buf[i], y;
            if (form == 0) {
                y = fmaf(b0, x, z1);
                z1 = fmaf(-a1, y, fmaf(b1, x, z2));
                z2 = fmaf(b2, x, -a2 * y);
            } else if (form == 1) {
                y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
            } else if (form == 2) {
                y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                x2 = x1; x1 = x; y2 = y1; y1 = y;
            } else if (form == 3) {
                y = fmaf(-a2, y2, fmaf(-a1, y1, fmaf(b2, x2, fmaf(b1, x1, b0 * x))));
                x2 = x1; x1 = x; y2 = y1; y1 = y;
            } else if (form == 4) {
                float w = x - a1 * z1 - a2 * z2;
                y = b0 * w + b1 * z1 + b2 * z2;
                z2 = z1; z1 = w;
            } else if (form == 5) {
                float w = fmaf(-a2, z2, fmaf(-a1, z1, x));
                y = fmaf(b2, z2, fmaf(b1, z1, b0 * w));
                z2 = z1; z1 = w;
            } else {
                y = b0 * x + z1;
                z1 = (b1 * x + z2) - a1 * y;
                z2 = b2 * x - a2 * y;
            }
            buf[i] = y;
        }
    }
    memcpy(out, buf, N * sizeof(float));
    free(buf);
}
