
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* Test ALC envelope update formulas in float32! */
/* mode 0: s = s + a * (x - s)  [non-FMA] */
/* mode 1: s = fmaf(a, x - s, s) */
/* mode 2: s = b * s + a * x    [b = 1 - a] */
/* mode 3: s = fmaf(b, s, a * x) */
void run_alc_env(
    const float *x, float *out, size_t n,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, int mode
) {
    float s1 = 0.001f, s2 = 0.001f;
    int hold = H;
    for (size_t k = 0; k < n; k++) {
        float ax = fabsf(x[k]);
        float s1_old = s1;
        if (ax > s1) {
            if (mode == 0)      s1 = s1 + a_att * (ax - s1);
            else if (mode == 1) s1 = fmaf(a_att, ax - s1, s1);
            else if (mode == 2) s1 = b_att * s1 + a_att * ax;
            else                s1 = fmaf(b_att, s1, a_att * ax);

            int fast2 = (s1_old > s2);
            float a2 = fast2 ? a_att : a_rel;
            float b2 = fast2 ? b_att : b_rel;
            if (mode == 0)      s2 = s2 + a2 * (s1 - s2);
            else if (mode == 1) s2 = fmaf(a2, s1 - s2, s2);
            else if (mode == 2) s2 = b2 * s2 + a2 * s1;
            else                s2 = fmaf(b2, s2, a2 * s1);
            hold = H;
        } else {
            if (hold > 0) {
                if (ax > th * s1) hold = H;
                else hold--;
            } else {
                if (mode == 0)      s1 = s1 + a_rel * (ax - s1);
                else if (mode == 1) s1 = fmaf(a_rel, ax - s1, s1);
                else if (mode == 2) s1 = b_rel * s1 + a_rel * ax;
                else                s1 = fmaf(b_rel, s1, a_rel * ax);
            }
            if (mode == 0)      s2 = s2 + a_rel * (s1 - s2);
            else if (mode == 1) s2 = fmaf(a_rel, s1 - s2, s2);
            else if (mode == 2) s2 = b_rel * s2 + a_rel * s1;
            else                s2 = fmaf(b_rel, s2, a_rel * s1);
        }
        out[k] = s2;
    }
}
