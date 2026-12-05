#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}
static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}

int main(void) {
    float ref[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf32k_N2_6dB.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    float a1_0 = -1.11079407f, a2_0 = 0.398820162f;
    for (int mode = 0; mode < 3; mode++) {
        int best = 999; int bd1=0, bd2=0;
        for (int d1 = -20; d1 <= 20; d1++)
        for (int d2 = -20; d2 <= 20; d2++) {
            float a1 = step(a1_0, d1), a2 = step(a2_0, d2);
            int bad = 0;
            for (int n = 4; n < 50; n++) {
                float pred;
                if (mode == 0) pred = fmaf(-a1, ref[n-1], -a2 * ref[n-2]);
                else if (mode == 1) pred = fmaf(-a2, ref[n-2], -a1 * ref[n-1]);
                else pred = (-a1 * ref[n-1]) + (-a2 * ref[n-2]);
                if (ulpd(pred, ref[n]) != 0) bad++;
            }
            if (bad < best) { best = bad; bd1 = d1; bd2 = d2; }
        }
        printf("mode=%d: best=%d/46 bad at da1=%+d da2=%+d (a1=%.9g a2=%.9g)\n",
               mode, best, bd1, bd2, step(a1_0, bd1), step(a2_0, bd2));
    }
    /* ALSO check exact residual of best (mode=0) at n=3..20! */
    float a1 = a1_0, a2 = a2_0;
    printf("\nResidual ref[n] - fmaf(-a1, ref[n-1], -a2*ref[n-2]) for n=3..18:\n");
    for (int n = 3; n <= 18; n++) {
        float pred = fmaf(-a1, ref[n-1], -a2 * ref[n-2]);
        printf("  n=%2d: ref=%+.9g  pred=%+.9g  diff=%+.3e  ulp=%+d\n", n, ref[n], pred, ref[n]-pred, ulpd(ref[n], pred));
    }
    return 0;
}
