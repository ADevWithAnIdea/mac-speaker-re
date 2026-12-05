#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    /* Analyze the exact unwrapped error function around c = 1.125 (m in [1.0625, 1.1875])!
     * At the 8 jump points below 1.125: */
    uint32_t pts[] = {0x3f8b3b71, 0x3f8a287d, 0x3f89928e, 0x3f892717, 0x3f88d1f8, 0x3f888add, 0x3f884d74, 0x3f881731};
    double c = 1.125;
    double ulp = ldexp(1.0, -26); /* 1.49011612e-8 */
    printf("Jump points below c = 1.125 (ULP = 2^-26 = %.6e):\n", ulp);
    for (int i = 0; i < 8; i++) {
        double m = (double)u2f(pts[i]);
        double r = (m - c) / c;
        double target = (i + 0.5) * ulp;
        /* Check what log2(1+r) - Taylor_k(r) equals! */
        double lr = log2(1.0 + r);
        double t1 = r / log(2.0);
        double t2 = t1 - r*r / (2.0 * log(2.0));
        double t3 = t2 + r*r*r / (3.0 * log(2.0));
        double t4 = t3 - r*r*r*r / (4.0 * log(2.0));
        double t5 = t4 + r*r*r*r*r / (5.0 * log(2.0));
        printf("  k=%d.5*ulp=%9.3e | r=%+.6f | lr-t4=%+10.3e (ratio=%.3f) | lr-t3=%+10.3e\n",
               i, target, r, lr - t4, (lr - t4) / target, lr - t3);
    }

    /* WAIT A SECOND! Check if vvlog2f uses a SECOND-ORDER or THIRD-ORDER term that is SEPARATELY ADDED,
     * OR check log2(1+r) - (a1*r + a2*r^2 + a3*r^3 + a4*r^4) vs exact!
     * Wait: what is (lr - t4) / target? Let's ALSO check at c = 1.25 (ULP = 2^-25) and c = 1.0! */
    printf("\nCheck c = 1.25 (ULP = 2^-25 = %.6e) jumps:\n", ldexp(1.0, -25));
    uint32_t pts2[] = {0x3f9a198d, 0x3f98ba59};
    for (int i = 0; i < 2; i++) {
        double m = (double)u2f(pts2[i]);
        double r = (m - 1.25) / 1.25;
        double target = (i + 0.5) * ldexp(1.0, -25);
        double lr = log2(1.0 + r);
        double t4 = (r - r*r/2.0 + r*r*r/3.0 - r*r*r*r/4.0) / log(2.0);
        printf("  k=%d.5*ulp=%9.3e | r=%+.6f | lr-t4=%+10.3e (ratio=%.3f)\n",
               i, target, r, lr - t4, (lr - t4) / target);
    }

    /* Check near c = 1.125: how does vvlog2f(1.125 + k*2^-23) behave?
     * Especially check 1.125 + 1*2^-23! */
    printf("\nNear c = 1.125 (0x3f900000):\n");
    for (int k = -4; k <= 4; k++) {
        uint32_t u = 0x3f900000u + k;
        float m = u2f(u), y;
        int one = 1;
        vvlog2f(&y, &m, &one);
        double ex = log2((double)m);
        printf("  k=%+d m=0x%08x: y=0x%08x (exact=0x%08x) err=%+10.3e\n",
               k, u, f2u(y), f2u((float)ex), (double)y - ex);
    }

    /* Check what happens when we add e = 1, 2, 4, 8, 16, 32, 64 to m = 1.063..1.125!
     * DOES THE JUMP LOCATION MOVE WHEN e != 0?! */
    printf("\nDoes the jump near m=1.0877515 (0x3f8b3b71) move when multiplied by 2^e?\n");
    int es[] = {0, 1, 2, 4, 16};
    for (int ei = 0; ei < 5; ei++) {
        int e = es[ei];
        /* Scan [0x3f880000, 0x3f900000] shifted by e */
        double prev = 0;
        int found = 0;
        for (uint32_t u = 0x3f880000u; u < 0x3f900000u; u += 512) {
            float xs[256], ys[256];
            int nn = 256;
            for (int k = 0; k < nn; k++) xs[k] = ldexpf(u2f(u + k), e);
            vvlog2f(ys, xs, &nn);
            double s = 0;
            for (int k = 0; k < nn; k++) s += (double)ys[k] - log2((double)xs[k]);
            double cur = s / nn;
            if (u > 0x3f880000u && fabs(cur - prev) > ldexp(1.0, -25)) {
                printf("  e=%2d: JUMP near m=0x%08x (%.6f): %+.3e -> %+.3e\n",
                       e, u, u2f(u), prev, cur);
                found++;
                if (found >= 3) break;
            }
            prev = cur;
        }
        if (!found) printf("  e=%2d: no jump > 2^-25\n", e);
    }
    return 0;
}
