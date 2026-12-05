#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x >= 0.0f) u = (uint32_t)((int32_t)u + d);
    else u = (uint32_t)((int32_t)u - d);
    float r; memcpy(&r, &u, 4);
    return r;
}

static double G[40960];

/* Run bs=1 scalar TDF-II starting from exact 1.0 at i=8192 with step to x_lo = 0.25118864f,
 * then back to 1.0f at i=24576! Compare directly against G[8192..40960]!
 */
static double eval_gbs1(float b0, float b1, float b2, float a1, float a2, double *ret_err, double *mid_y) {
    float z1 = 1.0f - b0;
    float z2 = b2 - a2;
    double sse_dn = 0.0;
    float x_lo = 0.251188643150958f;
    for (int i = 8192; i < 14000; i++) {
        float y = fmaf(b0, x_lo, z1);
        z1 = fmaf(-a1, y, fmaf(b1, x_lo, z2));
        z2 = fmaf(b2, x_lo, -a2 * y);
        double d = (double)y - G[i];
        sse_dn += d * d;
    }
    if (!ret_err) return sqrt(sse_dn / (14000 - 8192));
    for (int i = 14000; i < 24576; i++) {
        float y = fmaf(b0, x_lo, z1);
        z1 = fmaf(-a1, y, fmaf(b1, x_lo, z2));
        z2 = fmaf(b2, x_lo, -a2 * y);
        if (i == 24000) *mid_y = y;
    }
    double sse_up = 0.0;
    for (int i = 24576; i < 40960; i++) {
        float y = fmaf(b0, 1.0f, z1);
        z1 = fmaf(-a1, y, fmaf(b1, 1.0f, z2));
        z2 = fmaf(b2, 1.0f, -a2 * y);
        if (i >= 28000) {
            double d = (double)y - G[i];
            sse_up += d * d;
        }
    }
    *ret_err = sqrt(sse_up / (40960 - 28000));
    return sqrt(sse_dn / (14000 - 8192));
}

int main(void) {
    FILE *fp = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/G_bs1.f64", "rb");
    fread(G, sizeof(double), 40960, fp);
    fclose(fp);

    /* First check our current Q=0.642, 20Hz on G_bs1! */
    double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/0.642 + K*K;
    float b0c = (float)(K*K/d), a1c = (float)(2*(K*K-1)/d), a2c = (float)((1-K/0.642+K*K)/d);
    double rerr, my;
    double derr = eval_gbs1(b0c, 2*b0c, b0c, a1c, a2c, &rerr, &my);
    printf("Current Q=0.642 20Hz: dn_rms=%.6e up_rms=%.6e mid_y=%.8f (ora 0.251000)\n", derr, rerr, my);

    /* Scan a1 around -1.9959329 (+-150 ULPs), sum in 110..122 * 2^-24, b0 around sum/4 (+-3% in 0.1% steps) */
    float a1_0 = -1.9959329f;
    double best = 1e9;
    float bb0=0, ba1=0, ba2=0;
    for (int da1 = -150; da1 <= 150; da1++) {
        float a1 = step_ulp(a1_0, da1);
        for (int s_ulp = 110; s_ulp <= 122; s_ulp++) {
            float a2 = (float)(-1.0 - (double)a1 + s_ulp * ldexp(1.0, -24));
            if (fabs((1.0 + (double)a1 + (double)a2) - s_ulp * ldexp(1.0, -24)) > 1e-12) continue;
            float b0_nom = (float)(0.25 * s_ulp * ldexp(1.0, -24));
            for (int ib = -25; ib <= 25; ib++) {
                float b0 = b0_nom * (1.0f + ib * 0.001f);
                double e = eval_gbs1(b0, 2*b0, b0, a1, a2, NULL, NULL);
                if (e < best) {
                    best = e; bb0 = b0; ba1 = a1; ba2 = a2;
                    double re, m;
                    eval_gbs1(b0, 2*b0, b0, a1, a2, &re, &m);
                    printf("BEST dn_rms=%.6e up_rms=%.6e mid=%.7f | sum=%d a1=%.9f a2=%.9f b0=%.9e (4b0/sum=%.6f)\n",
                           e, re, m, s_ulp, a1, a2, b0, 4.0*b0/(s_ulp*ldexp(1.0,-24)));
                }
            }
        }
    }

    /* Fine-tune b0 around best! */
    printf("\nFine-tuning b0 around best...\n");
    for (int ib = -200; ib <= 200; ib++) {
        float b0 = bb0 * (1.0f + ib * 0.00002f);
        double re, m;
        double e = eval_gbs1(b0, 2*b0, b0, ba1, ba2, &re, &m);
        if (e < best) {
            best = e; bb0 = b0;
            printf("FINE dn_rms=%.6e up_rms=%.6e mid=%.7f | b0=%.9e a1=%.9f a2=%.9f\n", e, re, m, b0, ba1, ba2);
        }
    }

    /* Print triangle wave comparison at 28672..39936 for best! */
    float z1 = 1.0f - bb0, z2 = bb0 - ba2, x_lo = 0.251188643150958f;
    printf("\nTriangle wave comparison (our vs ora) at best:\n");
    for (int i = 8192; i < 40960; i++) {
        float xv = (i < 24576) ? x_lo : 1.0f;
        float y = fmaf(bb0, xv, z1);
        z1 = fmaf(-ba1, y, fmaf(2*bb0, xv, z2));
        z2 = fmaf(bb0, xv, -ba2 * y);
        if (i >= 28672 && ((i - 28672) % 1024 == 0)) {
            printf("  i=%5d: our=%.9f  ora=%.9f  diff=%+.3e\n", i, y, G[i], y - G[i]);
        }
    }
    return 0;
}
