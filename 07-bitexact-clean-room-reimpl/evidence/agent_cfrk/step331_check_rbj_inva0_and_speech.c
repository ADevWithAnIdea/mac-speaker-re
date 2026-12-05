#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };

    // Target m=1 coeffs:
    uint32_t tgt[3][4];
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        if (s == 1) b0 = u2f(f2u(b0) - 1);
        tgt[s][0] = f2u(b0); tgt[s][1] = f2u(a1); tgt[s][2] = f2u(a2);
        printf("TARGET s=%d: b0=0x%08x a1=0x%08x a2=0x%08x\n", s, tgt[s][0], tgt[s][1], tgt[s][2]);
    }

    // Check RBJ with inv_a0, RBJ with fmaf, bilinear with K=tan(pi*fc/sr) with fmaf, etc.
    for (int v = 0; v < 8; v++) {
        printf("\nVariant %d:\n", v);
        for (int s = 0; s < 3; s++) {
            float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
            float cw = cosf(w0), sw = sinf(w0);
            float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
            float Q = (float)(1.0 / (2.0 * sin(M_PI * (2*sidxs[s]+1) / (2.0*orders[s]))));
            float b0=0, a1=0, a2=0;
            if (v == 0) { // RBJ inv_a0 with sp*sw (no fma)
                float alpha = sp * sw;
                float inva0 = 1.0f / (1.0f + alpha);
                b0 = (ishps[s] ? (1.0f + cw) : (1.0f - cw)) * 0.5f * inva0;
                a1 = (-2.0f * cw) * inva0;
                a2 = (1.0f - alpha) * inva0;
            } else if (v == 1) { // RBJ inv_a0 with fmaf
                float inva0 = 1.0f / fmaf(sp, sw, 1.0f);
                b0 = (ishps[s] ? (1.0f + cw) : (1.0f - cw)) * 0.5f * inva0;
                a1 = (-2.0f * cw) * inva0;
                a2 = fmaf(-sp, sw, 1.0f) * inva0;
            } else if (v == 2) { // RBJ div with fmaf
                float a0 = fmaf(sp, sw, 1.0f);
                b0 = ((ishps[s] ? (1.0f + cw) : (1.0f - cw)) * 0.5f) / a0;
                a1 = (-2.0f * cw) / a0;
                a2 = fmaf(-sp, sw, 1.0f) / a0;
            } else if (v == 3) { // RBJ Q-form inv_a0
                float alpha = sw / (2.0f * Q);
                float inva0 = 1.0f / (1.0f + alpha);
                b0 = (ishps[s] ? (1.0f + cw) : (1.0f - cw)) * 0.5f * inva0;
                a1 = (-2.0f * cw) * inva0;
                a2 = (1.0f - alpha) * inva0;
            } else if (v == 4) { // RBJ Q-form div
                float alpha = sw / (2.0f * Q);
                float a0 = 1.0f + alpha;
                b0 = ((ishps[s] ? (1.0f + cw) : (1.0f - cw)) * 0.5f) / a0;
                a1 = (-2.0f * cw) / a0;
                a2 = (1.0f - alpha) / a0;
            } else if (v == 5) { // RBJ Q-form with inv2Q = 0.5f / Q
                float inv2Q = (float)sin(M_PI * (2*sidxs[s]+1) / (2.0*orders[s]));
                float alpha = sw * inv2Q;
                float a0 = 1.0f + alpha;
                b0 = ((ishps[s] ? (1.0f + cw) : (1.0f - cw)) * 0.5f) / a0;
                a1 = (-2.0f * cw) / a0;
                a2 = (1.0f - alpha) / a0;
            } else if (v == 6) { // double RBJ cast to float
                double w0d = 2.0 * M_PI * fcs[s] / 48000.0;
                double cwd = cos(w0d), swd = sin(w0d), spd = sin(M_PI * (2*sidxs[s]+1) / (2.0*orders[s]));
                double a0 = 1.0 + spd * swd;
                b0 = (float)((ishps[s] ? (1.0 + cwd) : (1.0 - cwd)) * 0.5 / a0);
                a1 = (float)((-2.0 * cwd) / a0);
                a2 = (float)((1.0 - spd * swd) / a0);
            } else if (v == 7) { // PM with float32 w0, but sp = cos((2k+1)...)? Check sin((2k+1)pi/2N)
                // Check: what if a2 = (1 - sp*sw) / (1 + sp*sw) using fmaf, and b0 = 0.5*(1+cw)/(1+sp*sw)!
                float a0 = fmaf(sp, sw, 1.0f);
                a2 = fmaf(-sp, sw, 1.0f) / a0;
                a1 = -(1.0f + a2) * cw;
                b0 = (ishps[s] ? (0.5f + 0.5f * cw) : (0.5f - 0.5f * cw)) / a0;
            }
            printf("  s=%d: db0=%+d da1=%+d da2=%+d\n", s,
                   (int)(f2u(b0)-tgt[s][0]), (int)(f2u(a1)-tgt[s][1]), (int)(f2u(a2)-tgt[s][2]));
        }
    }
    return 0;
}
