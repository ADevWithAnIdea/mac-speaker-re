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

static double ss_vdsp(const double c[5], float val, int bs, int warm1) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in}; float *outs[1] = {out};
    if (warm1) {
        for (int i = 0; i < bs; i++) in[i] = 1.0f;
        for (int b = 0; b < 4096 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
    }
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = 24576 / bs;
    double acc = 0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    float gts[9] = {0.6588590f, 0.6493816f, 0.6456542f, 0.6419482f, 0.6401658f, 0.6382635f, 0.6345999f, 0.6309573f, 0.6220030f};
    double ora8[9] = {0.6541448, 0.6507768, 0.6397743, 0.6407811, 0.6396305, 0.6321231, 0.6351872, 0.6336310, 0.6313995};

    double K = tan(M_PI*20.0/48000.0);
    double d1 = 1 + K/0.642 + K*K, d2 = 1 + K/0.651 + K*K;
    double c642[5] = {(float)(K*K/d1), (float)(2*K*K/d1), (float)(K*K/d1), (float)(2*(K*K-1)/d1), (float)((1-K/0.642+K*K)/d1)};
    double c651[5] = {(float)(K*K/d2), (float)(2*K*K/d2), (float)(K*K/d2), (float)(2*(K*K-1)/d2), (float)((1-K/0.651+K*K)/d2)};
    /* Also check b0 = 1.711e-6, a1 = -1.995981336, a2 = 0.995988131 */
    double cbest[5] = {1.711e-6f, 2*1.711e-6f, 1.711e-6f, -1.995981336f, 0.995988131f};

    printf("   gt      |   ora8    |  642(w0)  |  642(w1)  |  651(w1)  | best(w1)\n");
    for (int i = 0; i < 9; i++) {
        printf(" %.7f | %.7f | %.7f | %.7f | %.7f | %.7f\n",
               gts[i], ora8[i],
               ss_vdsp(c642, gts[i], 8, 0), ss_vdsp(c642, gts[i], 8, 1),
               ss_vdsp(c651, gts[i], 8, 1), ss_vdsp(cbest, gts[i], 8, 1));
    }

    /* Check why ora8 dipped to 0.65414 at 0.65886 and 0.63212 at 0.63826!
     * Test vDSP_biquadm with f32-cast AND f64-raw across Q=0.50..0.75 (step 0.002) at fc=20.0! */
    printf("\nChecking min(g_out / gt) at gt=0.6382635 across Q=0.50..0.75 (fc=20.0):\n");
    double best_e = 1e9;
    for (int iq = 500; iq <= 750; iq += 1) {
        double Q = iq * 0.001, df = 1 + K/Q + K*K;
        double c32[5] = {(float)(K*K/df), (float)(2*K*K/df), (float)(K*K/df), (float)(2*(K*K-1)/df), (float)((1-K/Q+K*K)/df)};
        double y5 = ss_vdsp(c32, gts[5], 8, 1);
        double y0 = ss_vdsp(c32, gts[0], 8, 1);
        double y2 = ss_vdsp(c32, gts[2], 8, 1);
        double e = fabs(y5 - ora8[5]) + fabs(y0 - ora8[0]) + fabs(y2 - ora8[2]);
        if (e < best_e) {
            best_e = e;
            printf("  Q=%.3f: e3=%.6f | y0=%.7f (ora %.7f) y2=%.7f (ora %.7f) y5=%.7f (ora %.7f) bs8_1=%.7f\n",
                   Q, e, y0, ora8[0], y2, ora8[2], y5, ora8[5], ss_vdsp(c32, 1.0f, 8, 0));
        }
    }
    return 0;
}
