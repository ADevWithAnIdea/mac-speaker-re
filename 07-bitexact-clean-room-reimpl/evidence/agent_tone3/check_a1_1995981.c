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

static double ss_vdsp(const double c[5], float val, int bs, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in}; float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = n_samp / bs;
    double acc = 0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk*5)/6) { for (int i = 0; i < bs; i++) acc += out[i]; cnt += bs; }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

static double testA_err(const double c[5]) {
    /* Compare against exact oracle Test A blocks 18..23 (from our run above!) */
    static const double oraA[6] = {0.6173699, 0.6134797, 0.6104486, 0.6073386, 0.6030140, 0.5957048};
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[512], out[512];
    const float *ins[1] = {in}; float *outs[1] = {out};
    for (int i = 0; i < 512; i++) in[i] = 1.0f;
    for (int b = 0; b < 8; b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    double dt = 512.0/48000.0, aa = exp(-dt/0.100), env = 0.0, err = 0.0;
    for (int b = 0; b < 24; b++) {
        env = aa * env + (1.0 - aa) * 0.01;
        double lvl = 20.0 * log10(env + 1e-30);
        double cut = (lvl > -50.0) ? 0.5 * (lvl + 50.0) : 0.0;
        float gt = (float)pow(10.0, -cut / 20.0);
        for (int i = 0; i < 512; i++) in[i] = gt;
        vDSP_biquadm(st, ins, 1, outs, 1, 512);
        if (b >= 18) {
            double avg = 0; for (int i = 0; i < 512; i++) avg += out[i]; avg /= 512.0;
            err += fabs(avg - oraA[b - 18]);
        }
    }
    vDSP_biquadm_DestroySetup(st);
    return err;
}

int main(void) {
    /* Fine scan around a1 = -1.995981336 (+-12 ULPs) and b0 = 1.7090e-6..1.7130e-6 (step 5e-11)! */
    float a1_c = -1.995981336f;
    float gs[8] = {1.0f, 0.70794578f, 0.56234133f, 0.50118723f, 0.44668359f, 0.31622777f, 0.25118864f, 0.10000000f};
    double t4[8] = {1.00401331, 0.71019378, 0.56411217, 0.50289422, 0.44797921, 0.31725482, 0.25216984, 0.10031872};
    double t8[8] = {1.01366052, 0.71350830, 0.56712350, 0.50793962, 0.45333535, 0.31734941, 0.25420780, 0.10115176};

    double best = 1e9;
    float ba1=0, ba2=0, bb0=0;
    for (int da1 = -12; da1 <= 12; da1++) {
        float a1 = step_ulp(a1_c, da1);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        for (int ib = 0; ib <= 80; ib++) {
            float b0 = 1.7090e-6f + ib * 5.0e-11f;
            double cf[5] = {b0, 2*b0, b0, a1, a2};
            double s8 = ss_vdsp(cf, 1.0f, 8, 16384);
            if (fabs(s8 - t8[0]) > 0.00015) continue;
            double s4 = ss_vdsp(cf, 1.0f, 4, 16384);
            if (fabs(s4 - t4[0]) > 0.00015) continue;
            double err = fabs(s8 - t8[0]) + fabs(s4 - t4[0]);
            for (int k = 1; k < 8; k++) {
                err += fabs(ss_vdsp(cf, gs[k], 4, 16384) - t4[k]);
                err += fabs(ss_vdsp(cf, gs[k], 8, 16384) - t8[k]);
            }
            if (err < best) {
                best = err; ba1 = a1; ba2 = a2; bb0 = b0;
                printf("BEST err16=%.7f | a1=%.9f a2=%.9f b0=%.9e | testA_err=%.6f | 1:(%.7f,%.7f) -6_8:%.7f -7_8:%.7f -10_8:%.7f\n",
                       err, a1, a2, b0, testA_err(cf), s4, s8,
                       ss_vdsp(cf, gs[3], 8, 24576), ss_vdsp(cf, gs[4], 8, 24576), ss_vdsp(cf, gs[5], 8, 24576));
            }
        }
    }
    /* Also check testA_err on Q=0.642, 20 Hz! */
    double K = tan(M_PI*20.0/48000.0), d = 1 + K/0.642 + K*K;
    double c642[5] = {(float)(K*K/d), (float)(2*K*K/d), (float)(K*K/d), (float)(2*(K*K-1)/d), (float)((1-K/0.642+K*K)/d)};
    printf("Q=0.642 testA_err = %.6f\n", testA_err(c642));
    return 0;
}
