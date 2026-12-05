#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>

static double ss_vdsp(const double c[5], float val, int bs) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[512], out[512];
    const float *ins[1] = {in}; float *outs[1] = {out};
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
    double K = tan(M_PI*20.0/48000.0), d = 1 + K/0.642 + K*K;
    double c642[5] = {(float)(K*K/d), (float)(2*K*K/d), (float)(K*K/d), (float)(2*(K*K-1)/d), (float)((1-K/0.642+K*K)/d)};
    double d2 = 1 + K/0.651 + K*K;
    double c651[5] = {(float)(K*K/d2), (float)(2*K*K/d2), (float)(K*K/d2), (float)(2*(K*K-1)/d2), (float)((1-K/0.651+K*K)/d2)};

    printf("lvl   |  gt_lin   | Q=0.642 G (ratio)   | Q=0.651 G (ratio)\n");
    for (int k = -42; k <= -32; k++) {
        double lvl = k * 0.5;
        double cut = 0.5 * (lvl - (-25.7483));
        float gt = (float)pow(10.0, -cut / 20.0);
        double g1 = ss_vdsp(c642, gt, 512);
        double g2 = ss_vdsp(c651, gt, 512);
        printf("%5.1f | %.7f | %.7f (%7.5f) | %.7f (%7.5f)\n",
               lvl, gt, g1, g1/gt, g2, g2/gt);
    }
    return 0;
}
