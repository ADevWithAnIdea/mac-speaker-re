#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double ss_vdsp(const double c[5], float val, int bs, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    const float *ins[1] = {in};
    float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = val;
    int nblk = n_samp / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk * 5) / 6) {
            for (int i = 0; i < bs; i++) acc += out[i];
            cnt += bs;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

static double ss_bs1_from1(const double c[5], float val) {
    float b0=(float)c[0], b1=(float)c[1], b2=(float)c[2], a1=(float)c[3], a2=(float)c[4];
    float z1 = 1.0f - b0, z2 = b2 - a2, y = 1.0f;
    double acc = 0.0; int cnt = 0;
    for (int i = 0; i < 24576; i++) {
        y = fmaf(b0, val, z1);
        z1 = fmaf(-a1, y, fmaf(b1, val, z2));
        z2 = fmaf(b2, val, -a2 * y);
        if (i >= 20480) { acc += y; cnt++; }
    }
    return acc / cnt;
}

int main(void) {
    double fcs[4] = {20.0, 1.0/(2.0*M_PI*0.008), 19.95, 20.05};
    const char *fnames[4] = {"20.0Hz", "tau8ms(19.8944)", "19.95Hz", "20.05Hz"};
    for (int fi = 0; fi < 4; fi++) {
        double fc = fcs[fi];
        double best = 1e9;
        for (int iq = 63500; iq <= 66500; iq++) { /* Q = 0.63500 .. 0.66500 step 0.00001! */
            double Q = iq * 1e-5;
            double K = tan(M_PI * fc / 48000.0), d = 1.0 + K/Q + K*K;
            double c64[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
            double c32[5] = {(float)c64[0], (float)c64[1], (float)c64[2], (float)c64[3], (float)c64[4]};
            /* First fast filter: sum in f32 MUST be 114 * 2^-24! */
            int s_ulp = (int)llround((1.0 + c32[3] + c32[4]) * ldexp(1.0, 24));
            if (s_ulp != 114) continue;
            /* Test BOTH c64 and c32 on bs8(1.0) and bs4(1.0)! */
            for (int is32 = 0; is32 <= 1; is32++) {
                const double *c = is32 ? c32 : c64;
                double s8 = ss_vdsp(c, 1.0f, 8, 12288);
                if (fabs(s8 - 1.01366052) > 0.0004) continue;
                double s4 = ss_vdsp(c, 1.0f, 4, 12288);
                if (fabs(s4 - 1.00401329) > 0.0004) continue;
                /* Full check! */
                s8 = ss_vdsp(c, 1.0f, 8, 24576);
                s4 = ss_vdsp(c, 1.0f, 4, 24576);
                double s7 = ss_vdsp(c, 1.0f, 7, 24576);
                double s8_6 = ss_vdsp(c, 0.50118723f, 8, 24576);
                double s4_6 = ss_vdsp(c, 0.50118723f, 4, 24576);
                double s8_10 = ss_vdsp(c, 0.31622777f, 8, 24576);
                double y7 = ss_bs1_from1(c, 0.44668359f);
                double y12 = ss_bs1_from1(c, 0.25118864f);
                double err = fabs(s8-1.01366052)+fabs(s4-1.00401329)+fabs(s7-1.00371780)
                           + fabs(s8_6-0.50793962)+fabs(s4_6-0.50289422)+fabs(s8_10-0.31734941)
                           + fabs(y7-0.45196554)+fabs(y12-0.25100670);
                if (err < best || err < 0.0008) {
                    if (err < best) best = err;
                    printf("%-15s %s Q=%.5f | err8=%.7f | 1:(%.7f,%.7f,%.7f) -6:(%.7f,%.7f) -10_8:%.7f -7_1:%.7f -12_1:%.7f\n",
                           fnames[fi], is32?"f32":"f64", Q, err, s4, s7, s8, s4_6, s8_6, s8_10, y7, y12);
                }
            }
        }
    }
    return 0;
}
