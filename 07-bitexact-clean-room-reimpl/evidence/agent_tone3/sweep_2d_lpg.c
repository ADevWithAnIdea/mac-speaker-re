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
    /* 2D sweep: fc = 19.80..20.20 (step 0.01 = 41), Q = 0.635..0.665 (step 0.0002 = 151), both f64 & f32, bilinear & RBJ */
    double best = 1e9;
    for (int ifc = 1980; ifc <= 2020; ifc++) {
        double fc = ifc * 0.01;
        for (int iq = 6350; iq <= 6650; iq += 2) {
            double Q = iq * 0.0001;
            double K = tan(M_PI * fc / 48000.0), d = 1.0 + K/Q + K*K;
            double c64[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
            double c32[5] = {(float)c64[0], (float)c64[1], (float)c64[2], (float)c64[3], (float)c64[4]};
            int s_ulp = (int)llround((1.0 + c32[3] + c32[4]) * ldexp(1.0, 24));
            if (s_ulp != 114) continue;
            for (int is32 = 0; is32 <= 1; is32++) {
                const double *c = is32 ? c32 : c64;
                double s8 = ss_vdsp(c, 1.0f, 8, 12288);
                if (fabs(s8 - 1.01366052) > 0.00025) continue;
                double s4 = ss_vdsp(c, 1.0f, 4, 12288);
                if (fabs(s4 - 1.00401329) > 0.00025) continue;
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
                if (err < best || err < 0.0006) {
                    if (err < best) best = err;
                    printf("fc=%.2f Q=%.4f %s | err8=%.7f | 1:(%.7f,%.7f,%.7f) -6:(%.7f,%.7f) -10_8:%.7f -7_1:%.7f -12_1:%.7f\n",
                           fc, Q, is32?"f32":"f64", err, s4, s7, s8, s4_6, s8_6, s8_10, y7, y12);
                }
            }
        }
    }
    return 0;
}
