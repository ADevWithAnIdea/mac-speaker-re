#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double ss_vdsp(const double c[5], float val, int bs, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    for (int i = 0; i < bs; i++) in[i] = val;
    const float *ins[1] = {in};
    float *outs[1] = {out};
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

static void make_f(double fc, double Q, int mode, double c[5]) {
    double fs = 48000.0;
    if (mode == 0) { /* bilinear f64 */
        double K = tan(M_PI*fc/fs), d = 1 + K/Q + K*K;
        c[0]=K*K/d; c[1]=2*c[0]; c[2]=c[0]; c[3]=2*(K*K-1)/d; c[4]=(1-K/Q+K*K)/d;
    } else if (mode == 1) { /* RBJ f64 */
        double w = 2*M_PI*fc/fs, cw = cos(w), sw = sin(w), al = sw/(2*Q), a0 = 1+al;
        c[0]=(1-cw)*0.5/a0; c[1]=(1-cw)/a0; c[2]=c[0]; c[3]=(-2*cw)/a0; c[4]=(1-al)/a0;
    } else if (mode == 2) { /* matched-Z with (1+z^-1)^2 numerator, f64 */
        double w = 2*M_PI*fc/fs, z = 1.0/(2.0*Q);
        double r = exp(-z * w), wd = w * sqrt(fmax(0.0, 1.0 - z*z));
        double a1 = -2.0*r*cos(wd), a2 = r*r;
        double b0 = (1.0 + a1 + a2) * 0.25;
        c[0]=b0; c[1]=2*b0; c[2]=b0; c[3]=a1; c[4]=a2;
    } else if (mode == 3) { /* matched-Z all-pole (b0=1+a1+a2, b1=0, b2=0) f64 */
        double w = 2*M_PI*fc/fs, z = 1.0/(2.0*Q);
        double r = exp(-z * w), wd = w * sqrt(fmax(0.0, 1.0 - z*z));
        double a1 = -2.0*r*cos(wd), a2 = r*r;
        c[0]=1.0+a1+a2; c[1]=0; c[2]=0; c[3]=a1; c[4]=a2;
    } else if (mode == 4) { /* RBJ f32 */
        float w = (float)(2*M_PI*fc/fs), cw = cosf(w), sw = sinf(w), al = sw/(2*(float)Q), a0 = 1+al;
        float b0 = (1-cw)*0.5f/a0;
        c[0]=b0; c[1]=2*b0; c[2]=b0; c[3]=(-2*cw)/a0; c[4]=(1-al)/a0;
    } else if (mode == 5) { /* bilinear f32 */
        float K = tanf((float)(M_PI*fc/fs)), d = 1 + K/(float)Q + K*K;
        float b0 = K*K/d;
        c[0]=b0; c[1]=2*b0; c[2]=b0; c[3]=2*(K*K-1)/d; c[4]=(1-K/(float)Q+K*K)/d;
    } else if (mode == 6) { /* bilinear f64 -> cast to f32 */
        double K = tan(M_PI*fc/fs), d = 1 + K/Q + K*K;
        c[0]=(float)(K*K/d); c[1]=(float)(2*K*K/d); c[2]=c[0]; c[3]=(float)(2*(K*K-1)/d); c[4]=(float)((1-K/Q+K*K)/d);
    } else if (mode == 7) { /* matched-Z (1+z^-1)^2 cast to f32 */
        double w = 2*M_PI*fc/fs, z = 1.0/(2.0*Q);
        double r = exp(-z * w), wd = w * sqrt(fmax(0.0, 1.0 - z*z));
        double a1 = -2.0*r*cos(wd), a2 = r*r, b0 = (1+a1+a2)*0.25;
        c[0]=(float)b0; c[1]=(float)(2*b0); c[2]=(float)b0; c[3]=(float)a1; c[4]=(float)a2;
    }
}

int main(void) {
    /* Test clean fc candidates and Q candidates with ALL 8 modes! */
    double fcs[] = {19.894367886, 19.9, 19.95, 20.0, 20.05, 20.1, 20.134, 15.915494309, 25.0};
    double qs[]  = {0.5, 0.5773502692, 0.6, 0.625, 0.63, 0.635, 0.64, 0.641, 0.642, 0.6428, 0.643, 0.644, 0.645,
                    0.646, 0.647, 0.648, 0.649, 0.64935, 0.65, 0.651, 0.652, 0.653, 0.654, 0.655, 0.66, 0.6666667, 0.7071067812};
    double best = 1e9;
    for (int fi = 0; fi < 9; fi++) {
        for (int qi = 0; qi < 27; qi++) {
            for (int m = 0; m < 8; m++) {
                double c[5]; make_f(fcs[fi], qs[qi], m, c);
                double s8 = ss_vdsp(c, 1.0f, 8, 24576);
                if (fabs(s8 - 1.01366052) > 0.001) continue;
                double s4 = ss_vdsp(c, 1.0f, 4, 24576);
                if (fabs(s4 - 1.00401329) > 0.001) continue;
                double s8_6 = ss_vdsp(c, 0.50118723f, 8, 24576);
                double s4_6 = ss_vdsp(c, 0.50118723f, 4, 24576);
                double s8_10 = ss_vdsp(c, 0.31622777f, 8, 24576);
                double s1_7 = ss_vdsp(c, 0.44668359f, 1, 24576);
                double err = fabs(s8-1.01366052)+fabs(s4-1.00401329)+fabs(s8_6-0.50793962)+fabs(s4_6-0.50289422)+fabs(s8_10-0.31734941)+fabs(s1_7-0.45196554);
                if (err < best || err < 0.002) {
                    if (err < best) best = err;
                    printf("HIT err6=%.7f | fc=%.6f Q=%.6f m=%d | 1:(%.7f,%.7f) -6:(%.7f,%.7f) -10_8:%.7f -7_1:%.7f\n",
                           err, fcs[fi], qs[qi], m, s4, s8, s4_6, s8_6, s8_10, s1_7);
                }
            }
        }
    }
    return 0;
}
