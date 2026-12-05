#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Measured exact oracle lag=0..15 for sc = 0.01*(delta[0] - delta[2]) at 48 kHz! */
static const double ora[16] = {
    0.000346, 0.004698, 0.002158, 0.007010,
    0.000833, 0.000533, 0.000456, 0.000368,
    0.000315, 0.000256, 0.000218, 0.000179,
    0.000150, 0.000122, 0.000109, 0.000102
};

/* Also remember DC-step release from earlier:
 *   hop 0 (att): 0.0340 (of 0.0707 = 0.481)
 *   hop -1 (steady): 0.0685 (0.969)
 *   hop 0 (rel): 0.0363 (0.513)
 *   hop 1 (rel): 0.0963 (1.362, +36% overshoot!)
 *   hop k -> k+1 tail: 0.81828 per 16-sample hop (-1.742 dB/hop) => c_slow = 0.81828^(1/16) = 0.987551 (f_lo = 95.7 Hz at 48 kHz!)
 */

static void eval_geom(int na, int nb, double f_lo, double f_hi, int delay_b, double fs, int print_detail) {
    double ca[6], cb[6];
    int tot = na + nb;
    double r = pow(f_hi / f_lo, 1.0 / (tot - 1));
    for (int k = 0; k < na; k++) {
        double f = f_lo * pow(r, 2*k);
        double t = tan(M_PI * f / fs);
        ca[k] = (1.0 - t) / (1.0 + t);
    }
    for (int k = 0; k < nb; k++) {
        double f = f_lo * pow(r, 2*k + 1);
        double t = tan(M_PI * f / fs);
        cb[k] = (1.0 - t) / (1.0 + t);
    }
    /* Compute impulse response on sc = 0.01*(delta[0] - delta[2]) */
    double sc[32] = {0}; sc[0] = 0.01; sc[2] = -0.01;
    double I[32], Q0[32], Q[32];
    for (int i = 0; i < 32; i++) { I[i] = sc[i]; Q0[i] = sc[i]; }
    for (int s = 0; s < na; s++) {
        double c = ca[s], x1 = 0, y1 = 0;
        for (int i = 0; i < 32; i++) { double xi = I[i], yi = x1 + c*(y1 - xi); x1 = xi; y1 = yi; I[i] = yi; }
    }
    for (int s = 0; s < nb; s++) {
        double c = cb[s], x1 = 0, y1 = 0;
        for (int i = 0; i < 32; i++) { double xi = Q0[i], yi = x1 + c*(y1 - xi); x1 = xi; y1 = yi; Q0[i] = yi; }
    }
    for (int i = 0; i < 32; i++) Q[i] = (i >= delay_b) ? Q0[i - delay_b] : 0.0;
    double sse = 0.0;
    for (int i = 0; i < 16; i++) {
        double e = 0.5 * hypot(I[i], Q[i]);
        double d = (e - ora[i]) / (ora[i] + 1e-4);
        sse += d * d;
    }
    /* Also check DC step (1.0 for n=0..1599, 0.0 for n=1600..1700) scaled by 0.07071! */
    double dci[1700], dcq[1700];
    for (int i = 0; i < 1700; i++) dci[i] = dcq[i] = (i < 1600) ? 0.070710678 : 0.0;
    for (int s = 0; s < na; s++) {
        double c = ca[s], x1 = 0, y1 = 0;
        for (int i = 0; i < 1700; i++) { double xi = dci[i], yi = x1 + c*(y1 - xi); x1 = xi; y1 = yi; dci[i] = yi; }
    }
    for (int s = 0; s < nb; s++) {
        double c = cb[s], x1 = 0, y1 = 0;
        for (int i = 0; i < 1700; i++) { double xi = dcq[i], yi = x1 + c*(y1 - xi); x1 = xi; y1 = yi; dcq[i] = yi; }
    }
    double att0 = hypot(dci[0], delay_b ? 0.0 : dcq[0]) / sqrt(2.0);
    double rel0 = hypot(dci[1600], dcq[1600 - delay_b]) / sqrt(2.0);
    double rel1 = hypot(dci[1616], dcq[1616 - delay_b]) / sqrt(2.0);
    if (print_detail) {
        printf("(%d+%d d=%d) f_lo=%.1f f_hi=%.0f: imp_err=%.4f | DC att0=%.4f(0.034) rel0=%.4f(0.036) rel1=%.4f(0.096)\n",
               na, nb, delay_b, f_lo, f_hi, sqrt(sse/16.0), att0, rel0, rel1);
        for (int i = 0; i < 10; i++) printf("   lag %d: sim=%.6f ora=%.6f\n", i, 0.5*hypot(I[i], Q[i]), ora[i]);
    } else if (sqrt(sse/16.0) < 0.35) {
        printf("  (%d+%d d=%d) f_lo=%5.1f f_hi=%6.0f: imp_err=%.4f | DC att0=%.4f rel0=%.4f rel1=%.4f | lag0=%.5f lag1=%.5f lag2=%.5f lag3=%.5f lag4=%.5f\n",
               na, nb, delay_b, f_lo, f_hi, sqrt(sse/16.0), att0, rel0, rel1,
               0.5*hypot(I[0],Q[0]), 0.5*hypot(I[1],Q[1]), 0.5*hypot(I[2],Q[2]), 0.5*hypot(I[3],Q[3]), 0.5*hypot(I[4],Q[4]));
    }
}

int main(void) {
    printf("Testing geometric real-pole allpass Hilberts at fs=48000 (ora: lag0=0.00035 lag1=0.00470 lag2=0.00216 lag3=0.00701 lag4=0.00083):\n");
    int cfgs[][3] = {{2,2,0},{2,2,1},{3,2,0},{3,3,0},{3,3,1},{4,4,0},{4,4,1}};
    for (int ci = 0; ci < 7; ci++) {
        for (double f_hi = 8000; f_hi <= 23000; f_hi += 1000) {
            eval_geom(cfgs[ci][0], cfgs[ci][1], 95.7, f_hi, cfgs[ci][2], 48000.0, 0);
        }
    }
    /* Also test exact 2nd-order complex-conjugate / Regalia / classic 4-pole elliptic Hilbert! */
    return 0;
}
