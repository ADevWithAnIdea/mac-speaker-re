#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Test Vicanek 2016 exact equations (with phi0=1, phi1=sin^2(w/2), matching at w=0, pi/3, 2pi/3 -> phi1=0.25, 0.75!)
 * AND also test Tone3-style design_peaking with float32/double variations + pi literals! */
int main(void) {
    const uint32_t t_post[5] = {0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u};
    const uint32_t t_pre[5]  = {0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u};

    /* WAIT A SECOND! Check: what if ControlFreak's DeEsser uses Q = 1.000000... or G = pow(10, 12/20)
     * and solves for CUT (-12 dB) FIRST via 3-pt matching at (0, pi/3, 2pi/3), then INVERTS?
     * Wait: if you solve CUT (-12 dB) with poles at Q_p = Q, then CUT has poles at Q_p = Q,
     * so INVERTING CUT gives ZEROS at Q_p = Q (NOT poles at Q_p = Q!).
     * In our target, POST (+12 dB) has poles at a1=bee14fd8, a2=3e8a4959 (Q_p = Q!). So POST is solved first! */

    /* Check: what if a1, a2 are computed via 2*M_PI*f0/fs, and then b0,b1,b2 are solved via
     * 3-point matching with DIFFERENT (w1, w2) or float32 phi/cos/sin?
     * Wait: in step263, |H_targ(0)|^2 = 1.000000108, |H_targ(pi/3)|^2 = ana*(1-1.10e-7), |H_targ(2pi/3)|^2 = ana*(1-3.43e-7)!
     * Check what happens when we pass DOUBLE (b0,b1,b2,a1,a2) vs FLOAT32!
     * WAIT A SECOND! Look at step261:
     *   t_post = 40251ee3 bfc94306 be35e2fb bee14fd8 3e8a4959
     *   f32 1/post = 3ec672e7 be2ea8e1 3dd66598 bf1c042c bd8cff31
     *   t_pre      = 3ec672e7 be2ea8e2 3dd66598 bf1c042c bd8cff31
     * Notice t_pre[1] = be2ea8e2 = a1/b0 in DOUBLE when a1 is slightly more negative OR b0 is slightly smaller!
     * Check: in double, u2f(0xbee14fd8) / u2f(0x40251ee3) = ?
     */
    double b0=u2f(t_post[0]), b1=u2f(t_post[1]), b2=u2f(t_post[2]), a1=u2f(t_post[3]), a2=u2f(t_post[4]);
    printf("dbl 1/f32_post: %08x %08x %08x %08x %08x\n",
           f2u((float)(1.0/b0)), f2u((float)(a1/b0)), f2u((float)(a2/b0)), f2u((float)(b1/b0)), f2u((float)(b2/b0)));
    printf("t_pre         : %08x %08x %08x %08x %08x\n",
           t_pre[0], t_pre[1], t_pre[2], t_pre[3], t_pre[4]);

    /* Test 1/b0 * a1 vs a1 / b0 in float32! */
    float inv_b0 = 1.0f / (float)b0;
    printf("f32 (1/b0)*x  : %08x %08x %08x %08x %08x\n",
           f2u(inv_b0), f2u((float)a1*inv_b0), f2u((float)a2*inv_b0), f2u((float)b1*inv_b0), f2u((float)b2*inv_b0));

    /* Check: what double (b0, b1, b2, a1, a2) quantizes to t_post AND its double inverse quantizes to t_pre?
     * Look at a1/b0:
     *   u2f(bee14fd8) = -0.4400622844696045, u2f(40251ee3) = 2.580010175704956
     *   ratio = -0.170566104... -> 0xbe2ea8e1 (-0.170566097) vs 0xbe2ea8e2 (-0.170566112)!
     *   It's at 0.49 ULP -> literally a tiny 1e-9 shift in double a1 or b0 flips it to 0xbe2ea8e2!
     * Now check ALL pi literals + float32 sinf/cosf(pi/3, 2pi/3) + float32 sqrtf!
     */
    double pis[4] = { 3.14159265358979323846, (double)3.14159265358979323846f, 3.14159265, 3.1415927 };
    for (int pi_i=0; pi_i<4; pi_i++) {
        double P = pis[pi_i];
        double w0 = 2.0 * P * 10000.0 / 48000.0;
        double sig = w0 * 0.5;
        double ea1 = -2.0 * exp(-sig) * cos(sqrt(w0*w0 - sig*sig));
        double ea2 = exp(-2.0 * sig);
        double G = pow(10.0, 12.0/20.0);
        double s32 = sqrt(3.0)*0.5;
        double r1 = 1+0.5*ea1-0.5*ea2, i1 = s32*(ea1+ea2);
        double r2 = 1-0.5*ea1-0.5*ea2, i2 = s32*(ea1-ea2);
        double A1 = r1*r1+i1*i1, A2 = r2*r2+i2*i2;
        double w1 = P/3.0, w2 = 2.0*P/3.0;
        double d1 = w0*w0-w1*w1, d2 = w0*w0-w2*w2;
        double h1sq = (d1*d1 + w0*w0*w1*w1*G*G)/(d1*d1 + w0*w0*w1*w1);
        double h2sq = (d2*d2 + w0*w0*w2*w2*G*G)/(d2*d2 + w0*w0*w2*w2);
        double s0 = 1+ea1+ea2, M0 = s0*s0, M1 = A1*h1sq, M2 = A2*h2sq;
        double B1 = M0-2*M1+2*M2, B2 = 2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
        double sB1 = sqrt(B1), W = 0.5*(s0+sB1), eb1 = 0.5*(s0-sB1);
        double eb0 = 0.5*(W+sqrt(W*W+B2)), eb2 = W - eb0;
        printf("pi[%d]: post=%08x %08x %08x %08x %08x | pre=%08x %08x %08x %08x %08x\n",
               pi_i, f2u((float)eb0), f2u((float)eb1), f2u((float)eb2), f2u((float)ea1), f2u((float)ea2),
               f2u((float)(1/eb0)), f2u((float)(ea1/eb0)), f2u((float)(ea2/eb0)), f2u((float)(eb1/eb0)), f2u((float)(eb2/eb0)));
    }
    return 0;
}
