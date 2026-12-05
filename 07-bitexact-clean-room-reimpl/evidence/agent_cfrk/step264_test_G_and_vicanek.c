#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    const uint32_t t_post[5] = {0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u};
    const uint32_t t_pre[5]  = {0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u};
    /* Given a1 = bee14fd8, a2 = 3e8a4959, check what (w0, G) produces post[0..2] = 40251ee3, bfc94306, be35e2fb! */
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    float fn = 10000.0f / 48000.0f;
    double w0_exact = 2.0 * PId * 10000.0 / 48000.0;
    double w0_fn = 2.0 * PId * (double)fn;

    /* Test sweeping G by +-4 ULP around pow(10, 12/20) AND w0 in {w0_exact, w0_fn, (float)w0_exact, 2*PIf*fn}
     * AND also test Vicanek phi basis (B0, B1, B2) in float32 and double! */
    double G0 = pow(10.0, 12.0 / 20.0);
    float G0f = (float)G0;
    printf("G0=%.10f (0x%08x), expf(12*ln10/20)=0x%08x, exp2f(12*log2_10/20)=0x%08x, powf=0x%08x\n",
           G0, f2u(G0f), f2u(expf(12.0f*0.11512925465f)), f2u(exp2f(12.0f*0.16609640474f)), f2u(powf(10.0f, 0.6f)));

    /* Wait: what about Q = 1.0, and check if A1, A2 are computed from DOUBLE a1,a2 vs FLOAT32 a1,a2! */
    double w0s[5] = { w0_exact, w0_fn, (double)(float)w0_exact, (double)(2.0f*PIf*fn), (double)(2.0f*PIf*10000.0f/48000.0f) };
    for (int wi=0; wi<5; wi++)
    for (int dG=-4; dG<=4; dG++)
    for (int a_quant=0; a_quant<2; a_quant++)
    for (int w12_f=0; w12_f<2; w12_f++) {
        double w0 = w0s[wi];
        double G = (double)u2f(f2u(G0f) + (uint32_t)dG);
        double sig = w0 * 0.5;
        double a1 = -2.0 * exp(-sig) * cos(sqrt(w0*w0 - sig*sig));
        double a2 = exp(-2.0 * sig);
        if (a_quant) { a1 = (double)(float)a1; a2 = (double)(float)a2; }
        double s32 = sqrt(3.0) * 0.5;
        double r1 = 1.0 + 0.5*a1 - 0.5*a2, i1 = s32*(a1 + a2);
        double r2 = 1.0 - 0.5*a1 - 0.5*a2, i2 = s32*(a1 - a2);
        double A1 = r1*r1 + i1*i1, A2 = r2*r2 + i2*i2;
        double w1 = w12_f ? (double)(PIf/3.0f) : (PId/3.0);
        double w2 = w12_f ? (double)(2.0f*PIf/3.0f) : (2.0*PId/3.0);
        double d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
        double n1 = w0*w1*G, k1 = w0*w1, n2 = w0*w2*G, k2 = w0*w2;
        double h1sq = (d1*d1 + n1*n1)/(d1*d1 + k1*k1);
        double h2sq = (d2*d2 + n2*n2)/(d2*d2 + k2*k2);
        double s0 = 1.0 + a1 + a2, M0 = s0*s0, M1 = A1*h1sq, M2 = A2*h2sq;
        double B1 = M0 - 2.0*M1 + 2.0*M2, B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
        double sB1 = sqrt(B1), W = 0.5*(s0 + sB1), b1 = 0.5*(s0 - sB1);
        double b0 = 0.5*(W + sqrt(W*W + B2)), b2 = W - b0;
        uint32_t post[5] = {f2u((float)b0), f2u((float)b1), f2u((float)b2), f2u((float)a1), f2u((float)a2)};
        uint32_t pre[5]  = {f2u((float)(1.0/b0)), f2u((float)(a1/b0)), f2u((float)(a2/b0)), f2u((float)(b1/b0)), f2u((float)(b2/b0))};
        int ex=0; for(int i=0;i<5;i++){ if(post[i]==t_post[i])ex++; if(pre[i]==t_pre[i])ex++; }
        if (ex >= 5) {
            printf("wi=%d dG=%+d aq=%d w12f=%d -> ex=%2d/10 | post=%08x %08x %08x %08x %08x | pre=%08x %08x %08x %08x %08x\n",
                   wi, dG, a_quant, w12_f, ex,
                   post[0],post[1],post[2],post[3],post[4], pre[0],pre[1],pre[2],pre[3],pre[4]);
        }
    }

    /* WAIT A SECOND! What about DIFFERENT 3-point frequencies (e.g., w = 0, pi/2, pi? No, pi was +0.347!).
     * What about w = 0, w1, w2 where w1 = pi/3, w2 = 2pi/3, AND check what M1, M2 give t_post! */
    double b0=u2f(t_post[0]), b1=u2f(t_post[1]), b2=u2f(t_post[2]), a1=u2f(t_post[3]), a2=u2f(t_post[4]);
    /* Solve inverse: from b0,b1,b2 -> W=b0+b2, s0=W+b1, B1=(W-b1)^2, B2=4*b0*b2 - W^2? No: b0*b2 = -B2/4! */
    printf("\nCheck B0, B1, B2 of TARGET vs exact double:\n");
    double s0_t = b0+b1+b2, W_t = b0+b2, B1_t = (W_t-b1)*(W_t-b1), B2_t = -4.0*b0*b2;
    /* Compare to exact double at w0_fn: */
    double w0=w0_fn, sig=w0*0.5;
    double ea1=-2.0*exp(-sig)*cos(sqrt(w0*w0-sig*sig)), ea2=exp(-2.0*sig);
    double s32=sqrt(3.0)*0.5;
    double r1=1+0.5*ea1-0.5*ea2, i1=s32*(ea1+ea2), r2=1-0.5*ea1-0.5*ea2, i2=s32*(ea1-ea2);
    double A1=r1*r1+i1*i1, A2=r2*r2+i2*i2;
    double w1=PId/3, w2=2*PId/3, d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
    double h1sq=(d1*d1+w0*w0*w1*w1*G0*G0)/(d1*d1+w0*w0*w1*w1);
    double h2sq=(d2*d2+w0*w0*w2*w2*G0*G0)/(d2*d2+w0*w0*w2*w2);
    double s0_e=1+ea1+ea2, M0=s0_e*s0_e, M1=A1*h1sq, M2=A2*h2sq;
    double B1_e=M0-2*M1+2*M2, B2_e=2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
    printf("  s0: targ=%.10f  ex=%.10f  diff=%+.3e\n", s0_t, s0_e, s0_t-s0_e);
    printf("  B1: targ=%.10f  ex=%.10f  diff=%+.3e\n", B1_t, B1_e, B1_t-B1_e);
    printf("  B2: targ=%.10f  ex=%.10f  diff=%+.3e\n", B2_t, B2_e, B2_t-B2_e);
    /* Invert (M0, M1, M2) from (s0_t, B1_t, B2_t):
     *   B1 = M0 - 2*M1 + 2*M2
     *   B2 = -4/3 M0 + 2*M1 - 2/3 M2
     *   B1 + B2 = -1/3 M0 + 4/3 M2  => M2 = 0.75*(B1 + B2 + M0/3)
     *   M1 = 0.5*(M0 + 2*M2 - B1)
     */
    double M0_t = s0_t*s0_t;
    double M2_t = 0.75*(B1_t + B2_t + M0_t/3.0);
    double M1_t = 0.5*(M0_t + 2.0*M2_t - B1_t);
    printf("  M1: targ=%.10f  ex=%.10f  rel=%+.3e\n", M1_t, M1, (M1_t-M1)/M1);
    printf("  M2: targ=%.10f  ex=%.10f  rel=%+.3e\n", M2_t, M2, (M2_t-M2)/M2);
    return 0;
}
