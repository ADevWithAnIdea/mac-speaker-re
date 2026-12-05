#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    const uint32_t t_post[5] = {0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u};
    const uint32_t t_pre[5]  = {0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u};
    float f0 = 10000.0f, Q = 1.0f, dB = 12.0f, fs = 48000.0f;
    float fn = f0 / fs;
    /* Try 4 variants of w0_cd + G (double vs float powf) */
    for (int gm=0; gm<3; gm++)
    for (int wm=0; wm<2; wm++) {
        double w0 = (wm==0) ? (2.0 * M_PI * (double)fn) : (double)(2.0f * (float)M_PI * fn);
        double G  = (gm==0) ? pow(10.0, (double)dB/20.0) : ((gm==1) ? (double)powf(10.0f, dB/20.0f) : (double)powf(10.0f, 0.05f*dB));
        double sig = w0 / (2.0 * (double)Q);
        double a1 = -2.0 * exp(-sig) * cos(sqrt(w0*w0 - sig*sig));
        double a2 = exp(-2.0 * sig);
        double s32 = sqrt(3.0) * 0.5;
        double r1 = 1.0 + 0.5*a1 - 0.5*a2, i1 = s32*(a1 + a2);
        double r2 = 1.0 - 0.5*a1 - 0.5*a2, i2 = s32*(a1 - a2);
        double A1 = r1*r1 + i1*i1, A2 = r2*r2 + i2*i2;
        double w1 = M_PI/3.0, w2 = 2.0*M_PI/3.0;
        double d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
        double n1 = w0*w1*G/(double)Q, k1 = w0*w1/(double)Q;
        double n2 = w0*w2*G/(double)Q, k2 = w0*w2/(double)Q;
        double h1sq = (d1*d1 + n1*n1)/(d1*d1 + k1*k1);
        double h2sq = (d2*d2 + n2*n2)/(d2*d2 + k2*k2);
        double s0 = 1.0 + a1 + a2, M0 = s0*s0, M1 = A1*h1sq, M2 = A2*h2sq;
        double B1 = M0 - 2.0*M1 + 2.0*M2, B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
        double sB1 = sqrt(B1), W = 0.5*(s0 + sB1), b1 = 0.5*(s0 - sB1);
        double b0 = 0.5*(W + sqrt(W*W + B2)), b2 = W - b0;
        uint32_t post[5] = {f2u((float)b0), f2u((float)b1), f2u((float)b2), f2u((float)a1), f2u((float)a2)};
        uint32_t pre[5]  = {f2u((float)(1.0/b0)), f2u((float)(a1/b0)), f2u((float)(a2/b0)), f2u((float)(b1/b0)), f2u((float)(b2/b0))};
        int ex = 0;
        for(int i=0;i<5;i++) { if(post[i]==t_post[i]) ex++; if(pre[i]==t_pre[i]) ex++; }
        printf("gm=%d wm=%d -> ex=%2d/10 | post=%08x %08x %08x %08x %08x | pre=%08x %08x %08x %08x %08x\n",
               gm, wm, ex, post[0],post[1],post[2],post[3],post[4], pre[0],pre[1],pre[2],pre[3],pre[4]);
    }
    printf("TARGET       ->         | post=%08x %08x %08x %08x %08x | pre=%08x %08x %08x %08x %08x\n",
           t_post[0],t_post[1],t_post[2],t_post[3],t_post[4], t_pre[0],t_pre[1],t_pre[2],t_pre[3],t_pre[4]);
    return 0;
}
