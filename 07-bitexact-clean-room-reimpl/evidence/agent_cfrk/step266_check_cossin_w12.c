#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    const uint32_t t_post[5] = {0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u};
    const uint32_t t_pre[5]  = {0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u};
    const float PIf = 3.14159265358979323846f;
    float f0 = 10000.0f, fs = 48000.0f, Q = 1.0f, dB = 12.0f;
    float w0 = 2.0f * PIf * (f0 / fs);
    /* Wait: also check cosf/sinf of w1=PIf/3, w2=2*PIf/3 in A(e^jw) = 1 + a1*e^-jw + a2*e^-2jw! */
    float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
    printf("cosf(w1)=%.9f cosf(2w1)=%.9f sinf(w1)=%.9f sinf(2w1)=%.9f\n", cosf(w1), cosf(2*w1), sinf(w1), sinf(2*w1));
    printf("cosf(w2)=%.9f cosf(2w2)=%.9f sinf(w2)=%.9f sinf(2w2)=%.9f\n", cosf(w2), cosf(2*w2), sinf(w2), sinf(2*w2));

    /* Check: what if H_ana is evaluated via s = j*w / w0 (normalized u = w / w0):
     * |H(u)|^2 = ((1 - u^2)^2 + (G*u/Q)^2) / ((1 - u^2)^2 + (u/Q)^2)!! */
    for (int fma=0; fma<2; fma++)
    for (int norm_u=0; norm_u<2; norm_u++)
    for (int use_cs=0; use_cs<2; use_cs++) {
        double w0d = 2.0 * M_PI * (double)(f0 / fs);
        double sigd = w0d * 0.5;
        float a1 = (float)(-2.0 * exp(-sigd) * cos(sqrt(w0d*w0d - sigd*sigd)));
        float a2 = (float)(exp(-2.0 * sigd));
        float A1, A2;
        if (use_cs) {
            float r1 = 1.0f + a1*cosf(w1) + a2*cosf(2*w1), i1 = -a1*sinf(w1) - a2*sinf(2*w1);
            float r2 = 1.0f + a1*cosf(w2) + a2*cosf(2*w2), i2 = -a1*sinf(w2) - a2*sinf(2*w2);
            A1 = fma ? fmaf(i1,i1,r1*r1) : (r1*r1+i1*i1);
            A2 = fma ? fmaf(i2,i2,r2*r2) : (r2*r2+i2*i2);
        } else {
            float s32 = sqrtf(3.0f)*0.5f;
            float r1=1+0.5f*a1-0.5f*a2, i1=s32*(a1+a2), r2=1-0.5f*a1-0.5f*a2, i2=s32*(a1-a2);
            A1 = fma ? fmaf(i1,i1,r1*r1) : (r1*r1+i1*i1);
            A2 = fma ? fmaf(i2,i2,r2*r2) : (r2*r2+i2*i2);
        }
        float G = powf(10.0f, dB/20.0f);
        float h1sq, h2sq;
        if (norm_u) {
            float u1=w1/w0, u2=w2/w0, d1=1.0f-u1*u1, d2=1.0f-u2*u2;
            h1sq = (d1*d1 + (G*u1/Q)*(G*u1/Q)) / (d1*d1 + (u1/Q)*(u1/Q));
            h2sq = (d2*d2 + (G*u2/Q)*(G*u2/Q)) / (d2*d2 + (u2/Q)*(u2/Q));
        } else {
            float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2, n1=w0*w1*G/Q, k1=w0*w1/Q, n2=w0*w2*G/Q, k2=w0*w2/Q;
            h1sq = (d1*d1+n1*n1)/(d1*d1+k1*k1);
            h2sq = (d2*d2+n2*n2)/(d2*d2+k2*k2);
        }
        double s0=1.0+(double)a1+(double)a2, M0=s0*s0, M1=(double)A1*(double)h1sq, M2=(double)A2*(double)h2sq;
        double B1=M0-2*M1+2*M2, B2=2*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
        double sB1=sqrt(B1), W=0.5*(s0+sB1), b1=0.5*(s0-sB1), b0=0.5*(W+sqrt(W*W+B2)), b2=W-b0;
        uint32_t post[5]={f2u((float)b0),f2u((float)b1),f2u((float)b2),f2u(a1),f2u(a2)};
        uint32_t pre[5]={f2u((float)(1/b0)),f2u((float)((double)a1/b0)),f2u((float)((double)a2/b0)),f2u((float)(b1/b0)),f2u((float)(b2/b0))};
        int ex=0; for(int i=0;i<5;i++){if(post[i]==t_post[i])ex++; if(pre[i]==t_pre[i])ex++;}
        printf("fma=%d u=%d cs=%d -> ex=%2d/10 | post=%08x %08x %08x %08x %08x | pre=%08x %08x %08x %08x %08x\n",
               fma, norm_u, use_cs, ex, post[0],post[1],post[2],post[3],post[4], pre[0],pre[1],pre[2],pre[3],pre[4]);
    }
    return 0;
}
