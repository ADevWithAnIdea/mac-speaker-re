#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Compute EXACT target M1, M2 implied by TARGET post={40251ee3, bfc94306, be35e2fb, bee14fd8, 3e8a4959}
 * AND compare against 3pt double M1, M2, h1sq, h2sq! */
int main(void) {
    const uint32_t t_post[5] = {0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u};
    const uint32_t t_pre[5]  = {0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u};
    double b0=u2f(t_post[0]), b1=u2f(t_post[1]), b2=u2f(t_post[2]), a1=u2f(t_post[3]), a2=u2f(t_post[4]);

    /* Compare |H_target(w)|^2 vs |H_analog(w)|^2 at w=0, pi/3, w0, 2pi/3, pi! */
    double w0 = 2.0 * M_PI * 10000.0 / 48000.0;
    double G = pow(10.0, 12.0 / 20.0);
    double ws[5] = {0.0, M_PI/3.0, w0, 2.0*M_PI/3.0, M_PI};
    const char *wn[5] = {"0", "pi/3", "w0", "2pi/3", "pi"};
    printf("=== Target post |H(w)|^2 vs analog |H_ana(w)|^2 ===\n");
    for (int i=0; i<5; i++) {
        double w = ws[i];
        double nr = b0 + b1*cos(w) + b2*cos(2*w), ni = -b1*sin(w) - b2*sin(2*w);
        double dr = 1.0 + a1*cos(w) + a2*cos(2*w), di = -a1*sin(w) - a2*sin(2*w);
        double h2_dig = (nr*nr + ni*ni)/(dr*dr + di*di);
        double d = w0*w0 - w*w, n = w0*w*G, k = w0*w;
        double h2_ana = (d*d + n*n)/(d*d + k*k);
        printf("  w=%5s: dig=%.10f  ana=%.10f  rel_diff=%+.3e\n", wn[i], h2_dig, h2_ana, (h2_dig-h2_ana)/h2_ana);
    }

    /* Now sweep ALL float32 / double combinations of:
     * - w0 (double, float(2*pi*f/fs), 2*PIf*(f/fs), 2*PId*(float)(f/fs))
     * - a1,a2 (kept as float32 vs double)
     * - A1,A2,h1,h2 (float32 vs double, FMA vs no-FMA, sqrtf^2 vs direct h^2)
     * - B1,B2,W,b0,b1,b2 (float32 vs double, FMA vs no-FMA)
     * - pre (1/b0 in double vs float32, before vs after post->float32)
     */
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float f0 = 10000.0f, fs = 48000.0f, dB = 12.0f, Q = 1.0f;
    float fn = f0 / fs;
    double w0s[4] = { 2.0*PId*f0/fs, (double)(float)(2.0*PId*f0/fs), 2.0*PId*(double)fn, (double)(2.0f*PIf*fn) };
    double Gs[3]  = { pow(10.0, 12.0/20.0), (double)powf(10.0f, 12.0f/20.0f), (double)powf(10.0f, 0.05f*12.0f) };

    int best_ex = 0;
    for (int wi=0; wi<4; wi++)
    for (int gi=0; gi<3; gi++)
    for (int pm=0; pm<3; pm++) /* 0: dbl exp/cos, 1: f32 expf/cosf, 2: f32 exp2f/cosf */
    for (int ah_f32=0; ah_f32<2; ah_f32++)
    for (int solv_f32=0; solv_f32<2; solv_f32++)
    for (int fma=0; fma<2; fma++) {
        double w = w0s[wi], Gv = Gs[gi];
        float wf = (float)w, Gf = (float)Gv;
        double ta1, ta2;
        if (pm==0) { double sig=w*0.5; ta1=-2.0*exp(-sig)*cos(sqrt(w*w-sig*sig)); ta2=exp(-2.0*sig); }
        else if (pm==1) { float sig=wf*0.5f; ta1=-2.0f*expf(-sig)*cosf(sqrtf(wf*wf-sig*sig)); ta2=expf(-2.0f*sig); }
        else { float sig=wf*0.5f; ta1=-2.0f*exp2f(-sig*1.4426950408889634f)*cosf(wf*sqrtf(0.75f)); ta2=exp2f(-2.0f*sig*1.4426950408889634f); }
        double tb0, tb1, tb2;
        if (solv_f32) {
            float fa1=(float)ta1, fa2=(float)ta2, s32=0.8660254037844386f;
            float r1=1.0f+0.5f*fa1-0.5f*fa2, i1=s32*(fa1+fa2);
            float r2=1.0f-0.5f*fa1-0.5f*fa2, i2=s32*(fa1-fa2);
            float A1 = fma ? fmaf(i1,i1,r1*r1) : (r1*r1+i1*i1);
            float A2 = fma ? fmaf(i2,i2,r2*r2) : (r2*r2+i2*i2);
            float w1=PIf/3.0f, w2=2.0f*PIf/3.0f;
            float d1 = fma ? fmaf(-w1,w1,wf*wf) : (wf*wf-w1*w1);
            float d2 = fma ? fmaf(-w2,w2,wf*wf) : (wf*wf-w2*w2);
            float n1=wf*w1*Gf, k1=wf*w1, n2=wf*w2*Gf, k2=wf*w2;
            float h1sq = fma ? (fmaf(n1,n1,d1*d1)/fmaf(k1,k1,d1*d1)) : ((d1*d1+n1*n1)/(d1*d1+k1*k1));
            float h2sq = fma ? (fmaf(n2,n2,d2*d2)/fmaf(k2,k2,d2*d2)) : ((d2*d2+n2*n2)/(d2*d2+k2*k2));
            if (ah_f32) { float h1=sqrtf(h1sq), h2=sqrtf(h2sq); h1sq=h1*h1; h2sq=h2*h2; }
            float s0=1.0f+fa1+fa2, M0=s0*s0, M1=A1*h1sq, M2=A2*h2sq;
            float B1 = fma ? fmaf(2.0f, M2, fmaf(-2.0f, M1, M0)) : (M0 - 2.0f*M1 + 2.0f*M2);
            float B2 = fma ? fmaf(-(2.0f/3.0f), M2, fmaf(-(4.0f/3.0f), M0, 2.0f*M1)) : (2.0f*M1 - (4.0f/3.0f)*M0 - (2.0f/3.0f)*M2);
            float sB1=sqrtf(B1), W=0.5f*(s0+sB1), fb1=0.5f*(s0-sB1);
            float fb0=0.5f*(W+sqrtf(fma?fmaf(W,W,B2):(W*W+B2))), fb2=W-fb0;
            tb0=fb0; tb1=fb1; tb2=fb2; ta1=fa1; ta2=fa2;
        } else {
            double A1, A2, h1sq, h2sq;
            if (ah_f32) {
                float fa1=(float)ta1, fa2=(float)ta2, s32=0.8660254037844386f;
                float r1=1.0f+0.5f*fa1-0.5f*fa2, i1=s32*(fa1+fa2);
                float r2=1.0f-0.5f*fa1-0.5f*fa2, i2=s32*(fa1-fa2);
                A1 = fma ? fmaf(i1,i1,r1*r1) : (r1*r1+i1*i1);
                A2 = fma ? fmaf(i2,i2,r2*r2) : (r2*r2+i2*i2);
                float w1=PIf/3.0f, w2=2.0f*PIf/3.0f;
                float d1 = fma ? fmaf(-w1,w1,wf*wf) : (wf*wf-w1*w1);
                float d2 = fma ? fmaf(-w2,w2,wf*wf) : (wf*wf-w2*w2);
                float n1=wf*w1*Gf, k1=wf*w1, n2=wf*w2*Gf, k2=wf*w2;
                h1sq = fma ? (fmaf(n1,n1,d1*d1)/fmaf(k1,k1,d1*d1)) : ((d1*d1+n1*n1)/(d1*d1+k1*k1));
                h2sq = fma ? (fmaf(n2,n2,d2*d2)/fmaf(k2,k2,d2*d2)) : ((d2*d2+n2*n2)/(d2*d2+k2*k2));
            } else {
                double s32=sqrt(3.0)*0.5;
                double r1=1.0+0.5*ta1-0.5*ta2, i1=s32*(ta1+ta2);
                double r2=1.0-0.5*ta1-0.5*ta2, i2=s32*(ta1-ta2);
                A1=r1*r1+i1*i1; A2=r2*r2+i2*i2;
                double w1=PId/3.0, w2=2.0*PId/3.0;
                double d1=w*w-w1*w1, d2=w*w-w2*w2, n1=w*w1*Gv, k1=w*w1, n2=w*w2*Gv, k2=w*w2;
                h1sq=(d1*d1+n1*n1)/(d1*d1+k1*k1); h2sq=(d2*d2+n2*n2)/(d2*d2+k2*k2);
            }
            double s0=1.0+ta1+ta2, M0=s0*s0, M1=A1*h1sq, M2=A2*h2sq;
            double B1=M0-2.0*M1+2.0*M2, B2=2.0*M1-(4.0/3.0)*M0-(2.0/3.0)*M2;
            double sB1=sqrt(B1), W=0.5*(s0+sB1);
            tb1=0.5*(s0-sB1); tb0=0.5*(W+sqrt(W*W+B2)); tb2=W-tb0;
        }
        uint32_t post[5] = {f2u((float)tb0), f2u((float)tb1), f2u((float)tb2), f2u((float)ta1), f2u((float)ta2)};
        uint32_t pre[5]  = {f2u((float)(1.0/tb0)), f2u((float)(ta1/tb0)), f2u((float)(ta2/tb0)), f2u((float)(tb1/tb0)), f2u((float)(tb2/tb0))};
        int ex=0; for(int i=0;i<5;i++){ if(post[i]==t_post[i])ex++; if(pre[i]==t_pre[i])ex++; }
        if (ex > best_ex) best_ex = ex;
        if (ex >= 5) {
            printf("wi=%d gi=%d pm=%d ah=%d sf=%d fma=%d -> ex=%2d/10 | post=%08x %08x %08x %08x %08x | pre=%08x %08x %08x %08x %08x\n",
                   wi, gi, pm, ah_f32, solv_f32, fma, ex,
                   post[0],post[1],post[2],post[3],post[4], pre[0],pre[1],pre[2],pre[3],pre[4]);
        }
    }
    printf("best_ex = %d/10\n", best_ex);
    return 0;
}
