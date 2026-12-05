#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz); fread(p, 1, (size_t)sz, f); fclose(f); *out_n = (size_t)sz / 4; return p;
}

static void design_deesser(int mode, float f0, float Q, float gain_db, float fs, double pre[5], double post[5]) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    float G = powf(10.0f, 0.05f * gain_db);
    float w0 = (mode == 0 || mode == 2) ? (float)(2.0 * PId * (double)f0 / (double)fs)
                                        : (2.0f * PIf * f0 / fs);
    float sig = w0 / (2.0f * Q);
    float sw = sig / w0;
    float a1, a2;
    if (mode == 0 || mode == 1) {
        a1 = -2.0f * exp2f(-sig * LOG2Ef) * cosf(w0 * sqrtf(1.0f - sw * sw));
        a2 = exp2f(-2.0f * sig * LOG2Ef);
    } else if (mode == 2) {
        a1 = -2.0f * expf(-sig) * cosf(sqrtf(fmaf(-sig, sig, w0 * w0)));
        a2 = expf(-2.0f * sig);
    } else {
        /* Exact double */
        double w0d = 2.0 * PId * (double)f0 / (double)fs, sigd = w0d / (2.0 * (double)Q);
        a1 = (float)(-2.0 * exp(-sigd) * cos(sqrt(w0d*w0d - sigd*sigd)));
        a2 = (float)(exp(-2.0 * sigd));
    }

    const float s32 = 0.8660254037844386f;
    float r1 = 1.0f + 0.5f * a1 - 0.5f * a2;
    float i1 = s32 * (a1 + a2);
    float r2 = 1.0f - 0.5f * a1 - 0.5f * a2;
    float i2 = s32 * (a1 - a2);
    float A1f = fmaf(i1, i1, r1 * r1);
    float A2f = fmaf(i2, i2, r2 * r2);

    float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
    float d1 = fmaf(-w1, w1, w0 * w0);
    float d2 = fmaf(-w2, w2, w0 * w0);
    float n1 = (w0 * w1) * G / Q, k1 = (w0 * w1) / Q;
    float n2 = (w0 * w2) * G / Q, k2 = (w0 * w2) / Q;
    float h1 = sqrtf(fmaf(n1, n1, d1 * d1) / fmaf(k1, k1, d1 * d1));
    float h2 = sqrtf(fmaf(n2, n2, d2 * d2) / fmaf(k2, k2, d2 * d2));

    double s0d = 1.0 + (double)a1 + (double)a2;
    double M0d = s0d * s0d;
    double M1d = (double)A1f * ((double)h1 * (double)h1);
    double M2d = (double)A2f * ((double)h2 * (double)h2);
    double B1d = M0d - 2.0 * M1d + 2.0 * M2d;
    double B2d = 2.0 * M1d - (4.0 / 3.0) * M0d - (2.0 / 3.0) * M2d;
    double sB1d = sqrt(B1d);
    double Wd   = 0.5 * (s0d + sB1d);
    double b1d  = 0.5 * (s0d - sB1d);
    double b0d  = 0.5 * (Wd + sqrt(Wd * Wd + B2d));
    double b2d  = Wd - b0d;

    if (mode == 4) {
        /* Quantize post to float32 BEFORE inverting pre! */
        float fb0=(float)b0d, fb1=(float)b1d, fb2=(float)b2d;
        post[0]=fb0; post[1]=fb1; post[2]=fb2; post[3]=a1; post[4]=a2;
        pre[0]=1.0f/fb0; pre[1]=a1/fb0; pre[2]=a2/fb0; pre[3]=fb1/fb0; pre[4]=fb2/fb0;
    } else {
        post[0]=b0d; post[1]=b1d; post[2]=b2d; post[3]=(double)a1; post[4]=(double)a2;
        pre[0]=1.0/b0d; pre[1]=(double)a1/b0d; pre[2]=(double)a2/b0d; pre[3]=b1d/b0d; pre[4]=b2d/b0d;
    }
}

int main(void) {
    /* First test against the exact step220 oracle impulse response o_t[0..5] (bs=1, flav=0 linear pre*post)! */
    const uint32_t o_t[6] = {0x3f800000, 0x322925ba, 0x32841208, 0x32266ec0, 0x3222b65a, 0xb1f59da4};
    for (int m=0; m<5; m++) {
        double pre[5], post[5];
        design_deesser(m, 10000.0f, 1.0f, 12.0f, 48000.0f, pre, post);
        double pre2[10], post2[10];
        for (int i=0;i<5;i++){ pre2[i]=pre2[5+i]=pre[i]; post2[i]=post2[5+i]=post[i]; }
        vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
        vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
        float xL[20]={0}, xR[20]={0}, mL[20]={0}, mR[20]={0}, oL[20]={0}, oR[20]={0};
        xL[0] = 1.0f;
        for (int p=0;p<16;p++) {
            const float *i1[2]={xL+p,xR+p}; float *o1[2]={mL+p,mR+p}; vDSP_biquadm(sp,i1,1,o1,1,1);
            const float *i2[2]={mL+p,mR+p}; float *o2[2]={oL+p,oR+p}; vDSP_biquadm(sb,i2,1,o2,1,1);
        }
        int ex=0; for(int k=0;k<6;k++) if(f2u(oL[k])==o_t[k]) ex++;
        printf("mode=%d (bs=1 pre*post): ex=%d/6 | post=%08x %08x %08x %08x %08x | y1..5=%08x %08x %08x %08x %08x\n",
               m, ex, f2u((float)post[0]), f2u((float)post[1]), f2u((float)post[2]), f2u((float)post[3]), f2u((float)post[4]),
               f2u(oL[1]), f2u(oL[2]), f2u(oL[3]), f2u(oL[4]), f2u(oL[5]));
        vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
    }
    printf("Oracle o_t[1..5]        :                                                        %08x %08x %08x %08x %08x\n",
           o_t[1], o_t[2], o_t[3], o_t[4], o_t[5]);
    return 0;
}
