#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float adj(float x, int d) {
    uint32_t u = bits(x);
    u = (uint32_t)((int64_t)u + d);
    float r; memcpy(&r, &u, 4); return r;
}

static int test_tdf2_fma1(float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float z1=0, z2=0; int diffs=0;
    for (int i=0;i<n;i++) {
        float x = (i==0)?1.0f:0.0f;
        float out = fmaf(b0, x, z1);
        z1 = fmaf(-a1, out, fmaf(b1, x, z2));
        z2 = fmaf(-a2, out, b2*x);
        if (bits(out)!=bits(ref[i])) diffs++;
    }
    return diffs;
}

static int test_tdf2_nofma(float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float z1=0, z2=0; int diffs=0;
    for (int i=0;i<n;i++) {
        float x = (i==0)?1.0f:0.0f;
        float out = b0*x + z1;
        z1 = b1*x - a1*out + z2;
        z2 = b2*x - a2*out;
        if (bits(out)!=bits(ref[i])) diffs++;
    }
    return diffs;
}

static int test_df1_fma1(float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float x1=0, x2=0, y1=0, y2=0; int diffs=0;
    for (int i=0;i<n;i++) {
        float x = (i==0)?1.0f:0.0f;
        float out = fmaf(-a2, y2, fmaf(-a1, y1, fmaf(b2, x2, fmaf(b1, x1, b0*x))));
        x2=x1; x1=x; y2=y1; y1=out;
        if (bits(out)!=bits(ref[i])) diffs++;
    }
    return diffs;
}

static int test_df1_fma2(float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float x1=0, x2=0, y1=0, y2=0; int diffs=0;
    for (int i=0;i<n;i++) {
        float x = (i==0)?1.0f:0.0f;
        float out = fmaf(b0, x, fmaf(b1, x1, fmaf(b2, x2, fmaf(-a1, y1, -a2*y2))));
        x2=x1; x1=x; y2=y1; y1=out;
        if (bits(out)!=bits(ref[i])) diffs++;
    }
    return diffs;
}

static int test_df1_fma3(float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float x1=0, x2=0, y1=0, y2=0; int diffs=0;
    for (int i=0;i<n;i++) {
        float x = (i==0)?1.0f:0.0f;
        float out = fmaf(-a1, y1, fmaf(-a2, y2, fmaf(b0, x, fmaf(b1, x1, b2*x2))));
        x2=x1; x1=x; y2=y1; y1=out;
        if (bits(out)!=bits(ref[i])) diffs++;
    }
    return diffs;
}

static int test_df1_nofma(float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float x1=0, x2=0, y1=0, y2=0; int diffs=0;
    for (int i=0;i<n;i++) {
        float x = (i==0)?1.0f:0.0f;
        float out = (b0*x + b1*x1 + b2*x2) - a1*y1 - a2*y2;
        x2=x1; x1=x; y2=y1; y1=out;
        if (bits(out)!=bits(ref[i])) diffs++;
    }
    return diffs;
}

static int test_df2_fma(float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float w1=0, w2=0; int diffs=0;
    for (int i=0;i<n;i++) {
        float x = (i==0)?1.0f:0.0f;
        float w = fmaf(-a2, w2, fmaf(-a1, w1, x));
        float out = fmaf(b2, w2, fmaf(b1, w1, b0*w));
        w2=w1; w1=w;
        if (bits(out)!=bits(ref[i])) diffs++;
    }
    return diffs;
}

static int test_df2_nofma(float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float w1=0, w2=0; int diffs=0;
    for (int i=0;i<n;i++) {
        float x = (i==0)?1.0f:0.0f;
        float w = x - a1*w1 - a2*w2;
        float out = b0*w + b1*w1 + b2*w2;
        w2=w1; w1=w;
        if (bits(out)!=bits(ref[i])) diffs++;
    }
    return diffs;
}

typedef int (*fn_t)(float,float,float,float,float,const float*,int);

int main(void) {
    FILE *fp = fopen("lsm_imp_bs1.f32", "rb");
    float ref[672]; fread(ref, sizeof(float), 672, fp); fclose(fp);

    double Rdc=4.211227893829346, Bl=0.7775164842605591, Mms=0.7559999823570251e-3, Rms=0.8043289184570312, Kms=8109.3486328125;
    double w0=sqrt(Kms/Mms), f0=w0/(2*M_PI), Q0=sqrt(Kms*Mms)/(Rms+Bl*Bl/Rdc);
    double fp_=f0*pow(10.0, -1.2000000476837158/40.0), wp=2*M_PI*fp_, Qp=1.399999976158142;
    double K=96000.0, K2=K*K, A0=K2+(wp/Qp)*K+wp*wp;
    float b0=(float)((K2+(w0/Q0)*K+w0*w0)/A0), b1=(float)(2*(w0*w0-K2)/A0), b2=(float)((K2-(w0/Q0)*K+w0*w0)/A0);
    float a1=(float)(2*(wp*wp-K2)/A0), a2=(float)((K2-(wp/Qp)*K+wp*wp)/A0);

    fn_t fns[] = {test_tdf2_fma1, test_tdf2_nofma, test_df1_fma1, test_df1_fma2, test_df1_fma3, test_df1_nofma, test_df2_fma, test_df2_nofma};
    const char *names[] = {"TDF2_FMA1", "TDF2_NOFMA", "DF1_FMA1", "DF1_FMA2", "DF1_FMA3", "DF1_NOFMA", "DF2_FMA", "DF2_NOFMA"};

    for (int f = 0; f < 8; f++) {
        int best = 9999, bd[4]={0};
        for (int db1=-3; db1<=3; db1++)
        for (int db2=-3; db2<=3; db2++)
        for (int da1=-3; da1<=3; da1++)
        for (int da2=-3; da2<=3; da2++) {
            int d = fns[f](b0, adj(b1,db1), adj(b2,db2), adj(a1,da1), adj(a2,da2), ref, 16);
            if (d < best) {
                int d_full = fns[f](b0, adj(b1,db1), adj(b2,db2), adj(a1,da1), adj(a2,da2), ref, 672);
                best = d;
                bd[0]=db1; bd[1]=db2; bd[2]=da1; bd[3]=da2;
                if (d == 0) {
                    printf("EXACT 16/16 on %s! d=(%d,%d,%d,%d) full_diffs=%d/672\n", names[f], db1, db2, da1, da2, d_full);
                }
            }
        }
        int d_full = fns[f](b0, adj(b1,bd[0]), adj(b2,bd[1]), adj(a1,bd[2]), adj(a2,bd[3]), ref, 672);
        printf("%-12s: best_16=%2d/16 full=%3d/672 at d=(%d,%d,%d,%d)\n", names[f], best, d_full, bd[0], bd[1], bd[2], bd[3]);
    }
    return 0;
}
