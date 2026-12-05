#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x >= 0.0f) u = (uint32_t)((int32_t)u + d);
    else u = (uint32_t)((int32_t)u - d);
    float r; memcpy(&r, &u, 4);
    return r;
}

static double ss_bs1_from1(float b0, float b1, float b2, float a1, float a2, float val) {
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

/* Fast DynBq3 (exact match to vDSP_biquadm f32 c!) */
static double ss_dynbq3(float b0, float b1, float b2, float a1, float a2, float val, int bs, int n_samp) {
    double bd0=b0, bd1=b1, bd2=b2, ad1=a1, ad2=a2;
    float H[8], C1[8], C2[8];
    double dz1=0, dz2=0;
    for (int k=0;k<8;k++){double x=(k==0)?1.0:0.0, y=bd0*x+dz1; dz1=bd1*x-ad1*y+dz2; dz2=bd2*x-ad2*y; H[k]=(float)y;}
    dz1=1; dz2=0;
    for (int k=0;k<8;k++){double y=dz1; dz1=-ad1*y+dz2; dz2=-ad2*y; C1[k]=(float)y;}
    dz1=0; dz2=1;
    for (int k=0;k<8;k++){double y=dz1; dz1=-ad1*y+dz2; dz2=-ad2*y; C2[k]=(float)y;}
    float z1=0, z2=0, x[8], y[8];
    for (int i=0;i<8;i++) x[i]=val;
    int nblk = n_samp / bs;
    double acc=0; int cnt=0;
    for (int b=0; b<nblk; b++) {
        if (bs == 8) {
            for (int k=0;k<4;k++){float s=H[k]*x[0]; for(int j=1;j<=k;j++) s=fmaf(H[k-j],x[j],s); y[k]=fmaf(C2[k],z2,fmaf(C1[k],z1,s));}
            for (int k=4;k<8;k++){
                float A=fmaf(C1[k],z1,fmaf(H[k-3],x[3],fmaf(H[k-2],x[2],fmaf(H[k-1],x[1],H[k]*x[0]))));
                float B=fmaf(C2[k],z2,H[k-4]*x[4]); for(int j=5;j<=k;j++) B=fmaf(H[k-j],x[j],B);
                y[k]=A+B;
            }
            z1=fmaf(-a1,y[7],fmaf(-a2,y[6],fmaf(b1,x[7],b2*x[6])));
            z2=fmaf(-a2,y[7],b2*x[7]);
        } else {
            for (int k=0;k<4;k++){float s=H[k]*x[0]; for(int j=1;j<=k;j++) s=fmaf(H[k-j],x[j],s); y[k]=fmaf(C2[k],z2,fmaf(C1[k],z1,s));}
            z1=fmaf(-a1,y[3],fmaf(-a2,y[2],fmaf(b1,x[3],b2*x[2])));
            z2=fmaf(-a2,y[3],b2*x[3]);
        }
        if (b >= (nblk*5)/6) { for (int i=0;i<bs;i++) acc+=y[i]; cnt+=bs; }
    }
    return acc / cnt;
}

int main(void) {
    /* Scan WIDE b0 = 1.670e-6 .. 1.750e-6 (step 1e-9 = 81 steps!) across a1 = -1.99603..-1.99588 (1250 ULPs) with sum=114!
     * Fast-filter on bs8(1.0) == 1.01366052 +- 0.00015 AND bs4(1.0) == 1.00401329 +- 0.00015! */
    float a1_start = -1.996030f;
    double best = 1e9;
    float gs[7] = {0.70794578f, 0.56234133f, 0.50118723f, 0.44668359f, 0.31622777f, 0.25118864f, 0.10000000f};
    double t1[7] = {0.71052778, 0.56140446, 0.50201265, 0.45196510, 0.31578436, 0.25100670, 0.10087647};
    double t8[7] = {0.71350830, 0.56712350, 0.50793962, 0.45333535, 0.31734941, 0.25420780, 0.10115176};
    double t4[7] = {0.71019378, 0.56411217, 0.50289422, 0.44797921, 0.31725482, 0.25216984, 0.10031872};

    for (int da1 = 0; da1 < 1260; da1++) {
        float a1 = step_ulp(a1_start, da1);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        for (int ib = 0; ib <= 80; ib++) {
            float b0 = 1.670e-6f + ib * 1.0e-9f;
            double s8 = ss_dynbq3(b0, 2*b0, b0, a1, a2, 1.0f, 8, 12288);
            if (fabs(s8 - 1.01366052) > 0.00025) continue;
            double s4 = ss_dynbq3(b0, 2*b0, b0, a1, a2, 1.0f, 4, 12288);
            if (fabs(s4 - 1.00401329) > 0.00025) continue;
            double s8_6 = ss_dynbq3(b0, 2*b0, b0, a1, a2, gs[2], 8, 16384);
            if (fabs(s8_6 - t8[2]) > 0.0003) continue;
            double s8_7 = ss_dynbq3(b0, 2*b0, b0, a1, a2, gs[3], 8, 16384);
            if (fabs(s8_7 - t8[3]) > 0.0003) continue;
            /* Full 23-point evaluation! */
            double err = fabs(s8 - 1.01366052) + fabs(s4 - 1.00401329);
            for (int k = 0; k < 7; k++) {
                err += fabs(ss_bs1_from1(b0, 2*b0, b0, a1, a2, gs[k]) - t1[k]);
                err += fabs(ss_dynbq3(b0, 2*b0, b0, a1, a2, gs[k], 4, 16384) - t4[k]);
                err += fabs(ss_dynbq3(b0, 2*b0, b0, a1, a2, gs[k], 8, 16384) - t8[k]);
            }
            if (err < best) {
                best = err;
                printf("BEST err23=%.7f | a1=%.9f a2=%.9f b0=%.9e | 1:(%.7f,%.7f) -6_8:%.7f -7_1:%.7f -7_8:%.7f\n",
                       err, a1, a2, b0, s4, s8, s8_6, ss_bs1_from1(b0,2*b0,b0,a1,a2,gs[3]), s8_7);
            }
        }
    }
    return 0;
}
