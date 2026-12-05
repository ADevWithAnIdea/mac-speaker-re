#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct { float b0,b1,b2,a1,a2, H[8],C1[8],C2[8]; } Bq3;
static void bq3_init(Bq3 *q, float b0, float b1, float b2, float a1, float a2, int f32_pre) {
    q->b0=b0; q->b1=b1; q->b2=b2; q->a1=a1; q->a2=a2;
    if (!f32_pre) {
        double bd0=b0,bd1=b1,bd2=b2,ad1=a1,ad2=a2,z1=0,z2=0;
        for(int k=0;k<8;k++){double x=(k==0)?1.0:0.0, y=bd0*x+z1; z1=bd1*x-ad1*y+z2; z2=bd2*x-ad2*y; q->H[k]=(float)y;}
        z1=1;z2=0; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C1[k]=(float)y;}
        z1=0;z2=1; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C2[k]=(float)y;}
    } else {
        float z1=0,z2=0;
        for(int k=0;k<8;k++){float x=(k==0)?1.0f:0.0f, y=b0*x+z1; z1=b1*x-a1*y+z2; z2=b2*x-a2*y; q->H[k]=y;}
        z1=1;z2=0; for(int k=0;k<8;k++){float y=z1; z1=-a1*y+z2; z2=-a2*y; q->C1[k]=y;}
        z1=0;z2=1; for(int k=0;k<8;k++){float y=z1; z1=-a1*y+z2; z2=-a2*y; q->C2[k]=y;}
    }
}
static float run3(const Bq3 *q, float val, int bs, int nofma) {
    float z1=0, z2=0, y[8];
    int nblk = 20000 / bs;
    for(int blk=0; blk<nblk; blk++) {
        if(bs==8){
            if (!nofma) {
                for(int k=0;k<4;k++){float acc=q->H[k]*val; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],val,acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
                for(int k=4;k<8;k++){float A=fmaf(q->C1[k],z1,fmaf(q->H[k-3],val,fmaf(q->H[k-2],val,fmaf(q->H[k-1],val,q->H[k]*val)))); float B=fmaf(q->C2[k],z2,q->H[k-4]*val); for(int j=5;j<=k;j++) B=fmaf(q->H[k-j],val,B); y[k]=A+B;}
                z1=fmaf(-q->a1,y[7],fmaf(-q->a2,y[6],fmaf(q->b1,val,q->b2*val)));
                z2=fmaf(-q->a2,y[7],q->b2*val);
            } else {
                for(int k=0;k<8;k++){float acc=0; for(int j=0;j<=k;j++) acc += q->H[k-j]*val; y[k]=acc + q->C1[k]*z1 + q->C2[k]*z2;}
                z1 = -q->a1*y[7] - q->a2*y[6] + q->b1*val + q->b2*val;
                z2 = -q->a2*y[7] + q->b2*val;
            }
        } else if(bs==4){
            for(int k=0;k<4;k++){float acc=q->H[k]*val; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],val,acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
            z1=fmaf(-q->a1,y[3],fmaf(-q->a2,y[2],fmaf(q->b1,val,q->b2*val)));
            z2=fmaf(-q->a2,y[3],q->b2*val);
        } else {
            float yv=fmaf(q->b0,val,z1);
            z1=fmaf(-q->a1,yv,fmaf(q->b1,val,z2));
            z2=fmaf(q->b2,val,-q->a2*yv);
            y[0]=yv;
        }
    }
    return y[bs-1];
}

int main(void) {
    // Test a1=-1.99598622, a2=0.99599302 (1+a1+a2 = 114*2^-24) across f32_pre={0,1}, nofma={0,1}, allpole={0,1}!
    float a1 = -1.99598622f;
    float a2 = (float)(114.0/16777216.0 - 1.0 - (double)a1);
    float s = (float)(114.0/16777216.0);
    printf("a1=%.8f a2=%.8f s=%.9e\n", a1, a2, s);
    for (int f32p=0; f32p<2; f32p++)
    for (int nf=0; nf<2; nf++)
    for (int ap=0; ap<2; ap++) {
        float b0 = ap ? s : (s * 0.25f);
        float b1 = ap ? 0.0f : (2.0f*b0);
        float b2 = ap ? 0.0f : b0;
        Bq3 q; bq3_init(&q, b0, b1, b2, a1, a2, f32p);
        float y1=run3(&q,1.0f,1,nf), y4=run3(&q,1.0f,4,nf), y8=run3(&q,1.0f,8,nf);
        printf("f32p=%d nf=%d ap=%d: bs1=%+.6f  bs4=%+.6f  bs8=%+.6f\n",
               f32p, nf, ap, 20*log10(y1), 20*log10(y4), 20*log10(y8));
    }
    // WAIT A SECOND!! Check a1 from -1.99590 to -1.99635 with f32p=1 (float32 H,C1,C2)!!
    printf("\nSweep a1 with 1+a1+a2=114*2^-24 and f32_pre=1 (float32 H,C1,C2):\n");
    for (int step = -200; step <= 200; step += 10) {
        float a1t = -1.99598622f + step * 1.1920929e-7f;
        float a2t = (float)(114.0/16777216.0 - 1.0 - (double)a1t);
        float b0 = s * 0.25f;
        Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1t, a2t, 1);
        float y1=run3(&q,1.0f,1,0), y4=run3(&q,1.0f,4,0), y8=run3(&q,1.0f,8,0);
        double d1=20*log10(y1), d4=20*log10(y4), d8=20*log10(y8);
        if (d8 > 0.05 && d4 > 0.01) {
            printf("  step=%+4d a1=%.8f a2=%.8f: bs1=%+.5f bs4=%+.5f bs8=%+.5f\n", step, a1t, a2t, d1, d4, d8);
        }
    }
    return 0;
}
