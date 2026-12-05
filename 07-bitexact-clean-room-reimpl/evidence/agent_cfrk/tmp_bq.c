
#include <math.h>
#include <stddef.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
typedef struct { float b0,b1,b2,a1,a2,H[8],C1[8],C2[8],z1,z2; } Bq;
static void bq_init(Bq *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0=b0; bq->b1=b1; bq->b2=b2; bq->a1=a1; bq->a2=a2; bq->z1=0; bq->z2=0;
    double hd[8],C1d[8],C2d[8],z1d=0,z2d=0;
    for(int i=0;i<8;i++){double xi=(i==0)?1.0:0.0;double o=b0*xi+z1d;z1d=b1*xi-a1*o+z2d;z2d=b2*xi-a2*o;hd[i]=o;}
    C1d[0]=1; C1d[1]=-a1; C2d[0]=0; C2d[1]=1;
    for(int i=2;i<8;i++){C1d[i]=-a1*C1d[i-1]-a2*C1d[i-2]; C2d[i]=-a1*C2d[i-1]-a2*C2d[i-2];}
    for(int i=0;i<8;i++){bq->H[i]=(float)hd[i]; bq->C1[i]=(float)C1d[i]; bq->C2[i]=(float)C2d[i];}
}
void run_3tier(const float *x, float *y, size_t n, const double *c15) {
    Bq bq[3];
    for(int s=0;s<3;s++) bq_init(&bq[s], (float)c15[s*5], (float)c15[s*5+1], (float)c15[s*5+2], (float)c15[s*5+3], (float)c15[s*5+4]);
    memcpy(y, x, n*sizeof(float));
    for(int s=0;s<3;s++){
        Bq *b=&bq[s]; float z1=0,z2=0;
        for(size_t i=0;i+8<=n;i+=8){
            float xb[8]; memcpy(xb,y+i,32); float *yb=y+i;
            for(int k=0;k<4;k++){float a=b->H[k]*xb[0]; for(int j=1;j<=k;j++) a=fmaf(b->H[k-j],xb[j],a); a=fmaf(b->C1[k],z1,a); a=fmaf(b->C2[k],z2,a); yb[k]=a;}
            for(int k=4;k<8;k++){float A=b->H[k]*xb[0]; A=fmaf(b->H[k-1],xb[1],A); A=fmaf(b->H[k-2],xb[2],A); A=fmaf(b->H[k-3],xb[3],A); A=fmaf(b->C1[k],z1,A); float B=b->H[k-4]*xb[4]; B=fmaf(b->C2[k],z2,B); if(k>=5)B=fmaf(b->H[k-5],xb[5],B); if(k>=6)B=fmaf(b->H[k-6],xb[6],B); if(k>=7)B=fmaf(b->H[k-7],xb[7],B); yb[k]=A+B;}
            z1=fmaf(-b->a1,yb[7],fmaf(-b->a2,yb[6],fmaf(b->b1,xb[7],b->b2*xb[6])));
            z2=fmaf(-b->a2,yb[7],b->b2*xb[7]);
        }
    }
}
void run_tdf2(const float *x, float *y, size_t n, const double *c15) {
    memcpy(y, x, n*sizeof(float));
    for(int s=0;s<3;s++){
        float b0=(float)c15[s*5],b1=(float)c15[s*5+1],b2=(float)c15[s*5+2],a1=(float)c15[s*5+3],a2=(float)c15[s*5+4];
        float z1=0,z2=0;
        for(size_t i=0;i<n;i++){float xi=y[i]; float o=fmaf(b0,xi,z1); z1=fmaf(-a1,o,fmaf(b1,xi,z2)); z2=fmaf(b2,xi,-a2*o); y[i]=o;}
    }
}
