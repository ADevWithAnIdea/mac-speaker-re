#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double K = tan(M_PI*f0/fs), d = 1.0 + K/Q + K*K;
    q->b0=(K/Q)/d; q->b1=0; q->b2=-q->b0; q->a1=2*(K*K-1)/d; q->a2=(1-K/Q+K*K)/d; q->z1=q->z2=0;
}
static inline double step(Bq *q, double x) {
    double y=q->b0*x+q->z1; q->z1=q->b1*x-q->a1*y+q->z2; q->z2=q->b2*x-q->a2*y; return y;
}
typedef struct { float b0,b1,b2,a1,a2, H[8],C1[8],C2[8], z1,z2; } Bq3;
static void bq3_init(Bq3 *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0=b0; q->b1=b1; q->b2=b2; q->a1=a1; q->a2=a2; q->z1=0; q->z2=0;
    double bd0=b0,bd1=b1,bd2=b2,ad1=a1,ad2=a2,z1=0,z2=0;
    for(int k=0;k<8;k++){double x=(k==0)?1.0:0.0, y=bd0*x+z1; z1=bd1*x-ad1*y+z2; z2=bd2*x-ad2*y; q->H[k]=(float)y;}
    z1=1;z2=0; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C1[k]=(float)y;}
    z1=0;z2=1; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C2[k]=(float)y;}
}
static void bq3_proc(Bq3 *q, const float *in, float *out, size_t n) {
    float z1=q->z1, z2=q->z2; size_t i=0;
    while (i+8 <= n) {
        const float *x=in+i; float *y=out+i;
        for(int k=0;k<4;k++){float acc=q->H[k]*x[0]; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],x[j],acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
        for(int k=4;k<8;k++){float A=fmaf(q->C1[k],z1,fmaf(q->H[k-3],x[3],fmaf(q->H[k-2],x[2],fmaf(q->H[k-1],x[1],q->H[k]*x[0])))); float B=fmaf(q->C2[k],z2,q->H[k-4]*x[4]); for(int j=5;j<=k;j++) B=fmaf(q->H[k-j],x[j],B); y[k]=A+B;}
        z1=fmaf(-q->a1,y[7],fmaf(-q->a2,y[6],fmaf(q->b1,x[7],q->b2*x[6])));
        z2=fmaf(-q->a2,y[7],q->b2*x[7]);
        i += 8;
    }
    while (i < n) {
        float xv=in[i], yv=fmaf(q->b0,xv,z1);
        z1=fmaf(-q->a1,yv,fmaf(q->b1,xv,z2));
        z2=fmaf(q->b2,xv,-q->a2*yv);
        out[i++]=yv;
    }
    q->z1=z1; q->z2=z2;
}
static inline double softplus(double u, double s) {
    double z = u / s; if (z > 30) return u; if (z < -30) return 0;
    return s * log1p(exp(z));
}

int main(void) {
    const char *d = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char a0[256],a5[256]; snprintf(a0,256,"%s/synA_in.f32",d); snprintf(a5,256,"%s/synA_y5.f32",d);
    FILE *fi=fopen(a0,"rb"), *fy=fopen(a5,"rb");
    fseek(fi,0,SEEK_END); size_t bytes=ftell(fi); rewind(fi); size_t nf=bytes/8;
    float *x=malloc(bytes), *y=malloc(bytes);
    fread(x,1,bytes,fi); fread(y,1,bytes,fy); fclose(fi); fclose(fy);

    double fs=48000.0, f0=574.7650756835938, Q=1.600000023841858, T=-25.748336791992188;
    Bq bp_sc, bp_L; bq_bp(&bp_sc,f0,Q,fs); bq_bp(&bp_L,f0,Q,fs);
    float a1=-1.996013284f, a2=0.996020079f, b0=1.709e-6f;
    Bq3 lp; bq3_init(&lp, b0, 2*b0, b0, a1, a2);
    float ones[512], tmp[512]; for(int i=0;i<512;i++) ones[i]=1.0f;
    for(int w=0;w<40;w++) bq3_proc(&lp, ones, tmp, 512);
    double dt=512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200), env=0;
    float gin[512], gout[512];
    printf("blk | sc_dB  env_dB | G_ora    G_mine   diff    | max_err\n");
    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        double acc=0, bL[512];
        for (size_t k=0;k<512;k++) {
            size_t i=pos+k; bL[k]=step(&bp_L, x[i*2]);
            double sc=step(&bp_sc, x[i*2]+x[i*2+1]); acc+=sc*sc;
        }
        double rms=sqrt(acc/512.0);
        env=(rms>env)?(a_att*env+(1-a_att)*rms):(a_rel*env+(1-a_rel)*rms);
        double lvl=20*log10(env+1e-30)-3.010299956639812;
        double c=0.5*softplus(lvl-T, 0.60);
        double cl=6.0-softplus(6.0-c, 0.30);
        float gt=(float)pow(10.0, -cl/20.0);
        for(size_t k=0;k<512;k++) gin[k]=gt;
        bq3_proc(&lp, gin, gout, 512);
        double num=0, den=0, gsum=0, mx=0;
        for(size_t k=0;k<512;k++) {
            size_t i=pos+k;
            num += ((double)y[i*2] - x[i*2])*bL[k];
            den += bL[k]*bL[k];
            gsum += gout[k];
            double e = fabs((x[i*2]+(gout[k]-1)*bL[k]) - y[i*2]);
            if (e > mx) mx = e;
        }
        if (bi >= 8 && bi <= 42) {
            double go = 20*log10(1.0 + num/(den+1e-30)), gm = 20*log10(gsum/512.0);
            printf("%3zu | %+6.2f %+6.2f | %+7.4f  %+7.4f  %+7.4f | %.2e\n", bi, 20*log10(rms+1e-30)-3.0103, lvl, go, gm, gm-go, mx);
        }
    }
    return 0;
}
