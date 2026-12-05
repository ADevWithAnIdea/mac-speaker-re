#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double K = tan(M_PI*f0/fs), d = 1.0 + K/Q + K*K;
    q->b0=(K/Q)/d; q->b1=0; q->b2=-q->b0; q->a1=2*(K*K-1)/d; q->a2=(1-K/Q+K*K)/d; q->z1=q->z2=0;
}
static void bq_hp3(Bq *q1, Bq *q2, double f0, double fs) {
    double K = tan(3.14159265358979323846f*(double)f0/fs), d2 = 1 + K + K*K;
    q1->a1=(float)(2*(K*K-1)/d2); q1->a2=(float)((1-K+K*K)/d2);
    q1->b0=(float)(((1+q1->a2)-q1->a1)*0.25); q1->b1=-2*q1->b0; q1->b2=q1->b0; q1->z1=q1->z2=0;
    float cot = (float)(1.0 / tan(3.14159265358979323846f*(double)f0/fs));
    q2->a1=(1.0f-cot)/(1.0f+cot); q2->a2=0; q2->b0=(1.0f-q2->a1)*0.5f; q2->b1=-q2->b0; q2->b2=0; q2->z1=q2->z2=0;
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
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/02_VirtBass.f32";
    const char *p_ref = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/03_Tone1.f32";
    FILE *fi=fopen(p_in,"rb"), *fy=fopen(p_ref,"rb");
    fseek(fi,0,SEEK_END); size_t bS=ftell(fi); rewind(fi); size_t nfS=bS/8;
    float *xS=malloc(bS), *yS=malloc(bS); fread(xS,1,bS,fi); fread(yS,1,bS,fy); fclose(fi); fclose(fy);
    double fs=48000.0, f0=574.7650756835938, Q=1.600000023841858, T=-25.748336791992188;
    double *xLS=malloc(nfS*8), *xRS=malloc(nfS*8), *bLS=malloc(nfS*8), *bRS=malloc(nfS*8), *rmsS=malloc(((nfS+511)/512)*8);
    Bq h1L,h2L,h1R,h2R,s,l,r; bq_hp3(&h1L,&h2L,90,fs); bq_hp3(&h1R,&h2R,90,fs); bq_bp(&s,f0,Q,fs); bq_bp(&l,f0,Q,fs); bq_bp(&r,f0,Q,fs);
    double sig_all = 0;
    for(size_t p=0,bi=0;p<nfS;p+=512,bi++){
        size_t m=(p+512<=nfS)?512:(nfS-p); double acc=0;
        for(size_t k=0;k<m;k++){
            size_t i=p+k;
            xLS[i]=step(&h2L,step(&h1L,xS[i*2])); xRS[i]=step(&h2R,step(&h1R,xS[i*2+1]));
            bLS[i]=step(&l,xLS[i]); bRS[i]=step(&r,xRS[i]);
            double sc=step(&s,xLS[i]+xRS[i]); acc+=sc*sc;
            if (i >= 2048) sig_all += (double)yS[i*2]*yS[i*2] + (double)yS[i*2+1]*yS[i*2+1];
        }
        rmsS[bi]=sqrt(acc/(double)m);
    }

    double dt=512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200);
    const float PIf = 3.14159265358979323846f;
    // Scan pure analytical formulas (bilin64, bilin32, rbj64, rbj32) at fc=20.0 Hz, Q in [0.640..0.670] step 0.001!
    for (int ftype = 0; ftype < 4; ftype++) {
        for (int qi = 640; qi <= 670; qi++) {
            double Qv = qi * 0.001;
            float b0, a1, a2;
            if (ftype == 0) { // bilin64
                double K=tan(M_PI*20.0/fs), d=1+K/Qv+K*K;
                b0=(float)(K*K/d); a1=(float)(2*(K*K-1)/d); a2=(float)((1-K/Qv+K*K)/d);
            } else if (ftype == 1) { // bilin32
                float K=tanf(PIf*20.0f/(float)fs), d=1.0f+K/(float)Qv+K*K;
                b0=(K*K)/d; a1=2.0f*(K*K-1.0f)/d; a2=(1.0f-K/(float)Qv+K*K)/d;
            } else if (ftype == 2) { // rbj64
                double w=2*M_PI*20.0/fs, al=sin(w)/(2*Qv), d=1+al;
                b0=(float)(0.5*(1-cos(w))/d); a1=(float)(-2*cos(w)/d); a2=(float)((1-al)/d);
            } else { // rbj32
                float w=2*PIf*20.0f/(float)fs, al=sinf(w)/(2*(float)Qv), d=1.0f+al;
                b0=0.5f*(1.0f-cosf(w))/d; a1=-2.0f*cosf(w)/d; a2=(1.0f-al)/d;
            }
            double n = (1.0 + (double)a1 + (double)a2) * 16777216.0;
            if (fabs(n - 114.0) > 0.5) continue;
            Bq3 lp; bq3_init(&lp, b0, 2*b0, b0, a1, a2);
            float ones[512], tmp[512]; for(int i=0;i<512;i++) ones[i]=1.0f;
            for(int w=0;w<40;w++) bq3_proc(&lp, ones, tmp, 512);
            double ss8 = 20*log10(tmp[511]);
            if (fabs(ss8 - 0.118) > 0.035) continue;
            double env=0, err=0, mx=0; float gin[512], gout[512];
            for(size_t p=0,bi=0;p<nfS;p+=512,bi++) {
                size_t m=(p+512<=nfS)?512:(nfS-p); double rr=rmsS[bi];
                env=(rr>env)?(a_att*env+(1-a_att)*rr):(a_rel*env+(1-a_rel)*rr);
                double lvl=20*log10(env+1e-30)-3.010299956639812;
                double c = 0.5*softplus(lvl-T, 0.60);
                double cl = 6.0 - softplus(6.0-c, 0.30);
                float gt=(float)pow(10.0, -cl/20.0);
                for(size_t k=0;k<m;k++) gin[k]=gt;
                bq3_proc(&lp, gin, gout, m);
                for(size_t k=0;k<m;k++) {
                    size_t i=p+k;
                    if (i>=2048) {
                        double gl=gout[k], dL=(xLS[i]+(gl-1)*bLS[i])-yS[i*2], dR=(xRS[i]+(gl-1)*bRS[i])-yS[i*2+1];
                        err += dL*dL + dR*dR;
                        if(fabs(dL)>mx) mx=fabs(dL); if(fabs(dR)>mx) mx=fabs(dR);
                    }
                }
            }
            const char *fn[] = {"bilin64", "bilin32", "rbj64", "rbj32"};
            if (10*log10(sig_all/err) > 57.0)
                printf("%-8s fc=20.0 Q=%.3f (ss8=%+.4f a1=%.8f b0=%.6e): SNR=%6.3f dB max=%.3e\n",
                       fn[ftype], Qv, ss8, a1, b0, 10*log10(sig_all/err), mx);
        }
    }
    return 0;
}
