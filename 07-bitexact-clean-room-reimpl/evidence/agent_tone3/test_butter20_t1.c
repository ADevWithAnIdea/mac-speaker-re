
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double w0 = 2.0 * M_PI * f0 / fs, al = sin(w0)/(2.0*Q), d = 1.0 + al;
    q->b0=al/d; q->b1=0; q->b2=-al/d; q->a1=-2*cos(w0)/d; q->a2=(1-al)/d; q->z1=q->z2=0;
}
static void bq_hp3(Bq *q1, Bq *q2, double f0, double fs) {
    double K = tan(M_PI*f0/fs), d2 = 1 + K + K*K;
    q1->a1=2*(K*K-1)/d2; q1->a2=(1-K+K*K)/d2;
    q1->b0=((1+q1->a2)-q1->a1)*0.25; q1->b1=-2*q1->b0; q1->b2=q1->b0; q1->z1=q1->z2=0;
    q2->a1=(K-1)/(K+1); q2->a2=0; q2->b0=(1-q2->a1)*0.5; q2->b1=-q2->b0; q2->b2=0; q2->z1=q2->z2=0;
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
    while (i+4 <= n) {
        const float *x=in+i; float *y=out+i;
        for(int k=0;k<4;k++){float acc=q->H[k]*x[0]; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],x[j],acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
        z1=fmaf(-q->a1,y[3],fmaf(-q->a2,y[2],fmaf(q->b1,x[3],q->b2*x[2])));
        z2=fmaf(-q->a2,y[3],q->b2*x[3]);
        i += 4;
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
    if (s <= 0) return u > 0 ? u : 0;
    double z = u / s; if (z > 30) return u; if (z < -30) return 0;
    return s * log1p(exp(z));
}
static inline double quad_knee(double u, double W) {
    if (W <= 0) return u > 0 ? u : 0;
    double h = 0.5*W; if (u <= -h) return 0; if (u >= h) return u;
    double t = u + h; return (t*t)/(2*W);
}

int main(void) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/02_VirtBass.f32";
    const char *p_ref = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/03_Tone1.f32";
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr); fclose(fi); fclose(fr);
    double *xL=malloc(nf*8), *xR=malloc(nf*8), *bL=malloc(nf*8), *bR=malloc(nf*8);
    size_t nblk = (nf + 511)/512; double *rms_blk = malloc(nblk*8);
    double fs = 48000.0;
    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_L, bp_R;
    bq_hp3(&hp1L,&hp2L,90.0,fs); bq_hp3(&hp1R,&hp2R,90.0,fs);
    bq_bp(&bp_sc,574.7650756835938,1.600000023841858,fs);
    bq_bp(&bp_L, 574.7650756835938,1.600000023841858,fs);
    bq_bp(&bp_R, 574.7650756835938,1.600000023841858,fs);
    double sig_all = 0;
    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        size_t m = (pos+512<=nf)?512:(nf-pos); double acc=0;
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k;
            xL[i]=step(&hp2L,step(&hp1L,x[i*2])); xR[i]=step(&hp2R,step(&hp1R,x[i*2+1]));
            bL[i]=step(&bp_L,xL[i]); bR[i]=step(&bp_R,xR[i]);
            double sc=step(&bp_sc,xL[i]+xR[i]); acc+=sc*sc;
            if (i>=2048) sig_all += (double)y[i*2]*y[i*2] + (double)y[i*2+1]*y[i*2+1];
        }
        rms_blk[bi]=sqrt(acc/(double)m);
    }

    double dt=512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200), T=-25.748336791992188;
    
    struct { const char *n; float b0, a1, a2; } cands[] = {
        {"bilin32 20Hz Butter", 1.710306040e-6f, -1.99629772f, 0.99630451f},
        {"bilin64 20Hz Q=0.6565 (114)", 1.7100623e-6f, -1.996013284f, 0.996020079f},
        {"bilin64 20Hz Q=0.6565 (b0=1.709)", 1.709e-6f, -1.996013284f, 0.996020079f},
        {"bilin32 20Hz Q=0.654", 0, 0, 0},
    };
    { float K = tanf(3.14159265358979323846f * 20.0f / 48000.0f), d = 1.0f + K/0.654f + K*K;
      cands[3].b0 = (K*K)/d; cands[3].a1 = 2.0f*(K*K-1.0f)/d; cands[3].a2 = (1.0f-K/0.654f+K*K)/d; }
    for (int ci = 0; ci < 4; ci++) {
      float b0 = cands[ci].b0, a1 = cands[ci].a1, a2 = cands[ci].a2;
      printf("=== %s (n=%.0f) ===\n", cands[ci].n, (1.0+(double)a1+(double)a2)*16777216.0);
    
    for (int km = 0; km <= 2; km++) {
        for (double p = 0.50; p <= 0.75; p += 0.05) {
            if (km == 0 && p > 0.51) break;
            Bq3 lp; bq3_init(&lp, b0, 2*b0, b0, a1, a2);
            float ones[512], tmp[512]; for (int i=0;i<512;i++) ones[i]=1.0f;
            for (int w=0;w<40;w++) bq3_proc(&lp, ones, tmp, 512);
            double env=0, err=0, mx=0;
            float gin[512], gout[512];
            for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
                size_t m=(pos+512<=nf)?512:(nf-pos); double rms=rms_blk[bi];
                env = (rms>env)?(a_att*env+(1-a_att)*rms):(a_rel*env+(1-a_rel)*rms);
                double lvl = 20*log10(env+1e-30) - 3.010299956639812;
                double cl = 0;
                if (km == 0) { double c = 0.5*quad_knee(lvl-T, 4.0); cl = 6.0 - quad_knee(6.0-c, 1.5); }
                else if (km == 1) { double c = 0.5*softplus(lvl-T, p); cl = 6.0 - softplus(6.0-c, p*0.5); }
                else { double c = 0.5*softplus(lvl-T, p); cl = 6.0 - softplus(6.0-c, p*0.35); }
                float gt = (float)pow(10.0, -cl/20.0);
                for (size_t k=0;k<m;k++) gin[k]=gt;
                bq3_proc(&lp, gin, gout, m);
                for (size_t k=0;k<m;k++) {
                    size_t i=pos+k;
                    if (i>=2048) {
                        double gl=gout[k], dL=(xL[i]+(gl-1)*bL[i])-y[i*2], dR=(xR[i]+(gl-1)*bR[i])-y[i*2+1];
                        err += dL*dL + dR*dR;
                        if (fabs(dL)>mx) mx=fabs(dL); if (fabs(dR)>mx) mx=fabs(dR);
                    }
                }
            }
            printf("  km=%d p=%.2f -> SNR = %6.3f dB, max = %.4e\n", km, p, 10*log10(sig_all/err), mx);
        }
    }
        }
    return 0;
}
