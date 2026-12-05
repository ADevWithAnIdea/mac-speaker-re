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
    double z = u / s; if (z > 30) return u; if (z < -30) return 0;
    return s * log1p(exp(z));
}

int main(void) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/02_VirtBass.f32";
    const char *p_ref = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/03_Tone1.f32";
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr); fclose(fi); fclose(fr);
    double fs = 48000.0, f0 = 574.7650756835938, Q = 1.600000023841858, T = -25.748336791992188;

    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_L, bp_R;
    bq_hp3(&hp1L,&hp2L,90.0,fs); bq_hp3(&hp1R,&hp2R,90.0,fs);
    bq_bp(&bp_sc,f0,Q,fs); bq_bp(&bp_L,f0,Q,fs); bq_bp(&bp_R,f0,Q,fs);
    float a1 = -1.996013284f, a2 = 0.996020079f, b0 = 1.709e-6f;
    Bq3 lp; bq3_init(&lp, b0, 2*b0, b0, a1, a2);
    float ones[512], tmp[512]; for(int i=0;i<512;i++) ones[i]=1.0f;
    for(int w=0;w<40;w++) bq3_proc(&lp, ones, tmp, 512);

    double dt=512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200), env=0;
    float gin[512], gout[512];
    double e_par = 0, e_orth = 0, sig_all = 0;

    // Decompose error in EVERY 64-sample sub-block into:
    //   1) parallel to BP(x) (pure G(t) error!)
    //   2) orthogonal to BP(x) (audio-path filter mismatch: HP3 or BP!)
    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        size_t m=(pos+512<=nf)?512:(nf-pos); double acc=0;
        double xL[512], xR[512], bL[512], bR[512];
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k;
            xL[k]=step(&hp2L,step(&hp1L,x[i*2])); xR[k]=step(&hp2R,step(&hp1R,x[i*2+1]));
            bL[k]=step(&bp_L,xL[k]); bR[k]=step(&bp_R,xR[k]);
            double sc=step(&bp_sc,xL[k]+xR[k]); acc+=sc*sc;
        }
        double rms=sqrt(acc/(double)m);
        env = (rms>env)?(a_att*env+(1-a_att)*rms):(a_rel*env+(1-a_rel)*rms);
        double lvl = 20*log10(env+1e-30) - 3.010299956639812;
        double c = 0.5*softplus(lvl-T, 0.60);
        double cl = 6.0 - softplus(6.0-c, 0.30);
        float gt = (float)pow(10.0, -cl/20.0);
        for (size_t k=0;k<m;k++) gin[k]=gt;
        bq3_proc(&lp, gin, gout, m);

        if (pos >= 2048) {
            for (size_t sub=0; sub<m; sub+=64) {
                size_t sm = (sub+64<=m)?64:(m-sub);
                double dot_db=0, bb=0, dd=0, num_g=0;
                for (size_t k=0;k<sm;k++) {
                    size_t kk = sub+k, i = pos+kk;
                    double gl=gout[kk];
                    double rL=y[i*2], rR=y[i*2+1];
                    double dL=(xL[kk]+(gl-1)*bL[kk])-rL, dR=(xR[kk]+(gl-1)*bR[kk])-rR;
                    sig_all += rL*rL + rR*rR;
                    dd += dL*dL + dR*dR;
                    bb += bL[kk]*bL[kk] + bR[kk]*bR[kk];
                    dot_db += dL*bL[kk] + dR*bR[kk];
                    num_g += (rL - xL[kk])*bL[kk] + (rR - xR[kk])*bR[kk];
                }
                double ep = (bb > 1e-14) ? (dot_db*dot_db / bb) : 0.0;
                double eo = dd - ep; if (eo < 0) eo = 0;
                e_par += ep; e_orth += eo;
                if (bi == 1064 || bi == 189 || bi == 190 || bi == 825) {
                    double g_ora = (bb > 1e-12) ? (1.0 + num_g/bb) : 1.0;
                    double g_mine = gout[sub + sm/2];
                    printf("  blk %4zu+%3zu: G_ora=%+7.4f dB  G_mine=%+7.4f dB  dG=%+7.4f dB | par=%.1f%% orth=%.1f%% (err_rms=%.2e)\n",
                           bi, sub, 20*log10(g_ora), 20*log10(g_mine), 20*log10(g_mine/g_ora),
                           100*ep/(dd+1e-30), 100*eo/(dd+1e-30), sqrt(dd/(2*sm)));
                }
            }
        }
    }
    printf("\nTOTAL DECOMPOSITION (64-sample sub-blocks):\n");
    printf("  Total SNR      : %.2f dB\n", 10*log10(sig_all/(e_par+e_orth)));
    printf("  Parallel (G)   : %.1f%% of error energy (if fixed -> %.2f dB)\n",
           100*e_par/(e_par+e_orth), 10*log10(sig_all/e_orth));
    printf("  Orthogonal (BP): %.1f%% of error energy (if fixed -> %.2f dB)\n",
           100*e_orth/(e_par+e_orth), 10*log10(sig_all/e_par));
    return 0;
}
