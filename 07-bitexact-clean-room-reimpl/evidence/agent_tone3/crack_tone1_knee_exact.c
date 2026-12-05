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
    // Load synA AND full system_sounds_v075
    const char *d = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char a0[256],a5[256]; snprintf(a0,256,"%s/synA_in.f32",d); snprintf(a5,256,"%s/synA_y5.f32",d);
    FILE *fi=fopen(a0,"rb"), *fy=fopen(a5,"rb");
    fseek(fi,0,SEEK_END); size_t bA=ftell(fi); rewind(fi); size_t nfA=bA/8;
    float *xA=malloc(bA), *yA=malloc(bA); fread(xA,1,bA,fi); fread(yA,1,bA,fy); fclose(fi); fclose(fy);

    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/02_VirtBass.f32";
    const char *p_ref = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/03_Tone1.f32";
    fi=fopen(p_in,"rb"); fy=fopen(p_ref,"rb");
    fseek(fi,0,SEEK_END); size_t bS=ftell(fi); rewind(fi); size_t nfS=bS/8;
    float *xS=malloc(bS), *yS=malloc(bS); fread(xS,1,bS,fi); fread(yS,1,bS,fy); fclose(fi); fclose(fy);

    double fs=48000.0, f0=574.7650756835938, Q=1.600000023841858, T=-25.748336791992188;
    // Precompute synA
    double *bLA=malloc(nfA*8), *bRA=malloc(nfA*8), *rmsA=malloc(((nfA+511)/512)*8);
    { Bq s,l,r; bq_bp(&s,f0,Q,fs); bq_bp(&l,f0,Q,fs); bq_bp(&r,f0,Q,fs);
      for(size_t p=0,bi=0;p<nfA;p+=512,bi++){ double acc=0; for(size_t k=0;k<512;k++){size_t i=p+k; bLA[i]=step(&l,xA[i*2]); bRA[i]=step(&r,xA[i*2+1]); double sc=step(&s,xA[i*2]+xA[i*2+1]); acc+=sc*sc;} rmsA[bi]=sqrt(acc/512.0); } }
    // Precompute system_sounds
    double *xLS=malloc(nfS*8), *xRS=malloc(nfS*8), *bLS=malloc(nfS*8), *bRS=malloc(nfS*8), *rmsS=malloc(((nfS+511)/512)*8);
    { Bq h1L,h2L,h1R,h2R,s,l,r; bq_hp3(&h1L,&h2L,90,fs); bq_hp3(&h1R,&h2R,90,fs); bq_bp(&s,f0,Q,fs); bq_bp(&l,f0,Q,fs); bq_bp(&r,f0,Q,fs);
      for(size_t p=0,bi=0;p<nfS;p+=512,bi++){ size_t m=(p+512<=nfS)?512:(nfS-p); double acc=0; for(size_t k=0;k<m;k++){size_t i=p+k; xLS[i]=step(&h2L,step(&h1L,xS[i*2])); xRS[i]=step(&h2R,step(&h1R,xS[i*2+1])); bLS[i]=step(&l,xLS[i]); bRS[i]=step(&r,xRS[i]); double sc=step(&s,xLS[i]+xRS[i]); acc+=sc*sc;} rmsS[bi]=sqrt(acc/(double)m); } }

    // Test knee formulas (all strictly analytical, loff = 0.0!)
    //   0: softplus(s_lo, s_hi) on (lvl-T) and (gmax-cut)
    //   1: softplus BOTH in lvl-domain: lvl_eff = softplus(lvl-T, s) - softplus(lvl-(T+gmax/slope), s), cut = slope*lvl_eff!
    //   2: quad BOTH in lvl-domain: W_lo, W_hi
    //   3: smooth rational/linear gain: G_t = ((1 + (E/E_T)^k) / (1 + (E/E_hi)^k))^(-slope/k)!!
    //      WAIT A SECOND!! Look at #3: in dB, #3 IS EXACTLY #1 with s = 20 / (k * ln(10)) = 8.6859 / k!!
    //      At k = 12: s = 0.7238 dB! At k = 14: s = 0.6204 dB! At k = 16: s = 0.5429 dB!
    //   4: ASYMMETRIC softplus / tanh / erf!
    printf("=== Sweep analytical knee models (loff=0.0, a1=-1.996013284, b0=1.710e-6) ===\n");
    float a1=-1.996013284f, a2=0.996020079f, b0=1.710e-6f;
    double dt=512.0/fs, a_att=exp(-dt/0.100), a_rel=exp(-dt/0.200);
    for (int km = 0; km <= 2; km++) {
        for (double p1 = 0.45; p1 <= 0.85; p1 += 0.05) {
            for (double p2 = 0.25; p2 <= 0.85; p2 += 0.10) {
                if (km == 1 && fabs(p2 - p1) > 0.01) continue;
                if (km == 2 && p1 > 0.50) continue; // only run quad once with W=3..6
                // Eval on synA and sysS
                double snrA = 0, snrS = 0, mxS = 0;
                for (int ds = 0; ds < 2; ds++) {
                    size_t nf = ds ? nfS : nfA;
                    const float *y = ds ? yS : yA;
                    const double *rms = ds ? rmsS : rmsA;
                    Bq3 lp; bq3_init(&lp, b0, 2*b0, b0, a1, a2);
                    float ones[512], tmp[512]; for(int i=0;i<512;i++) ones[i]=1.0f;
                    for(int w=0;w<40;w++) bq3_proc(&lp, ones, tmp, 512);
                    double env=0, sig=0, err=0, mx=0; float gin[512], gout[512];
                    for (size_t p=0,bi=0; p<nf; p+=512,bi++) {
                        size_t m=(p+512<=nf)?512:(nf-p); double r=rms[bi];
                        env=(r>env)?(a_att*env+(1-a_att)*r):(a_rel*env+(1-a_rel)*r);
                        double lvl=20*log10(env+1e-30)-3.010299956639812;
                        double cl=0;
                        if (km == 0) {
                            double c = 0.5*softplus(lvl-T, p1);
                            cl = 6.0 - softplus(6.0-c, p2);
                        } else if (km == 1) {
                            // Symmetric in lvl-domain: exact power-law ratio ((1+(E/ET)^k)/(1+(E/Ehi)^k))^(-slope/k)
                            cl = 0.5*(softplus(lvl-T, p1) - softplus(lvl-(T+12.0), p1));
                        } else {
                            double W = p2 * 8.0; // 2.0..6.8 dB
                            cl = 0.5*(quad_knee(lvl-T, W) - quad_knee(lvl-(T+12.0), W));
                        }
                        float gt=(float)pow(10.0, -cl/20.0);
                        for(size_t k=0;k<m;k++) gin[k]=gt;
                        bq3_proc(&lp, gin, gout, m);
                        for(size_t k=0;k<m;k++) {
                            size_t i=p+k;
                            if (i >= (ds ? 2048 : 4096)) {
                                double gl=gout[k];
                                double xl = ds ? xLS[i] : xA[i*2], xr = ds ? xRS[i] : xA[i*2+1];
                                double bl = ds ? bLS[i] : bLA[i], br = ds ? bRS[i] : bRA[i];
                                double dL=(xl+(gl-1)*bl)-y[i*2], dR=(xr+(gl-1)*br)-y[i*2+1];
                                sig += (double)y[i*2]*y[i*2] + (double)y[i*2+1]*y[i*2+1];
                                err += dL*dL + dR*dR;
                                if(fabs(dL)>mx) mx=fabs(dL); if(fabs(dR)>mx) mx=fabs(dR);
                            }
                        }
                    }
                    if (!ds) snrA = 10*log10(sig/err); else { snrS = 10*log10(sig/err); mxS = mx; }
                }
                if (snrA > 57.5 || snrS > 60.5)
                    printf("  km=%d p1=%.2f p2=%.2f -> synA=%6.2f dB | sysS=%6.2f dB (max=%.3e)\n", km, p1, p2, snrA, snrS, mxS);
            }
        }
    }
    return 0;
}
