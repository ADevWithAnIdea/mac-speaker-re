#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
typedef struct { double a[4], b[4], xa1[4], ya1[4], xb1[4], yb1[4]; } Hilb;
static void hilb_init(Hilb *h, double fs_h) {
    memset(h, 0, sizeof(*h));
    double r = pow((0.4166666667*fs_h) / 13.26, 1.0/7.0);
    for (int i=0;i<4;i++) {
        double ta = tan(M_PI*13.26*pow(r,2*i)/fs_h), tb = tan(M_PI*13.26*pow(r,2*i+1)/fs_h);
        h->a[i]=(1-ta)/(1+ta); h->b[i]=(1-tb)/(1+tb);
    }
}
static inline double hilb_env(Hilb *h, double x) {
    double va=x, vb=x;
    for (int i=0;i<4;i++) {
        double ya = h->xa1[i] + h->a[i]*(h->ya1[i] - va); h->xa1[i]=va; h->ya1[i]=ya; va=ya;
        double yb = h->xb1[i] + h->b[i]*(h->yb1[i] - vb); h->xb1[i]=vb; h->yb1[i]=yb; vb=yb;
    }
    return sqrt(0.5*(va*va + vb*vb));
}
static inline double softplus(double u, double s) {
    double z = u / s; if (z > 30) return u; if (z < -30) return 0;
    return s * log1p(exp(z));
}

static void eval_det(const char *name, const double *xL, const double *xR, const double *bL, const double *bR,
                     const double *det_blk, const float *y, size_t nf, double sig_all,
                     double sa, double sr, double sp_lo, double sp_hi, double lvl_off) {
    double fs = 48000.0, T = -25.748336791992188;
    float a1 = -1.996013284f, a2 = 0.996020079f, b0 = 1.709e-6f;
    Bq3 lp; bq3_init(&lp, b0, 2*b0, b0, a1, a2);
    float ones[512], tmp[512]; for(int i=0;i<512;i++) ones[i]=1.0f;
    for(int w=0;w<40;w++) bq3_proc(&lp, ones, tmp, 512);
    double dt=512.0/fs, a_att=exp(-dt/(0.100*sa)), a_rel=exp(-dt/(0.200*sr)), env=0;
    double err=0, mx=0; float gin[512], gout[512];
    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        size_t m=(pos+512<=nf)?512:(nf-pos); double d = det_blk[bi];
        env = (d>env)?(a_att*env+(1-a_att)*d):(a_rel*env+(1-a_rel)*d);
        double lvl = 20*log10(env+1e-30) - 3.010299956639812 + lvl_off;
        double c = 0.5*softplus(lvl-T, sp_lo);
        double cl = 6.0 - softplus(6.0-c, sp_hi);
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
    printf("  %-28s (sa=%.2f sr=%.2f loff=%+.3f): SNR = %6.3f dB, max = %.4e\n", name, sa, sr, lvl_off, 10*log10(sig_all/err), mx);
}

int main(void) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/02_VirtBass.f32";
    const char *p_ref = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/03_Tone1.f32";
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr); fclose(fi); fclose(fr);
    double fs = 48000.0, f0 = 574.7650756835938, Q = 1.600000023841858;
    size_t nblk = (nf+511)/512;

    double *xL=malloc(nf*8), *xR=malloc(nf*8), *bL=malloc(nf*8), *bR=malloc(nf*8);
    double *d_rms=malloc(nblk*8), *d_hilb_mean=malloc(nblk*8), *d_hilb_rms=malloc(nblk*8),
           *d_hilb_last=malloc(nblk*8), *d_rms_odd=malloc(nblk*8), *d_prehp=malloc(nblk*8),
           *d_abs=malloc(nblk*8), *d_max=malloc(nblk*8);

    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_pre, bp_L, bp_R;
    bq_hp3(&hp1L,&hp2L,90.0,fs); bq_hp3(&hp1R,&hp2R,90.0,fs);
    bq_bp(&bp_sc,f0,Q,fs); bq_bp(&bp_pre,f0,Q,fs); bq_bp(&bp_L,f0,Q,fs); bq_bp(&bp_R,f0,Q,fs);
    Hilb hb; hilb_init(&hb, 24000.0);
    double sig_all = 0, he = 0;

    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        size_t m = (pos+512<=nf)?512:(nf-pos);
        double a_rms=0, a_odd=0, a_hm=0, a_hr=0, a_pre=0, a_abs=0, a_max=0;
        size_t nodd = 0;
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k;
            xL[i]=step(&hp2L,step(&hp1L,x[i*2])); xR[i]=step(&hp2R,step(&hp1R,x[i*2+1]));
            bL[i]=step(&bp_L,xL[i]); bR[i]=step(&bp_R,xR[i]);
            double sc = step(&bp_sc, xL[i]+xR[i]);
            double sp = step(&bp_pre, (double)x[i*2] + (double)x[i*2+1]);
            if (i & 1) { he = hilb_env(&hb, sc); a_odd += sc*sc; nodd++; }
            a_rms += sc*sc; a_pre += sp*sp; a_hm += he; a_hr += he*he;
            a_abs += fabs(sc); if (fabs(sc) > a_max) a_max = fabs(sc);
            if (i>=2048) sig_all += (double)y[i*2]*y[i*2] + (double)y[i*2+1]*y[i*2+1];
        }
        d_rms[bi]       = sqrt(a_rms / (double)m);
        d_rms_odd[bi]   = sqrt(a_odd / (double)(nodd ? nodd : 1));
        d_prehp[bi]     = sqrt(a_pre / (double)m);
        d_hilb_mean[bi] = a_hm / (double)m;
        d_hilb_rms[bi]  = sqrt(a_hr / (double)m);
        d_hilb_last[bi] = he;
        d_abs[bi]       = (a_abs / (double)m) * (M_PI / (2.0 * sqrt(2.0))); // calibrated to sine RMS!
        d_max[bi]       = a_max / sqrt(2.0);
    }

    eval_det("block RMS (baseline)",     xL,xR,bL,bR, d_rms,       y,nf,sig_all, 1.0,1.0, 0.60,0.30, 0.0);
    eval_det("block RMS odd-only",       xL,xR,bL,bR, d_rms_odd,   y,nf,sig_all, 1.0,1.0, 0.60,0.30, 0.0);
    eval_det("block RMS pre-HP3",        xL,xR,bL,bR, d_prehp,     y,nf,sig_all, 1.0,1.0, 0.60,0.30, 0.0);
    eval_det("block mean(Hilbert env)",  xL,xR,bL,bR, d_hilb_mean, y,nf,sig_all, 1.0,1.0, 0.60,0.30, 0.0);
    eval_det("block RMS(Hilbert env)",   xL,xR,bL,bR, d_hilb_rms,  y,nf,sig_all, 1.0,1.0, 0.60,0.30, 0.0);
    eval_det("block last(Hilbert env)",  xL,xR,bL,bR, d_hilb_last, y,nf,sig_all, 1.0,1.0, 0.60,0.30, 0.0);
    eval_det("block mean(|sc|)*pi/2rt2", xL,xR,bL,bR, d_abs,       y,nf,sig_all, 1.0,1.0, 0.60,0.30, 0.0);
    eval_det("block max(|sc|)/rt2",      xL,xR,bL,bR, d_max,       y,nf,sig_all, 1.0,1.0, 0.60,0.30, 0.0);

    // Also test subtle lvl_off / tau_att / tau_rel on best!
    printf("\n--- Fine sweep on block mean(Hilbert env) & block RMS ---\n");
    for (double lo = -0.15; lo <= 0.10; lo += 0.05) {
        eval_det("block RMS",           xL,xR,bL,bR, d_rms,       y,nf,sig_all, 1.0,1.0, 0.60,0.30, lo);
        eval_det("block mean(Hilb)",    xL,xR,bL,bR, d_hilb_mean, y,nf,sig_all, 1.0,1.0, 0.60,0.30, lo);
    }
    return 0;
}
