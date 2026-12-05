#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double w0 = 2.0 * M_PI * f0 / fs;
    double al = sin(w0) / (2.0 * Q), d = 1.0 + al;
    q->b0 = al/d; q->b1 = 0.0; q->b2 = -al/d;
    q->a1 = -2.0*cos(w0)/d; q->a2 = (1.0 - al)/d;
    q->z1 = q->z2 = 0.0;
}
static void bq_hp3(Bq *q1, Bq *q2, double f0, double fs) {
    double K = tan(M_PI * f0 / fs);
    double d2 = 1.0 + K + K*K;
    q1->a1 = 2.0*(K*K - 1.0)/d2; q1->a2 = (1.0 - K + K*K)/d2;
    q1->b0 = ((1.0 + q1->a2) - q1->a1) * 0.25; q1->b1 = -2.0*q1->b0; q1->b2 = q1->b0;
    q1->z1 = q1->z2 = 0.0;
    q2->a1 = (K - 1.0)/(K + 1.0); q2->a2 = 0.0;
    q2->b0 = (1.0 - q2->a1) * 0.5; q2->b1 = -q2->b0; q2->b2 = 0.0;
    q2->z1 = q2->z2 = 0.0;
}
static inline double step(Bq *q, double x) {
    double y = q->b0*x + q->z1;
    q->z1 = q->b1*x - q->a1*y + q->z2;
    q->z2 = q->b2*x - q->a2*y;
    return y;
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
    float z1=q->z1, z2=q->z2;
    size_t i=0;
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

static double soft_knee(double x, double W) {
    if (W <= 0.0) return x > 0.0 ? x : 0.0;
    double h = 0.5 * W;
    if (x <= -h) return 0.0;
    if (x >= h) return x;
    double t = x + h;
    return (t*t)/(2.0*W);
}

static double eval3(const double *xL, const double *xR, const double *bL, const double *bR,
                    const double *rms_blk, const float *yref, size_t nf,
                    float b0, float a1, float a2, double k_lo, double k_hi, double *out_mx) {
    Bq3 lp; bq3_init(&lp, b0, 2*b0, b0, a1, a2);
    // Warm up with 1.0f for 24000 samples (or check z1=z2=0 startup!)
    float ones[512], tmp[512];
    for (int i=0;i<512;i++) ones[i]=1.0f;
    for (int w=0;w<40;w++) bq3_proc(&lp, ones, tmp, 512);

    size_t bs = 512;
    double dt = 512.0/48000.0;
    double a_att = exp(-dt/0.100), a_rel = exp(-dt/0.200);
    double env = 0.0, thresh = -25.748336791992188;
    double sig = 0.0, err = 0.0, mx = 0.0;
    float gin[512], gout[512];

    for (size_t pos = 0, bi = 0; pos < nf; pos += bs, bi++) {
        size_t m = (pos + bs <= nf) ? bs : (nf - pos);
        double rms = rms_blk[bi];
        env = (rms > env) ? (a_att*env + (1.0-a_att)*rms) : (a_rel*env + (1.0-a_rel)*rms);
        double lvl_db = 20.0*log10(env + 1e-30) - 3.010299956639812;
        double cut = 0.5 * soft_knee(lvl_db - thresh, k_lo);
        double clamped = 6.0 - soft_knee(6.0 - cut, k_hi);
        float gt = (float)pow(10.0, -clamped/20.0);
        for (size_t k=0; k<m; k++) gin[k] = gt;
        bq3_proc(&lp, gin, gout, m);
        for (size_t k=0; k<m; k++) {
            size_t idx = pos + k;
            if (idx >= 2048) {
                double gl = gout[k];
                double oL = xL[idx] + (gl - 1.0)*bL[idx];
                double oR = xR[idx] + (gl - 1.0)*bR[idx];
                double rL = yref[idx*2], rR = yref[idx*2+1];
                sig += rL*rL + rR*rR;
                double dL = oL - rL, dR = oR - rR;
                err += dL*dL + dR*dR;
                if (fabs(dL) > mx) mx = fabs(dL);
                if (fabs(dR) > mx) mx = fabs(dR);
            }
        }
    }
    *out_mx = mx;
    return 10.0 * log10(sig / err);
}

int main(void) {
    const char *p_in  = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/02_VirtBass.f32";
    const char *p_ref = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/03_Tone1.f32";
    FILE *fi = fopen(p_in, "rb"), *fr = fopen(p_ref, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y, 1, bytes, fr);
    fclose(fi); fclose(fr);

    double *xL = malloc(nf*sizeof(double)), *xR = malloc(nf*sizeof(double));
    double *bL = malloc(nf*sizeof(double)), *bR = malloc(nf*sizeof(double));
    size_t nblk = (nf + 511) / 512;
    double *rms_blk = malloc(nblk*sizeof(double));
    double fs = 48000.0;
    Bq hp1L, hp2L, hp1R, hp2R, bp_sc, bp_L, bp_R;
    bq_hp3(&hp1L, &hp2L, 90.0, fs); bq_hp3(&hp1R, &hp2R, 90.0, fs);
    double f0 = 574.7650756835938, Q = 1.600000023841858;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    for (size_t pos = 0, bi = 0; pos < nf; pos += 512, bi++) {
        size_t m = (pos + 512 <= nf) ? 512 : (nf - pos);
        double acc = 0.0;
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            xL[i] = step(&hp2L, step(&hp1L, (double)x[i*2]));
            xR[i] = step(&hp2R, step(&hp1R, (double)x[i*2+1]));
            bL[i] = step(&bp_L, xL[i]); bR[i] = step(&bp_R, xR[i]);
            double sc = step(&bp_sc, xL[i] + xR[i]);
            acc += sc * sc;
        }
        rms_blk[bi] = sqrt(acc / (double)m);
    }

    float cands[][3] = {
        { 1.707000024e-06f, -1.99602973f, 0.99603653f },
        { 1.711999971e-06f, -1.99604142f, 0.99604821f },
        { 1.705999921e-06f, -1.99609077f, 0.99609756f },
        { 1.710306040e-06f, -1.99629772f, 0.99630451f },
    };
    for (int i = 0; i < 4; i++) {
        double mx = 0;
        double s = eval3(xL,xR,bL,bR,rms_blk,y,nf, cands[i][0], cands[i][1], cands[i][2], 4.0, 1.5, &mx);
        printf("cand %d (b0=%.7e a1=%.8f a2=%.8f): SNR = %.3f dB, max = %.3e\n", i, cands[i][0], cands[i][1], cands[i][2], s, mx);
    }
    return 0;
}
