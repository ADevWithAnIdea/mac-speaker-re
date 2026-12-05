#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double K = tan(M_PI*f0/fs), d = 1.0 + K/Q + K*K;
    q->b0=(K/Q)/d; q->b1=0; q->b2=-q->b0; q->a1=2*(K*K-1)/d; q->a2=(1-K/Q+K*K)/d; q->z1=q->z2=0;
}
static void bq_lp2(Bq *q, double fc, double Q, double fs) {
    double K = tan(M_PI*fc/fs), d = 1.0 + K/Q + K*K;
    q->b0=(K*K)/d; q->b1=2*q->b0; q->b2=q->b0;
    q->a1=2*(K*K-1)/d; q->a2=(1-K/Q+K*K)/d; q->z1=q->z2=0;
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

// Test AR update variants on BOTH bs=1 and bs=512:
//   ar_var = 0: standard exp(-dt/tau) on linear rms
//   ar_var = 1: standard exp(-dt/tau) with tau_att*sa, tau_rel*sr
//   ar_var = 2: 1-block delayed (use PREVIOUS block's env? or update env AFTER computing G!)
//   ar_var = 3: AR uses alpha_att = 1 - exp(-dt/tau) AND DIFFERENT update when rms==0? No
//   ar_var = 4: env in float32!
//   ar_var = 5: BOTH channels RMS separately? sqrt(0.5*(rmsL^2 + rmsR^2)) vs rms(L+R)/sqrt(2)
static double eval_one(const float *x, const float *yref, size_t nf, size_t bs,
                       int ar_var, double sa, double sr, double sp, double loff) {
    double fs=48000.0, f0=574.7650756835938, Q=1.600000023841858, T=-25.748336791992188;
    Bq bp_sc, bp_L, bp_R; bq_bp(&bp_sc,f0,Q,fs); bq_bp(&bp_L,f0,Q,fs); bq_bp(&bp_R,f0,Q,fs);
    float a1 = -1.996013284f, a2 = 0.996020079f, b0 = 1.709e-6f;
    Bq3 lp; bq3_init(&lp, b0, 2*b0, b0, a1, a2);
    float ones[512], tmp[512]; for(int i=0;i<512;i++) ones[i]=1.0f;
    for(int w=0;w<40000/(int)bs;w++) bq3_proc(&lp, ones, tmp, bs);

    double dt = (double)bs / fs;
    double a_att = exp(-dt/(0.100*sa)), a_rel = exp(-dt/(0.200*sr));
    double env = 0.0, sig=0, err=0;
    float envf = 0.0f;
    float gin[512], gout[512];
    for (size_t pos=0; pos<nf; pos+=bs) {
        size_t m = (pos+bs<=nf)?bs:(nf-pos);
        double acc=0, accL=0, accR=0, bL[512], bR[512];
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k;
            double xL=x[i*2], xR=x[i*2+1];
            bL[k]=step(&bp_L,xL); bR[k]=step(&bp_R,xR);
            double sc=step(&bp_sc,xL+xR);
            acc += sc*sc; accL += bL[k]*bL[k]; accR += bR[k]*bR[k];
        }
        double det = (ar_var == 5) ? sqrt(2.0*(accL + accR)/(double)m) : sqrt(acc/(double)m);
        double cur_env = env;
        if (ar_var == 2) {
            cur_env = env; // use OLD env for this block!
            env = (det > env) ? (a_att*env + (1-a_att)*det) : (a_rel*env + (1-a_rel)*det);
        } else if (ar_var == 4) {
            float df = (float)det, aa = (float)a_att, ar = (float)a_rel;
            envf = (df > envf) ? (aa*envf + (1.0f-aa)*df) : (ar*envf + (1.0f-ar)*df);
            cur_env = envf;
        } else {
            env = (det > env) ? (a_att*env + (1-a_att)*det) : (a_rel*env + (1-a_rel)*det);
            cur_env = env;
        }
        double lvl = 20.0*log10(cur_env + 1e-30) - 3.010299956639812 + loff;
        double c = 0.5*softplus(lvl-T, sp);
        double cl = 6.0 - softplus(6.0-c, sp*0.5);
        float gt = (float)pow(10.0, -cl/20.0);
        for (size_t k=0;k<m;k++) gin[k]=gt;
        bq3_proc(&lp, gin, gout, m);
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k;
            if (i >= 4096) {
                double gl=gout[k];
                double dL=(x[i*2]+(gl-1)*bL[k])-yref[i*2], dR=(x[i*2+1]+(gl-1)*bR[k])-yref[i*2+1];
                sig += (double)yref[i*2]*yref[i*2] + (double)yref[i*2+1]*yref[i*2+1];
                err += dL*dL + dR*dR;
            }
        }
    }
    return 10.0*log10(sig/err);
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char p0[256], p1[256], p5[256];
    snprintf(p0,256,"%s/t1_sl_in.f32",dir); snprintf(p1,256,"%s/t1_sl_y1.f32",dir); snprintf(p5,256,"%s/t1_sl_y5.f32",dir);
    FILE *f0=fopen(p0,"rb"), *f1=fopen(p1,"rb"), *f5=fopen(p5,"rb");
    fseek(f0,0,SEEK_END); size_t bytes=ftell(f0); rewind(f0); size_t nf=bytes/8;
    float *x=malloc(bytes), *y1=malloc(bytes), *y5=malloc(bytes);
    fread(x,1,bytes,f0); fread(y1,1,bytes,f1); fread(y5,1,bytes,f5); fclose(f0); fclose(f1); fclose(f5);

    printf("Baseline (var=0):       bs=1: %6.2f dB | bs=512: %6.2f dB\n", eval_one(x,y1,nf,1,0,1,1,0.6,0), eval_one(x,y5,nf,512,0,1,1,0.6,0));
    printf("1-blk delay (var=2):    bs=1: %6.2f dB | bs=512: %6.2f dB\n", eval_one(x,y1,nf,1,2,1,1,0.6,0), eval_one(x,y5,nf,512,2,1,1,0.6,0));
    printf("float32 env (var=4):    bs=1: %6.2f dB | bs=512: %6.2f dB\n", eval_one(x,y1,nf,1,4,1,1,0.6,0), eval_one(x,y5,nf,512,4,1,1,0.6,0));
    printf("L^2+R^2 rms (var=5):    bs=1: %6.2f dB | bs=512: %6.2f dB\n", eval_one(x,y1,nf,1,5,1,1,0.6,0), eval_one(x,y5,nf,512,5,1,1,0.6,0));

    printf("\n=== Joint (sa, sr) sweep on BOTH bs=1 and bs=512 (loff=0.0) ===\n");
    for (double sa = 0.85; sa <= 1.25; sa += 0.05) {
        for (double sr = 0.75; sr <= 1.15; sr += 0.05) {
            double s1 = eval_one(x,y1,nf,1, 0, sa,sr, 0.6, 0.0);
            double s5 = eval_one(x,y5,nf,512, 0, sa,sr, 0.6, 0.0);
            if (s1 > 60.0 || s5 > 60.0)
                printf("  sa=%.2f sr=%.2f -> bs=1: %6.2f dB | bs=512: %6.2f dB\n", sa, sr, s1, s5);
        }
    }
    return 0;
}
