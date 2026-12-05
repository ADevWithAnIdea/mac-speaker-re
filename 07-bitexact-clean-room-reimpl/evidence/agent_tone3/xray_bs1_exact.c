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
static inline double softplus(double u, double s) {
    double z = u / s; if (z > 30) return u; if (z < -30) return 0;
    return s * log1p(exp(z));
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char p0[256], p1[256], p5[256];
    snprintf(p0,256,"%s/t1_sl_in.f32",dir); snprintf(p1,256,"%s/t1_sl_y1.f32",dir); snprintf(p5,256,"%s/t1_sl_y5.f32",dir);
    FILE *f0=fopen(p0,"rb"), *f1=fopen(p1,"rb"), *f5=fopen(p5,"rb");
    fseek(f0,0,SEEK_END); size_t bytes=ftell(f0); rewind(f0); size_t nf=bytes/8;
    float *x=malloc(bytes), *y1=malloc(bytes), *y5=malloc(bytes);
    fread(x,1,bytes,f0); fread(y1,1,bytes,f1); fread(y5,1,bytes,f5); fclose(f0); fclose(f1); fclose(f5);

    double fs=48000.0, f0_hz=574.7650756835938, Q=1.600000023841858, T=-25.748336791992188;
    Bq bp_sc, bp_L, bp_R, lp1, lp5;
    bq_bp(&bp_sc,f0_hz,Q,fs); bq_bp(&bp_L,f0_hz,Q,fs); bq_bp(&bp_R,f0_hz,Q,fs);
    bq_lp2(&lp1, 20.0, 0.654, fs); lp1.z1=1-lp1.b0; lp1.z2=lp1.b2-lp1.a2;

    double a_att1 = exp(-1.0/(fs*0.100)), a_rel1 = exp(-1.0/(fs*0.200));
    double env1 = 0.0;
    printf("=== bs = 1 trajectory across burst (blocks 10..32 of slice, each 512 samples) ===\n");
    printf("blk | sc_rms  env_dB | G_ora1   G_mine1  diff1  | G_ora5   diff(5-1)\n");
    for (size_t pos=0, bi=0; pos<nf; pos+=512, bi++) {
        double acc=0, num1=0, num5=0, den=0, gsum1=0;
        for (size_t k=0;k<512;k++) {
            size_t i=pos+k;
            double xL=x[i*2], xR=x[i*2+1];
            double bL=step(&bp_L,xL), bR=step(&bp_R,xR);
            double sc=step(&bp_sc,xL+xR);
            acc += sc*sc;
            double v = fabs(sc);
            env1 = (v>env1)?(a_att1*env1+(1-a_att1)*v):(a_rel1*env1+(1-a_rel1)*v);
            double lvl = 20*log10(env1+1e-30) - 3.010299956639812;
            double c = 0.5*softplus(lvl-T, 0.60);
            double cl = 6.0 - softplus(6.0-c, 0.30);
            double gl = step(&lp1, pow(10.0, -cl/20.0));
            gsum1 += gl;
            num1 += ((double)y1[i*2]-xL)*bL + ((double)y1[i*2+1]-xR)*bR;
            num5 += ((double)y5[i*2]-xL)*bL + ((double)y5[i*2+1]-xR)*bR;
            den  += bL*bL + bR*bR;
        }
        if (bi >= 10 && bi <= 32) {
            double g_o1 = 20*log10(1.0 + num1/(den+1e-30));
            double g_o5 = 20*log10(1.0 + num5/(den+1e-30));
            double g_m1 = 20*log10(gsum1/512.0);
            printf("%3zu | %+6.2f  %+6.2f | %+7.4f  %+7.4f  %+7.4f | %+7.4f  %+7.4f\n",
                   bi, 10*log10(acc/512+1e-30)-3.0103, 20*log10(env1+1e-30)-3.0103,
                   g_o1, g_m1, g_m1-g_o1, g_o5, g_o5-g_o1);
        }
    }
    return 0;
}
