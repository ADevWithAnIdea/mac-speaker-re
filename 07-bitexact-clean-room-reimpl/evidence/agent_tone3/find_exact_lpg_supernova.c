/* Exhaustive IEEE-754 float32 scan of ALL ~2,000 (a1, a2) pairs with 1+a1+a2 = 114*2^-24
 * (and 113, 115!) directly against 03_Tone1 (613k frames) & T2 Slot 3 & T2 Slot 0 & 30-pt curve!
 * Also scans b0 around 1.7100e-6 on top hits!
 */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PId = 3.14159265358979323846;

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static inline double bq_step(Bq *f, double x) {
    double y = f->b0*x + f->z1; f->z1 = f->b1*x - f->a1*y + f->z2; f->z2 = f->b2*x - f->a2*y; return y;
}
static void bq_bp(Bq *f, double f0, double Q, double fs) {
    double K = tan(PId*f0/fs), d = 1+K/Q+K*K;
    f->b0=(K/Q)/d; f->b1=0; f->b2=-f->b0; f->a1=2*(K*K-1)/d; f->a2=(1-K/Q+K*K)/d; f->z1=f->z2=0;
}

static inline double gain_db_bsp3(double lvl_db, double T, double slope, double g_max_abs) {
    const double STEP = 100.0 / 43.0;
    double pos = (lvl_db + 100.0) / STEP;
    if (pos < 0.0) pos = 0.0; if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos); double t = pos - k, om = 1.0 - t;
    double ws[4] = { om*om*om/6.0, (3*t*t*t-6*t*t+4)/6.0, (-3*t*t*t+3*t*t+3*t+1)/6.0, t*t*t/6.0 };
    double acc = 0.0;
    for (int j=0;j<4;j++){
        int idx=k+j-1; if(idx<0) idx=0; if(idx>43) idx=43;
        double L = -100.0 + idx*STEP;
        double raw = slope*(L - T);
        if(raw<0) raw=0; if(raw>g_max_abs) raw=g_max_abs;
        acc += ws[j]*raw;
    }
    return -acc;
}

static void load_f32_stereo(const char *path, float *L, float *R, size_t n) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float *buf = malloc(2*n*4); fread(buf, 4, 2*n, f); fclose(f);
    for (size_t i=0;i<n;i++){ L[i]=buf[2*i]; R[i]=buf[2*i+1]; } free(buf);
}

static void run_hp3_90(const float *inL, const float *inR, float *outL, float *outR, size_t N) {
    float PIf = 3.14159265358979323846f, w0 = 2.0f*PIf*90.0f/48000.0f, cw = cosf(w0), sw = sinf(w0);
    float sp = (float)sin(PId/6.0), a2 = fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1 = -(1.0f+a2)*cw;
    float b0 = ((1.0f-a1)+a2)*0.25f, cot_w = (float)(1.0/tan((double)PIf*90.0/48000.0));
    float a1_1 = (1.0f-cot_w)/(1.0f+cot_w), b0_1 = (1.0f-a1_1)*0.5f;
    double c[20] = {b0,-2*b0,b0,a1,a2, b0,-2*b0,b0,a1,a2, b0_1,-b0_1,0,a1_1,0, b0_1,-b0_1,0,a1_1,0};
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c, 2, 2);
    for (size_t pos=0;pos<N;pos+=512){size_t m=(pos+512<=N)?512:(N-pos); const float *in[2]={inL+pos,inR+pos}; float *out[2]={outL+pos,outR+pos}; vDSP_biquadm(s,in,1,out,1,(vDSP_Length)m);}
    vDSP_biquadm_DestroySetup(s);
}

static double eval_lpg_precomp(const float *gin, const float *bpL, const float *bpR,
                               const float *inL, const float *inR, const float *refL, const float *refR,
                               size_t N, size_t st, float b0, float a1, float a2, double *mx_o) {
    double cl[5] = { b0, 2.0f*b0, b0, a1, a2 };
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(cl, 1, 1);
    static float wi[512], wo[512];
    for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(s,in,1,out,1,512);}
    double se=0, sr=0, mx=0;
    for (size_t pos=0; pos<N; pos+=512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        const float *in[1]={gin+pos}; float *out[1]={wo};
        vDSP_biquadm(s, in, 1, out, 1, (vDSP_Length)m);
        if (pos + m <= st) continue;
        for (size_t k=0;k<m;k++) {
            size_t i = pos + k; if (i < st) continue;
            double gl = wo[k];
            double eL = (inL[i] + (gl-1)*bpL[i]) - refL[i];
            double eR = (inR[i] + (gl-1)*bpR[i]) - refR[i];
            se += eL*eL + eR*eR; sr += (double)refL[i]*refL[i] + (double)refR[i]*refR[i];
            if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
        }
    }
    vDSP_biquadm_DestroySetup(s);
    if (mx_o) *mx_o = mx;
    return 10.0*log10((sr+1e-30)/(se+1e-30));
}

int main(void) {
    const size_t N = 613134;
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *in1L=malloc(N*4),*in1R=malloc(N*4),*hpL=malloc(N*4),*hpR=malloc(N*4),*ref1L=malloc(N*4),*ref1R=malloc(N*4);
    float *in2L=malloc(N*4),*in2R=malloc(N*4),*ref3L=malloc(N*4),*ref3R=malloc(N*4);
    float *bp1L=malloc(N*4),*bp1R=malloc(N*4),*gin1=malloc(N*4);
    float *bp3L=malloc(N*4),*bp3R=malloc(N*4),*gin3=malloc(N*4);
    char p[512];
    snprintf(p,sizeof(p),"%s/02_VirtBass.f32",cap100); load_f32_stereo(p,in1L,in1R,N);
    snprintf(p,sizeof(p),"%s/03_Tone1.f32",cap100); load_f32_stereo(p,ref1L,ref1R,N);
    run_hp3_90(in1L,in1R,hpL,hpR,N);
    snprintf(p,sizeof(p),"%s/04_XTC.f32",cap100); load_f32_stereo(p,in2L,in2R,N);
    snprintf(p,sizeof(p),"%s/tone2_s3_v100_ref.f32",dir); load_f32_stereo(p,ref3L,ref3R,N);

    /* Precompute gin1, bp1 and gin3, bp3 once! (Makes each lp_g evaluation take ONLY 0.5 ms!) */
    const double fs = 48000.0;
    {
        Bq sc, bL, bR; bq_bp(&sc,574.765076,1.6,fs); bq_bp(&bL,574.765076,1.6,fs); bq_bp(&bR,574.765076,1.6,fs);
        double dt=512.0/fs, aa=exp(-dt/0.1), ar=exp(-dt/0.2), env=0;
        for (size_t pos=0;pos<N;pos+=512) {
            size_t m=(pos+512<=N)?512:(N-pos); double acc=0;
            for (size_t k=0;k<m;k++){double s=bq_step(&sc,(double)hpL[pos+k]+hpR[pos+k]); acc+=s*s;}
            double rms=sqrt(acc/(double)m); env=(rms>env)?(aa*env+(1-aa)*rms):(ar*env+(1-ar)*rms);
            float gt=(float)pow(10.0,gain_db_bsp3(20*log10(env+1e-30)-3.010299956639812,-25.748337,0.5,6.0)/20.0);
            for (size_t k=0;k<m;k++){gin1[pos+k]=gt; bp1L[pos+k]=(float)bq_step(&bL,hpL[pos+k]); bp1R[pos+k]=(float)bq_step(&bR,hpR[pos+k]);}
        }
    }
    {
        Bq sc, bL, bR; bq_bp(&sc,120.133049,2.0,fs); bq_bp(&bL,120.133049,2.0,fs); bq_bp(&bR,120.133049,2.0,fs);
        double dt=512.0/fs, aa=exp(-dt/0.02), ar=exp(-dt/0.1), env=0;
        for (size_t pos=0;pos<N;pos+=512) {
            size_t m=(pos+512<=N)?512:(N-pos); double acc=0;
            for (size_t k=0;k<m;k++){double s=bq_step(&sc,(double)in2L[pos+k]+in2R[pos+k]); acc+=s*s;}
            double rms=sqrt(acc/(double)m); env=(rms>env)?(aa*env+(1-aa)*rms):(ar*env+(1-ar)*rms);
            float gt=(float)pow(10.0,gain_db_bsp3(20*log10(env+1e-30)-3.010299956639812,-22.979313,2.0/3.0,6.0)/20.0);
            for (size_t k=0;k<m;k++){gin3[pos+k]=gt; bp3L[pos+k]=(float)bq_step(&bL,in2L[pos+k]); bp3R[pos+k]=(float)bq_step(&bR,in2R[pos+k]);}
        }
    }

    printf("Scanning ALL float32 (a1, a2) with k=114 in Q=[0.635..0.675] on FULL 613k 03_Tone1 + T2 Slot 3!\n");
    double best_sum = 0;
    float ba1=0, ba2=0, bb0=0;
    /* Note: b0 for fc=20 Hz, Q~0.65 is 1.7100e-6! Scan a1 with b0 = 1.7100e-6 first, then refine b0 on top hits! */
    for (float a1 = -1.996120f; a1 <= -1.995880f; a1 += ldexpf(1.0f, -23)) {
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2)*16777216.0 - 114.0) > 0.01) continue;
        double m1, m3;
        float b0 = 1.7100e-6f;
        double s1 = eval_lpg_precomp(gin1,bp1L,bp1R,hpL,hpR,ref1L,ref1R,N,0,b0,a1,a2,&m1);
        if (s1 < 61.5) continue;
        double s3 = eval_lpg_precomp(gin3,bp3L,bp3R,in2L,in2R,ref3L,ref3R,N,4096,b0,a1,a2,&m3);
        if (s1 + s3 > best_sum || s1 > 64.0 || s3 > 72.0) {
            if (s1 + s3 > best_sum) { best_sum = s1 + s3; ba1 = a1; ba2 = a2; bb0 = b0; }
            double Q = sqrt(1.0+a1+a2)/(1.0-a2);
            printf("  HIT a1=%.9f a2=%.9f (Q=%.5f) | Tone1=%6.2f dB (%.5f) | T2_S3=%6.2f dB (%.5f)\n",
                   a1, a2, Q, s1, m1, s3, m3);
        }
    }

    printf("\nRefining b0 in [1.690e-6 .. 1.730e-6] around top a1=%.9f (and ±4 ULPs)...\n", ba1);
    for (int da1 = -4; da1 <= 4; da1++) {
        float a1 = ba1 + da1 * ldexpf(1.0f, -23);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        for (int ib = 0; ib <= 400; ib++) {
            float b0 = (float)(1.690e-6 + ib * 1.0e-10);
            double m1, m3;
            double s1 = eval_lpg_precomp(gin1,bp1L,bp1R,hpL,hpR,ref1L,ref1R,N,0,b0,a1,a2,&m1);
            if (s1 < 63.0) continue;
            double s3 = eval_lpg_precomp(gin3,bp3L,bp3R,in2L,in2R,ref3L,ref3R,N,4096,b0,a1,a2,&m3);
            if (s1 + s3 > best_sum) {
                best_sum = s1 + s3; bb0 = b0;
                printf("  REFINE da1=%+d b0=%.9e a1=%.9f a2=%.9f | Tone1=%6.2f dB (%.5f) | T2_S3=%6.2f dB (%.5f)\n",
                       da1, b0, a1, a2, s1, m1, s3, m3);
            }
        }
    }
    return 0;
}
