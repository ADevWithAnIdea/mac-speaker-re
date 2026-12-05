/* Sweep Q in [0.640..0.656] (step 0.001, plus fine around best) for 20 Hz float32 DynBq3
 * across ALL 7 audio tests (03_Tone1, T2 S3, T2 S0/S2/S10/S13, T2 S8_v025 & S8_v100) + lpg_clean_bs8!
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
static void bq_lp2(Bq *f, double fc, double Q, double fs) {
    double K = tan(PId*fc/fs), d = 1+K/Q+K*K;
    f->b0=K*K/d; f->b1=2*f->b0; f->b2=f->b0; f->a1=2*(K*K-1)/d; f->a2=(1-K/Q+K*K)/d; f->z1=f->z2=0;
}

typedef struct { double a[2], b[2], xa1[2], ya1[2], xb1[2], yb1[2]; } Hilb;
static void hilb_init(Hilb *h, double f_hilb, double fs) {
    memset(h, 0, sizeof(*h));
    double K = tan(PId*f_hilb/fs);
    const double r[4] = {0.1514, 0.5970, 1.6750, 6.6053};
    for (int i=0;i<2;i++){double ta=r[2*i]*K, tb=r[2*i+1]*K; h->a[i]=(1-ta)/(1+ta); h->b[i]=(1-tb)/(1+tb);}
}
static inline double hilb_env2(Hilb *h, double x) {
    double va=x, vb=x;
    for (int i=0;i<2;i++){
        double ca=h->a[i], ya=h->xa1[i]+ca*(h->ya1[i]-va); h->xa1[i]=va; h->ya1[i]=ya; va=ya;
        double cb=h->b[i], yb=h->xb1[i]+cb*(h->yb1[i]-vb); h->xb1[i]=vb; h->yb1[i]=yb; vb=yb;
    }
    return 0.5*(va*va + vb*vb);
}

static inline double gain_db_bsp3(double lvl_db, double T, double slope, double g_max_abs, int is_up) {
    const double STEP = 100.0 / 43.0;
    double pos = (lvl_db + 100.0) / STEP;
    if (pos < 0.0) pos = 0.0; if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos); double t = pos - k, om = 1.0 - t;
    double ws[4] = { om*om*om/6.0, (3*t*t*t-6*t*t+4)/6.0, (-3*t*t*t+3*t*t+3*t+1)/6.0, t*t*t/6.0 };
    double acc = 0.0;
    for (int j=0;j<4;j++){
        int idx=k+j-1; if(idx<0) idx=0; if(idx>43) idx=43;
        double L = -100.0 + idx*STEP;
        double raw = is_up ? (slope*(T - L)) : (slope*(L - T));
        if(raw<0) raw=0; if(raw>g_max_abs) raw=g_max_abs;
        acc += ws[j]*raw;
    }
    return is_up ? acc : -acc;
}

static vDSP_biquadm_Setup make_lpg_Q(double Q) {
    double K = tan(PId*20.0/48000.0), d = 1+K/Q+K*K;
    float b0 = (float)(K*K/d);
    double cl[5] = {b0, 2.0f*b0, b0, (float)(2*(K*K-1)/d), (float)((1-K/Q+K*K)/d)};
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512]; for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(s,in,1,out,1,512);}
    return s;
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

static double eval_15_Q(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                        double f0, double Q, double g_max, double ratio, double thresh,
                        double att, double rel, int ar, double lpg_Q, size_t st) {
    const double fs = 48000.0;
    Bq bp_sc, bp_L, bp_R; bq_bp(&bp_sc,f0,Q,fs); bq_bp(&bp_L,f0,Q,fs); bq_bp(&bp_R,f0,Q,fs);
    Hilb hb; hilb_init(&hb, f0, fs);
    vDSP_biquadm_Setup lpg = make_lpg_Q(lpg_Q);
    double slope = 1.0 - 1.0/ratio, max_cut = fabs(g_max);
    double dt = 512.0/fs, aa = (att>0)?exp(-dt/(att*1e-3)):0, a_r = (rel>0)?exp(-dt/(rel*1e-3)):0;
    double env = 0; float cur_gt = 1.0f, gin[512], gout[512];
    double se=0, sr=0;
    for (size_t pos=0;pos<N;pos+=512) {
        size_t m=(pos+512<=N)?512:(N-pos);
        if (ar) {
            double acc=0; for(size_t k=0;k<m;k++){double sc=bq_step(&bp_sc,(double)inL[pos+k]+inR[pos+k]); acc+=sc*sc;}
            double rms=sqrt(acc/(double)m); env=(rms>env)?(aa*env+(1-aa)*rms):(a_r*env+(1-a_r)*rms);
            float gt=(float)pow(10.0,gain_db_bsp3(20*log10(env+1e-30)-3.010299956639812,thresh,slope,max_cut,0)/20.0);
            for(size_t k=0;k<m;k++) gin[k]=gt;
        } else {
            for(size_t k=0;k<m;k++){
                size_t i=pos+k; double e2=hilb_env2(&hb, bq_step(&bp_sc,(double)inL[i]+inR[i]));
                if((i&15)==0) cur_gt=(float)pow(10.0,gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812,thresh,slope,max_cut,0)/20.0);
                gin[k]=cur_gt;
            }
        }
        const float *in[1]={gin}; float *out[1]={gout}; vDSP_biquadm(lpg,in,1,out,1,(vDSP_Length)m);
        for(size_t k=0;k<m;k++){
            size_t i=pos+k; double gl=gout[k];
            double yL=inL[i]+(gl-1)*bq_step(&bp_L,inL[i]), yR=inR[i]+(gl-1)*bq_step(&bp_R,inR[i]);
            if(i>=st){double eL=yL-refL[i], eR=yR-refR[i]; se+=eL*eL+eR*eR; sr+=(double)refL[i]*refL[i]+(double)refR[i]*refR[i];}
        }
    }
    vDSP_biquadm_DestroySetup(lpg);
    return 10.0*log10((sr+1e-30)/(se+1e-30));
}

int main(void) {
    const size_t N = 613134;
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *in1L=malloc(N*4),*in1R=malloc(N*4),*hpL=malloc(N*4),*hpR=malloc(N*4),*ref1L=malloc(N*4),*ref1R=malloc(N*4);
    float *in2L=malloc(N*4),*in2R=malloc(N*4),*r3L=malloc(N*4),*r3R=malloc(N*4),*r0L=malloc(N*4),*r0R=malloc(N*4),*r13L=malloc(N*4),*r13R=malloc(N*4);
    char p[512];
    snprintf(p,sizeof(p),"%s/02_VirtBass.f32",cap100); load_f32_stereo(p,in1L,in1R,N);
    snprintf(p,sizeof(p),"%s/03_Tone1.f32",cap100); load_f32_stereo(p,ref1L,ref1R,N);
    run_hp3_90(in1L,in1R,hpL,hpR,N);
    snprintf(p,sizeof(p),"%s/04_XTC.f32",cap100); load_f32_stereo(p,in2L,in2R,N);
    snprintf(p,sizeof(p),"%s/tone2_s3_v100_ref.f32",dir); load_f32_stereo(p,r3L,r3R,N);
    snprintf(p,sizeof(p),"%s/tone2_s0_v100_ref.f32",dir); load_f32_stereo(p,r0L,r0R,N);
    snprintf(p,sizeof(p),"%s/tone2_s13_v100_ref.f32",dir); load_f32_stereo(p,r13L,r13R,N);

    printf("   Q    | sum |  Tone1 |  T2_S3 |  T2_S0 | T2_S13\n");
    for (int iq = 640; iq <= 656; iq++) {
        double Q = iq * 0.001;
        double K = tan(PId*20.0/48000.0), d = 1+K/Q+K*K;
        float a1 = (float)(2*(K*K-1)/d), a2 = (float)((1-K/Q+K*K)/d);
        double ksum = (1.0 + (double)a1 + (double)a2)*16777216.0;
        double s1 = eval_15_Q(hpL,hpR,ref1L,ref1R,N,574.765076,1.6,-6.0,2.0,-25.748337,100,200,1,Q,0);
        double s3 = eval_15_Q(in2L,in2R,r3L,r3R,N,120.133049,2.0,-6.0,3.0,-22.979313,20,100,1,Q,4096);
        double s0 = eval_15_Q(in2L,in2R,r0L,r0R,N,1910.005615,1.6,-2.0,2.0,-23.678249,0,0,0,Q,4096);
        double s13= eval_15_Q(in2L,in2R,r13L,r13R,N,610.572144,2.0,-2.0,2.0,-20.000000,0,0,0,Q,4096);
        printf(" %.4f | %3.0f | %6.2f | %6.2f | %6.2f | %6.2f\n", Q, ksum, s1, s3, s0, s13);
    }
    return 0;
}
