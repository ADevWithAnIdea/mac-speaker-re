/* 2D (c_att, c_rel) scan on 03_Tone1 & Tone2 Slot 3 with exact 44-knot BSP3 LUT!
 * Also checks exact att_ms/rel_ms definitions:
 *   - dt = 512/fs vs (512/fs) with 1-sample?
 *   - exp(-dt / (c * tau)) with independent c_att, c_rel
 *   - 2-pole or non-zero init or exact float32 expf / sqrtf / vDSP_svesq!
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

static double eval_fast(const double *rms_blk, int nblk, const float *bpL, const float *bpR,
                        const float *inL, const float *inR, const float *refL, const float *refR,
                        size_t N, size_t st, double T, double slope, double max_cut,
                        double att_ms, double rel_ms, double c_att, double c_rel, int lpg_m, double *mx_o) {
    const double fs = 48000.0;
    double cl[5];
    if (lpg_m == 0) {
        double K=tan(PId*20.0/fs), Ql=0.642, d=1+K/Ql+K*K; float b0=(float)(K*K/d);
        cl[0]=b0; cl[1]=2*b0; cl[2]=b0; cl[3]=(float)(2*(K*K-1)/d); cl[4]=(float)((1-K/Ql+K*K)/d);
    } else {
        float b0 = 1.7099937395e-6f;
        cl[0]=b0; cl[1]=2*b0; cl[2]=b0; cl[3]=-1.995981812f; cl[4]=0.995988607f;
    }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(cl, 1, 1);
    static float wi[512], wo[512], gin[512];
    for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(s,in,1,out,1,512);}

    double dt = 512.0/fs;
    double aa = exp(-dt / (c_att * att_ms * 1e-3));
    double ar = exp(-dt / (c_rel * rel_ms * 1e-3));
    double env = 0.0, se=0, sr=0, mx=0;
    for (int bi = 0; bi < nblk; bi++) {
        size_t pos = (size_t)bi * 512;
        size_t m = (pos + 512 <= N) ? 512 : (N - pos);
        double r = rms_blk[bi];
        env = (r > env) ? (aa*env + (1-aa)*r) : (ar*env + (1-ar)*r);
        double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
        float gt = (float)pow(10.0, gain_db_bsp3(lvl, T, slope, max_cut)/20.0);
        for (size_t k=0;k<m;k++) gin[k] = gt;
        const float *in[1]={gin}; float *out[1]={wo};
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
    int nblk = (int)((N + 511) / 512);
    const char *cap = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *in1L=malloc(N*4),*in1R=malloc(N*4),*hpL=malloc(N*4),*hpR=malloc(N*4),*ref1L=malloc(N*4),*ref1R=malloc(N*4);
    float *in2L=malloc(N*4),*in2R=malloc(N*4),*ref3L=malloc(N*4),*ref3R=malloc(N*4);
    float *bp1L=malloc(N*4),*bp1R=malloc(N*4),*bp3L=malloc(N*4),*bp3R=malloc(N*4);
    double *rms1=malloc(nblk*8), *rms3=malloc(nblk*8);
    char p[512];
    snprintf(p,sizeof(p),"%s/02_VirtBass.f32",cap); load_f32_stereo(p,in1L,in1R,N);
    snprintf(p,sizeof(p),"%s/03_Tone1.f32",cap); load_f32_stereo(p,ref1L,ref1R,N);
    run_hp3_90(in1L,in1R,hpL,hpR,N);
    snprintf(p,sizeof(p),"%s/04_XTC.f32",cap); load_f32_stereo(p,in2L,in2R,N);
    snprintf(p,sizeof(p),"%s/tone2_s3_v100_ref.f32",dir); load_f32_stereo(p,ref3L,ref3R,N);

    const double fs = 48000.0;
    Bq sc1, b1L, b1R; bq_bp(&sc1,574.765076,1.6,fs); bq_bp(&b1L,574.765076,1.6,fs); bq_bp(&b1R,574.765076,1.6,fs);
    Bq sc3, b3L, b3R; bq_bp(&sc3,120.133049,2.0,fs); bq_bp(&b3L,120.133049,2.0,fs); bq_bp(&b3R,120.133049,2.0,fs);
    for (int bi = 0; bi < nblk; bi++) {
        size_t pos=(size_t)bi*512, m=(pos+512<=N)?512:(N-pos);
        double a1=0, a3=0;
        for (size_t k=0;k<m;k++) {
            double s1=bq_step(&sc1,(double)hpL[pos+k]+hpR[pos+k]); a1+=s1*s1;
            bp1L[pos+k]=(float)bq_step(&b1L,hpL[pos+k]); bp1R[pos+k]=(float)bq_step(&b1R,hpR[pos+k]);
            double s3=bq_step(&sc3,(double)in2L[pos+k]+in2R[pos+k]); a3+=s3*s3;
            bp3L[pos+k]=(float)bq_step(&b3L,in2L[pos+k]); bp3R[pos+k]=(float)bq_step(&b3R,in2R[pos+k]);
        }
        rms1[bi] = sqrt(a1/(double)m); rms3[bi] = sqrt(a3/(double)m);
    }

    for (int lm = 0; lm < 2; lm++) {
        double best1=0, ba1=0, br1=0, bm1=0;
        double best3=0, ba3=0, br3=0, bm3=0;
        for (int ia = 90; ia <= 115; ia++) {
            double ca = ia * 0.01;
            for (int ir = 90; ir <= 115; ir++) {
                double cr = ir * 0.01;
                double m1, m3;
                double s1 = eval_fast(rms1,nblk,bp1L,bp1R,hpL,hpR,ref1L,ref1R,N,0,-25.748337,0.5,6.0,100,200,ca,cr,lm,&m1);
                double s3 = eval_fast(rms3,nblk,bp3L,bp3R,in2L,in2R,ref3L,ref3R,N,4096,-22.979313,2.0/3.0,6.0,20,100,ca,cr,lm,&m3);
                if (s1 > best1) { best1=s1; ba1=ca; br1=cr; bm1=m1; }
                if (s3 > best3) { best3=s3; ba3=ca; br3=cr; bm3=m3; }
            }
        }
        printf("lpg=%s | Tone1 BEST: %.2f dB (max=%.5f) @ c_att=%.2f c_rel=%.2f | T2_S3 BEST: %.2f dB (max=%.5f) @ c_att=%.2f c_rel=%.2f\n",
               lm==0?"Q642":"WIN ", best1, bm1, ba1, br1, best3, bm3, ba3, br3);
    }
    return 0;
}
