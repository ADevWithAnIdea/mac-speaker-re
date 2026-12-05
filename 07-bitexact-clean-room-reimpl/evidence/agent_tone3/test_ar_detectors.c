/* TEST THE JENSEN'S INEQUALITY HYPOTHESIS ON 03_Tone1 & Tone2 Slot 3!
 * On a pure sine wave, RMS == mean(sqrt(hilb_env2)) == mean(|sc|)*pi/(2*sqrt(2)) == sqrt(mean(hilb_env2)).
 * On a transient block (like blk 818!), mean(sqrt(hilb_env2)) and mean(|sc|) are LOWER than RMS!
 * Let's test ALL 10 block-level detectors on FULL 03_Tone1 (all 5 tracks!) and Tone2 Slot 3!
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

static double test_det(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                       double f0, double Q, double g_max, double ratio, double thresh,
                       double att_ms, double rel_ms, int det_mode, int lpg_mode, size_t st, double *mx_o) {
    const double fs = 48000.0;
    Bq bp_sc, bp_L, bp_R; bq_bp(&bp_sc,f0,Q,fs); bq_bp(&bp_L,f0,Q,fs); bq_bp(&bp_R,f0,Q,fs);
    Hilb hb; hilb_init(&hb, f0, fs);
    double cl[5];
    if (lpg_mode == 0) { /* Q=0.642 */
        double K=tan(PId*20.0/fs), Ql=0.642, d=1+K/Ql+K*K; float b0=(float)(K*K/d);
        cl[0]=b0; cl[1]=2*b0; cl[2]=b0; cl[3]=(float)(2*(K*K-1)/d); cl[4]=(float)((1-K/Ql+K*K)/d);
    } else if (lpg_mode == 1) { /* Q=0.651 */
        double K=tan(PId*20.0/fs), Ql=0.651, d=1+K/Ql+K*K; float b0=(float)(K*K/d);
        cl[0]=b0; cl[1]=2*b0; cl[2]=b0; cl[3]=(float)(2*(K*K-1)/d); cl[4]=(float)((1-K/Ql+K*K)/d);
    } else { /* WIN_1ULP */
        float b0 = 1.7099937395e-6f;
        cl[0]=b0; cl[1]=2*b0; cl[2]=b0; cl[3]=-1.995981812f; cl[4]=0.995988607f;
    }
    vDSP_biquadm_Setup lpg = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512]; for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(lpg,in,1,out,1,512);}

    double slope = 1.0 - 1.0/ratio, max_cut = fabs(g_max);
    double env = 0.0, env2_ar = 0.0;
    float gin[512], gout[512];
    double se=0, sr=0, mx=0;

    for (size_t pos=0; pos<N; pos+=512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        double dt = (double)m / fs;
        double aa = exp(-dt / (att_ms*1e-3)), ar = exp(-dt / (rel_ms*1e-3));
        double aa1 = exp(-(1.0/fs) / (att_ms*1e-3)), ar1 = exp(-(1.0/fs) / (rel_ms*1e-3));
        double aa16 = exp(-(16.0/fs) / (att_ms*1e-3)), ar16 = exp(-(16.0/fs) / (rel_ms*1e-3));

        if (det_mode <= 5) {
            double s_sq = 0, s_h1 = 0, s_h2 = 0, s_abs = 0, h_end = 0, h_mid = 0;
            for (size_t k=0;k<m;k++) {
                double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]);
                double e2 = hilb_env2(&hb, sc);
                s_sq  += sc * sc;
                s_h1  += sqrt(e2);
                s_h2  += e2;
                s_abs += fabs(sc);
                if (k == m - 1) h_end = sqrt(e2);
                if (k == 0)     h_mid = sqrt(e2);
            }
            double val = 0;
            if      (det_mode == 0) val = sqrt(s_sq / (double)m);               /* Block RMS */
            else if (det_mode == 1) val = s_h1 / (double)m;                     /* Block mean(sqrt(hilb_env2))! */
            else if (det_mode == 2) val = sqrt(s_h2 / (double)m);               /* Block sqrt(mean(hilb_env2))! */
            else if (det_mode == 3) val = (s_abs / (double)m) * (PId / (2.0*sqrt(2.0))); /* Block mean(|sc|) */
            else if (det_mode == 4) val = h_end;                                /* Hilbert sampled at end of block */
            else                    val = h_mid;                                /* Hilbert sampled at start of block */
            env = (val > env) ? (aa*env + (1-aa)*val) : (ar*env + (1-ar)*val);
            double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut)/20.0);
            for (size_t k=0;k<m;k++) gin[k] = gt;
        } else if (det_mode == 6) {
            /* Sample-rate Hilbert + 16-sample hop AR (att_ms, rel_ms)! */
            float cur_gt = 1.0f;
            for (size_t k=0;k<m;k++) {
                size_t i = pos + k;
                double sc = bq_step(&bp_sc, (double)inL[i]+inR[i]);
                double e = sqrt(hilb_env2(&hb, sc));
                if ((i & 15) == 0) {
                    env = (e > env) ? (aa16*env + (1-aa16)*e) : (ar16*env + (1-ar16)*e);
                    double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
                    cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut)/20.0);
                }
                gin[k] = cur_gt;
            }
        } else if (det_mode == 7) {
            /* Sample-rate Hilbert + sample-rate AR + 16-sample hop LUT! */
            float cur_gt = 1.0f;
            for (size_t k=0;k<m;k++) {
                size_t i = pos + k;
                double sc = bq_step(&bp_sc, (double)inL[i]+inR[i]);
                double e = sqrt(hilb_env2(&hb, sc));
                env = (e > env) ? (aa1*env + (1-aa1)*e) : (ar1*env + (1-ar1)*e);
                if ((i & 15) == 0) {
                    double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
                    cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut)/20.0);
                }
                gin[k] = cur_gt;
            }
        } else if (det_mode == 8) {
            /* Block-RMS, AR on env^2 (power) with exp(-dt/tau)! */
            double s_sq = 0;
            for (size_t k=0;k<m;k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); s_sq += sc*sc; }
            double pwr = s_sq / (double)m;
            env2_ar = (pwr > env2_ar) ? (aa*env2_ar + (1-aa)*pwr) : (ar*env2_ar + (1-ar)*pwr);
            double lvl = 10.0*log10(env2_ar + 1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut)/20.0);
            for (size_t k=0;k<m;k++) gin[k] = gt;
        } else {
            /* Block-rate AR on 16-sample hop mean(sqrt(hilb_env2))! (only 32 samples averaged!) */
            double s_h = 0; int cnt = 0;
            for (size_t k=0;k<m;k++) {
                double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]);
                double e2 = hilb_env2(&hb, sc);
                if ((k & 15) == 0) { s_h += sqrt(e2); cnt++; }
            }
            double val = s_h / (double)cnt;
            env = (val > env) ? (aa*env + (1-aa)*val) : (ar*env + (1-ar)*val);
            double lvl = 20.0*log10(env + 1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut)/20.0);
            for (size_t k=0;k<m;k++) gin[k] = gt;
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k=0;k<m;k++) {
            size_t i = pos + k; double gl = gout[k];
            double yL = inL[i] + (gl-1)*bq_step(&bp_L, inL[i]);
            double yR = inR[i] + (gl-1)*bq_step(&bp_R, inR[i]);
            if (i >= st) {
                double eL = yL-refL[i], eR = yR-refR[i];
                se += eL*eL + eR*eR; sr += (double)refL[i]*refL[i] + (double)refR[i]*refR[i];
                if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
            }
        }
    }
    vDSP_biquadm_DestroySetup(lpg);
    if (mx_o) *mx_o = mx;
    return 10.0*log10((sr+1e-30)/(se+1e-30));
}

int main(void) {
    const size_t N = 613134;
    const char *cap = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *in1L=malloc(N*4),*in1R=malloc(N*4),*hpL=malloc(N*4),*hpR=malloc(N*4),*ref1L=malloc(N*4),*ref1R=malloc(N*4);
    float *in2L=malloc(N*4),*in2R=malloc(N*4),*ref3L=malloc(N*4),*ref3R=malloc(N*4);
    char p[512];
    snprintf(p,sizeof(p),"%s/02_VirtBass.f32",cap); load_f32_stereo(p,in1L,in1R,N);
    snprintf(p,sizeof(p),"%s/03_Tone1.f32",cap); load_f32_stereo(p,ref1L,ref1R,N);
    run_hp3_90(in1L,in1R,hpL,hpR,N);
    snprintf(p,sizeof(p),"%s/04_XTC.f32",cap); load_f32_stereo(p,in2L,in2R,N);
    snprintf(p,sizeof(p),"%s/tone2_s3_v100_ref.f32",dir); load_f32_stereo(p,ref3L,ref3R,N);

    const char *dnames[10] = {
        "0: Block RMS sqrt(mean(sc^2))",
        "1: Block mean(sqrt(hilb_env2))",
        "2: Block sqrt(mean(hilb_env2))",
        "3: Block mean(|sc|)*pi/(2sqrt2)",
        "4: Hilbert @ block end (k=511)",
        "5: Hilbert @ block start (k=0)",
        "6: 16-samp hop Hilbert + hop16 AR",
        "7: Sample-rate Hilbert + SR AR",
        "8: Block RMS power-domain AR",
        "9: Block mean(hilb @ k&15==0)"
    };
    printf("%-35s | Q642 Tone1  T2_S3  | Q651 Tone1  T2_S3  | WIN  Tone1  T2_S3\n", "Detector (with 44-knot BSP3)");
    for (int d = 0; d < 10; d++) {
        double m;
        double a1 = test_det(hpL,hpR,ref1L,ref1R,N,574.765076,1.6,-6.0,2.0,-25.748337,100,200,d,0,0,&m);
        double a3 = test_det(in2L,in2R,ref3L,ref3R,N,120.133049,2.0,-6.0,3.0,-22.979313,20,100,d,0,4096,&m);
        double b1 = test_det(hpL,hpR,ref1L,ref1R,N,574.765076,1.6,-6.0,2.0,-25.748337,100,200,d,1,0,&m);
        double b3 = test_det(in2L,in2R,ref3L,ref3R,N,120.133049,2.0,-6.0,3.0,-22.979313,20,100,d,1,4096,&m);
        double c1 = test_det(hpL,hpR,ref1L,ref1R,N,574.765076,1.6,-6.0,2.0,-25.748337,100,200,d,2,0,&m);
        double c3 = test_det(in2L,in2R,ref3L,ref3R,N,120.133049,2.0,-6.0,3.0,-22.979313,20,100,d,2,4096,&m);
        printf("%-35s | %6.2f %6.2f | %6.2f %6.2f | %6.2f %6.2f\n", dnames[d], a1, a3, b1, b3, c1, c3);
    }
    return 0;
}
