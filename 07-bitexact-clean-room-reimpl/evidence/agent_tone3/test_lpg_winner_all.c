/* Test the exact 1-ULP lp_g winner (b0=1.70999374e-6, a1=-1.995981812, a2=0.995988607)
 * vs Q=0.651 and Q=0.642, PLUS exact 44-knot [-100,0] dB (step=100/43) Cubic B-Spline LUT,
 * PLUS hop_ph=0 vs hop_ph=15 vs 16-sample mean(env2), PLUS Slot 8 f_hilb = sqrt(20*f0) vs f0/4.5
 * across 03_Tone1 and ALL 6 05_Tone2 dynamic slots!
 */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PId = 3.14159265358979323846;

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static inline double bq_step(Bq *f, double x) {
    double y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}
static void bq_bp(Bq *f, double f0, double Q, double fs) {
    double K = tan(PId * f0 / fs), d = 1.0 + K/Q + K*K;
    f->b0 = (K/Q)/d; f->b1 = 0; f->b2 = -f->b0;
    f->a1 = 2*(K*K - 1)/d; f->a2 = (1 - K/Q + K*K)/d;
    f->z1 = f->z2 = 0;
}
static void bq_lp2(Bq *f, double fc, double Q, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K/Q + K*K;
    f->b0 = K*K/d; f->b1 = 2*f->b0; f->b2 = f->b0;
    f->a1 = 2*(K*K - 1)/d; f->a2 = (1 - K/Q + K*K)/d;
    f->z1 = f->z2 = 0;
}

typedef struct { double a[2], b[2], xa1[2], ya1[2], xb1[2], yb1[2]; } Hilb;
static void hilb_init(Hilb *h, double f_hilb, double fs) {
    memset(h, 0, sizeof(*h));
    double K = tan(PId * f_hilb / fs);
    const double r[4] = {0.1514, 0.5970, 1.6750, 6.6053};
    for (int i = 0; i < 2; i++) {
        double ta = r[2*i]*K, tb = r[2*i+1]*K;
        h->a[i] = (1-ta)/(1+ta); h->b[i] = (1-tb)/(1+tb);
    }
}
static inline double hilb_env2(Hilb *h, double x) {
    double va = x, vb = x;
    for (int i = 0; i < 2; i++) {
        double ca = h->a[i], ya = h->xa1[i] + ca*(h->ya1[i] - va);
        h->xa1[i] = va; h->ya1[i] = ya; va = ya;
        double cb = h->b[i], yb = h->xb1[i] + cb*(h->yb1[i] - vb);
        h->xb1[i] = vb; h->yb1[i] = yb; vb = yb;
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
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 1; if (idx < 0) idx = 0; if (idx > 43) idx = 43;
        double L = -100.0 + idx * STEP;
        double raw = is_up ? (slope*(T - L)) : (slope*(L - T));
        if (raw < 0.0) raw = 0.0; if (raw > g_max_abs) raw = g_max_abs;
        acc += ws[j] * raw;
    }
    return is_up ? acc : -acc;
}

static vDSP_biquadm_Setup make_lpg(int mode) {
    double cl[5];
    if (mode == 0) { /* Exact 1-ULP 30-pt winner (tot=0.005161, 4x 0-ULP hits!) */
        float b0 = 1.7099937395e-6f;
        cl[0] = (double)b0; cl[1] = (double)(2.0f*b0); cl[2] = (double)b0;
        cl[3] = (double)(-1.995981812f); cl[4] = (double)(0.995988607f);
    } else if (mode == 1) { /* Q = 0.651 */
        double K = tan(PId*20.0/48000.0), Q = 0.651, d = 1+K/Q+K*K;
        float b0 = (float)(K*K/d);
        cl[0]=b0; cl[1]=2.0f*b0; cl[2]=b0; cl[3]=(float)(2*(K*K-1)/d); cl[4]=(float)((1-K/Q+K*K)/d);
    } else if (mode == 2) { /* Q = 0.642 */
        double K = tan(PId*20.0/48000.0), Q = 0.642, d = 1+K/Q+K*K;
        float b0 = (float)(K*K/d);
        cl[0]=b0; cl[1]=2.0f*b0; cl[2]=b0; cl[3]=(float)(2*(K*K-1)/d); cl[4]=(float)((1-K/Q+K*K)/d);
    } else { /* Ideal float64 (zero quantization bias — check how much quantization hurts/helps!) */
        double K = tan(PId*20.0/48000.0), Q = 0.651326, d = 1+K/Q+K*K;
        cl[0]=K*K/d; cl[1]=2*cl[0]; cl[2]=cl[0]; cl[3]=2*(K*K-1)/d; cl[4]=(1-K/Q+K*K)/d;
    }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(cl, 1, 1);
    float wi[512], wo[512]; for (int i=0;i<512;i++) wi[i]=1.0f;
    for (int b=0;b<48;b++){const float *in[1]={wi}; float *out[1]={wo}; vDSP_biquadm(s,in,1,out,1,512);}
    return s;
}

static void load_f32_stereo(const char *path, float *L, float *R, size_t n) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    float *buf = malloc(2*n*4); fread(buf, 4, 2*n, f); fclose(f);
    for (size_t i = 0; i < n; i++) { L[i] = buf[2*i]; R[i] = buf[2*i+1]; }
    free(buf);
}

static void run_hp3_90(const float *inL, const float *inR, float *outL, float *outR, size_t N) {
    float PIf = 3.14159265358979323846f, w0 = 2.0f*PIf*90.0f/48000.0f, cw = cosf(w0), sw = sinf(w0);
    float sp = (float)sin(PId/6.0), a2 = fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1 = -(1.0f+a2)*cw;
    float b0 = ((1.0f-a1)+a2)*0.25f, cot_w = (float)(1.0/tan((double)PIf*90.0/48000.0));
    float a1_1 = (1.0f-cot_w)/(1.0f+cot_w), b0_1 = (1.0f-a1_1)*0.5f;
    double c[20] = {b0,-2*b0,b0,a1,a2, b0,-2*b0,b0,a1,a2, b0_1,-b0_1,0,a1_1,0, b0_1,-b0_1,0,a1_1,0};
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c, 2, 2);
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        const float *in[2]={inL+pos,inR+pos}; float *out[2]={outL+pos,outR+pos};
        vDSP_biquadm(s, in, 1, out, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(s);
}

static double eval_15(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                      double f0, double Q, double g_max, double ratio, double thresh,
                      double att_ms, double rel_ms, int ar_en, int lpg_m, int hop_mode, size_t start_eval, double *mx_o) {
    const double fs = 48000.0;
    Bq bp_sc, bp_L, bp_R;
    bq_bp(&bp_sc, f0, Q, fs); bq_bp(&bp_L, f0, Q, fs); bq_bp(&bp_R, f0, Q, fs);
    Hilb hb; hilb_init(&hb, f0, fs);
    vDSP_biquadm_Setup lpg = make_lpg(lpg_m);
    double slope = 1.0 - 1.0/ratio, max_cut = fabs(g_max);
    double dt = 512.0/fs, a_att = (att_ms>0)?exp(-dt/(att_ms*1e-3)):0, a_rel = (rel_ms>0)?exp(-dt/(rel_ms*1e-3)):0;
    double env = 0.0, acc16 = 0.0;
    float cur_gt = 1.0f, gin[512], gout[512];
    double se=0, sr=0, mx=0;
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        if (ar_en) {
            double acc=0;
            for (size_t k=0;k<m;k++) { double sc = bq_step(&bp_sc, (double)inL[pos+k]+inR[pos+k]); acc += sc*sc; }
            double rms = sqrt(acc/(double)m);
            env = (rms > env) ? (a_att*env + (1-a_att)*rms) : (a_rel*env + (1-a_rel)*rms);
            double lvl = 20.0*log10(env+1e-30) - 3.010299956639812;
            float gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut, 0)/20.0);
            for (size_t k=0;k<m;k++) gin[k] = gt;
        } else {
            for (size_t k=0;k<m;k++) {
                size_t i = pos + k;
                double sc = bq_step(&bp_sc, (double)inL[i]+inR[i]);
                double env2 = hilb_env2(&hb, sc);
                if (hop_mode == 0) { /* (i & 15) == 0 */
                    if ((i & 15) == 0) {
                        double lvl = 10.0*log10(env2+1e-30) - 3.010299956639812;
                        cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut, 0)/20.0);
                    }
                } else if (hop_mode == 1) { /* (i & 15) == 15 */
                    if ((i & 15) == 15) {
                        double lvl = 10.0*log10(env2+1e-30) - 3.010299956639812;
                        cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut, 0)/20.0);
                    }
                } else { /* 16-sample mean(env2) updated at (i & 15) == 15 */
                    acc16 += env2;
                    if ((i & 15) == 15) {
                        double lvl = 10.0*log10(acc16/16.0 + 1e-30) - 3.010299956639812;
                        acc16 = 0;
                        cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, max_cut, 0)/20.0);
                    }
                }
                gin[k] = cur_gt;
            }
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k=0;k<m;k++) {
            size_t i = pos + k; double gl = gout[k];
            double yL = inL[i] + (gl-1)*bq_step(&bp_L, inL[i]);
            double yR = inR[i] + (gl-1)*bq_step(&bp_R, inR[i]);
            if (i >= start_eval) {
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

static double eval_17(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                      double f0, double g_max, double ratio, double thresh,
                      int lpg_m, int hop_mode, double f_hilb, double *mx_o) {
    const double fs = 48000.0;
    Bq sc_lp; bq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    Hilb hb; hilb_init(&hb, f_hilb, fs);
    vDSP_biquadm_Setup lpg = make_lpg(lpg_m);
    double G_max_lin = pow(10.0, g_max/20.0), K = 2.0*PId*f0/fs;
    double kp_old = K/G_max_lin, kp_new = kp_old, zLo=0, zRo=0, zLn=0, zRn=0;
    int xf_len = 961, xf_pos = xf_len; double inv_xf = 1.0/960.0;
    double g_ring[1024], g_sum=0; int g_idx=0, g_cnt=0;
    double slope = 1.0 - 1.0/ratio, acc16=0;
    float cur_gt = (float)G_max_lin, gin[512], gout[512];
    double se=0, sr=0, mx=0;
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        for (size_t k=0;k<m;k++) {
            size_t i = pos + k;
            double sc = bq_step(&sc_lp, (double)inL[i]+inR[i]);
            double env2 = hilb_env2(&hb, sc);
            if (hop_mode == 0) {
                if ((i & 15) == 0) {
                    double lvl = 10.0*log10(env2+1e-30) - 3.010299956639812;
                    cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, g_max, 1)/20.0);
                }
            } else if (hop_mode == 1) {
                if ((i & 15) == 15) {
                    double lvl = 10.0*log10(env2+1e-30) - 3.010299956639812;
                    cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, g_max, 1)/20.0);
                }
            } else {
                acc16 += env2;
                if ((i & 15) == 15) {
                    double lvl = 10.0*log10(acc16/16.0+1e-30) - 3.010299956639812; acc16 = 0;
                    cur_gt = (float)pow(10.0, gain_db_bsp3(lvl, thresh, slope, g_max, 1)/20.0);
                }
            }
            gin[k] = cur_gt;
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k=0;k<m;k++) {
            double gv = gout[k]; if (gv<0.2) gv=0.2;
            if (g_cnt<1024) { g_ring[g_idx]=gv; g_sum+=gv; g_cnt++; }
            else { g_sum += gv - g_ring[g_idx]; g_ring[g_idx]=gv; }
            g_idx = (g_idx+1)&1023;
        }
        if (xf_pos >= xf_len) {
            double g_box = g_sum/(double)g_cnt; if (g_box<0.2) g_box=0.2;
            kp_new = K/g_box; if (pos == 0) kp_old = kp_new;
            zLn = zLo; zRn = zRo; xf_pos = 0;
        }
        double pb0o=kp_old/(1+kp_old), pa1o=(kp_old-1)/(1+kp_old);
        double pb0n=kp_new/(1+kp_new), pa1n=(kp_new-1)/(1+kp_new);
        for (size_t k=0;k<m;k++) {
            size_t i = pos + k; double G = gout[k]; if (G<0.2) G=0.2;
            double xL=inL[i], xR=inR[i];
            double lpLo=pb0o*xL+zLo; zLo=pb0o*xL-pa1o*lpLo;
            double lpRo=pb0o*xR+zRo; zRo=pb0o*xR-pa1o*lpRo;
            double lpL=lpLo, lpR=lpRo;
            if (xf_pos < xf_len) {
                double lpLn=pb0n*xL+zLn; zLn=pb0n*xL-pa1n*lpLn;
                double lpRn=pb0n*xR+zRn; zRn=pb0n*xR-pa1n*lpRn;
                double u = (xf_pos<960) ? (xf_pos*inv_xf) : 1.0;
                double w = u*u;
                lpL = (1-w)*lpLo + w*lpLn; lpR = (1-w)*lpRo + w*lpRn;
                if (++xf_pos >= xf_len) { kp_old=kp_new; zLo=zLn; zRo=zRn; pb0o=pb0n; pa1o=pa1n; }
            }
            if (i >= 4096) {
                double eL = (xL+(G-1)*lpL)-refL[i], eR = (xR+(G-1)*lpR)-refR[i];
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
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    const char *cap025 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *in1L=malloc(N*4), *in1R=malloc(N*4), *hpL=malloc(N*4), *hpR=malloc(N*4), *ref1L=malloc(N*4), *ref1R=malloc(N*4);
    float *in2L=malloc(N*4), *in2R=malloc(N*4), *in25L=malloc(N*4), *in25R=malloc(N*4);
    float *rL=malloc(N*4), *rR=malloc(N*4);
    char p[512];
    snprintf(p,sizeof(p),"%s/02_VirtBass.f32",cap100); load_f32_stereo(p,in1L,in1R,N);
    snprintf(p,sizeof(p),"%s/03_Tone1.f32",   cap100); load_f32_stereo(p,ref1L,ref1R,N);
    run_hp3_90(in1L,in1R,hpL,hpR,N);
    snprintf(p,sizeof(p),"%s/04_XTC.f32",cap100); load_f32_stereo(p,in2L,in2R,N);
    snprintf(p,sizeof(p),"%s/04_XTC.f32",cap025); load_f32_stereo(p,in25L,in25R,N);

    double t25 = 0.25/0.44221925735473633;
    double f25 = 400.0*pow(374.1657409667969/400.0, t25), g25 = 18.0 + t25*(8.0-18.0);

    printf("%-22s | %-11s | %-11s | %-11s | %-11s | %-11s\n",
           "Slot", "WIN_1ULP", "Q651", "Q642", "WIN+ph15", "WIN+mean16");
    struct { const char *n; const char *ref; double f0, Q, g, R, T, att, rel; int ar; } sl[5] = {
        {"T2 S0 (1910,noAR)", "tone2_s0_v100_ref.f32",  1910.005615, 1.6, -2.0,      2.0, -23.678249,   0,   0, 0},
        {"T2 S2 ( 948,noAR)", "tone2_s2_v100_ref.f32",   948.349976, 2.0, -2.588620, 2.0, -17.072243,   0,   0, 0},
        {"T2 S3 ( 120,AR=1)", "tone2_s3_v100_ref.f32",   120.133049, 2.0, -6.0,      3.0, -22.979313,  20, 100, 1},
        {"T2 S10( 207,noAR)", "tone2_s10_ref.f32",       206.547302, 3.0, -2.558960, 2.5, -27.771044,   0,   0, 0},
        {"T2 S13( 611,noAR)", "tone2_s13_v100_ref.f32",  610.572144, 2.0, -2.0,      2.0, -20.000000,   0,   0, 0},
    };
    for (int i = 0; i < 5; i++) {
        snprintf(p,sizeof(p),"%s/%s",dir,sl[i].ref); load_f32_stereo(p,rL,rR,N);
        double m, a = eval_15(in2L,in2R,rL,rR,N,sl[i].f0,sl[i].Q,sl[i].g,sl[i].R,sl[i].T,sl[i].att,sl[i].rel,sl[i].ar,0,0,4096,&m);
        double b = eval_15(in2L,in2R,rL,rR,N,sl[i].f0,sl[i].Q,sl[i].g,sl[i].R,sl[i].T,sl[i].att,sl[i].rel,sl[i].ar,1,0,4096,&m);
        double c = eval_15(in2L,in2R,rL,rR,N,sl[i].f0,sl[i].Q,sl[i].g,sl[i].R,sl[i].T,sl[i].att,sl[i].rel,sl[i].ar,2,0,4096,&m);
        double d = eval_15(in2L,in2R,rL,rR,N,sl[i].f0,sl[i].Q,sl[i].g,sl[i].R,sl[i].T,sl[i].att,sl[i].rel,sl[i].ar,0,1,4096,&m);
        double e = eval_15(in2L,in2R,rL,rR,N,sl[i].f0,sl[i].Q,sl[i].g,sl[i].R,sl[i].T,sl[i].att,sl[i].rel,sl[i].ar,0,2,4096,&m);
        printf("%-22s | %7.2f dB  | %7.2f dB  | %7.2f dB  | %7.2f dB  | %7.2f dB\n", sl[i].n, a, b, c, d, e);
    }
    /* 03_Tone1 */
    {
        double m;
        double a = eval_15(hpL,hpR,ref1L,ref1R,N,574.765076,1.6,-6.0,2.0,-25.748337,100,200,1,0,0,0,&m);
        double b = eval_15(hpL,hpR,ref1L,ref1R,N,574.765076,1.6,-6.0,2.0,-25.748337,100,200,1,1,0,0,&m);
        double c = eval_15(hpL,hpR,ref1L,ref1R,N,574.765076,1.6,-6.0,2.0,-25.748337,100,200,1,2,0,0,&m);
        printf("%-22s | %7.2f dB  | %7.2f dB  | %7.2f dB  |     ---     |     ---\n", "03_Tone1 (full)", a, b, c);
    }
    /* Slot 8 v025 & v100 (both sqrt(20*f0) and f0/4.5!) */
    snprintf(p,sizeof(p),"%s/tone2_s8_v025_ref.f32",dir); load_f32_stereo(p,rL,rR,N);
    {
        double m;
        double a = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,0,0,sqrt(20*f25),&m);
        double b = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,1,0,sqrt(20*f25),&m);
        double c = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,2,0,sqrt(20*f25),&m);
        double d = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,0,1,sqrt(20*f25),&m);
        double e = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,0,2,sqrt(20*f25),&m);
        printf("%-22s | %7.2f dB  | %7.2f dB  | %7.2f dB  | %7.2f dB  | %7.2f dB\n", "T2 S8 v025 (sqrt20f)", a, b, c, d, e);
        double a2 = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,0,0,f25/4.5,&m);
        double b2 = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,1,0,f25/4.5,&m);
        double d2 = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,0,1,f25/4.5,&m);
        double e2 = eval_17(in25L,in25R,rL,rR,N,f25,g25,2.5,-14.695173263549805,0,2,f25/4.5,&m);
        printf("%-22s | %7.2f dB  | %7.2f dB  |     ---     | %7.2f dB  | %7.2f dB\n", "T2 S8 v025 (f0/4.5)", a2, b2, d2, e2);
    }
    snprintf(p,sizeof(p),"%s/tone2_s8_v100_ref.f32",dir); load_f32_stereo(p,rL,rR,N);
    {
        double m;
        double a = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,0,0,sqrt(20*360.0),&m);
        double b = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,1,0,sqrt(20*360.0),&m);
        double c = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,2,0,sqrt(20*360.0),&m);
        double d = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,0,1,sqrt(20*360.0),&m);
        double e = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,0,2,sqrt(20*360.0),&m);
        printf("%-22s | %7.2f dB  | %7.2f dB  | %7.2f dB  | %7.2f dB  | %7.2f dB\n", "T2 S8 v100 (sqrt20f)", a, b, c, d, e);
        double a2 = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,0,0,360.0/4.5,&m);
        double b2 = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,1,0,360.0/4.5,&m);
        double d2 = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,0,1,360.0/4.5,&m);
        double e2 = eval_17(in2L,in2R,rL,rR,N,360.0,3.5,2.5,-14.695173263549805,0,2,360.0/4.5,&m);
        printf("%-22s | %7.2f dB  | %7.2f dB  |     ---     | %7.2f dB  | %7.2f dB\n", "T2 S8 v100 (f0/4.5)", a2, b2, d2, e2);
    }
    return 0;
}
