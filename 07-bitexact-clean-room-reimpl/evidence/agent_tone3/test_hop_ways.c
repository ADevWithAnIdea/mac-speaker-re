/* Test Way A (ZOH at k=0), Way B (chunk-end k=15 filled into 0..15), Way C (ph=15),
 * Way D (linear ramp prev_gt -> gt(env2[15]) across 0..15!), and Way E (ZOH at k=0..15 with 1-sample shifts)
 * across ALL 5 noAR Tone2 slots (S0, S2, S8_v025, S8_v100, S10, S13)!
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

static vDSP_biquadm_Setup make_lpg_q651(void) {
    double K = tan(PId*20.0/48000.0), Q = 0.651, d = 1+K/Q+K*K;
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

static double run_15_way(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                         double f0, double Q, double g_max, double ratio, double thresh, int way) {
    const double fs = 48000.0;
    Bq bp_sc, bp_L, bp_R; bq_bp(&bp_sc,f0,Q,fs); bq_bp(&bp_L,f0,Q,fs); bq_bp(&bp_R,f0,Q,fs);
    Hilb hb; hilb_init(&hb, f0, fs);
    vDSP_biquadm_Setup lpg = make_lpg_q651();
    double slope = 1.0 - 1.0/ratio, max_cut = fabs(g_max);
    float prev_gt = 1.0f, cur_gt = 1.0f, gin[512], gout[512];
    double se=0, sr=0;
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        if (way == 0) { /* Way A: ZOH at k=0 */
            for (size_t k=0;k<m;k++) {
                size_t i=pos+k; double e2 = hilb_env2(&hb, bq_step(&bp_sc, (double)inL[i]+inR[i]));
                if ((i&15)==0) cur_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, max_cut, 0)/20.0);
                gin[k] = cur_gt;
            }
        } else if (way == 1) { /* Way B: chunk-end k=15 filled into gin[c..c+15] (15-samp lookahead!) */
            for (size_t c = 0; c < m; c += 16) {
                size_t cm = (c+16<=m)?16:(m-c);
                double e2 = 0;
                for (size_t j=0;j<cm;j++) e2 = hilb_env2(&hb, bq_step(&bp_sc, (double)inL[pos+c+j]+inR[pos+c+j]));
                cur_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, max_cut, 0)/20.0);
                for (size_t j=0;j<cm;j++) gin[c+j] = cur_gt;
            }
        } else if (way == 2) { /* Way C: ph=15 (1-samp earlier than ph=0) */
            for (size_t k=0;k<m;k++) {
                size_t i=pos+k; double e2 = hilb_env2(&hb, bq_step(&bp_sc, (double)inL[i]+inR[i]));
                if ((i&15)==15) cur_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, max_cut, 0)/20.0);
                gin[k] = cur_gt;
            }
        } else if (way == 3) { /* Way D: linear ramp prev_gt -> gt(e2[15]) across 0..15 */
            for (size_t c = 0; c < m; c += 16) {
                size_t cm = (c+16<=m)?16:(m-c);
                double e2 = 0;
                for (size_t j=0;j<cm;j++) e2 = hilb_env2(&hb, bq_step(&bp_sc, (double)inL[pos+c+j]+inR[pos+c+j]));
                cur_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, max_cut, 0)/20.0);
                for (size_t j=0;j<cm;j++) gin[c+j] = prev_gt + (cur_gt - prev_gt) * (float)(j + 1) / (float)cm;
                prev_gt = cur_gt;
            }
        } else if (way == 4) { /* Way E: per-sample hop=1 (no ZOH!) */
            for (size_t k=0;k<m;k++) {
                size_t i=pos+k; double e2 = hilb_env2(&hb, bq_step(&bp_sc, (double)inL[i]+inR[i]));
                gin[k] = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, max_cut, 0)/20.0);
            }
        } else { /* Way F: chunk-end k=15 into NEXT chunk (1-samp delay from ph=15 -> ph=0 using e2[15] of prev chunk) */
            for (size_t c = 0; c < m; c += 16) {
                size_t cm = (c+16<=m)?16:(m-c);
                for (size_t j=0;j<cm;j++) gin[c+j] = prev_gt;
                double e2 = 0;
                for (size_t j=0;j<cm;j++) e2 = hilb_env2(&hb, bq_step(&bp_sc, (double)inL[pos+c+j]+inR[pos+c+j]));
                prev_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, max_cut, 0)/20.0);
            }
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k; double gl = gout[k];
            double yL = inL[i]+(gl-1)*bq_step(&bp_L,inL[i]), yR = inR[i]+(gl-1)*bq_step(&bp_R,inR[i]);
            if (i>=4096){double eL=yL-refL[i], eR=yR-refR[i]; se+=eL*eL+eR*eR; sr+=(double)refL[i]*refL[i]+(double)refR[i]*refR[i];}
        }
    }
    vDSP_biquadm_DestroySetup(lpg);
    return 10.0*log10((sr+1e-30)/(se+1e-30));
}

static double run_17_way(const float *inL, const float *inR, const float *refL, const float *refR, size_t N,
                         double f0, double g_max, double ratio, double thresh, int way) {
    const double fs = 48000.0;
    Bq sc_lp; bq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    Hilb hb; hilb_init(&hb, f0 / 4.5, fs);
    vDSP_biquadm_Setup lpg = make_lpg_q651();
    double G_max_lin = pow(10.0, g_max/20.0), K = 2.0*PId*f0/fs;
    double kp_old = K/G_max_lin, kp_new = kp_old, zLo=0, zRo=0, zLn=0, zRn=0;
    int xf_len = 961, xf_pos = xf_len; double inv_xf = 1.0/960.0;
    double g_ring[1024], g_sum=0; int g_idx=0, g_cnt=0;
    double slope = 1.0 - 1.0/ratio;
    float prev_gt = (float)G_max_lin, cur_gt = (float)G_max_lin, gin[512], gout[512];
    double se=0, sr=0;
    for (size_t pos = 0; pos < N; pos += 512) {
        size_t m = (pos+512<=N)?512:(N-pos);
        if (way == 0) {
            for (size_t k=0;k<m;k++) {
                size_t i=pos+k; double e2 = hilb_env2(&hb, bq_step(&sc_lp, (double)inL[i]+inR[i]));
                if ((i&15)==0) cur_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, g_max, 1)/20.0);
                gin[k] = cur_gt;
            }
        } else if (way == 1) {
            for (size_t c=0;c<m;c+=16) {
                size_t cm=(c+16<=m)?16:(m-c); double e2=0;
                for (size_t j=0;j<cm;j++) e2 = hilb_env2(&hb, bq_step(&sc_lp, (double)inL[pos+c+j]+inR[pos+c+j]));
                cur_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, g_max, 1)/20.0);
                for (size_t j=0;j<cm;j++) gin[c+j] = cur_gt;
            }
        } else if (way == 2) {
            for (size_t k=0;k<m;k++) {
                size_t i=pos+k; double e2 = hilb_env2(&hb, bq_step(&sc_lp, (double)inL[i]+inR[i]));
                if ((i&15)==15) cur_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, g_max, 1)/20.0);
                gin[k] = cur_gt;
            }
        } else if (way == 3) {
            for (size_t c=0;c<m;c+=16) {
                size_t cm=(c+16<=m)?16:(m-c); double e2=0;
                for (size_t j=0;j<cm;j++) e2 = hilb_env2(&hb, bq_step(&sc_lp, (double)inL[pos+c+j]+inR[pos+c+j]));
                cur_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, g_max, 1)/20.0);
                for (size_t j=0;j<cm;j++) gin[c+j] = prev_gt + (cur_gt - prev_gt)*(float)(j+1)/(float)cm;
                prev_gt = cur_gt;
            }
        } else if (way == 4) {
            for (size_t k=0;k<m;k++) {
                size_t i=pos+k; double e2 = hilb_env2(&hb, bq_step(&sc_lp, (double)inL[i]+inR[i]));
                gin[k] = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, g_max, 1)/20.0);
            }
        } else {
            for (size_t c=0;c<m;c+=16) {
                size_t cm=(c+16<=m)?16:(m-c);
                for (size_t j=0;j<cm;j++) gin[c+j] = prev_gt;
                double e2=0;
                for (size_t j=0;j<cm;j++) e2 = hilb_env2(&hb, bq_step(&sc_lp, (double)inL[pos+c+j]+inR[pos+c+j]));
                prev_gt = (float)pow(10.0, gain_db_bsp3(10*log10(e2+1e-30)-3.010299956639812, thresh, slope, g_max, 1)/20.0);
            }
        }
        const float *in[1]={gin}; float *out[1]={gout};
        vDSP_biquadm(lpg, in, 1, out, 1, (vDSP_Length)m);
        for (size_t k=0;k<m;k++) {
            double gv=gout[k]; if(gv<0.2) gv=0.2;
            if(g_cnt<1024){g_ring[g_idx]=gv; g_sum+=gv; g_cnt++;} else {g_sum+=gv-g_ring[g_idx]; g_ring[g_idx]=gv;}
            g_idx=(g_idx+1)&1023;
        }
        if (xf_pos >= xf_len) {
            double g_box=g_sum/(double)g_cnt; if(g_box<0.2) g_box=0.2;
            kp_new=K/g_box; if(pos==0) kp_old=kp_new; zLn=zLo; zRn=zRo; xf_pos=0;
        }
        double pb0o=kp_old/(1+kp_old), pa1o=(kp_old-1)/(1+kp_old), pb0n=kp_new/(1+kp_new), pa1n=(kp_new-1)/(1+kp_new);
        for (size_t k=0;k<m;k++) {
            size_t i=pos+k; double G=gout[k]; if(G<0.2) G=0.2;
            double xL=inL[i], xR=inR[i];
            double lpLo=pb0o*xL+zLo; zLo=pb0o*xL-pa1o*lpLo;
            double lpRo=pb0o*xR+zRo; zRo=pb0o*xR-pa1o*lpRo;
            double lpL=lpLo, lpR=lpRo;
            if (xf_pos < xf_len) {
                double lpLn=pb0n*xL+zLn; zLn=pb0n*xL-pa1n*lpLn;
                double lpRn=pb0n*xR+zRn; zRn=pb0n*xR-pa1n*lpRn;
                double u=(xf_pos<960)?(xf_pos*inv_xf):1.0, w=u*u;
                lpL=(1-w)*lpLo+w*lpLn; lpR=(1-w)*lpRo+w*lpRn;
                if(++xf_pos>=xf_len){kp_old=kp_new; zLo=zLn; zRo=zRn; pb0o=pb0n; pa1o=pa1n;}
            }
            if(i>=4096){double eL=(xL+(G-1)*lpL)-refL[i], eR=(xR+(G-1)*lpR)-refR[i]; se+=eL*eL+eR*eR; sr+=(double)refL[i]*refL[i]+(double)refR[i]*refR[i];}
        }
    }
    vDSP_biquadm_DestroySetup(lpg);
    return 10.0*log10((sr+1e-30)/(se+1e-30));
}

int main(void) {
    const size_t N = 613134;
    const char *cap100 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32";
    const char *cap025 = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float *inL=malloc(N*4), *inR=malloc(N*4), *in25L=malloc(N*4), *in25R=malloc(N*4);
    load_f32_stereo(cap100, inL, inR, N); load_f32_stereo(cap025, in25L, in25R, N);
    struct { const char *ref; double f0, Q, g, R, T; } sl[4] = {
        {"tone2_s0_v100_ref.f32",  1910.005615, 1.6, -2.0,      2.0, -23.678249},
        {"tone2_s2_v100_ref.f32",   948.349976, 2.0, -2.588620, 2.0, -17.072243},
        {"tone2_s10_ref.f32",       206.547302, 3.0, -2.558960, 2.5, -27.771044},
        {"tone2_s13_v100_ref.f32",  610.572144, 2.0, -2.0,      2.0, -20.000000},
    };
    float *rL[6], *rR[6];
    char p[512];
    for (int i=0;i<4;i++){rL[i]=malloc(N*4); rR[i]=malloc(N*4); snprintf(p,sizeof(p),"%s/%s",dir,sl[i].ref); load_f32_stereo(p,rL[i],rR[i],N);}
    rL[4]=malloc(N*4); rR[4]=malloc(N*4); snprintf(p,sizeof(p),"%s/tone2_s8_v025_ref.f32",dir); load_f32_stereo(p,rL[4],rR[4],N);
    rL[5]=malloc(N*4); rR[5]=malloc(N*4); snprintf(p,sizeof(p),"%s/tone2_s8_v100_ref.f32",dir); load_f32_stereo(p,rL[5],rR[5],N);

    double t25 = 0.25/0.44221925735473633;
    double f25 = 400.0*pow(374.1657409667969/400.0, t25), g25 = 18.0 + t25*(8.0-18.0);

    const char *wnames[6] = {"A: ZOH @ k=0", "B: chunk-end k=15->0..15", "C: ph=15 (1-samp early)", "D: linear ramp 0..15", "E: per-sample hop=1", "F: prev-chunk k=15->0..15"};
    printf("%-26s |   S0   |   S2   |  S10   |  S13   | S8_v25 | S8_v100 |  AVG\n", "Hop Way (Q651 + BSP3)");
    for (int w = 0; w < 6; w++) {
        double s[6], avg=0;
        for (int i=0;i<4;i++) s[i] = run_15_way(inL,inR,rL[i],rR[i],N,sl[i].f0,sl[i].Q,sl[i].g,sl[i].R,sl[i].T,w);
        s[4] = run_17_way(in25L,in25R,rL[4],rR[4],N,f25,g25,2.5,-14.695173263549805,w);
        s[5] = run_17_way(inL,inR,rL[5],rR[5],N,360.0,3.5,2.5,-14.695173263549805,w);
        for (int i=0;i<6;i++) avg += s[i];
        printf("%-26s | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f |  %6.2f | %6.2f\n",
               wnames[w], s[0], s[1], s[2], s[3], s[4], s[5], avg/6.0);
    }
    return 0;
}
