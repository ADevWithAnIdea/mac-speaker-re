import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000

# Read p122_b3.c and add asymmetric hist_dec (tau_up when L_m > L_I + thresh, tau_dn otherwise, plus per-bin variant!)
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} NormBiquad;

static void norm_biquad_init(NormBiquad *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0=b0; bq->b1=b1; bq->b2=b2; bq->a1=a1; bq->a2=a2; bq->z1=0; bq->z2=0;
    double hd[8], C1d[8], C2d[8], z1d=0, z2d=0;
    for (int i=0;i<8;i++) {
        double xi=(i==0)?1.0:0.0, out=(double)b0*xi+z1d;
        z1d=(double)b1*xi-(double)a1*out+z2d;
        z2d=(double)b2*xi-(double)a2*out;
        hd[i]=out;
    }
    C1d[0]=1; C1d[1]=-(double)a1; C2d[0]=0; C2d[1]=1;
    for (int i=2;i<8;i++) {
        C1d[i]=-(double)a1*C1d[i-1]-(double)a2*C1d[i-2];
        C2d[i]=-(double)a1*C2d[i-1]-(double)a2*C2d[i-2];
    }
    for (int i=0;i<8;i++) { bq->H[i]=(float)hd[i]; bq->C1[i]=(float)C1d[i]; bq->C2[i]=(float)C2d[i]; }
}

static void norm_biquad_process_block(NormBiquad *bq, const float *x, float *y, size_t n) {
    const float b0=bq->b0, b1=bq->b1, b2=bq->b2, a1=bq->a1, a2=bq->a2;
    const float *H=bq->H, *C1=bq->C1, *C2=bq->C2;
    float z1=bq->z1, z2=bq->z2;
    size_t i=0;
    while (i+8<=n) {
        const float *xb=x+i; float *yb=y+i;
        for (int k=0;k<4;k++) {
            float acc=H[k]*xb[0];
            for (int j=1;j<=k;j++) acc=fmaf(H[k-j],xb[j],acc);
            acc=fmaf(C1[k],z1,acc); acc=fmaf(C2[k],z2,acc); yb[k]=acc;
        }
        for (int k=4;k<8;k++) {
            float A=H[k]*xb[0];
            A=fmaf(H[k-1],xb[1],A); A=fmaf(H[k-2],xb[2],A); A=fmaf(H[k-3],xb[3],A); A=fmaf(C1[k],z1,A);
            float B=H[k-4]*xb[4]; B=fmaf(C2[k],z2,B);
            if (k>=5) B=fmaf(H[k-5],xb[5],B);
            if (k>=6) B=fmaf(H[k-6],xb[6],B);
            if (k>=7) B=fmaf(H[k-7],xb[7],B);
            yb[k]=A+B;
        }
        z1=fmaf(-a1,yb[7],fmaf(-a2,yb[6],fmaf(b1,xb[7],b2*xb[6])));
        z2=fmaf(-a2,yb[7],b2*xb[7]);
        i+=8;
    }
    while (i+4<=n) {
        const float *xb=x+i; float *yb=y+i;
        for (int k=0;k<4;k++) {
            float acc=H[k]*xb[0];
            for (int j=1;j<=k;j++) acc=fmaf(H[k-j],xb[j],acc);
            acc=fmaf(C1[k],z1,acc); acc=fmaf(C2[k],z2,acc); yb[k]=acc;
        }
        z1=fmaf(-a1,yb[3],fmaf(-a2,yb[2],fmaf(b1,xb[3],b2*xb[2])));
        z2=fmaf(-a2,yb[3],b2*xb[3]);
        i+=4;
    }
    while (i<n) {
        const float xi=x[i], out=fmaf(b0,xi,z1);
        z1=fmaf(-a1,out,fmaf(b1,xi,z2)); z2=fmaf(b2,xi,-a2*out); y[i]=out; i++;
    }
    bq->z1=z1; bq->z2=z2;
}

static inline double bspline3(double u) {
    double a=fabs(u);
    if (a<1.0) return (2.0/3.0)-a*a+0.5*a*a*a;
    if (a<2.0) { double t=2.0-a; return (t*t*t)/6.0; }
    return 0.0;
}
static inline double pwl_gain(double L, double T, double M, double U, double D) {
    if (L <= T-(M+U)) return M;
    if (L <= T) return -(M/(M+U))*(L-T);
    return -((fabs(T)-D)/fabs(T))*(L-T);
}
static double eval_bspline_curve(double L) {
    double T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5;
    int k0=(int)floor((L-T)/h);
    double val=0.0;
    for (int k=k0-1;k<=k0+2;k++) {
        double Lk=T+k*h;
        val += pwl_gain(Lk,T,M,U,D)*bspline3((L-Lk)/h);
    }
    return val;
}
static int cmp_double(const void *a, const void *b) {
    double da=*(const double*)a, db=*(const double*)b;
    return (da>db)-(da<db);
}

#define MED_WIN_LEN 95
#define HIST_BINS 801

static inline int l2bin(double L) {
    int bi = (int)llround((L + 70.0) * 10.0);
    if (bi < 0) bi = 0;
    if (bi >= HIST_BINS) bi = HIST_BINS - 1;
    return bi;
}

void run_asym(const float *in2, float *out2, size_t n_frames, size_t bs,
              double w_init, double tau_up, double tau_dn, double rel_gate_db,
              int win_512_len, int delay_512, int push_min_k, int asym_mode, int gap_mode) {
    /*
     * asym_mode:
     *   0: global dec = (L_m > L_I + 0.038) ? dec_up : dec_dn
     *   1: global dec = (L_m >= L_I) ? dec_up : dec_dn
     *   2: per-bin: bins j <= b_I decay by dec_up, bins j > b_I decay by dec_dn
     *   3: global dec = (L_m > L_I + 0.038) ? dec_up : dec_dn, AND when L_m < L_I - 25 skip? No, normal -70 gate.
     *   4: global dec smoothly interpolated or based on L_d3_track: (L_m > L_d3_track) ? dec_up : dec_dn
     *   5: global dec = (L_m < L_I) ? dec_dn : dec_up, WITH push_min_k=1 (push from block 1 like old stage01!)
     * gap_mode:
     *   0: original stage01_norm.c gap detector (act=3)
     *   1: original gap detector with act=5 and med_win shift
     *   2: gap_mode=0 with L_blk < -52 guard (avoid stepped_pink b=225 false trigger)
     */
    double sr = 48000.0;
    double sc[10];
    sc[0]=(float)1.53512485958697; sc[1]=(float)-2.69169618940638; sc[2]=(float)1.19839281085285;
    sc[3]=(float)-1.69065929318241; sc[4]=(float)0.73248077421585;
    double k80 = tan(M_PI * 80.0 / sr);
    double nm = 1.0 / (1.0 + sqrt(2.0)*k80 + k80*k80);
    sc[5]=(float)nm; sc[6]=(float)(-2.0*nm); sc[7]=(float)nm;
    sc[8]=(float)(2.0*(k80*k80-1.0)*nm); sc[9]=(float)((1.0-sqrt(2.0)*k80+k80*k80)*nm);
    vDSP_biquad_Setup sc_setup = vDSP_biquad_CreateSetup(sc, 2);
    float sc_delay[2][6] = {{0}};

    double k200 = tan(M_PI * 200.0 / sr);
    float b0_200 = (float)(k200 / (1.0 + k200));
    float a1_200 = (float)((k200 - 1.0) / (1.0 + k200));
    NormBiquad g_bq;
    norm_biquad_init(&g_bq, b0_200, b0_200, 0.0f, a1_200, 0.0f);
    double L_init = -18.0;
    float g_init = (float)pow(10.0, eval_bspline_curve(L_init)/20.0);
    g_bq.z1 = g_init * (1.0f - b0_200);

    float dbuf[2*144] = {0};
    size_t dpos = 0;

    float a_pf = (float)exp(-1.0 / (sr * 0.030));
    float b_pf = 1.0f - a_pf;
    float p_fast = 0.0f;
    double L_det1 = L_init;
    double det1_tau = 64.0;

    double med_win[MED_WIN_LEN];
    double p_init_b2 = pow(10.0, L_init / 10.0);
    for (int i=0;i<MED_WIN_LEN;i++) med_win[i] = p_init_b2;
    int med_pos = 0;
    double c_b2 = 1.0 - exp(-512.0 / (sr * 2.3157));
    double L_det2 = L_init;

    double p512_ring[256] = {0};
    int p512_idx = 0;
    double acc512 = 0.0;
    int acc512_cnt = 0;

    double hist_w[HIST_BINS] = {0};
    double bin_p[HIST_BINS];
    for (int j=0;j<HIST_BINS;j++) {
        double Lj = -70.0 + 0.1 * j;
        bin_p[j] = pow(10.0, (Lj + 0.691) / 10.0);
    }
    int bi0 = l2bin(L_init);
    hist_w[bi0] = w_init;
    double dec_up = exp(-4096.0 / (sr * tau_up));
    double dec_dn = exp(-4096.0 / (sr * tau_dn));

    double p_gate = pow(10.0, (L_init + 0.691) / 10.0);
    double a_gate = exp(-4096.0 / (sr * 1.0));
    double L_d3_track = L_init;
    double L_I = L_init;
    double L_det3 = -120.0;
    int det3_k = 0;

    int sil_cnt = 0, act_cnt = 0, was_sil = 0;
    double min_gap_L = 0.0;
    double L_eff = L_init;

    uint64_t sample_idx = 0;
    uint64_t chunk_idx = 0;
    float xL[512], xR[512], wL[512], wR[512], u_buf[512], g_buf[512];

    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) { xL[i]=in2[2*(pos+i)]; xR[i]=in2[2*(pos+i)+1]; }
        if (chunk_idx == 1) memset(sc_delay, 0, sizeof(sc_delay));
        vDSP_biquad(sc_setup, sc_delay[0], xL, 1, wL, 1, n);
        vDSP_biquad(sc_setup, sc_delay[1], xR, 1, wR, 1, n);

        int tau_done = 0;
        for (size_t i=0;i<n;i++) {
            float wlf=wL[i], wrf=wR[i];
            float pf_in = wlf*wlf + wrf*wrf;
            p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);
            double p = (double)wlf*(double)wlf + (double)wrf*(double)wrf;

            if ((sample_idx & 63ULL) == 0ULL) {
                double pf = (double)p_fast;
                double Lf1 = 10.0*log10(pf>1e-12?pf:1e-12) - 1.0;
                double Lf8 = Lf1 - 7.0;
                if (!tau_done && Lf8 > -70.0) {
                    double dt_t = (n >= 64 ? (double)n : 64.0) / sr;
                    det1_tau = det1_tau + (dt_t / 0.64) * (0.064 - det1_tau);
                    tau_done = 1;
                }
                if (Lf8 >= L_det1) L_det1 = Lf8;
                else if (Lf1 < L_det1) {
                    L_det1 += (1.0 - exp(-(64.0/sr)/det1_tau)) * (Lf1 - L_det1);
                }
            }

            if ((sample_idx & 511ULL) == 0ULL) {
                med_win[med_pos] = (double)p_fast;
                med_pos = (med_pos + 1) % MED_WIN_LEN;
                double tmp[MED_WIN_LEN];
                memcpy(tmp, med_win, sizeof(tmp));
                qsort(tmp, MED_WIN_LEN, sizeof(double), cmp_double);
                double L_m0 = 10.0*log10(tmp[MED_WIN_LEN/2] > 1e-12 ? tmp[MED_WIN_LEN/2] : 1e-12);
                double L_m5 = L_m0 - 5.0;
                if (L_m5 >= L_det2) L_det2 = L_m5;
                else if (L_m0 < L_det2 - 1e-12) L_det2 += c_b2 * (L_m0 - L_det2);
            }

            if (sample_idx > 0ULL && (sample_idx & 4095ULL) == 0ULL) {
                det3_k++;
                double sum_w = 0.0;
                for (int j=0; j<win_512_len; j++) {
                    int idx = (p512_idx - 1 - delay_512 - j) & 255;
                    sum_w += p512_ring[idx];
                }
                double p_m = sum_w / (double)win_512_len;
                double L_m = 10.0*log10(p_m>1e-18?p_m:1e-18) - 0.691;

                double p4_del = 0.0;
                for (int j=0;j<8;j++) p4_del += p512_ring[(p512_idx - 1 - delay_512 - j) & 255];
                p4_del *= 0.125;
                p_gate = a_gate * p_gate + (1.0 - a_gate) * p4_del;
                double L_gate_ref = 10.0*log10(p_gate>1e-18?p_gate:1e-18) - 0.691;

                if (det3_k >= push_min_k && L_m > -70.0) {
                    if (asym_mode == 2) {
                        int bI = l2bin(L_I);
                        for (int j=0;j<HIST_BINS;j++) {
                            hist_w[j] *= (j <= bI) ? dec_up : dec_dn;
                        }
                    } else {
                        double d = dec_up;
                        if (asym_mode == 0) d = (L_m > L_I + 0.038) ? dec_up : dec_dn;
                        else if (asym_mode == 1) d = (L_m >= L_I) ? dec_up : dec_dn;
                        else if (asym_mode == 4) d = (L_m > L_d3_track) ? dec_up : dec_dn;
                        else if (asym_mode == 5) d = (L_m > L_I) ? dec_up : dec_dn;
                        for (int j=0;j<HIST_BINS;j++) hist_w[j] *= d;
                    }
                    int bi = l2bin(L_m);
                    hist_w[bi] += 1.0;

                    double wu=0, pu=0;
                    for (int j=0;j<HIST_BINS;j++) { wu += hist_w[j]; pu += hist_w[j]*bin_p[j]; }
                    double L_ung = (wu>1e-9) ? (10.0*log10((pu/wu)>1e-18?(pu/wu):1e-18) - 0.691) : L_init;
                    int b_min = l2bin(L_ung - rel_gate_db);
                    double wg=0, pg=0;
                    for (int j=b_min; j<HIST_BINS; j++) {
                        wg += hist_w[j];
                        pg += hist_w[j] * bin_p[j];
                    }
                    if (wg > 1e-9) {
                        L_I = 10.0*log10((pg/wg)>1e-18?(pg/wg):1e-18) - 0.691;
                        double p4_now = 0.0;
                        for (int j=0;j<8;j++) p4_now += p512_ring[(p512_idx - 1 - j) & 255];
                        p4_now *= 0.125;
                        double L_up_cap = 10.0*log10(p4_now>1e-18?p4_now:1e-18) - 2.0;
                        if (L_I > L_d3_track && L_up_cap > L_d3_track) {
                            L_d3_track = (L_I < L_up_cap) ? L_I : L_up_cap;
                        } else if (L_I < L_d3_track) {
                            L_d3_track = L_I;
                        }
                        if (det3_k >= 11) L_det3 = L_d3_track;
                    }
                }
            }

            acc512 += p;
            acc512_cnt++;
            if (acc512_cnt == 512) {
                double p512 = acc512 / 512.0;
                acc512 = 0.0; acc512_cnt = 0;
                p512_ring[p512_idx & 255] = p512;
                p512_idx++;

                double p_s8 = 0.0;
                for (int j=0;j<8;j++) p_s8 += p512_ring[(p512_idx - 1 - j) & 255];
                p_s8 *= 0.125;
                double L_up_cap_512 = 10.0*log10(p_s8>1e-18?p_s8:1e-18) - 2.0;
                if (det3_k >= 11 && L_I > L_d3_track && L_up_cap_512 > L_d3_track) {
                    L_d3_track = (L_I < L_up_cap_512) ? L_I : L_up_cap_512;
                    L_det3 = L_d3_track;
                }

                double L_cur = L_det1;
                if (L_det2 > L_cur) L_cur = L_det2;
                if (L_det3 > L_cur) L_cur = L_det3;
                double L_blk = 10.0*log10(p512>1e-18?p512:1e-18) - 0.691;
                int in_gap = (L_blk < L_cur - 25.0);
                if (gap_mode == 2) in_gap = (L_blk < L_cur - 25.0 && L_blk < -52.0);
                int act_req = (gap_mode == 1) ? 5 : 3;
                if (in_gap && !(was_sil && L_blk > min_gap_L + 3.0 && L_blk > L_cur - 38.0)) {
                    sil_cnt++; act_cnt = 0;
                    if (sil_cnt == 1 || L_blk < min_gap_L) min_gap_L = L_blk;
                    if (sil_cnt >= 17) was_sil = 1;
                } else {
                    if (was_sil && L_blk > L_cur - 38.0 && L_blk > -70.0) {
                        act_cnt++;
                        if (act_cnt == act_req) {
                            if (L_blk < L_cur - 10.0) {
                                const double drop = 1.5;
                                L_d3_track -= drop;
                                L_I -= drop;
                                double nw[HIST_BINS] = {0};
                                for (int j=0;j<HIST_BINS;j++) {
                                    int nj = j - 15; if (nj < 0) nj = 0;
                                    nw[nj] += hist_w[j];
                                }
                                memcpy(hist_w, nw, sizeof(nw));
                                if (L_det3 > -100.0) L_det3 = L_d3_track;
                                if (L_det1 > L_d3_track) L_det1 = L_d3_track;
                                if (L_det2 > L_d3_track) L_det2 = L_d3_track;
                                if (gap_mode == 1) {
                                    double sc_m = pow(10.0, -drop / 10.0);
                                    for (int j=0;j<MED_WIN_LEN;j++) med_win[j] *= sc_m;
                                }
                            }
                            was_sil = 0; sil_cnt = 0; act_cnt = 0;
                        }
                    } else if (!in_gap) {
                        was_sil = 0; sil_cnt = 0; act_cnt = 0;
                    }
                }
            }

            double m = L_det1;
            if (L_det2 > m) m = L_det2;
            if (L_det3 > m) m = L_det3;
            L_eff = m;
            sample_idx++;
        }
        chunk_idx++;

        float u = (float)pow(10.0, eval_bspline_curve(L_eff) / 20.0);
        for (size_t i=0;i<n;i++) u_buf[i] = u;
        norm_biquad_process_block(&g_bq, u_buf, g_buf, n);
        for (size_t i=0;i<n;i++) {
            size_t base = dpos * 2;
            float dl = dbuf[base], dr = dbuf[base+1];
            dbuf[base] = xL[i]; dbuf[base+1] = xR[i];
            dpos++; if (dpos == 144) dpos = 0;
            out2[2*(pos+i)] = dl * g_buf[i];
            out2[2*(pos+i)+1] = dr * g_buf[i];
        }
    }
    vDSP_biquad_DestroySetup(sc_setup);
}
"""
scratch = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
cpath = f"{scratch}/p124_asym.c"; dpath = f"{scratch}/p124_asym.dylib"
with open(cpath, "w") as f: f.write(c_code)
subprocess.run(["clang", "-O2", "-shared", "-fPIC", cpath, "-framework", "Accelerate", "-lm", "-o", dpath], check=True)
lib = ctypes.CDLL(dpath)
lib.run_asym.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
]

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for c in clips:
    d = oracle.CAPTURES_DIR / f"{c}_v100_Poff"
    data[c] = (oracle.read_f32(d / "00_in.f32"), oracle.read_f32(d / "01_Norm.f32"))

def eval_cfg(label, wi, tup, tdn, rg, w512, d512, pmin, amode, gmode):
    snrs = []; parts = []
    for c in clips:
        xin, ref = data[c]
        out = array.array("f", [0.0]*len(xin))
        lib.run_asym(
            ctypes.cast(xin.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
            len(xin)//2, 512, wi, tup, tdn, rg, w512, d512, pmin, amode, gmode
        )
        s = oracle.compare_f32(ref, out)["snr_db"]
        snrs.append(s); parts.append(f"{c[:4]}={s:5.2f}")
    print(f"  {label:36s}: mean={sum(snrs)/5:5.2f} dB | " + "  ".join(parts))

eval_cfg("m0: tup=5.0 tdn=2.0 w16.4 g0",      16.4, 5.0, 2.0, 25.0, 75, 26, 11, 0, 0)
eval_cfg("m0: tup=5.0 tdn=2.0 w16.4 g1(a5)",  16.4, 5.0, 2.0, 25.0, 75, 26, 11, 0, 1)
eval_cfg("m0: tup=5.0 tdn=2.0 w16.4 g2(-52)", 16.4, 5.0, 2.0, 25.0, 75, 26, 11, 0, 2)
eval_cfg("m0: tup=5.0 tdn=2.5 w16.4 g0",      16.4, 5.0, 2.5, 25.0, 75, 26, 11, 0, 0)
eval_cfg("m0: tup=5.0 tdn=2.0 w15.0 g0",      15.0, 5.0, 2.0, 25.0, 75, 26, 11, 0, 0)
eval_cfg("m0: tup=5.0 tdn=2.0 w14.0 g0",      14.0, 5.0, 2.0, 25.0, 75, 26, 11, 0, 0)
eval_cfg("m1: tup=5.0 tdn=2.0 w15.0 g0",      15.0, 5.0, 2.0, 25.0, 75, 26, 11, 1, 0)
eval_cfg("m2(perbin): tup=5 tdn=2 w15 g0",    15.0, 5.0, 2.0, 25.0, 75, 26, 11, 2, 0)
eval_cfg("m4(d3trk): tup=5 tdn=2 w15 g0",     15.0, 5.0, 2.0, 25.0, 75, 26, 11, 4, 0)
eval_cfg("m0: tup=5 tdn=2 w15 win64 del16",   15.0, 5.0, 2.0, 25.0, 64, 16, 11, 0, 0)
eval_cfg("m0: tup=5 tdn=2.0 w15 pmin=1",      15.0, 5.0, 2.0, 25.0, 75, 26,  1, 0, 0)
eval_cfg("m0: tup=5 tdn=2.0 w16.4 rg=20",     16.4, 5.0, 2.0, 20.0, 75, 26, 11, 0, 0)
eval_cfg("m0: tup=5 tdn=2.0 w16.4 rg=15",     16.4, 5.0, 2.0, 15.0, 75, 26, 11, 0, 0)
eval_cfg("m0: tup=5 tdn=2.0 w16.4 rg=10",     16.4, 5.0, 2.0, 10.0, 75, 26, 11, 0, 0)
