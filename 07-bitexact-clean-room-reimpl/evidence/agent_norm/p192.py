import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")

# Write p192_test.c: identical to p186_b3.c but with vDSP_biquadm AND configurable Branch 1 chunk-rate update mode!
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

typedef struct { float b0,b1,b2,a1,a2; float H[8],C1[8],C2[8]; float z1,z2; } NBq;
static void nbq_init(NBq *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0=b0; bq->b1=b1; bq->b2=b2; bq->a1=a1; bq->a2=a2; bq->z1=0; bq->z2=0;
    double hd[8],C1d[8],C2d[8],z1d=0,z2d=0;
    for (int i=0;i<8;i++) {
        double xi=(i==0)?1.0:0.0, out=(double)b0*xi+z1d;
        z1d=(double)b1*xi-(double)a1*out+z2d; z2d=(double)b2*xi-(double)a2*out; hd[i]=out;
    }
    C1d[0]=1; C1d[1]=-(double)a1; C2d[0]=0; C2d[1]=1;
    for (int i=2;i<8;i++) { C1d[i]=-(double)a1*C1d[i-1]-(double)a2*C1d[i-2]; C2d[i]=-(double)a1*C2d[i-1]-(double)a2*C2d[i-2]; }
    for (int i=0;i<8;i++) { bq->H[i]=(float)hd[i]; bq->C1[i]=(float)C1d[i]; bq->C2[i]=(float)C2d[i]; }
}
static void nbq_proc(NBq *bq, const float *x, float *y, size_t n) {
    const float b0=bq->b0,b1=bq->b1,b2=bq->b2,a1=bq->a1,a2=bq->a2;
    const float *H=bq->H,*C1=bq->C1,*C2=bq->C2;
    float z1=bq->z1,z2=bq->z2; size_t i=0;
    while (i+8<=n) {
        const float *xb=x+i; float *yb=y+i;
        for (int k=0;k<4;k++) {
            float acc=H[k]*xb[0]; for(int j=1;j<=k;j++) acc=fmaf(H[k-j],xb[j],acc);
            yb[k]=fmaf(C2[k],z2,fmaf(C1[k],z1,acc));
        }
        for (int k=4;k<8;k++) {
            float A=fmaf(C1[k],z1,fmaf(H[k-3],xb[3],fmaf(H[k-2],xb[2],fmaf(H[k-1],xb[1],H[k]*xb[0]))));
            float B=fmaf(C2[k],z2,H[k-4]*xb[4]);
            if(k>=5) B=fmaf(H[k-5],xb[5],B);
            if(k>=6) B=fmaf(H[k-6],xb[6],B);
            if(k>=7) B=fmaf(H[k-7],xb[7],B);
            yb[k]=A+B;
        }
        z1=fmaf(-a1,yb[7],fmaf(-a2,yb[6],fmaf(b1,xb[7],b2*xb[6])));
        z2=fmaf(-a2,yb[7],b2*xb[7]); i+=8;
    }
    while (i+4<=n) {
        const float *xb=x+i; float *yb=y+i;
        for (int k=0;k<4;k++) {
            float acc=H[k]*xb[0]; for(int j=1;j<=k;j++) acc=fmaf(H[k-j],xb[j],acc);
            yb[k]=fmaf(C2[k],z2,fmaf(C1[k],z1,acc));
        }
        z1=fmaf(-a1,yb[3],fmaf(-a2,yb[2],fmaf(b1,xb[3],b2*xb[2])));
        z2=fmaf(-a2,yb[3],b2*xb[3]); i+=4;
    }
    while (i<n) {
        float xi=x[i], out=fmaf(b0,xi,z1);
        z1=fmaf(-a1,out,fmaf(b1,xi,z2)); z2=fmaf(b2,xi,-a2*out); y[i]=out; i++;
    }
    bq->z1=z1; bq->z2=z2;
}
static inline double bs3(double u){double a=fabs(u);if(a<1)return 2./3.-a*a+.5*a*a*a;if(a<2){double t=2-a;return t*t*t/6.;}return 0;}
static inline double pwl(double L){if(L<=-29)return 8;if(L<=-12)return -(8./17.)*(L+12);return -(2./12.)*(L+12);}
static double eval_bs(double L){int k0=(int)floor((L+12)/5.5);double v=0;for(int k=k0-1;k<=k0+2;k++){double Lk=-12+5.5*k;v+=pwl(Lk)*bs3((L-Lk)/5.5);}return v;}
static int cmp_double(const void *a, const void *b){double da=*(const double*)a,db=*(const double*)b;return (da>db)-(da<db);}

#define MED_WIN_LEN 95
#define HIST_BINS 701
static inline int l2bin(double L){int bi=(int)llround((L+70.0)*10.0);if(bi<0)bi=0;if(bi>=HIST_BINS)bi=HIST_BINS-1;return bi;}

void run_test(const float *in2, float *out2, size_t n_frames, size_t bs, int b1_mode, float pf_init) {
    /* b1_mode 0: old 64-sample step
     * b1_mode 1: once per chunk n, using max(p_fast) over chunk (all samples)
     * b1_mode 2: once per chunk n, using max(p_fast) over i%64==0 in chunk
     * b1_mode 3: once per chunk n, using max(p_fast) over chunk, attack=max_pf, release=max_pf, exp tau(n/sr)
     * b1_mode 4: once per chunk n, using max(p_fast) over chunk, Euler tau(n/sr)
     */
    const double sr = 48000.0;
    const double dt4k = 4096.0 / sr;
    double s1[5] = {1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585};
    double k80 = tan(M_PI * 80.0 / sr), n80 = 1.0 / (1.0 + sqrt(2.0)*k80 + k80*k80);
    double s2[5] = {n80, -2.0*n80, n80, 2.0*(k80*k80 - 1.0)*n80, (1.0 - sqrt(2.0)*k80 + k80*k80)*n80};
    double scm[20];
    for (int c=0;c<2;c++) for (int k=0;k<5;k++) { scm[(0*2+c)*5+k]=s1[k]; scm[(1*2+c)*5+k]=s2[k]; }
    vDSP_biquadm_Setup mset = vDSP_biquadm_CreateSetup(scm, 2, 2);

    double k200=tan(M_PI*200.0/sr);
    float b0_200=(float)(k200/(1.0+k200)), a1_200=(float)((k200-1.0)/(1.0+k200));
    NBq gbq; nbq_init(&gbq, b0_200, b0_200, 0, a1_200, 0);
    gbq.z1 = (float)pow(10.0, eval_bs(-18.0)/20.0) * (1.0f - b0_200);
    float dbuf[2*144]; memset(dbuf, 0, sizeof(dbuf)); size_t dpos=0;

    float a_pf = (float)exp(-1.0/(sr*0.030)), b_pf = 1.0f - a_pf;
    float p_fast = pf_init;
    double L_det1 = -18.0, det1_tau = 64.0, det1_a_ad = exp(-64.0/(sr*0.64));

    double med_win[MED_WIN_LEN], p_init_b2 = pow(10.0, -18.0/10.0);
    for (int i=0;i<MED_WIN_LEN;i++) med_win[i]=p_init_b2;
    int med_pos = 0; double c_b2 = 1.0 - exp(-512.0/(sr*2.3157)), L_det2 = -18.0;

    double p512_ring[256]; memset(p512_ring, 0, sizeof(p512_ring));
    int p512_idx = 0, acc512_cnt = 0, det3_k = 0; double acc512 = 0.0;
    double hist_w[HIST_BINS], bin_p[HIST_BINS]; memset(hist_w, 0, sizeof(hist_w));
    for (int j=0;j<HIST_BINS;j++) bin_p[j] = pow(10.0, (-70.0 + 0.1*j + 0.691)/10.0);
    hist_w[l2bin(-18.0)] = 1.0 / dt4k;
    double p_gate = 0.0, a_gate = exp(-dt4k / 1.0);
    double L_I = -18.0, L_d3_track = -18.0, L_det3 = -18.0;
    double onset_L_min = -18.0, onset_L_prev = -18.0; int onset_armed = 0;

    uint64_t sample_idx = 0, chunk_idx = 0;
    float xL[512], xR[512], wL[512], wR[512], u_buf[512], g_buf[512];

    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) { xL[i]=in2[2*(pos+i)]; xR[i]=in2[2*(pos+i)+1]; }
        if (chunk_idx == 1) vDSP_biquadm_ResetState(mset);
        const float *ins[2] = {xL, xR}; float *outs[2] = {wL, wR};
        vDSP_biquadm(mset, ins, 1, outs, 1, n);

        float pf_chunk_max = 0.0f;
        float pf_hop_max = 0.0f;
        for (size_t i=0;i<n;i++) {
            float wlf=wL[i], wrf=wR[i];
            p_fast = fmaf(a_pf, p_fast, b_pf * (wlf*wlf + wrf*wrf));
            if (p_fast > pf_chunk_max) pf_chunk_max = p_fast;
            double p = (double)wlf*wlf + (double)wrf*wrf;

            if ((sample_idx & 63ULL) == 0ULL) {
                if (p_fast > pf_hop_max) pf_hop_max = p_fast;
                if (b1_mode == 0) {
                    double pf = (double)p_fast;
                    double Lf1 = 10.0*log10(pf>1e-12?pf:1e-12) - 1.0, Lf8 = Lf1 - 7.0;
                    if (Lf8 > -70.0) det1_tau = det1_a_ad*det1_tau + (1.0-det1_a_ad)*0.064;
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-(64.0/sr)/det1_tau)) * (Lf1 - L_det1);
                }
            }
            if ((sample_idx & 511ULL) == 0ULL) {
                if (sample_idx > 0ULL) {
                    double L_fast = 10.0*log10(p_fast>1e-12?(double)p_fast:1e-12);
                    if (det3_k >= 5 && L_I > L_d3_track && (L_fast - 2.0) >= L_I) {
                        L_d3_track = L_I; L_det3 = L_d3_track;
                    }
                }
                med_win[med_pos] = (double)p_fast;
                med_pos = (med_pos + 1) % MED_WIN_LEN;
                double tmp[MED_WIN_LEN]; memcpy(tmp, med_win, sizeof(tmp));
                qsort(tmp, MED_WIN_LEN, sizeof(double), cmp_double);
                double L_m0 = 10.0*log10(tmp[MED_WIN_LEN/2]>1e-12?tmp[MED_WIN_LEN/2]:1e-12);
                double L_m5 = L_m0 - 5.0;
                if (L_m5 >= L_det2) L_det2 = L_m5;
                else if (L_m0 < L_det2 - 1e-12) L_det2 += c_b2 * (L_m0 - L_det2);
            }
            if (sample_idx > 0ULL && (sample_idx & 4095ULL) == 0ULL) {
                det3_k++;
                double sum_w = 0.0;
                for (int j=0;j<75;j++) sum_w += p512_ring[(p512_idx - 1 - 26 - j) & 255];
                double p_m = sum_w / 75.0;
                double L_m = 10.0*log10(p_m>1e-18?p_m:1e-18) - 0.691;
                p_gate = a_gate*p_gate + (1.0-a_gate)*p_m;
                double L_gate_ref = 10.0*log10(p_gate>1e-18?p_gate:1e-18) - 0.691;
                if (det3_k >= 4 && L_m > -70.0) {
                    int b_min = l2bin(L_gate_ref - 20.0), b_I = l2bin(L_I);
                    double Wtot=0, Wle=0;
                    for (int j=b_min;j<HIST_BINS;j++) { Wtot+=hist_w[j]; if(j<=b_I) Wle+=hist_w[j]; }
                    double cdf = (Wtot>1e-12)?(Wle/Wtot):0.0;
                    double tau = 5.0;
                    if (cdf >= 0.9999) tau = 2.0;
                    else { double R = cdf/(1.0-cdf); if (R>=3.25) tau=2.0; else if (R>1.25) tau=5.0-3.0*(R-1.25)/2.0; }
                    double dec = exp(-dt4k/tau);
                    for (int j=0;j<HIST_BINS;j++) if(hist_w[j]>0) hist_w[j]*=dec;
                    hist_w[l2bin(L_m)] += 1.0;
                    double wg=0, pg=0;
                    for (int j=b_min;j<HIST_BINS;j++) if(hist_w[j]>0) { wg+=hist_w[j]; pg+=hist_w[j]*bin_p[j]; }
                    if (wg > 1e-9) {
                        L_I = 10.0*log10((pg/wg)>1e-18?(pg/wg):1e-18) - 0.691;
                        double L_fast = 10.0*log10(p_fast>1e-18?(double)p_fast:1e-18);
                        if (L_I > L_d3_track) { if ((L_fast - 2.0) >= L_I) L_d3_track = L_I; }
                        else if (L_I < L_d3_track) L_d3_track = L_I;
                        if (det3_k >= 5) L_det3 = L_d3_track;
                    }
                }
            }
            acc512 += p; acc512_cnt++;
            if (acc512_cnt == 512) {
                p512_ring[p512_idx & 255] = acc512 / 512.0;
                p512_idx++; acc512 = 0; acc512_cnt = 0;
                double L_fast = 10.0*log10(p_fast>1e-12?(double)p_fast:1e-12);
                if (L_fast < onset_L_min) onset_L_min = L_fast;
                if (L_fast - onset_L_min > 6.0) onset_armed = 1;
                if (onset_armed && (L_fast - onset_L_prev) < 1.0) {
                    if (L_fast > -70.0 && L_fast < L_d3_track - 8.0) {
                        L_d3_track -= 1.5; L_I -= 1.5; L_det3 = L_d3_track;
                        double new_w[HIST_BINS]; memset(new_w, 0, sizeof(new_w));
                        for (int j=0;j<HIST_BINS;j++) if(hist_w[j]>0) { int nj=j-15; if(nj<0)nj=0; new_w[nj]+=hist_w[j]; }
                        memcpy(hist_w, new_w, sizeof(new_w));
                    }
                    onset_L_min = L_fast; onset_armed = 0;
                }
                onset_L_prev = L_fast;
            }
            sample_idx++;
        }

        if (b1_mode >= 1) {
            double pf = (double)((b1_mode == 2) ? pf_hop_max : pf_chunk_max);
            double Lf1 = 10.0*log10(pf>1e-12?pf:1e-12) - 1.0, Lf8 = Lf1 - 7.0;
            double dt_c = (double)n / sr;
            if (Lf8 > -70.0) {
                if (b1_mode == 4) det1_tau += (dt_c / 0.64) * (0.064 - det1_tau);
                else { double a_c = exp(-dt_c / 0.64); det1_tau = a_c*det1_tau + (1.0-a_c)*0.064; }
            }
            if (Lf8 >= L_det1) L_det1 = Lf8;
            else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt_c / det1_tau)) * (Lf1 - L_det1);
        }
        chunk_idx++;

        double m = L_det1; if (L_det2 > m) m = L_det2; if (L_det3 > m) m = L_det3;
        float u = (float)pow(10.0, eval_bs(m)/20.0);
        for (size_t i=0;i<n;i++) u_buf[i]=u;
        nbq_proc(&gbq, u_buf, g_buf, n);
        for (size_t i=0;i<n;i++) {
            size_t base=dpos*2; float dl=dbuf[base], dr=dbuf[base+1];
            dbuf[base]=xL[i]; dbuf[base+1]=xR[i]; dpos++; if(dpos==144)dpos=0;
            out2[2*(pos+i)]=dl*g_buf[i]; out2[2*(pos+i)+1]=dr*g_buf[i];
        }
    }
    vDSP_biquadm_DestroySetup(mset);
}
"""
c_path = SCRATCH / "p192_test.c"
so_path = SCRATCH / "libp192.dylib"
c_path.write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.run_test.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_float]

def run_m(x, bs, mode, pf_init=0.0):
    nf = len(x) // 2
    out = array.array("f", [0.0]) * (2 * nf)
    lib.run_test((ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs, mode, pf_init)
    return out

SR = 48000
print("=== 1. 1 kHz 0 dBFS onset (bs=64, 256, 512) & 0->-60 release (bs=64, 512) ===")
x_on = array.array("f", [0.0]*(2*4096))
for i in range(4096):
    x_on[2*i] = math.sin(2*math.pi*1000.0*i/SR); x_on[2*i+1] = 1.0/65536.0
x_rel = array.array("f", [0.0]*(2*int(SR*0.6)))
a60 = 10.0**(-60.0/20.0)
for i in range(int(SR*0.6)):
    s = math.sin(2*math.pi*1000.0*i/SR) * (1.0 if i < int(SR*0.2) else a60)
    x_rel[2*i] = s; x_rel[2*i+1] = s

for mode in (0, 1, 2, 4):
    parts = []
    for bs in (64, 256, 512):
        r = oracle.compare_f32(oracle.run_box("Norm", x_on, 2, block_size=bs), run_m(x_on, bs, mode))
        parts.append(f"on{bs}={r['snr_db']:.1f}({r['max_ulp']}u)")
    for bs in (64, 512):
        r = oracle.compare_f32(oracle.run_box("Norm", x_rel, 2, block_size=bs), run_m(x_rel, bs, mode))
        parts.append(f"rel{bs}={r['snr_db']:.1f}({r['max_ulp']}u)")
    print(f"  mode={mode}: " + " | ".join(parts))

print("\n=== 2. All 5 real tracks at bs=512 AND bs=256 ===")
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for bs in (512, 256):
    for mode in (0, 1, 2, 4):
        snrs = []
        parts = []
        for clip in clips:
            cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
            xin = oracle.read_f32(cap_dir / "00_in.f32")
            ref = oracle.read_f32(cap_dir / "01_Norm.f32") if bs == 512 else oracle.run_box("Norm", xin, 2, block_size=bs)
            r = oracle.compare_f32(ref, run_m(xin, bs, mode))
            snrs.append(r["snr_db"])
            parts.append(f"{clip[:6]}={r['snr_db']:5.2f}")
        print(f"  bs={bs:3d} mode={mode}: mean={sum(snrs)/5:6.2f} dB | " + " ".join(parts))

print("\n=== 3. Test pf_init = 1e-7 / 5e-8 on stepped_pink & onset ===")
for pfi in (0.0, 1e-8, 5e-8, 1e-7, 2e-7):
    cap_dir = oracle.CAPTURES_DIR / "stepped_pink_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    ref = oracle.read_f32(cap_dir / "01_Norm.f32")
    r_sp = oracle.compare_f32(ref, run_m(xin, 512, 1, pf_init=pfi))
    r_on = oracle.compare_f32(oracle.run_box("Norm", x_on, 2, block_size=512), run_m(x_on, 512, 1, pf_init=pfi))
    print(f"  pf_init={pfi:.1e}: stepped_pink={r_sp['snr_db']:.2f} dB | onset512={r_on['snr_db']:.2f} dB ({r_on['max_ulp']}u)")
