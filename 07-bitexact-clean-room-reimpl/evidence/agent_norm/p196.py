import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline float bs3f(float u){float a=fabsf(u);if(a<1.0f)return (2.0f/3.0f)-a*a+0.5f*a*a*a;if(a<2.0f){float t=2.0f-a;return (t*t*t)/6.0f;}return 0.0f;}
static inline float pwlf(float L){if(L<=-29.0f)return 8.0f;if(L<=-12.0f)return -(8.0f/17.0f)*(L+12.0f);return -(2.0f/12.0f)*(L+12.0f);}
static float eval_bsf(float L){int k0=(int)floorf((L+12.0f)/5.5f);float v=0.0f;for(int k=k0-1;k<=k0+2;k++){float Lk=-12.0f+5.5f*(float)k;v+=pwlf(Lk)*bs3f((L-Lk)/5.5f);}return v;}

static inline double bs3d(double u){double a=fabs(u);if(a<1.0)return 2.0/3.0-a*a+0.5*a*a*a;if(a<2.0){double t=2.0-a;return t*t*t/6.0;}return 0.0;}
static inline double pwld(double L){if(L<=-29.0)return 8.0;if(L<=-12.0)return -(8.0/17.0)*(L+12.0);return -(2.0/12.0)*(L+12.0);}
static double eval_bsd(double L){int k0=(int)floor((L+12.0)/5.5);double v=0.0;for(int k=k0-1;k<=k0+2;k++){double Lk=-12.0+5.5*(double)k;v+=pwld(Lk)*bs3d((L-Lk)/5.5);}return v;}

/* Test static gain curve formulas for L -> linear gain u */
float test_static_u(float L, int mode) {
    /* mode 0: double eval_bsd + double pow(10, gdb/20) -> float
     * mode 1: float eval_bsf + powf(10.0f, gdb/20.0f)
     * mode 2: float eval_bsf + expf(gdb * (ln10/20))
     * mode 3: double eval_bsd on L_eff = max(L, 10*log10f(powf(10.0f, L/10.0f))) + double pow
     * mode 4: float eval_bsf on L_eff = max(L, 10*log10f(powf(10.0f, L/10.0f))) + powf
     * mode 5: double eval_bsd with 0.1 dB LUT (linear interp) on [-70, 0] -> float pow
     * mode 6: double eval_bsd with 0.05 dB LUT (linear interp)
     * mode 7: float eval_bsf + exp10f(gdb/20.0f)
     * mode 8: double eval_bsd + __exp10f((float)gdb * 0.05f)
     */
    if (mode == 0) return (float)pow(10.0, eval_bsd((double)L) / 20.0);
    if (mode == 1) return powf(10.0f, eval_bsf(L) / 20.0f);
    if (mode == 2) return expf(eval_bsf(L) * (float)(M_LN10 / 20.0));
    if (mode == 3) {
        float p = powf(10.0f, L / 10.0f);
        float Lb = 10.0f * log10f(p);
        double Le = (Lb > L) ? (double)Lb : (double)L;
        return (float)pow(10.0, eval_bsd(Le) / 20.0);
    }
    if (mode == 4) {
        float p = powf(10.0f, L / 10.0f);
        float Lb = 10.0f * log10f(p);
        float Le = (Lb > L) ? Lb : L;
        return powf(10.0f, eval_bsf(Le) / 20.0f);
    }
    if (mode == 5 || mode == 6) {
        double step = (mode == 5) ? 0.1 : 0.05;
        double idx = ((double)L + 70.0) / step;
        int i0 = (int)floor(idx);
        double f = idx - (double)i0;
        double g0 = eval_bsd(-70.0 + i0 * step);
        double g1 = eval_bsd(-70.0 + (i0 + 1) * step);
        return (float)pow(10.0, (g0 + f * (g1 - g0)) / 20.0);
    }
    if (mode == 7) return __exp10f(eval_bsf(L) * 0.05f);
    if (mode == 8) return __exp10f((float)eval_bsd((double)L) * 0.05f);
    return 1.0f;
}

/* Test Branch 1 onset precision variants */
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

void test_b1_onset(const float *in2, float *out2, size_t n_frames, size_t bs, int pmode) {
    /* pmode 0: f32 fmaf(a_pf, p_fast, b_pf * pf_in), a_pf=(float)exp(-1/(48000*0.030))
     * pmode 1: f64 p_fast, a_pf=exp(-1/(48000*0.030))
     * pmode 2: f32 non-FMA: a_pf*p_fast + b_pf*pf_in
     * pmode 3: f32 1-pole biquad (TDF-II / bilinear 1/(2*pi*0.030) = 5.30516 Hz!)
     * pmode 4: f32 p_fast + b_pf * (pf_in - p_fast)
     * pmode 5: f32 1-pole biquad (b0 = 1 - exp(-1/(sr*0.030)), a1 = -exp(-1/(sr*0.030)), vDSP_deq22/biquad!)
     * pmode 6: f32 fmaf, tau = 0.030 -> alpha = 1 / (1 + 1/(sr*0.030)) (backward Euler)
     * pmode 7: f32 fmaf, b_pf = 1/(sr*0.030), a_pf = 1 - b_pf (forward Euler)
     * pmode 8: f32 fmaf, but sample_idx % 64 == 63 (END of 64-sample block instead of start!)
     * pmode 9: f32 fmaf, sample_idx % 64 == 0, but p_fast updated AFTER checking sample_idx % 64 == 0!
     */
    const double sr = 48000.0;
    double s1[5] = {1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585};
    double k80 = tan(M_PI * 80.0 / sr), n80 = 1.0 / (1.0 + sqrt(2.0)*k80 + k80*k80);
    double s2[5] = {n80, -2.0*n80, n80, 2.0*(k80*k80 - 1.0)*n80, (1.0 - sqrt(2.0)*k80 + k80*k80)*n80};
    for (int k=0;k<5;k++) { s1[k]=(double)(float)s1[k]; s2[k]=(double)(float)s2[k]; }
    double scm[20];
    for (int c=0;c<2;c++) for (int k=0;k<5;k++) { scm[(0*2+c)*5+k]=s1[k]; scm[(1*2+c)*5+k]=s2[k]; }
    vDSP_biquadm_Setup mset = vDSP_biquadm_CreateSetup(scm, 2, 2);

    double k200=tan(M_PI*200.0/sr);
    float b0_200=(float)(k200/(1.0+k200)), a1_200=(float)((k200-1.0)/(1.0+k200));
    NBq gbq; nbq_init(&gbq, b0_200, b0_200, 0, a1_200, 0);
    gbq.z1 = (float)pow(10.0, eval_bsd(-18.0)/20.0) * (1.0f - b0_200);
    float dbuf[2*144]; memset(dbuf, 0, sizeof(dbuf)); size_t dpos=0;

    double a_pfd = exp(-1.0/(sr*0.030)), b_pfd = 1.0 - a_pfd;
    float a_pf = (float)a_pfd, b_pf = 1.0f - a_pf;
    if (pmode == 6) { a_pf = (float)(1.0 / (1.0 + 1.0/(sr*0.030))); b_pf = 1.0f - a_pf; }
    if (pmode == 7) { b_pf = (float)(1.0 / (sr*0.030)); a_pf = 1.0f - b_pf; }

    /* Bilinear 1st order at fc = 1/(2*pi*0.030) for pmode 3 */
    double k_p = tan(M_PI * (1.0 / (2.0 * M_PI * 0.030)) / sr);
    float bp0 = (float)(k_p / (1.0 + k_p)), ap1 = (float)((k_p - 1.0) / (1.0 + k_p));
    NBq pbq; nbq_init(&pbq, bp0, bp0, 0, ap1, 0);

    float p_fast = 0.0f; double p_fastd = 0.0;
    double L_det1 = -18.0;
    uint64_t sidx = 0, cidx = 0;
    float xL[512], xR[512], wL[512], wR[512], pbuf[512], pfbuf[512], u_buf[512], g_buf[512];

    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) { xL[i]=in2[2*(pos+i)]; xR[i]=in2[2*(pos+i)+1]; }
        if (cidx == 1) vDSP_biquadm_ResetState(mset);
        const float *ins[2] = {xL, xR}; float *outs[2] = {wL, wR};
        vDSP_biquadm(mset, ins, 1, outs, 1, n);
        if (pmode == 3) {
            for (size_t i=0;i<n;i++) pbuf[i] = wL[i]*wL[i] + wR[i]*wR[i];
            nbq_proc(&pbq, pbuf, pfbuf, n);
        }
        double pf_max = 0.0;
        for (size_t i=0;i<n;i++) {
            float pf_in = wL[i]*wL[i] + wR[i]*wR[i];
            if (pmode == 9 && (sidx & 63ULL) == 0ULL) {
                if ((double)p_fast > pf_max) pf_max = (double)p_fast;
            }
            if (pmode == 0 || pmode == 6 || pmode == 7 || pmode == 8 || pmode == 9) p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);
            else if (pmode == 1) { p_fastd = a_pfd * p_fastd + b_pfd * ((double)wL[i]*wL[i] + (double)wR[i]*wR[i]); p_fast = (float)p_fastd; }
            else if (pmode == 2) p_fast = a_pf * p_fast + b_pf * pf_in;
            else if (pmode == 3) p_fast = pfbuf[i];
            else if (pmode == 4) p_fast = p_fast + b_pf * (pf_in - p_fast);
            else if (pmode == 5) {
                double pf_d = (double)wL[i]*wL[i] + (double)wR[i]*wR[i];
                p_fastd = (double)a_pf * p_fastd + (double)b_pf * pf_d;
                p_fast = (float)p_fastd;
            }
            if (pmode == 8) {
                if ((sidx & 63ULL) == 63ULL && (double)p_fast > pf_max) pf_max = (double)p_fast;
            } else if (pmode != 9) {
                if ((sidx & 63ULL) == 0ULL) {
                    double cur = (pmode == 1 || pmode == 5) ? p_fastd : (double)p_fast;
                    if (cur > pf_max) pf_max = cur;
                }
            }
            sidx++;
        }
        double Lf8 = 10.0 * log10(pf_max > 1e-12 ? pf_max : 1e-12) - 8.0;
        if (Lf8 >= L_det1) L_det1 = Lf8;
        cidx++;
        float u = (float)pow(10.0, eval_bsd(L_det1)/20.0);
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
c_path = SCRATCH / "p196_test.c"
so_path = SCRATCH / "libp196.dylib"
c_path.write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.test_static_u.argtypes = [ctypes.c_float, ctypes.c_int]
lib.test_static_u.restype = ctypes.c_float
lib.test_b1_onset.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]

print("=== 1. STATIC B-SPLINE MODES ACROSS 15 POINTS (including -29.0, -28.65, -11.95, -11.5) ===")
DC = 1.0 / 65536.0
x_dc = array.array("f", [DC] * (2 * 512))
Ls = [-34.0, -30.0, -29.05, -29.0, -28.95, -28.65, -28.60, -24.0, -18.0, -12.0, -11.95, -11.75, -11.50, -11.20, 0.0]
ora_g = []
for L in Ls:
    y = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, float(L))])
    # Extract steady gain (note: 200Hz smoother has exact DC gain = g_init * (1 - eps) in 8-wide; compare against mode 0!)
    ora_g.append(y[2*511] / DC)
# Note: in our 200 Hz smoother, y[511]/DC = u * smoother_dc_factor, so compare ratios or compare u directly using mode 0's known 0 ULP at -34,-30,-18,-12,0!
# Better: compute smoother output for each u! Actually just compare u(mode) vs u(mode 0) at -29.0, -28.65, -11.95, -11.50!
for mode in range(9):
    max_err_db = 0.0
    errs = []
    for L, go in zip(Ls, ora_g):
        u0 = lib.test_static_u(L, 0)
        um = lib.test_static_u(L, mode)
        # Since mode 0 gives g0 = go * (g_prd0 / g_ora), wait: let's compute err_db = 20*log10(um / go) - dc_bias
        # At L=-18.0, mode 0 is 0 ULP, so dc_bias = 20*log10(u0(-18) / ora_g(-18))
        pass
    dc_ratio = ora_g[Ls.index(-18.0)] / lib.test_static_u(-18.0, 0)
    for L, go in zip(Ls, ora_g):
        um = lib.test_static_u(L, mode)
        gp = um * dc_ratio
        ed = abs(20.0 * math.log10(gp / go))
        max_err_db = max(max_err_db, ed)
        if L in (-29.0, -28.65, -11.95, -11.50):
            errs.append(f"{L}:{(20*math.log10(gp/go))*1e6:+.2f}")
    print(f"  mode={mode}: max_err={max_err_db*1e6:6.2f}e-6 dB | " + "  ".join(errs))

print("\n=== 2. BRANCH 1 ONSET PRECISION MODES (80 Hz, 1 kHz, 4 kHz, bs=512) ===")
SR = 48000; n = 4096
stims = {}
for freq in (80.0, 1000.0, 4000.0):
    x = array.array("f", [0.0]*(2*n))
    for i in range(n):
        x[2*i] = math.sin(2*math.pi*freq*i/SR); x[2*i+1] = DC
    stims[freq] = (x, oracle.run_box("Norm", x, 2, block_size=512))

for pmode in range(10):
    parts = []
    for freq in (80.0, 1000.0, 4000.0):
        x, ref = stims[freq]
        out = array.array("f", [0.0])*(2*n)
        lib.test_b1_onset((ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), n, 512, pmode)
        r = oracle.compare_f32(ref, out)
        parts.append(f"{int(freq):4d}Hz={r['snr_db']:6.2f}({r['max_ulp']:3d}u)")
    print(f"  pmode={pmode}: " + " | ".join(parts))
