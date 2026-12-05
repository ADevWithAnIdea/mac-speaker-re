import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SR = 48000
DC = 1.0 / 65536.0

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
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
static inline double bs3d(double u){double a=fabs(u);if(a<1.0)return 2.0/3.0-a*a+0.5*a*a*a;if(a<2.0){double t=2.0-a;return t*t*t/6.0;}return 0.0;}
static inline double pwld(double L){if(L<=-29.0)return 8.0;if(L<=-12.0)return -(8.0/17.0)*(L+12.0);return -(2.0/12.0)*(L+12.0);}
static double eval_bsd(double L){int k0=(int)floor((L+12.0)/5.5);double v=0.0;for(int k=k0-1;k<=k0+2;k++){double Lk=-12.0+5.5*(double)k;v+=pwld(Lk)*bs3d((L-Lk)/5.5);}return v;}

void test_pfast_impl(const float *in2, float *out2, size_t n_frames, size_t bs, int mode) {
    /* mode 0: scalar fmaf, a_pf = (float)exp(-1/(48000*0.030))
     * mode 1: NormBiquad (3-tier TDF-II) with b0=1-a_pf, b1=0, a1=-a_pf
     * mode 2: vDSP_biquad with b0=1-a_pf, b1=0, a1=-a_pf
     * mode 3: vDSP_deq22 with b0=1-a_pf, b1=0, a1=-a_pf
     * mode 4: vDSP_biquadm (1 sec, 1 ch) with b0=1-a_pf, b1=0, a1=-a_pf
     * mode 5: scalar fmaf, a_pf = expf(-1.0f / (48000.0f * 0.030f))
     * mode 6: NormBiquad with a_pf = expf(-1.0f / (48000.0f * 0.030f))
     * mode 7: vDSP_biquad with f64 a_pf = exp(-1.0/(48000.0*0.030))
     * mode 8: scalar fmaf with f32 log10f + f32 eval_bsf + powf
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

    float a_pf = (mode == 5 || mode == 6) ? expf(-1.0f / (48000.0f * 0.030f)) : (float)exp(-1.0 / (sr * 0.030));
    float b_pf = 1.0f - a_pf;
    double ad = (mode == 7) ? exp(-1.0/(sr*0.030)) : (double)a_pf;
    double bd = (mode == 7) ? (1.0 - ad) : (double)b_pf;

    NBq pbq; nbq_init(&pbq, b_pf, 0.0f, 0.0f, -a_pf, 0.0f);
    double pc[5] = {bd, 0.0, 0.0, -ad, 0.0};
    vDSP_biquad_Setup pbq_v = vDSP_biquad_CreateSetup(pc, 1);
    float pbq_del[4] = {0};
    vDSP_biquadm_Setup pbq_m = vDSP_biquadm_CreateSetup(pc, 1, 1);
    float deq_c[5] = {b_pf, 0.0f, 0.0f, -a_pf, 0.0f};
    float deq_in[514] = {0}, deq_out[514] = {0};

    float p_fast = 0.0f;
    double L_det1 = -18.0;
    uint64_t sidx = 0, cidx = 0;
    float xL[512], xR[512], wL[512], wR[512], pbuf[512], pfbuf[512], u_buf[512], g_buf[512];

    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) { xL[i]=in2[2*(pos+i)]; xR[i]=in2[2*(pos+i)+1]; }
        if (cidx == 1) vDSP_biquadm_ResetState(mset);
        const float *ins[2] = {xL, xR}; float *outs[2] = {wL, wR};
        vDSP_biquadm(mset, ins, 1, outs, 1, n);
        for (size_t i=0;i<n;i++) pbuf[i] = wL[i]*wL[i] + wR[i]*wR[i];

        if (mode == 1 || mode == 6) {
            nbq_proc(&pbq, pbuf, pfbuf, n);
        } else if (mode == 2 || mode == 7) {
            vDSP_biquad(pbq_v, pbq_del, pbuf, 1, pfbuf, 1, n);
        } else if (mode == 3) {
            memcpy(deq_in + 2, pbuf, n * sizeof(float));
            vDSP_deq22(deq_in, 1, deq_c, deq_out, 1, n);
            memcpy(pfbuf, deq_out + 2, n * sizeof(float));
            deq_in[0] = deq_in[n]; deq_in[1] = deq_in[n+1];
            deq_out[0] = deq_out[n]; deq_out[1] = deq_out[n+1];
        } else if (mode == 4) {
            const float *pi[1] = {pbuf}; float *po[1] = {pfbuf};
            vDSP_biquadm(pbq_m, pi, 1, po, 1, n);
        } else {
            for (size_t i=0;i<n;i++) {
                p_fast = fmaf(a_pf, p_fast, b_pf * pbuf[i]);
                pfbuf[i] = p_fast;
            }
        }

        float pf_max = 0.0f;
        for (size_t i=0;i<n;i++) {
            if ((sidx & 63ULL) == 0ULL && pfbuf[i] > pf_max) pf_max = pfbuf[i];
            sidx++;
        }
        double Lf8 = (mode == 8) ? (double)(10.0f * log10f(pf_max > 1e-12f ? pf_max : 1e-12f) - 8.0f)
                                 : (10.0 * log10((double)pf_max > 1e-12 ? (double)pf_max : 1e-12) - 8.0);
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
    vDSP_biquad_DestroySetup(pbq_v);
    vDSP_biquadm_DestroySetup(pbq_m);
}
"""
c_path = SCRATCH / "p218_pf.c"
so_path = SCRATCH / "libp218_pf.dylib"
c_path.write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.test_pfast_impl.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]

print("=== 1. TEST p_fast REALIZATIONS ON 80 Hz, 1 kHz, 4 kHz ONSET (bs=512) ===")
n = 4096
stims = {}
for freq in (80.0, 1000.0, 4000.0):
    x = array.array("f", [0.0]*(2*n))
    for i in range(n):
        x[2*i] = math.sin(2.0*math.pi*freq*i/SR); x[2*i+1] = DC
    stims[freq] = (x, oracle.run_box("Norm", x, 2, block_size=512))

names = ["fmaf(f64->f32)", "NormBiquad", "vDSP_biquad", "vDSP_deq22", "vDSP_biquadm", "fmaf(expf)", "NormBq(expf)", "vDSP_bq(f64)", "fmaf+log10f"]
for mode in range(9):
    parts = []
    for freq in (80.0, 1000.0, 4000.0):
        x, ref = stims[freq]
        out = array.array("f", [0.0])*(2*n)
        lib.test_pfast_impl((ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), n, 512, mode)
        r = oracle.compare_f32(ref, out)
        parts.append(f"{int(freq):4d}Hz={r['snr_db']:6.2f}({r['max_ulp']:3d}u)")
    print(f"  {mode}:{names[mode]:14s} | " + " | ".join(parts))

print("\n=== 2. TRUE ISOLATED BRANCH 2 RELEASE (-12 dBFS 75 blks -> -36 dBFS 150 blks, p28=-36) ===")
def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

n1 = 75 * 512; n2 = 150 * 512
a12 = 10.0**(-12.0/20.0); a36 = 10.0**(-36.0/20.0)
x_b2r = array.array("f", [0.0]*(2*(n1+n2)))
for i in range(n1+n2):
    s = math.sin(2.0*math.pi*1000.0*i/SR) * (a12 if i < n1 else a36)
    x_b2r[2*i] = s; x_b2r[2*i+1] = s
yo = oracle.run_box("Norm", x_b2r, 2, block_size=512, overrides=[("Norm", 28, -36.0)])
lib2 = ctypes.CDLL(str(SCRATCH / "libp216_test.dylib"))
lib2.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib2.norm_create.restype = ctypes.c_void_p
lib2.norm_destroy.argtypes = [ctypes.c_void_p]
lib2.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib2.set_p216.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
lib2.set_p216(0, 0, 0, 11.71875, 1.25, 3.35, 600, 0)
yp = array.array("f", [0.0])*(2*(n1+n2))
st = lib2.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -36.0, 3.0, 0.0, 0.0, 0)
lib2.norm_process_interleaved(st, (ctypes.c_float*len(x_b2r)).from_buffer(x_b2r), (ctypes.c_float*len(yp)).from_buffer(yp), n1+n2, 512)
lib2.norm_destroy(st)
L_m0 = -36.0 + 0.66564
for b in range(70, 175, 5):
    i0, i1 = b*512+256, b*512+512
    ei = sum(x_b2r[2*(j-144)]**2+x_b2r[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(yp[2*j]**2+yp[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f"  b={b:3d}: Lo={Lo:9.5f} Lp={Lp:9.5f} (diff={Lp-Lo:+.6f})")
def getL(y, b):
    i0, i1 = b*512+256, b*512+512
    ei = sum(x_b2r[2*(j-144)]**2+x_b2r[2*(j-144)+1]**2 for j in range(i0,i1))
    return inv_bs(10*math.log10(sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))/ei))
La, Lb = getL(yo, 130), getL(yo, 160)
tau_b2_exact = -((160 - 130)*512.0/SR) / math.log((Lb - L_m0)/(La - L_m0))
print(f"  Exact measured tau_b2 (b=130->160): {tau_b2_exact:.7f} s (ln(10)={math.log(10):.7f}, 2.3157=2.3157)")
print("  B2 release segment (b=120..165):", oracle.fmt_cmp("B2_rel", oracle.compare_f32(yo[2*120*512:2*165*512], yp[2*120*512:2*165*512])))
