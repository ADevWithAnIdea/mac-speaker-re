import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")

c_code = r"""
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

static inline float bs3f(float u){float a=fabsf(u);if(a<1.0f)return (2.0f/3.0f)-a*a+0.5f*a*a*a;if(a<2.0f){float t=2.0f-a;return (t*t*t)/6.0f;}return 0.0f;}
static inline float pwlf(float L){if(L<=-29.0f)return 8.0f;if(L<=-12.0f)return -(8.0f/17.0f)*(L+12.0f);return -(2.0f/12.0f)*(L+12.0f);}
static float eval_bsf(float L){int k0=(int)floorf((L+12.0f)/5.5f);float v=0.0f;for(int k=k0-1;k<=k0+2;k++){float Lk=-12.0f+5.5f*(float)k;v+=pwlf(Lk)*bs3f((L-Lk)/5.5f);}return v;}

/* Analytical cubic B-spline convolution of piecewise-linear curve with 2 kinks at K1=-29, K2=-12!
 *Wait: the exact convolution of a piecewise-linear function with a uniform cubic B-spline (knots at L_k)
 * is a uniform cubic B-spline with coefficients pwl(L_k) ONLY IF the kinks lie on knots — wait:
 * -12 IS a knot, while -29 is NOT a knot of -12 + 5.5*k (-28.5 is!).
 * What if the knots are centered at -29 or -12, OR what if it's f32 Horner cubic B-spline on [-12+5.5*k]?
 */
static float eval_bsf_horner(float L) {
    float s = (L + 12.0f) / 5.5f;
    int k0 = (int)floorf(s);
    float t = s - (float)k0;
    float p0 = pwlf(-12.0f + 5.5f * (float)(k0 - 1));
    float p1 = pwlf(-12.0f + 5.5f * (float)(k0));
    float p2 = pwlf(-12.0f + 5.5f * (float)(k0 + 1));
    float p3 = pwlf(-12.0f + 5.5f * (float)(k0 + 2));
    float t2 = t * t, t3 = t2 * t;
    float w0 = (1.0f - 3.0f*t + 3.0f*t2 - t3) / 6.0f;
    float w1 = (4.0f - 6.0f*t2 + 3.0f*t3) / 6.0f;
    float w2 = (1.0f + 3.0f*t + 3.0f*t2 - 3.0f*t3) / 6.0f;
    float w3 = t3 / 6.0f;
    return w0*p0 + w1*p1 + w2*p2 + w3*p3;
}

void run_dc_nbq(float L, float dc, size_t n_frames, size_t bs, int mode, float *out2) {
    /* mode 0: double eval_bsd + double pow
     * mode 1: float eval_bsf + powf
     * mode 2: float eval_bsf + expf(gdb * 0.11512925464970229f)
     * mode 3: float eval_bsf + __exp10f(gdb * 0.05f)
     * mode 4: float eval_bsf_horner + powf
     * mode 5: float eval_bsf_horner + expf(gdb * (ln10/20))
     * mode 6: float eval_bsf_horner + __exp10f(gdb * 0.05f)
     * mode 7: double eval_bsd + powf(10.0f, (float)gdb / 20.0f)
     * mode 8: double eval_bsd + expf((float)gdb * (float)(M_LN10 / 20.0))
     * mode 9: double eval_bsd + __exp10f((float)gdb * 0.05f)
     * mode 10: u = (float)pow(10.0, eval_bsd(L)/20.0), z1 = (float)((double)u * (1.0 - (double)b0f))
     */
    const double sr = 48000.0;
    double k200 = tan(M_PI * 200.0 / sr);
    float b0f = (float)(k200 / (1.0 + k200));
    float a1f = (float)((k200 - 1.0) / (1.0 + k200));
    NBq bq; nbq_init(&bq, b0f, b0f, 0.0f, a1f, 0.0f);

    float u = 1.0f;
    if (mode == 0 || mode == 10) u = (float)pow(10.0, eval_bsd((double)L) / 20.0);
    else if (mode == 1) u = powf(10.0f, eval_bsf(L) / 20.0f);
    else if (mode == 2) u = expf(eval_bsf(L) * (float)(M_LN10 / 20.0));
    else if (mode == 3) u = __exp10f(eval_bsf(L) * 0.05f);
    else if (mode == 4) u = powf(10.0f, eval_bsf_horner(L) / 20.0f);
    else if (mode == 5) u = expf(eval_bsf_horner(L) * (float)(M_LN10 / 20.0));
    else if (mode == 6) u = __exp10f(eval_bsf_horner(L) * 0.05f);
    else if (mode == 7) u = powf(10.0f, (float)eval_bsd((double)L) / 20.0f);
    else if (mode == 8) u = expf((float)eval_bsd((double)L) * (float)(M_LN10 / 20.0));
    else if (mode == 9) u = __exp10f((float)eval_bsd((double)L) * 0.05f);

    if (mode == 10) bq.z1 = (float)((double)u * (1.0 - (double)b0f));
    else bq.z1 = u * (1.0f - b0f);

    float dbuf[2*144]; memset(dbuf, 0, sizeof(dbuf)); size_t dpos = 0;
    float ubuf[512], gbuf[512];
    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) ubuf[i] = u;
        nbq_proc(&bq, ubuf, gbuf, n);
        for (size_t i=0;i<n;i++) {
            size_t base = dpos*2;
            float dl = dbuf[base], dr = dbuf[base+1];
            dbuf[base] = dc; dbuf[base+1] = dc;
            dpos++; if (dpos == 144) dpos = 0;
            out2[2*(pos+i)] = dl * gbuf[i];
            out2[2*(pos+i)+1] = dr * gbuf[i];
        }
    }
}
"""
c_path = SCRATCH / "p224_nbq.c"
so_path = SCRATCH / "libp224_nbq.dylib"
c_path.write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.run_dc_nbq.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]

DC = 1.0 / 65536.0
x_dc = array.array("f", [DC] * (2 * 512))
Ls = [-40.0, -34.0, -30.0, -29.09, -29.0, -28.98, -28.65, -28.0, -24.0, -20.0, -18.0, -14.0, -12.0, -11.95, -11.86, -11.5, -10.0, -6.0, 0.0]

for bs in (1, 4, 8, 512):
    print(f"\n=== bs={bs} ===")
    refs = {L: oracle.run_box("Norm", x_dc, 2, block_size=bs, overrides=[("Norm", 28, float(L))]) for L in Ls}
    for mode in range(11):
        ulps = []
        zeros = 0
        for L in Ls:
            out = array.array("f", [0.0]) * (2 * 512)
            lib.run_dc_nbq(L, DC, 512, bs, mode, (ctypes.c_float*len(out)).from_buffer(out))
            u = oracle.compare_f32(refs[L], out)["max_ulp"]
            if u == 0: zeros += 1
            ulps.append((L, u))
        mx = max(u for _, u in ulps)
        bad = " ".join(f"{L}:{u}u" for L, u in ulps if u > 0)
        print(f"  mode={mode:2d}: {zeros:2d}/{len(Ls)} 0-ULP, max={mx:2d}u | {bad[:90]}")
