import array, ctypes, math, struct, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")

c_code = r"""
#include <math.h>
#include <stdint.h>
#pragma STDC FP_CONTRACT OFF

static inline float bs3f(float u){float a=fabsf(u);if(a<1.0f)return (2.0f/3.0f)-a*a+0.5f*a*a*a;if(a<2.0f){float t=2.0f-a;return (t*t*t)/6.0f;}return 0.0f;}
static inline float pwl_y(float L){
    if(L<=-29.0f) return L + 8.0f;
    if(L<=-12.0f) return L - (8.0f/17.0f)*(L+12.0f);
    return L - (2.0f/12.0f)*(L+12.0f);
}
static inline float pwl_y_alt(float L){
    /* Written directly as output loudness: slope 1 below -29, slope 9/17 on [-29,-12], slope 10/12 above -12 */
    if(L<=-29.0f) return L + 8.0f;
    if(L<=-12.0f) return -12.0f + (9.0f/17.0f)*(L+12.0f);
    return -12.0f + (10.0f/12.0f)*(L+12.0f);
}
static float eval_y_bs(float L, int alt) {
    int k0 = (int)floorf((L + 12.0f) / 5.5f);
    float v = 0.0f;
    for (int k = k0 - 1; k <= k0 + 2; k++) {
        float Lk = -12.0f + 5.5f * (float)k;
        float yk = alt ? pwl_y_alt(Lk) : pwl_y(Lk);
        v += yk * bs3f((L - Lk) / 5.5f);
    }
    return v - L;
}
static float eval_y_horner(float L, int alt) {
    float s = (L + 12.0f) / 5.5f;
    int k0 = (int)floorf(s);
    float t = s - (float)k0;
    float p[4];
    for (int j=0;j<4;j++) {
        float Lk = -12.0f + 5.5f * (float)(k0 - 1 + j);
        p[j] = alt ? pwl_y_alt(Lk) : pwl_y(Lk);
    }
    float t2 = t*t, t3 = t2*t;
    float w0 = (1.0f - 3.0f*t + 3.0f*t2 - t3) / 6.0f;
    float w1 = (4.0f - 6.0f*t2 + 3.0f*t3) / 6.0f;
    float w2 = (1.0f + 3.0f*t + 3.0f*t2 - 3.0f*t3) / 6.0f;
    float w3 = t3 / 6.0f;
    return (w0*p[0] + w1*p[1] + w2*p[2] + w3*p[3]) - L;
}
/* Also test exact cubic Bezier / Catmull-Rom / 0.1 dB LUT of gain_dB or u_lin! */
static inline double bs3d(double u){double a=fabs(u);if(a<1.0)return 2.0/3.0-a*a+0.5*a*a*a;if(a<2.0){double t=2.0-a;return t*t*t/6.0;}return 0.0;}
static inline double pwld(double L){if(L<=-29.0)return 8.0;if(L<=-12.0)return -(8.0/17.0)*(L+12.0);return -(2.0/12.0)*(L+12.0);}
static double eval_bsd(double L){int k0=(int)floor((L+12.0)/5.5);double v=0.0;for(int k=k0-1;k<=k0+2;k++){double Lk=-12.0+5.5*(double)k;v+=pwld(Lk)*bs3d((L-Lk)/5.5);}return v;}

float eval_mode(float L, int mode) {
    float gdb;
    if (mode == 0) gdb = eval_y_bs(L, 0);
    else if (mode == 1) gdb = eval_y_bs(L, 1);
    else if (mode == 2) gdb = eval_y_horner(L, 0);
    else if (mode == 3) gdb = eval_y_horner(L, 1);
    else if (mode == 4) return expf(eval_y_bs(L, 1) * (float)(M_LN10 / 20.0));
    else if (mode == 5) return expf(eval_y_horner(L, 1) * (float)(M_LN10 / 20.0));
    else if (mode == 6) return __exp10f(eval_y_bs(L, 1) * 0.05f);
    else if (mode == 7) {
        /* Test cubic B-spline with f32 knots anchored at -70.0 instead of -12.0! Wait: -12 + 5.5*k = -72.5, -67.0... */
        /* Test de Boor / f32 powf on exact double eval_bsd */
        return powf(10.0f, (float)eval_bsd((double)L) / 20.0f);
    }
    else if (mode == 8) {
        /* Test linear LUT of u_lin or gdb with spacing 0.05 or 0.025 or 1/32? */
        float step = 1.0f / 32.0f;
        float idx = (L + 70.0f) / step;
        int i0 = (int)floorf(idx);
        float f = idx - (float)i0;
        float g0 = (float)eval_bsd(-70.0 + i0 * (double)step);
        float g1 = (float)eval_bsd(-70.0 + (i0 + 1) * (double)step);
        return powf(10.0f, (g0 + f * (g1 - g0)) / 20.0f);
    }
    else return (float)pow(10.0, eval_bsd((double)L) / 20.0);
    return powf(10.0f, gdb / 20.0f);
}
"""
c_path = SCRATCH / "p226_curve.c"
so_path = SCRATCH / "libp226_curve.dylib"
c_path.write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.eval_mode.argtypes = [ctypes.c_float, ctypes.c_int]
lib.eval_mode.restype = ctypes.c_float

def f2i(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def i2f(i): return struct.unpack("<f", struct.pack("<I", i))[0]

# Exact u_ora recovered from p225 (18/19 hit [0,0,0,0] across bs=1,4,8,512!)
# Recompute exact u_ora ints from p225 values:
def bs3(u):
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
    return sum(pwl(-12.0+5.5*k)*bs3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))

targets = [
    (-40.00, 0), (-34.00, 0), (-30.00, 0), (-29.09, -2), (-29.00, -1), (-28.98, -2),
    (-28.65, -1), (-28.00, -2), (-24.00, +1), (-20.00, -1), (-18.00, 0), (-14.00, -1),
    (-12.00, 0), (-11.95, -3), (-11.86, -2), (-11.50, -1), (-10.00, +1), (-6.00, -1), (0.00, 0),
]
u_ora = {L: f2i(10.0**(eval_bs(L)/20.0)) + du for L, du in targets}

for mode in range(10):
    diffs = []
    zeros = 0
    for L, _ in targets:
        um = f2i(lib.eval_mode(L, mode))
        d = um - u_ora[L]
        if d == 0: zeros += 1
        diffs.append((L, d))
    mx = max(abs(d) for _, d in diffs)
    s_bad = " ".join(f"{L}:{d:+d}" for L, d in diffs if d != 0)
    print(f"mode={mode}: {zeros:2d}/19 0-ULP, max={mx}u | {s_bad[:90]}")
