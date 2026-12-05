"""Step 104:
1) DeEsser: include the EXACT S=0x3f800008 and inv_S=0x3f7ffff0 between de_pre and de_post!
   Test TDF2_f64 / vDSP_biquadD / TDF2_f32 on flavor=0 de=12 impulse AND real HF audio (32768 frames)!
2) OS1 49-tap 2x FIR:
   - Identify exact window matching w[0..24] INCLUDING w[24] = 0.0011775!
   - Test Gauss-Newton exact tap refinement on oracle(A=0.5) autocorrelation + oracle(A=1.65) X-ray!
"""
import array
import ctypes
import math
import struct
import subprocess
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# 1. DEESSER WITH EXACT S AND inv_S BETWEEN de_pre AND de_post!
# =========================================================================
print("=== 1. DEESSER WITH EXACT S=0x3f800008, inv_S=0x3f7ffff0 ===")
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void run_de_with_S(
    int mode,
    const double *c_pre,
    const double *c_post,
    const float *in,
    float *out,
    size_t n,
    float sf,
    float inv_sf
) {
    float *mid = (float*)malloc(n * sizeof(float));
    if (mode == 0) { // TDF2 f32 FMA
        float b0=c_pre[0], b1=c_pre[1], b2=c_pre[2], a1=c_pre[3], a2=c_pre[4];
        float z1=0, z2=0;
        for (size_t i=0;i<n;i++) {
            float x=in[i]; float y=fmaf(b0,x,z1);
            z1=fmaf(-a1,y,fmaf(b1,x,z2)); z2=fmaf(b2,x,-a2*y);
            mid[i] = (y * sf) * inv_sf;
        }
        b0=c_post[0]; b1=c_post[1]; b2=c_post[2]; a1=c_post[3]; a2=c_post[4];
        z1=0; z2=0;
        for (size_t i=0;i<n;i++) {
            float x=mid[i]; float y=fmaf(b0,x,z1);
            z1=fmaf(-a1,y,fmaf(b1,x,z2)); z2=fmaf(b2,x,-a2*y);
            out[i] = y;
        }
    } else if (mode == 1) { // TDF2 f64 state, f64 coeffs
        double b0=c_pre[0], b1=c_pre[1], b2=c_pre[2], a1=c_pre[3], a2=c_pre[4];
        double z1=0, z2=0;
        for (size_t i=0;i<n;i++) {
            double x=(double)in[i]; double y=b0*x+z1;
            z1=b1*x-a1*y+z2; z2=b2*x-a2*y;
            float yf = (float)y;
            mid[i] = (yf * sf) * inv_sf;
        }
        b0=c_post[0]; b1=c_post[1]; b2=c_post[2]; a1=c_post[3]; a2=c_post[4];
        z1=0; z2=0;
        for (size_t i=0;i<n;i++) {
            double x=(double)mid[i]; double y=b0*x+z1;
            z1=b1*x-a1*y+z2; z2=b2*x-a2*y;
            out[i] = (float)y;
        }
    } else if (mode == 2) { // TDF2 f64 state, f32 coeffs
        double b0=(float)c_pre[0], b1=(float)c_pre[1], b2=(float)c_pre[2], a1=(float)c_pre[3], a2=(float)c_pre[4];
        double z1=0, z2=0;
        for (size_t i=0;i<n;i++) {
            double x=(double)in[i]; double y=b0*x+z1;
            z1=b1*x-a1*y+z2; z2=b2*x-a2*y;
            float yf = (float)y;
            mid[i] = (yf * sf) * inv_sf;
        }
        b0=(float)c_post[0]; b1=(float)c_post[1]; b2=(float)c_post[2]; a1=(float)c_post[3]; a2=(float)c_post[4];
        z1=0; z2=0;
        for (size_t i=0;i<n;i++) {
            double x=(double)mid[i]; double y=b0*x+z1;
            z1=b1*x-a1*y+z2; z2=b2*x-a2*y;
            out[i] = (float)y;
        }
    } else if (mode == 3) { // vDSP_biquadD
        double *di = (double*)malloc(n*sizeof(double));
        double *do_ = (double*)malloc(n*sizeof(double));
        vDSP_biquad_SetupD s1 = vDSP_biquad_CreateSetupD(c_pre, 1);
        vDSP_biquad_SetupD s2 = vDSP_biquad_CreateSetupD(c_post, 1);
        double d1[4]={0}, d2[4]={0};
        for (size_t i=0;i<n;i++) di[i] = (double)in[i];
        vDSP_biquadD(s1, d1, di, 1, do_, 1, n);
        for (size_t i=0;i<n;i++) { float yf = (float)do_[i]; di[i] = (double)((yf * sf) * inv_sf); }
        vDSP_biquadD(s2, d2, di, 1, do_, 1, n);
        for (size_t i=0;i<n;i++) out[i] = (float)do_[i];
        vDSP_biquad_DestroySetupD(s1); vDSP_biquad_DestroySetupD(s2);
        free(di); free(do_);
    } else if (mode == 4) { // vDSP_biquad f32
        vDSP_biquad_Setup s1 = vDSP_biquad_CreateSetup(c_pre, 1);
        vDSP_biquad_Setup s2 = vDSP_biquad_CreateSetup(c_post, 1);
        float d1[4]={0}, d2[4]={0};
        vDSP_biquad(s1, d1, in, 1, mid, 1, n);
        for (size_t i=0;i<n;i++) mid[i] = (mid[i] * sf) * inv_sf;
        vDSP_biquad(s2, d2, mid, 1, out, 1, n);
        vDSP_biquad_DestroySetup(s1); vDSP_biquad_DestroySetup(s2);
    }
    free(mid);
}
"""
cp = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step104_de.c"
sp = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step104_de.dylib"
with open(cp, "w") as f: f.write(c_code)
subprocess.check_call(["clang", "-O2", "-shared", "-fPIC", "-framework", "Accelerate", "-lm", cp, "-o", sp])
lib104 = ctypes.CDLL(sp)
lib104.run_de_with_S.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_float, ctypes.c_float]

sr = 48000.0; f0 = 10000.0; Q = 1.0; G_db = 12.0
G = 10.0**(G_db / 20.0); w0 = 2.0 * math.pi * f0 / sr
sig_p = w0 / (2.0 * Q); wd = math.sqrt(max(0.0, w0*w0 - sig_p*sig_p))
a1_b = -2.0 * math.exp(-sig_p) * math.cos(wd)
a2_b = math.exp(-2.0 * sig_p)
def H2(w):
    x = w / w0
    return (1.0 + (G*G / (Q*Q) - 2.0)*x*x + x**4) / (1.0 + (1.0 / (Q*Q) - 2.0)*x*x + x**4)
def D2(w):
    c1 = math.cos(w); c2 = math.cos(2.0*w)
    return 1.0 + a1_b*a1_b + a2_b*a2_b + 2.0*a1_b*(1.0+a2_b)*c1 + 2.0*a2_b*c2
y0 = H2(0.0)*D2(0.0); y1 = H2(math.pi/3.0)*D2(math.pi/3.0); y2 = H2(2.0*math.pi/3.0)*D2(2.0*math.pi/3.0)
A1 = 0.5*(y1 - y2); A2 = (y0 - 1.5*y1 + 0.5*y2)/3.0; A0 = 0.5*(y1 + y2) + A2
u = math.sqrt(A0 + 2.0*A2 + 2.0*A1); v = math.sqrt(A0 + 2.0*A2 - 2.0*A1)
s02 = 0.5*(u + v); b1_b = 0.5*(u - v); disc = math.sqrt(max(0.0, s02*s02 - 4.0*A2))
b0_b = 0.5*(s02 + disc); b2_b = 0.5*(s02 - disc)
c_post = (ctypes.c_double*5)(b0_b, b1_b, b2_b, a1_b, a2_b)
c_pre  = (ctypes.c_double*5)(1.0/b0_b, a1_b/b0_b, a2_b/b0_b, b1_b/b0_b, b2_b/b0_b)

ov_de0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
          ("ControlFreakHF", 19, 12.0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
sig05 = array.array("f", [0.0]*512); sig05[0] = 0.5
inp05 = oracle.interleave([sig05, sig05])
ref05 = oracle.run_box("ControlFreakHF", inp05, 2, block_size=512, overrides=ov_de0)
ref05_L = array.array("f", [ref05[i*2] for i in range(512)])
sf = u2f(0x3f800008); inv_sf = f32(1.0 / sf)
print(f"Oracle y[0..5] = {[f'{ref05_L[i]:+.3e}' for i in range(6)]}")
for m, mn in [(0,"TDF2_f32_FMA"), (1,"TDF2_f64"), (2,"TDF2_f64s_f32c"), (3,"vDSP_biquadD"), (4,"vDSP_biquad")]:
    out_L = array.array("f", [0.0]*512)
    lib104.run_de_with_S(m, c_pre, c_post, as_f32_ptr(sig05), as_f32_ptr(out_L), 512, sf, inv_sf)
    print(f"  {mn:15s}: y[1..4]={[f'{out_L[i]:+.3e}' for i in range(1,5)]} | {oracle.fmt_cmp('vs oracle', oracle.compare_f32(ref05_L, out_L))}")

# Also test X-rayed coeffs from step80!
# b0_b = +2.5800102520, b1_b = -1.5723586159, b2_b = -0.1776235554, a1_b = -0.4400624023, a2_b = +0.2700909011
xr_post = (ctypes.c_double*5)(2.5800102520, -1.5723586159, -0.1776235554, -0.4400624023, 0.2700909011)
xr_pre  = (ctypes.c_double*5)(1.0/2.5800102520, -0.4400624023/2.5800102520, 0.2700909011/2.5800102520, -1.5723586159/2.5800102520, -0.1776235554/2.5800102520)
print("\nCompare Q_pole_3pt vs X-ray (step80) coeffs:")
for nm, a, b in zip(["b0","b1","b2","a1","a2"], [b0_b,b1_b,b2_b,a1_b,a2_b], [2.5800102520,-1.5723586159,-0.1776235554,-0.4400624023,0.2700909011]):
    print(f"  {nm}: Q_3pt={a:+.10f} (0x{f2u(f32(a)):08x}) | xray={b:+.10f} (0x{f2u(f32(b)):08x}) | diff={a-b:+.2e}")
for m, mn in [(1,"Xray TDF2_f64"), (3,"Xray vDSP_bqD")]:
    out_L = array.array("f", [0.0]*512)
    lib104.run_de_with_S(m, xr_pre, xr_post, as_f32_ptr(sig05), as_f32_ptr(out_L), 512, sf, inv_sf)
    print(f"  {mn:15s}: y[1..4]={[f'{out_L[i]:+.3e}' for i in range(1,5)]} | {oracle.fmt_cmp('vs oracle', oracle.compare_f32(ref05_L, out_L))}")

# =========================================================================
# 2. OS1: CHECK WINDOW CANDIDATES MATCHING w[0..24] INCLUDING w[24]=0.0011775!
# =========================================================================
print("\n=== 2. OS1 EXACT WINDOW SEARCH (INCLUDING w[24] = 0.0011775!) ===")
OS1_HALF = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864, -0.000000194, -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616, -0.000000064,  0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.000000005,
]
# Wait: check what w[24] is for Kaiser(M=25.4, beta=11.20) AND check Gaussian AND check Cosine^p AND check Nuttall/BH!
def i0(x):
    s = 1.0; term = 1.0
    for k in range(1, 40): term *= (x / (2.0 * k)) ** 2; s += term
    return s

# Check Kaiser with M = 25.0, 25.4, 25.5 at n=24:
for M, beta in [(24.0, 10.0), (25.0, 10.85), (25.4, 11.20), (25.5, 11.29), (26.0, 11.73)]:
    w24 = i0(beta * math.sqrt(max(0.0, 1.0 - (24.0/M)**2))) / i0(beta)
    print(f"  Kaiser(M={M}, beta={beta}): w[24] = {w24:.7f} (obs = 0.0011775)")

# Check 4-term cosine window a0 + a1*cos(pi*n/M) + a2*cos(2*pi*n/M) + a3*cos(3*pi*n/M) via least squares on w_obs!
w_obs = {}
for n in range(24):
    if n % 8 == 0 and n > 0: continue
    sc = 0.375 if n == 0 else math.sin(math.pi * 3.0 * n / 8.0) / (math.pi * n)
    w_obs[n] = OS1_HALF[n] / sc
w_obs[24] = 0.0011775

# Check Gaussian exp(-0.5 * (n / sigma)^2)
for si in range(700, 900, 10):
    sig_g = si * 0.01
    err = max(abs(math.exp(-0.5*(n/sig_g)**2) - w_obs[n]) for n in w_obs)
    if err < 0.01:
        print(f"  Gaussian(sigma={sig_g:.2f}): max_w_err = {err:.3e}")

# Check raised-cosine power: cos(pi * n / (2 * M))^p!
for M in [24.0, 25.0, 26.0, 27.0, 28.0]:
    best_p = (1e9, 0.0)
    for pi in range(200, 900, 5):
        p = pi * 0.01
        err = max(abs((math.cos(math.pi * n / (2.0 * M))**p) - w_obs[n]) for n in w_obs)
        if err < best_p[0]: best_p = (err, p)
    print(f"  cos^p(M={M}): best p={best_p[1]:.2f}, max_w_err={best_p[0]:.3e}")
