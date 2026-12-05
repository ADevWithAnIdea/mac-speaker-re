"""Step 103:
1) Check stage09_cfrk.c on os=1 A=0.5 impulse (does vDSP_conv itself give diff(p1-m1) = -4.47e-8?!)
   AND check if os=1 uses vDSP_convD or polyphase 25/24-tap branches or float32 vDSP_conv!
2) Test DeEsser (HF sat_only os=0 de=12) with double-precision TDF-II, DF-I, DF-II, vDSP_biquadD,
   and check exact coefficients (f64 vs f32 Q_pole_3pt vs X-ray) on BOTH flavor=0 de=12 impulse AND full HF sat_only os=0 de=12!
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
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# 1. CHECK stage09_cfrk.c ON os=1 flavor=0 de=0 A=0.5 IMPULSE!
# =========================================================================
print("=== 1. OS1 A=0.5 IMPULSE: ORACLE vs stage09_cfrk.c (vDSP_conv) ===")
ov_os = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1),
         ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
sig = [0.0]*512; sig[100] = 0.5
inp = oracle.interleave([array.array("f", sig), array.array("f", sig)])
ref_os = oracle.run_box("ControlFreakHF", inp, 2, block_size=512, overrides=ov_os)
pred_os = Stage09ControlFreak.from_introspect("ControlFreakHF", enable_limiter=0, os_mode=1, sat_flavor=0, deesser_strength=0.0, max_sat_db=20.0).process_interleaved(inp, 2, 512)
print("  " + oracle.fmt_cmp("os1 A=0.5 impulse", oracle.compare_f32(ref_os, pred_os)))
for m in range(-6, 7):
    r = ref_os[(124+m)*2]/0.5; p = pred_os[(124+m)*2]/0.5
    print(f"  m={m:+2d}: ref={r:+.10f} pred={p:+.10f} err={p-r:+.3e} ulp={f2u(pred_os[(124+m)*2])-f2u(ref_os[(124+m)*2]):+d}")

# Check ALL lags m=-25..+25 on oracle (is m=-25 or +25 nonzero?!)
print("\n  Check boundary lags m=-26..-23 and +23..+26:")
for m in [-26, -25, -24, -23, 23, 24, 25, 26]:
    print(f"    m={m:+3d}: ref={ref_os[(124+m)*2]/0.5:+.10e}")

# =========================================================================
# 2. DEESSER: TEST DOUBLE STATE (vDSP_biquadD, TDF2_d, DFI_d, DFII_d) & COEFFS!
# =========================================================================
print("\n=== 2. DEESSER BIQUAD REALIZATION & COEFF PRECISION ===")
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void run_de_pair(
    int mode,
    const double *c_pre,
    const double *c_post,
    const float *in,
    float *out,
    size_t n
) {
    // mode 0: scalar TDF-II f32 FMA (f32 coeffs) [current]
    // mode 1: scalar TDF-II f64 state, f64 coeffs
    // mode 2: scalar TDF-II f64 state, f32 coeffs
    // mode 3: vDSP_biquadD (f64 coeffs, f64 state)
    // mode 4: vDSP_biquad  (f32 state)
    // mode 5: DF-I f64 state, f64 coeffs
    // mode 6: DF-II f64 state, f64 coeffs
    // mode 7: TDF-II f64 state, f64 coeffs, NO f32 round between pre and post? (Wait: saturator sits between pre & post -> MUST be f32 between!)
    float *mid = (float*)malloc(n * sizeof(float));
    if (mode == 0) {
        const double *cs[2] = { c_pre, c_post };
        const float *src[2] = { in, mid };
        float *dst[2] = { mid, out };
        for (int k = 0; k < 2; k++) {
            float b0=cs[k][0], b1=cs[k][1], b2=cs[k][2], a1=cs[k][3], a2=cs[k][4];
            float z1=0, z2=0;
            for (size_t i = 0; i < n; i++) {
                float x = src[k][i];
                float y = fmaf(b0, x, z1);
                z1 = fmaf(-a1, y, fmaf(b1, x, z2));
                z2 = fmaf(b2, x, -a2 * y);
                dst[k][i] = y;
            }
        }
    } else if (mode == 1 || mode == 2) {
        const double *cs[2] = { c_pre, c_post };
        const float *src[2] = { in, mid };
        float *dst[2] = { mid, out };
        for (int k = 0; k < 2; k++) {
            double b0 = (mode==2) ? (double)(float)cs[k][0] : cs[k][0];
            double b1 = (mode==2) ? (double)(float)cs[k][1] : cs[k][1];
            double b2 = (mode==2) ? (double)(float)cs[k][2] : cs[k][2];
            double a1 = (mode==2) ? (double)(float)cs[k][3] : cs[k][3];
            double a2 = (mode==2) ? (double)(float)cs[k][4] : cs[k][4];
            double z1=0, z2=0;
            for (size_t i = 0; i < n; i++) {
                double x = (double)src[k][i];
                double y = b0 * x + z1;
                z1 = b1 * x - a1 * y + z2;
                z2 = b2 * x - a2 * y;
                dst[k][i] = (float)y;
            }
        }
    } else if (mode == 3) {
        double *di = (double*)malloc(n*sizeof(double));
        double *do_ = (double*)malloc(n*sizeof(double));
        vDSP_biquad_SetupD s1 = vDSP_biquad_CreateSetupD(c_pre, 1);
        vDSP_biquad_SetupD s2 = vDSP_biquad_CreateSetupD(c_post, 1);
        double d1[4]={0}, d2[4]={0};
        for (size_t i=0;i<n;i++) di[i] = (double)in[i];
        vDSP_biquadD(s1, d1, di, 1, do_, 1, n);
        for (size_t i=0;i<n;i++) di[i] = (double)(float)do_[i];
        vDSP_biquadD(s2, d2, di, 1, do_, 1, n);
        for (size_t i=0;i<n;i++) out[i] = (float)do_[i];
        vDSP_biquad_DestroySetupD(s1); vDSP_biquad_DestroySetupD(s2);
        free(di); free(do_);
    } else if (mode == 4) {
        vDSP_biquad_Setup s1 = vDSP_biquad_CreateSetup(c_pre, 1);
        vDSP_biquad_Setup s2 = vDSP_biquad_CreateSetup(c_post, 1);
        float d1[4]={0}, d2[4]={0};
        vDSP_biquad(s1, d1, in, 1, mid, 1, n);
        vDSP_biquad(s2, d2, mid, 1, out, 1, n);
        vDSP_biquad_DestroySetup(s1); vDSP_biquad_DestroySetup(s2);
    } else if (mode == 5) { // DF-I f64
        const double *cs[2] = { c_pre, c_post };
        const float *src[2] = { in, mid };
        float *dst[2] = { mid, out };
        for (int k = 0; k < 2; k++) {
            double b0=cs[k][0], b1=cs[k][1], b2=cs[k][2], a1=cs[k][3], a2=cs[k][4];
            double x1=0, x2=0, y1=0, y2=0;
            for (size_t i=0;i<n;i++) {
                double x = (double)src[k][i];
                double y = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2;
                x2=x1; x1=x; y2=y1; y1=y;
                dst[k][i] = (float)y;
            }
        }
    } else if (mode == 6) { // DF-II f64
        const double *cs[2] = { c_pre, c_post };
        const float *src[2] = { in, mid };
        float *dst[2] = { mid, out };
        for (int k = 0; k < 2; k++) {
            double b0=cs[k][0], b1=cs[k][1], b2=cs[k][2], a1=cs[k][3], a2=cs[k][4];
            double w1=0, w2=0;
            for (size_t i=0;i<n;i++) {
                double x = (double)src[k][i];
                double w = x - a1*w1 - a2*w2;
                double y = b0*w + b1*w1 + b2*w2;
                w2=w1; w1=w;
                dst[k][i] = (float)y;
            }
        }
    }
    free(mid);
}
"""
cp = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step103_de.c"
sp = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step103_de.dylib"
with open(cp, "w") as f: f.write(c_code)
subprocess.check_call(["clang", "-O2", "-shared", "-fPIC", "-framework", "Accelerate", "-lm", cp, "-o", sp])
lib103 = ctypes.CDLL(sp)
lib103.run_de_pair.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

# Analytical Q_pole_3pt coeffs (from stage09_cfrk.c)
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
B0 = (y0 + 2.0*y1 + 2.0*y2) / 5.0 # Wait: let's match exact stage09_cfrk.c formula!
# Solve [1, 2, 2; 1, 1, -1; 1, -1, -1] * [A0, A1, A2] = [y0, y1, y2]:
A1 = 0.5*(y1 - y2)
A2 = (y0 - 3.0*y1 + 2.0*y2) / 6.0 # wait let's check exact inverse!
# y1 + y2 = 2*A0 - 2*A2 -> A0 - A2 = (y1+y2)/2
# y0 = A0 + 2*A1 + 2*A2 -> A0 + 2*A2 = y0 - 2*A1
# Subtract: 3*A2 = y0 - 2*A1 - (y1+y2)/2 = y0 - (y1-y2) - 0.5*y1 - 0.5*y2 = y0 - 1.5*y1 + 0.5*y2!
A2 = (y0 - 1.5*y1 + 0.5*y2) / 3.0
A0 = 0.5*(y1 + y2) + A2
# Now b0^2+b1^2+b2^2=A0, b1*(b0+b2)=A1, b0*b2=A2!
# (b0+b2)^2 + b1^2 = A0 + 2*A2, (b0+b2)*b1 = A1 -> u = b0+b2+b1 = sqrt(A0+2*A2+2*A1), v = b0+b2-b1 = sqrt(A0+2*A2-2*A1)
u = math.sqrt(A0 + 2.0*A2 + 2.0*A1); v = math.sqrt(A0 + 2.0*A2 - 2.0*A1)
s02 = 0.5*(u + v); b1_b = 0.5*(u - v)
disc = math.sqrt(max(0.0, s02*s02 - 4.0*A2))
b0_b = 0.5*(s02 + disc); b2_b = 0.5*(s02 - disc)
c_post = (ctypes.c_double*5)(b0_b, b1_b, b2_b, a1_b, a2_b)
c_pre  = (ctypes.c_double*5)(1.0/b0_b, a1_b/b0_b, a2_b/b0_b, b1_b/b0_b, b2_b/b0_b)

# Test on flavor=0, os=0, de=12 impulse A=0.5 (pure pre -> post identity check!)
ov_de0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
          ("ControlFreakHF", 19, 12.0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]
sig05 = array.array("f", [0.0]*512); sig05[0] = 0.5
inp05 = oracle.interleave([sig05, sig05])
ref05 = oracle.run_box("ControlFreakHF", inp05, 2, block_size=512, overrides=ov_de0)
ref05_L = array.array("f", [ref05[i*2] for i in range(512)])
print(f"Oracle flavor=0 de=12 A=0.5 y[0..5] = {[f'{ref05_L[i]:+.3e}' for i in range(6)]}")

for m, mn in [(0,"TDF2_f32_FMA"), (1,"TDF2_f64"), (2,"TDF2_f64s_f32c"), (3,"vDSP_biquadD"), (4,"vDSP_biquad"), (5,"DFI_f64"), (6,"DFII_f64")]:
    out_L = array.array("f", [0.0]*512)
    lib103.run_de_pair(m, c_pre, c_post, as_f32_ptr(sig05), as_f32_ptr(out_L), 512)
    c = oracle.compare_f32(ref05_L, out_L)
    print(f"  {mn:15s}: y[1..4]={[f'{out_L[i]:+.3e}' for i in range(1,5)]} | {oracle.fmt_cmp('vs oracle', c)}")

# Also test on real HF audio (first 32768 frames, flavor=0, os=0, de=12 -> pure DeEsser isolation!)
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs = oracle.deinterleave(tone3, 4)
hf_L = array.array("f", chs[2][:32768])
hf_in = oracle.interleave([hf_L, array.array("f", chs[3][:32768])])
ref_de_real = oracle.run_box("ControlFreakHF", hf_in, 2, block_size=512, overrides=ov_de0)
ref_de_L = array.array("f", [ref_de_real[i*2] for i in range(32768)])
print("\n=== REAL AUDIO HF (32768 frames, flavor=0, os=0, de=12) ===")
for m, mn in [(0,"TDF2_f32_FMA"), (1,"TDF2_f64"), (2,"TDF2_f64s_f32c"), (3,"vDSP_biquadD"), (4,"vDSP_biquad"), (5,"DFI_f64"), (6,"DFII_f64")]:
    out_L = array.array("f", [0.0]*32768)
    lib103.run_de_pair(m, c_pre, c_post, as_f32_ptr(hf_L), as_f32_ptr(out_L), 32768)
    print("  " + oracle.fmt_cmp(mn, oracle.compare_f32(ref_de_L, out_L)))
