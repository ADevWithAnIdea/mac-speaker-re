"""Step 78:
1. Solve the EXACT 2^-18 formula for delay=47..52, 60, 100 in Python!
2. Inspect per-block CF2 accuracy (blk 0..9) & exact sample diffs at i=73, i=89 to crack CF2 to 10240/10240 (0 ULP)!
"""
import array
import ctypes
import math
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]

# PART 1: Find what float32 expression gives:
# d=10,30,44,45,46,60 -> ~0
# d=47,48,49,50,51 -> +3.8147e-6 (+2^-18)
# d=52 -> -3.8147e-6 (-2^-18)
# d=100 -> +7.6294e-6 (+2^-17)
print("=== PART 1: Test float32 delay expressions vs observed eps ===")
ds = [10, 30, 44, 45, 46, 47, 48, 49, 50, 51, 52, 60, 100]
obs = {10:0, 30:0, 44:0, 45:0, 46:0, 47:+3.815e-6, 48:+3.814e-6, 49:+3.816e-6, 50:+3.812e-6, 51:+3.815e-6, 52:-3.820e-6, 60:0, 100:+7.607e-6}

# Wait: 47/479*100 vs 47! Remember we passed gd = (d / 479.0) * 100.0 for 10ms, AND gd=49%, 49.5%, 49.9%, 50.0% for 2ms ALL gave +3.813e-6!
# So it depends ONLY on integer d!
# Wait: what is 2^-18 = 1/262144?
# Notice: 47..51 ALL have the EXACT SAME +2^-18, 52 has -2^-18, 60 has 0, 100 has +2^-17!
# WAIT A SECOND!! CHECK (float)(d / 48000.0)?? No, check ALL simple expressions of d:
exprs = {
    "f32(d * 2*pi / 1024) / (2*pi/1024) - d": lambda d: f32(d * 2.0 * math.pi / 1024.0) / (2.0 * math.pi / 1024.0) - d,
    "f32(d / 48000) * 48000 - d": lambda d: f32(d / 48000.0) * 48000.0 - d,
    "f32(d * 1000 / 48000) * 48 - d": lambda d: f32(d * 1000.0 / 48000.0) * 48.0 - d,
    "f32(d / 1024) * 1024 - d": lambda d: f32(d / 1024.0) * 1024.0 - d,
    "f32(d * pi / 512) / (pi/512) - d": lambda d: f32(d * math.pi / 512.0) / (math.pi / 512.0) - d,
}
for name, fn in exprs.items():
    vals = " ".join(f"{d}:{fn(d):+.1e}" for d in [46, 47, 48, 51, 52, 60, 100])
    print(f"  {name:42s} -> {vals}")

# WAIT A SECOND! Check if d=47..52 has a tiny phase error ONLY at k=512 (Nyquist) or across ALL k=1..511!!
# Look at step75: h[pk-1] = -3.815e-6, h[pk+1] = +3.815e-6!
# Compute h[pk+m] for m=-5..+5 on 2ms Mix=0% Tukey=0 gd=50% (delay=47)!!
N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0), ("XTC", 14, 50.0)]
for _ in range(5):
    L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
    if max(abs(v) for v in R[29*512:30*512]) == 0.0:
        break
print("\n=== 2ms Mix=0% Tukey=0 gd=50% (delay=47) taps 40..54 ===")
for i in range(40, 55):
    d = i - 47
    est_eps = L[pos + i] * d * ((-1)**(d-1)) if d != 0 else 0
    print(f"  tap {i:2d} (d={d:+2d}): val={L[pos+i]:+.9e}  implied_eps={est_eps:+.9e}")

# WAIT A SECOND!! CHECK 1024-pt FFT OF L[pos:pos+95] vs e^{-j*2*pi*k*47/1024}!!
# Actually, let's check WHY delay=47 has eps=+3.8147e-6 (EXACTLY 2^-18)!!
# Wait: 47 = 47.0! What is 47 * (1/1024) = 0.0458984375.
# WAIT A SECOND!! WHAT IS `sin(2*pi*511*47/1024)`?
# What is `47 + 2^-18`?
# NO!! CHECK `L[pos + 0..94]` AT `d = 47` FOR `k = 1..511`!!
# Wait: earlier in step40 we tested `r512[k] = cos(-2*pi*k*delay/1024)` at delay=10 and got 320/320 (0 ULP)!
# What does OUR `r512[k] = (float)cos(-2*pi*k*47/1024)` give at delay=47 vs Oracle?!
# WAIT A SECOND!! TEST OUR OWN `inv1k` AT `delay = 47` RIGHT NOW!!
c_test = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 128)*4); memset(p, 0, (n + 128)*4);
    return (float *)p;
}

void test_delay47(const float *ref_d47) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024]; DSPSplitComplex O = {o512r, o512i}; float sc = 1.0f/1024.0f;

    /* Test 6 ways of computing linear phase at delay=47! */
    const char *names[] = {
        "0: f64 ang = -2*pi*k*47/1024 -> (float)cos/sin",
        "1: f32 ang = -2*pi*k*47/1024 -> cosf/sinf",
        "2: f32 dphi = -2*pi*47/1024; ang = k*dphi -> cosf/sinf",
        "3: f32 ang = -2*pi*(k*47/1024) -> cosf/sinf",
        "4: f32 vramp(0, dphi, ang, 512) -> vvcosf/vvsinf",
        "5: f32 ang = fmod(-2*pi*k*47/1024, 2*pi) -> cosf/sinf",
        "6: f64 delay = 47.0 + 3.814697265625e-6 (47 + 2^-18!)",
        "7: f32 delay_f = (float)(47.0 / 48000.0) * 48000.0f",
    };
    for (int m = 0; m < 8; m++) {
        r512[0] = 1.0f; i512[0] = -1.0f; /* (-1)^47 = -1 */
        float dphi_f = -2.0f * (float)M_PI * 47.0f / 1024.0f;
        float angs[512]; float zero=0.0f; vDSP_vramp(&zero, &dphi_f, angs, 1, 512);
        for (int k = 1; k < 512; k++) {
            if (m == 0) { double a = -2.0*M_PI*k*47.0/1024.0; r512[k]=(float)cos(a); i512[k]=(float)sin(a); }
            else if (m == 1) { float a = -2.0f*(float)M_PI*(float)k*47.0f/1024.0f; r512[k]=cosf(a); i512[k]=sinf(a); }
            else if (m == 2) { float a = (float)k * dphi_f; r512[k]=cosf(a); i512[k]=sinf(a); }
            else if (m == 3) { float a = -2.0f*(float)M_PI*((float)k*47.0f/1024.0f); r512[k]=cosf(a); i512[k]=sinf(a); }
            else if (m == 4) { r512[k] = cosf(angs[k]); i512[k] = sinf(angs[k]); }
            else if (m == 5) { double a = -2.0*M_PI*k*47.0/1024.0; r512[k]=cosf((float)a); i512[k]=sinf((float)a); }
            else if (m == 6) { double a = -2.0*M_PI*k*(47.0 + 3.814697265625e-6)/1024.0; r512[k]=(float)cos(a); i512[k]=(float)sin(a); }
            else if (m == 7) { float ds = (float)(47.0/48000.0)*48000.0f; double a = -2.0*M_PI*k*ds/1024.0; r512[k]=(float)cos(a); i512[k]=(float)sin(a); }
        }
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        printf("  %-56s | h[46]=%+.3e h[47]=%.7f h[48]=%+.3e | max_d=%.2e\n",
               names[m], h1k[46], h1k[47], h1k[48], fmaxf(fabsf(h1k[46]-ref_d47[46]), fabsf(h1k[48]-ref_d47[48])));
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""
(SCRATCH / "step78.c").write_text(c_test)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step78.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep78.dylib")], check=True)
lib78 = ctypes.CDLL(str(SCRATCH / "libstep78.dylib"))
lib78.test_delay47.argtypes = [ctypes.POINTER(ctypes.c_float)]
ref_d47 = array.array("f", L[pos:pos+95])
print("\n=== Test delay=47 phase formulas ===")
lib78.test_delay47((ctypes.c_float * 95).from_buffer(ref_d47))
