"""Step 19: Fast exact W -> h synthesis analysis using vDSP C helper."""
import array
import ctypes
import json
import math
import plistlib
import struct
import subprocess
import sys
import zlib
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "irfft_helper.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libirfft.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libirfft.dylib"))
_dp = ctypes.POINTER(ctypes.c_double)
_fp = ctypes.POINTER(ctypes.c_float)
lib.irfft1024_f64.argtypes = [_dp, _dp, ctypes.c_double, _dp]
lib.irfft1024_vdsp_f32.argtypes = [_fp, _fp, ctypes.c_float, _fp, ctypes.c_int]

def irfft_f64(re, im, nyq=0.0):
    a_r = (ctypes.c_double * 512)(*re)
    a_i = (ctypes.c_double * 512)(*im)
    out = (ctypes.c_double * 1024)()
    lib.irfft1024_f64(a_r, a_i, nyq, out)
    # Check scale with delta first time? Wait: let's check scale!
    return list(out)

# Verify scale of irfft_f64 on [1, 1, ..., 1], nyq=1.0 -> should give out[0] = 1.0!
test_d = irfft_f64([1.0]*512, [0.0]*512, 1.0)
print(f"Sanity irfft_f64(ones): out[0]={test_d[0]:.6f}, out[1]={test_d[1]:.6e}")
scale_fix = 1.0 / test_d[0]

def irfft1024(re, im, nyq=0.0):
    v = irfft_f64(re, im, nyq)
    return [x * scale_fix for x in v]

def roll(arr, shift):
    s = shift % len(arr)
    return arr[-s:] + arr[:-s]

with open("/Users/user/gravity/audio_investigation/universal_analysis/plans/AID37_general.json") as f:
    plan = json.load(f)
with open(plan["strip_path"], "rb") as f:
    strip = plistlib.load(f)
ap = [e["aupreset"] for e in strip["strips"][0]["effects"] if e["displayname"] == "XTC"][0]
W = ap["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]

def load_w(key):
    raw = zlib.decompress(W[key], -15)
    return list(struct.unpack(f"<{len(raw)//4}f", raw))

W11r, W11i = load_w("W11real"), load_w("W11imag")
W12r, W12i = load_w("W12real"), load_w("W12imag")

print(f"W11[511]=({W11r[511]}, {W11i[511]}), |W11[511]|={math.hypot(W11r[511], W11i[511]):.9f}")
print(f"W12[511]=({W12r[511]}, {W12i[511]}), |W12[511]|={math.hypot(W12r[511], W12i[511]):.9f}")

N = 12288
imp = array.array("f", [0.0]) * (N * 2); imp[10240 * 2] = 1.0
def get_ir(ov):
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
    L, R = oracle.deinterleave(o, 2)
    return list(L[10240:10240+95]), list(R[10240:10240+95])

hAL, hAR = get_ir([("XTC",2,1.0), ("XTC",13,0.0), ("XTC",18,100.0), ("XTC",20,100.0)])
hBL, hBR = get_ir([("XTC",13,0.0), ("XTC",18,100.0), ("XTC",20,100.0)])
hCL, hCR = get_ir([("XTC",18,100.0), ("XTC",20,100.0)])
hDL, hDR = get_ir([])

def fit_ab(diff):
    ev = [diff[i] for i in range(0, 95, 2)]
    od = [diff[i] for i in range(1, 95, 2)]
    me = sum(ev) / len(ev)
    mo = sum(od) / len(od)
    a = 0.5 * (me + mo)
    b = 0.5 * (me - mo)
    resid = [diff[i] - (a + (b if i%2==0 else -b)) for i in range(95)]
    return a, b, max(abs(r) for r in resid)

# Stage A
t11 = roll(irfft1024(W11r, W11i, 0.0), 10)[:95]
t12 = roll(irfft1024(W12r, W12i, 0.0), 10)[:95]
aL, bL, rL = fit_ab([hAL[i] - t11[i] for i in range(95)])
aR, bR, rR = fit_ab([hAR[i] - t12[i] for i in range(95)])
print(f"\nStage A (noXov, noTuk, Mix100):")
print(f"  L: a={aL:+.9f}, nyq=b*1024={bL*1024:+.7f}, resid={rL:.3e}")
print(f"  R: a={aR:+.9f}, nyq=b*1024={bR*1024:+.7f}, resid={rR:.3e}")

# Stage B
sr = 48000.0; lp_f, lp_o = 9000.0, 4.0; hp_f, hp_o = 800.0, 4.0
M = [0.0 if k==0 else (1.0/(1.0+(hp_f/(k*sr/1024.0))**hp_o))*(1.0/(1.0+((k*sr/1024.0)/lp_f)**lp_o)) for k in range(513)]
e11r = [M[k]*(W11r[k]-1.0)+1.0 for k in range(512)]
e11i = [M[k]*W11i[k] for k in range(512)]
e12r = [M[k]*W12r[k] for k in range(512)]
e12i = [M[k]*W12i[k] for k in range(512)]

tBL = roll(irfft1024(e11r, e11i, 0.0), 10)[:95]
tBR = roll(irfft1024(e12r, e12i, 0.0), 10)[:95]
aBL, bBL, rBL = fit_ab([hBL[i] - tBL[i] for i in range(95)])
aBR, bBR, rBR = fit_ab([hBR[i] - tBR[i] for i in range(95)])
print(f"\nStage B (Xov, noTuk, Mix100):")
print(f"  L: a={aBL:+.9f}, nyq=b*1024={bBL*1024:+.7f}, resid={rBL:.3e}")
print(f"  R: a={aBR:+.9f}, nyq=b*1024={bBR*1024:+.7f}, resid={rBR:.3e}")
print(f"  Check nyqBL formula: M[512]*(+|W11[511]| - 1) + 1 = {M[512]*(math.hypot(W11r[511],W11i[511])-1)+1:+.7f}")
print(f"  Check nyqBL formula: M[512]*(W11r[511] - 1) + 1   = {M[512]*(W11r[511]-1)+1:+.7f}")
print(f"  Check nyqBL formula: M[512]*(-|W11[511]| - 1) + 1 = {M[512]*(-math.hypot(W11r[511],W11i[511])-1)+1:+.7f}")
print(f"  Check nyqBR formula: M[512]*|W12[511]|            = {M[512]*math.hypot(W12r[511],W12i[511]):+.7f}")
print(f"  Check nyqBR formula: M[512]*(-W12r[511])          = {M[512]*(-W12r[511]):+.7f}")

# Stage C & D using exact nyq = (bBL*1024, bBR*1024)
alpha = 0.19882813096046448
per = alpha * 94.0 / 2.0
win = [1.0] * 95
for n in range(95):
    if n < per: win[n] = 0.5 * (1.0 - math.cos(math.pi * n / per))
    elif n > 94.0 - per: win[n] = 0.5 * (1.0 - math.cos(math.pi * (94.0 - n) / per))

tCL_raw = [roll(irfft1024(e11r, e11i, bBL*1024), 10)[i] * win[i] for i in range(95)]
tCR_raw = [roll(irfft1024(e12r, e12i, bBR*1024), 10)[i] * win[i] for i in range(95)]
tCL = [v + (1.0 - sum(tCL_raw))/95.0 for v in tCL_raw]
tCR = [v + (0.0 - sum(tCR_raw))/95.0 for v in tCR_raw]
print(f"\nStage C (Xov, Tuk, Mix100): max|L|={max(abs(hCL[i]-tCL[i]) for i in range(95)):.3e}, max|R|={max(abs(hCR[i]-tCR[i]) for i in range(95)):.3e}")

m11r = [0.5*e11r[k] + 0.5 for k in range(512)]
m11i = [0.5*e11i[k] for k in range(512)]
m12r = [0.5*e12r[k] for k in range(512)]
m12i = [0.5*e12i[k] for k in range(512)]
tDL_raw = [roll(irfft1024(m11r, m11i, 0.5*bBL*1024 + 0.5), 10)[i] * win[i] for i in range(95)]
tDR_raw = [roll(irfft1024(m12r, m12i, 0.5*bBR*1024), 10)[i] * win[i] for i in range(95)]
tDL = [v + (1.0 - sum(tDL_raw))/95.0 for v in tDL_raw]
tDR = [v + (0.0 - sum(tDR_raw))/95.0 for v in tDR_raw]
print(f"Stage D (Default Mix50):    max|L|={max(abs(hDL[i]-tDL[i]) for i in range(95)):.3e}, max|R|={max(abs(hDR[i]-tDR[i]) for i in range(95)):.3e}")
print("  Stage D L diffs[:12]:", [f"{hDL[i]-tDL[i]:+.2e}" for i in range(12)])
print("  Stage D R diffs[:12]:", [f"{hDR[i]-tDR[i]:+.2e}" for i in range(12)])
