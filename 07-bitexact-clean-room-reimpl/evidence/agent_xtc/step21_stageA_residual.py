"""Step 21: Crack the 1e-7 residual in Stage A (noXov, noTuk, Mix100) and check fractional vs integer delay!"""
import array
import ctypes
import json
import math
import plistlib
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")
lib = ctypes.CDLL(str(SCRATCH / "libirfft.dylib"))
_dp = ctypes.POINTER(ctypes.c_double)
_fp = ctypes.POINTER(ctypes.c_float)
lib.irfft1024_f64.argtypes = [_dp, _dp, ctypes.c_double, _dp]
lib.irfft1024_vdsp_f32.argtypes = [_fp, _fp, ctypes.c_float, _fp, ctypes.c_int]

def irfft1024_f64(re, im, nyq=0.0):
    a_r = (ctypes.c_double * 512)(*re)
    a_i = (ctypes.c_double * 512)(*im)
    out = (ctypes.c_double * 1024)()
    lib.irfft1024_f64(a_r, a_i, nyq, out)
    return list(out)

def irfft1024_f32(re, im, nyq=0.0, use_zrip=1):
    a_r = (ctypes.c_float * 512)(*re)
    a_i = (ctypes.c_float * 512)(*im)
    out = (ctypes.c_float * 1024)()
    lib.irfft1024_vdsp_f32(a_r, a_i, nyq, out, use_zrip)
    return list(out)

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

N = 12288
imp = array.array("f", [0.0]) * (N * 2); imp[10240 * 2] = 1.0
def get_ir(ov):
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
    L, R = oracle.deinterleave(o, 2)
    return list(L[10240:10240+95]), list(R[10240:10240+95])

# 1. Sweep gd_pct from 10.0 to 11.2 to see integer vs fractional delay!
print("=== Sweep gd_pct (param 14) on Default ===")
prevL = None
for gd in [10.0, 10.4, 10.48, 10.5, 10.6, 10.9, 11.0, 11.2]:
    hL, hR = get_ir([("XTC", 14, gd)])
    pk = max(range(95), key=lambda i: abs(hL[i]))
    d = 0.0 if prevL is None else max(abs(a-b) for a,b in zip(hL, prevL))
    print(f"  gd={gd:5.2f}% (95*gd%={95*gd/100:.3f}, 96*gd%={96*gd/100:.3f}): pk={pk:2d} hL[10]={hL[10]:.8f} diff_prev={d:.3e}")
    prevL = hL

# 2. Check Stage A (BypassXover=1, Tukey=0, Mix=100%) with f64 vs f32 vDSP_fft_zrip vs f32 vDSP_DFT_zrop vs freq-domain phase shift!
hAL, hAR = get_ir([("XTC",2,1.0), ("XTC",13,0.0), ("XTC",18,100.0), ("XTC",20,100.0)])
nyq11 = -math.hypot(W11r[511], W11i[511])
nyq12 = +math.hypot(W12r[511], W12i[511])

print("\n=== Stage A residual analysis ===")
for name, fn in [
    ("f64 irfft + roll", lambda r, i, q: roll(irfft1024_f64(r, i, q), 10)[:95]),
    ("f32 fft_zrip + roll", lambda r, i, q: roll(irfft1024_f32(r, i, q, 1), 10)[:95]),
    ("f32 DFT_zrop + roll", lambda r, i, q: roll(irfft1024_f32(r, i, q, 0), 10)[:95]),
]:
    tL = fn(W11r, W11i, nyq11)
    tR = fn(W12r, W12i, nyq12)
    tL = [v + (1.0 - sum(tL))/95.0 for v in tL]
    tR = [v + (0.0 - sum(tR))/95.0 for v in tR]
    dL = [hAL[k] - tL[k] for k in range(95)]
    dR = [hAR[k] - tR[k] for k in range(95)]
    print(f"  {name:22s}: max|L|={max(abs(x) for x in dL):.3e} max|R|={max(abs(x) for x in dR):.3e}")
    if "f64" in name:
        print("    dL[:15]:", [f"{x:+.2e}" for x in dL[:15]])
        print("    dR[:15]:", [f"{x:+.2e}" for x in dR[:15]])
        # Check if dL + dR is tiny or big!
        print("    max|dL + dR|:", max(abs(a+b) for a,b in zip(dL, dR)))
        # Check correlation between dL and hAL, and dL and dR!
        dot = sum(a*b for a,b in zip(dL, dR))
        n1 = math.sqrt(sum(a*a for a in dL)); n2 = math.sqrt(sum(b*b for b in dR))
        print(f"    corr(dL, dR) = {dot/(n1*n2):+.5f}")
        # Check FFT of dL (95 samples) or compare dL[k] with W11!
        # Wait: what is dL[10] vs hAL[10]?
        print(f"    at k=10: dL={dL[10]:+.3e} dR={dR[10]:+.3e}")
        # Check sum(dL) and alt sum(dL)
        print(f"    sum(dL)={sum(dL):+.3e} alt(dL)={sum(dL[k]*(-1 if k&1 else 1) for k in range(95)):+.3e}")

# 3. WAIT A SECOND! Check if phase shift by 10 samples in freq domain (with f32 sinf/cosf) gives exact match!
def freq_shift_irfft(r, i, q, use_f32_trig=True, use_zrip=1):
    sr_r, sr_i = [0.0]*512, [0.0]*512
    sr_r[0] = r[0]
    for k in range(1, 512):
        ang = -2.0 * math.pi * k * 10.0 / 1024.0
        if use_f32_trig:
            c = mp.libm.cosf(mp.f32(ang)); s = mp.libm.sinf(mp.f32(ang))
            sr_r[k] = mp.f32(mp.f32(r[k]*c) - mp.f32(i[k]*s))
            sr_i[k] = mp.f32(mp.f32(r[k]*s) + mp.f32(i[k]*c))
        else:
            c = math.cos(ang); s = math.sin(ang)
            sr_r[k] = r[k]*c - i[k]*s
            sr_i[k] = r[k]*s + i[k]*c
    if use_zrip >= 0:
        return irfft1024_f32(sr_r, sr_i, q, use_zrip)[:95]
    return irfft1024_f64(sr_r, sr_i, q)[:95]

for name, f32t, uz in [
    ("freq_shift f32trig zrip", True, 1),
    ("freq_shift f32trig zrop", True, 0),
    ("freq_shift f64trig zrip", False, 1),
]:
    tL = freq_shift_irfft(W11r, W11i, nyq11, f32t, uz)
    tR = freq_shift_irfft(W12r, W12i, nyq12, f32t, uz)
    tL = [v + (1.0 - sum(tL))/95.0 for v in tL]
    tR = [v + (0.0 - sum(tR))/95.0 for v in tR]
    print(f"  {name:24s}: max|L|={max(abs(hAL[k]-tL[k]) for k in range(95)):.3e} max|R|={max(abs(hAR[k]-tR[k]) for k in range(95)):.3e}")
