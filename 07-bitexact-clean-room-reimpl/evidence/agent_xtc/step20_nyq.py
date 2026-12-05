"""Step 20: Crack the exact Nyquist rule and f32 vDSP IFFT synthesis of W -> h_same, h_cross!"""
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

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")
lib = ctypes.CDLL(str(SCRATCH / "libirfft.dylib"))
_dp = ctypes.POINTER(ctypes.c_double)
_fp = ctypes.POINTER(ctypes.c_float)
lib.irfft1024_f64.argtypes = [_dp, _dp, ctypes.c_double, _dp]
lib.irfft1024_vdsp_f32.argtypes = [_fp, _fp, ctypes.c_float, _fp, ctypes.c_int]

def irfft1024(re, im, nyq=0.0):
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

def fit_ab(diff):
    ev = [diff[i] for i in range(0, 95, 2)]
    od = [diff[i] for i in range(1, 95, 2)]
    me = sum(ev)/len(ev); mo = sum(od)/len(od)
    a = 0.5*(me+mo); b = 0.5*(me-mo)
    resid = max(abs(diff[i] - (a + (b if i%2==0 else -b))) for i in range(95))
    return a, b*1024.0, resid

# 1. Sweep lp_f = 5000, 9000, 15000, 22000 (noTuk, Mix100) AND delay=10 vs 11 (gd_pct=11.5)!
sr = 48000.0
hp_f, hp_o, lp_o = 800.0, 4.0, 4.0
print("=== Sweep lp_f (noTuk, Mix100, delay=10) to crack exact Nyquist formula ===")
for lp_f in [5000.0, 9000.0, 15000.0, 22000.0]:
    hL, hR = get_ir([("XTC", 4, lp_f), ("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)])
    M = [0.0 if k==0 else (1.0/(1.0+(hp_f/(k*sr/1024.0))**hp_o))*(1.0/(1.0+((k*sr/1024.0)/lp_f)**lp_o)) for k in range(513)]
    e11r = [M[k]*(W11r[k]-1.0)+1.0 for k in range(512)]
    e11i = [M[k]*W11i[k] for k in range(512)]
    e12r = [M[k]*W12r[k] for k in range(512)]
    e12i = [M[k]*W12i[k] for k in range(512)]
    tL = roll(irfft1024(e11r, e11i, 0.0), 10)[:95]
    tR = roll(irfft1024(e12r, e12i, 0.0), 10)[:95]
    aL, nyqL, rL = fit_ab([hL[i]-tL[i] for i in range(95)])
    aR, nyqR, rR = fit_ab([hR[i]-tR[i] for i in range(95)])
    # Also compute |e[511]|, e[511].real, and M[512]*(|W[511]|)
    abs11 = math.hypot(e11r[511], e11i[511])
    abs12 = math.hypot(e12r[511], e12i[511])
    m512_abs11 = M[512]*(math.hypot(W11r[511], W11i[511]) - 1.0) + 1.0
    m512_neg11 = M[512]*(-math.hypot(W11r[511], W11i[511]) - 1.0) + 1.0
    m512_abs12 = M[512]*math.hypot(W12r[511], W12i[511])
    print(f"  lp={lp_f:6.0f}: nyqL={nyqL:+.7f} (|e11[511]|={abs11:+.7f}, M512+|W|={m512_abs11:+.7f}, M512-|W|={m512_neg11:+.7f}) rL={rL:.2e}")
    print(f"            nyqR={nyqR:+.7f} (|e12[511]|={abs12:+.7f}, M512+|W|={m512_abs12:+.7f}) rR={rR:.2e}")

# 2. Check Stage A (BypassXover=1, noTuk, Mix100) with delay = 10 vs delay = 11 (gd_pct = 11.6)!
print("\n=== Stage A with delay=10 vs delay=11 (gd_pct=11.6) ===")
for gd, dly in [(10.48, 10), (11.6, 11)]:
    hL, hR = get_ir([("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, gd), ("XTC", 18, 100.0), ("XTC", 20, 100.0)])
    tL = roll(irfft1024(W11r, W11i, 0.0), dly)[:95]
    tR = roll(irfft1024(W12r, W12i, 0.0), dly)[:95]
    aL, nyqL, rL = fit_ab([hL[i]-tL[i] for i in range(95)])
    aR, nyqR, rR = fit_ab([hR[i]-tR[i] for i in range(95)])
    # Note: roll by odd dly flips (-1)^n sign! So effective nyq in spectrum = nyq * (-1)^dly!
    sgn = -1.0 if (dly & 1) else 1.0
    print(f"  delay={dly}: spec_nyqL={nyqL*sgn:+.7f} spec_nyqR={nyqR*sgn:+.7f} rL={rL:.2e} rR={rR:.2e}")

# 3. Check Default (Stage D) with f32 vDSP_fft_zrip vs vDSP_DFT_zrop vs f64!
print("\n=== Stage D (Default) precision: f64 vs f32 vDSP_fft_zrip vs f32 vDSP_DFT_zrop ===")
hDL, hDR = get_ir([])
lp_f = 9000.0
M = [0.0 if k==0 else (1.0/(1.0+(hp_f/(k*sr/1024.0))**hp_o))*(1.0/(1.0+((k*sr/1024.0)/lp_f)**lp_o)) for k in range(513)]
m11r = [0.5*(M[k]*(W11r[k]-1.0)+1.0) + 0.5 for k in range(512)]
m11i = [0.5*(M[k]*W11i[k]) for k in range(512)]
m12r = [0.5*(M[k]*W12r[k]) for k in range(512)]
m12i = [0.5*(M[k]*W12i[k]) for k in range(512)]
nyq11 = 0.5*(math.hypot(M[511]*(W11r[511]-1.0)+1.0, M[511]*W11i[511])) + 0.5
nyq12 = 0.5*(math.hypot(M[511]*W12r[511], M[511]*W12i[511]))

alpha = 0.19882813096046448
per = alpha * 94.0 / 2.0
win = [1.0]*95
for n in range(95):
    if n < per: win[n] = 0.5*(1.0 - math.cos(math.pi*n/per))
    elif n > 94.0 - per: win[n] = 0.5*(1.0 - math.cos(math.pi*(94.0-n)/per))

for label, fn in [
    ("f64 irfft", lambda r, i, q: irfft1024(r, i, q)),
    ("f32 vDSP_fft_zrip", lambda r, i, q: irfft1024_f32(r, i, q, 1)),
    ("f32 vDSP_DFT_zrop", lambda r, i, q: irfft1024_f32(r, i, q, 0)),
]:
    tL = [roll(fn(m11r, m11i, nyq11), 10)[k] * win[k] for k in range(95)]
    tR = [roll(fn(m12r, m12i, nyq12), 10)[k] * win[k] for k in range(95)]
    dL = (1.0 - sum(tL))/95.0; dR = (0.0 - sum(tR))/95.0
    pL = array.array("f", [v + dL for v in tL])
    pR = array.array("f", [v + dR for v in tR])
    cL = oracle.compare_f32(array.array("f", hDL), pL)
    cR = oracle.compare_f32(array.array("f", hDR), pR)
    print(f"  {label:20s}: L diffs={cL['diffs']:2d}/95 max_ulp={cL['max_ulp']:3d} max_abs={cL['max_abs']:.2e} | R diffs={cR['diffs']:2d}/95 max_ulp={cR['max_ulp']:3d} max_abs={cR['max_abs']:.2e}")
