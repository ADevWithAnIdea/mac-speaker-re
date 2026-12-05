"""Step 23: (1) Diagnose the ~1e-7 residual in Stage A/B/C/D; (2) Crack the 100 ms (0..4799) startup crossfade!"""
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

# =====================================================================
# PART 1: Startup crossfade probe (frames 0..5631)!
# =====================================================================
print("=== PART 1: Startup crossfade probe ===")
# Test 1A: Constant DC stereo input (L=1.0, R=0.0) and (L=1.0, R=-1.0) at bs=512, 256, 64, 1!
# Wait: for DC (L=1.0, R=0.0), steady-state XTC has DC gain = 1.0 on L and 0.0 on R!
# So DC won't show crossfade if both old and new filters have DC=1!
# Wait: what DOES the old filter (at t=0) have?! Let's check!
N_cf = 6144
dc_L = array.array("f", [0.0]) * (N_cf * 2)
for i in range(N_cf):
    dc_L[i * 2] = 1.0
    dc_L[i * 2 + 1] = 0.0

for bs in [512, 256]:
    o = oracle.run_box("XTC", dc_L, in_ch=2, block_size=bs)
    L, R = oracle.deinterleave(o, 2)
    print(f"\nDC(1,0) bs={bs}:")
    for idx in [0, 1, 9, 10, 11, 50, 95, 96, 100, 255, 256, 511, 512, 1000, 2400, 4798, 4799, 4800, 4801, 5119, 5120]:
        print(f"  t={idx:4d}: L={L[idx]:+.9f}  R={R[idx]:+.9f}")

# Test 1B: 1500 Hz Side sine (L=+sin, R=-sin) where XTC has +9.3 dB gain!
# Better yet: impulses at t = 0, 1, 10, 100, 256, 512, 1000, 2400, 4700, 4790, 4799, 4800, 4801, 5120!
# AND check t = 0 with bs = 512 vs bs = 256 vs bs = 64 vs bs = 1!
print("\n=== Impulse at t=0..5120: extract h_LL(t)[10] and h_RL(t)[10] ===")
def make_imp(n, pos, ch=0):
    b = array.array("f", [0.0]) * (n * 2)
    b[pos * 2 + ch] = 1.0
    return b

for bs in [512, 256, 64]:
    print(f"\nImpulse at t=0 (bs={bs}): first 16 lags of L and R:")
    o = oracle.run_box("XTC", make_imp(1024, 0, 0), in_ch=2, block_size=bs)
    L, R = oracle.deinterleave(o, 2)
    for k in range(16):
        print(f"  k={k:2d}: L={L[k]:+.9f}  R={R[k]:+.9f}")

# Check exact envelope on Side 1500 Hz sine (or alternating +1,-1 Nyquist on L, -1,+1 on R, OR impulse train)!
# Wait: even cleaner! Feed constant L=+1, R=-1 on a 2000 Hz or 1500 Hz sine, OR feed a step at t=0 with Mix=100%!
# Wait: look at DC(1,0) above first! At t=0..4800 we'll see immediately what DC(1,0) does!

# =====================================================================
# PART 2: Inspect Stage A & Stage C residual spectrum and check W_0..511
# =====================================================================
print("\n=== PART 2: Stage A & Stage C residual vs h ===")
lib = ctypes.CDLL(str(SCRATCH / "libirfft.dylib"))
_dp = ctypes.POINTER(ctypes.c_double)
lib.irfft1024_f64.argtypes = [_dp, _dp, ctypes.c_double, _dp]
def irfft1024(re, im, nyq=0.0):
    out = (ctypes.c_double * 1024)()
    lib.irfft1024_f64((ctypes.c_double*512)(*re), (ctypes.c_double*512)(*im), nyq, out)
    return list(out)
def roll(arr, s): s %= len(arr); return arr[-s:] + arr[:-s]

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
imp = make_imp(N, 10240, 0)
oC = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=[("XTC", 18, 100.0), ("XTC", 20, 100.0)])
hCL, hCR = oracle.deinterleave(oC, 2)
hCL, hCR = list(hCL[10240:10240+95]), list(hCR[10240:10240+95])

sr = 48000.0; lp_f, lp_o = 9000.0, 4.0; hp_f, hp_o = 800.0, 4.0
M = [0.0 if k==0 else (1.0/(1.0+(hp_f/(k*sr/1024.0))**hp_o))*(1.0/(1.0+((k*sr/1024.0)/lp_f)**lp_o)) for k in range(513)]
e11r = [M[k]*(W11r[k]-1.0)+1.0 for k in range(512)]
e11i = [M[k]*W11i[k] for k in range(512)]
e12r = [M[k]*W12r[k] for k in range(512)]
e12i = [M[k]*W12i[k] for k in range(512)]
nyq11 = math.hypot(e11r[511], e11i[511])
nyq12 = math.hypot(e12r[511], e12i[511])
alpha = 0.19882813096046448; per = alpha * 94.0 / 2.0
win = [1.0]*95
for n in range(95):
    if n < per: win[n] = 0.5*(1.0 - math.cos(math.pi*n/per))
    elif n > 94.0 - per: win[n] = 0.5*(1.0 - math.cos(math.pi*(94.0-n)/per))

tCL_raw = [roll(irfft1024(e11r, e11i, nyq11), 10)[k] * win[k] for k in range(95)]
tCR_raw = [roll(irfft1024(e12r, e12i, nyq12), 10)[k] * win[k] for k in range(95)]
tCL = [v + (1.0 - sum(tCL_raw))/95.0 for v in tCL_raw]
tCR = [v + (0.0 - sum(tCR_raw))/95.0 for v in tCR_raw]

dCL = [hCL[k] - tCL[k] for k in range(95)]
dCR = [hCR[k] - tCR[k] for k in range(95)]
print("Stage C (hCL - tCL) top 10 abs:")
topL = sorted([(abs(dCL[k]), k, dCL[k], hCL[k]) for k in range(95)], reverse=True)[:10]
for _, k, d, h in topL:
    print(f"  k={k:2d}: diff={d:+.3e}  h={h:+.8f}")
print("Stage C (hCR - tCR) top 10 abs:")
topR = sorted([(abs(dCR[k]), k, dCR[k], hCR[k]) for k in range(95)], reverse=True)[:10]
for _, k, d, h in topR:
    print(f"  k={k:2d}: diff={d:+.3e}  h={h:+.8f}")
