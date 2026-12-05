"""Step 32: (1) Check why CF1 0..4799 was 118 dB (inspect h_old_synth vs h_old_oracle);
(2) Test Conv640 on bs=1 and check if ANY H_mystery makes Conv640 0-ULP on Mix=0%!"""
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
lib = ctypes.CDLL(str(SCRATCH / "libstep31.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.synth_xtc_taps.argtypes = [_fp]*4 + [ctypes.c_float]*8 + [_fp, _fp, ctypes.c_int]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

with open("/Users/user/gravity/audio_investigation/universal_analysis/plans/AID37_general.json") as f:
    plan = json.load(f)
with open(plan["strip_path"], "rb") as f:
    strip = plistlib.load(f)
ap = [e["aupreset"] for e in strip["strips"][0]["effects"] if e["displayname"] == "XTC"][0]
W = ap["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]
def load_w(key):
    raw = zlib.decompress(W[key], -15)
    return array.array("f", struct.unpack(f"<{len(raw)//4}f", raw))
W11r, W11i = load_w("W11real"), load_w("W11imag")
W12r, W12i = load_w("W12real"), load_w("W12imag")

# 1. Compare h_old_synth vs h_old_oracle (defparams)
hL_old = array.array("f", [0.0]*95); hR_old = array.array("f", [0.0]*95)
lib.synth_xtc_taps(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                   10000.0, 4.0, 900.0, 2.0, 1.0, 50.0, 75.0, 48000.0, ptr(hL_old), ptr(hR_old), 0)

N = 12288
imp = array.array("f", [0.0]) * (N * 2); imp[10240 * 2] = 1.0
def_ov = [
    ("XTC", 4, 10000.0), ("XTC", 5, 4.0), ("XTC", 6, 900.0), ("XTC", 7, 2.0),
    ("XTC", 13, 1.0), ("XTC", 14, 50.0), ("XTC", 18, 75.0), ("XTC", 20, 75.0),
]
o_def = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=def_ov)
Ldef, Rdef = oracle.deinterleave(o_def, 2)
Ldef95 = list(Ldef[10240:10240+95]); Rdef95 = list(Rdef[10240:10240+95])
print("=== 1. h_old_synth vs Oracle defparams ===")
print("  max|L| =", max(abs(a-b) for a,b in zip(Ldef95, hL_old)))
print("  max|R| =", max(abs(a-b) for a,b in zip(Rdef95, hR_old)))
top = sorted([(abs(Ldef95[k]-hL_old[k]), k, Ldef95[k], hL_old[k]) for k in range(95)], reverse=True)[:8]
for d, k, o, p in top:
    print(f"  k={k:2d}: oracle={o:+.8f} pred={p:+.8f} diff={o-p:+.3e}")

# 2. Check if CF1 0..4799 on system_sounds improves from 118 dB -> 132 dB if we use Ldef95, Rdef95 directly!
# (If yes, then CF1's 118 dB was ONLY that tiny 3.8e-6 fractional delay at gd=50% in h_old!)
hL_new = array.array("f", [0.0]*95); hR_new = array.array("f", [0.0]*95)
lib.synth_xtc_taps(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                   9000.0, 4.0, 800.0, 4.0, 0.19882813096046448, 10.479999542236328, 50.0, 48000.0, ptr(hL_new), ptr(hR_new), 0)

lib.process_xtc_full.argtypes = [_fp]*4 + [ctypes.c_size_t]*2 + [_fp]*4 + [ctypes.c_size_t, ctypes.c_int]
x_full = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "03_Tone1.f32")[:12288 * 2]
xL, xR = oracle.deinterleave(x_full, 2)
y_ref = oracle.run_box("XTC", x_full, in_ch=2, block_size=512)
oL = array.array("f", [0.0])*12288; oR = array.array("f", [0.0])*12288
hLo_or = array.array("f", Ldef95); hRo_or = array.array("f", Rdef95)
lib.process_xtc_full(ptr(xL), ptr(xR), ptr(oL), ptr(oR), 12288, 512,
                     ptr(hLo_or), ptr(hRo_or), ptr(hL_new), ptr(hR_new), 4800, 1)
y_pred = oracle.interleave([oL, oR])
print("\n=== 2. system_sounds CF1 0..4799 using h_old_oracle (defparams) ===")
print(" ", oracle.fmt_cmp("CF1 0..4799", oracle.compare_f32(y_ref[:4800*2], y_pred[:4800*2])))

# 3. WAIT A SECOND! Check WHY Ldef95 has that 3.8e-6 diff around k=46, 48!
# Remember step30: gd=50% had eps = +3.794e-6!
# What is 95 * 0.50? 47.5! Wait: if gd_pct=50% shifts by 47.0000038 samples... why 3.794e-6?!
# CHECK: What is sin(pi * 0.5) / ... NO! What is 48000 / 1000 = 48 -> 2 ms = 96 samples -> 50% of 96 = 48, 50% of 95 = 47.5!
# WAIT: Look at Ldef95 - hL_old at k=46, 47, 48 above!
# Let's also test delay = 47 + eps (via frequency-domain phase shift e^{-j 2pi k * eps / 1024})!
# First let's see the printout of top diffs of Ldef95 - hL_old!
