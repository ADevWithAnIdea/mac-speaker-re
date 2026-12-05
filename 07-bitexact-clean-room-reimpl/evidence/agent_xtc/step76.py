"""Step 76:
1. Run the 22-variant CF2 crossfade sweep on system_sounds [5120..10239] (fixing dlopen cache!)
2. Test h_old (AU defaults: lp=10000/4, hp=900/2, tuk=1.0, gd=50%, mix=75%) on CF1 [0..5119] of system_sounds!
"""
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

c_code = (SCRATCH / "step75.c").read_text()
# Compile fresh as libstep76.dylib!
(SCRATCH / "step76.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step76.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep76.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep76.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.gen_cf2_inputs.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
inL, inR = oracle.deinterleave(in_buf, 2)
ref_buf = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
refL, refR = oracle.deinterleave(ref_buf, 2)
lib.gen_cf2_inputs(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(refL), ptr(refR))
