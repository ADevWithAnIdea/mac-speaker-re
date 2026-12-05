import sys, math, struct, plistlib, ctypes, random
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

fs = 48000.0
dt = 256.0 / fs
params = oracle.get_box_params("AID37_general", "LSM")
pl = plistlib.load(open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb"))
tr0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
tg0 = pl["ChannelData"][0]["TweeterGain"]
tr_arr = (ctypes.c_float * 1024)(*tr0)
lib = ctypes.CDLL("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_lsm_pdef/libmask_conv.dylib")

# 1. Check exact WN @ -42 dBFS (the probe11 masking test!)
N = 24000
rng = random.Random(42)
wn42 = [rng.gauss(0.0, 10.0**(-42.0/20.0)) for _ in range(N)]
n_blk = N // 256
ch2 = (ctypes.c_float * N)(*wn42)
gm = (ctypes.c_double * n_blk)()
p25 = (ctypes.c_double * n_blk)()
p40 = (ctypes.c_double * n_blk)()
p50 = (ctypes.c_double * n_blk)()
tgm = (ctypes.c_double * n_blk)()
am = (ctypes.c_double * n_blk)()
lib.analyze_conv_640(ch2, N, tr_arr, ctypes.c_float(tg0), 40, 133, gm, p25, p40, p50, tgm, am, n_blk)
print("=== WN @ -42 dBFS (expected Oracle E_mask = 92.33 - 42 = 50.33 dB!) ===")
def mean_tail(arr): return sum(arr[b] for b in range(20, n_blk)) / (n_blk - 20)
print(f"  am  = {mean_tail(am):.2f} dB (need {50.33 - mean_tail(am):+.2f})")
print(f"  gm  = {mean_tail(gm):.2f} dB (need {50.33 - mean_tail(gm):+.2f})")
print(f"  p50 = {mean_tail(p50):.2f} dB (need {50.33 - mean_tail(p50):+.2f})")
print(f"  p40 = {mean_tail(p40):.2f} dB (need {50.33 - mean_tail(p40):+.2f})")
print(f"  tgm = {mean_tail(tgm):.2f} dB (need {50.33 - mean_tail(tgm):+.2f})")

# 2. Check ACTUAL Oracle E_mask on this exact WN @ -42 dBFS (and probe11's exact seed/signal!)
with open("/Users/user/gravity/audio_investigation/bitexact_reimpl/probes/probe11_lsm_pdef.py") as f:
    src = f.read()
idx = src.find("WN@-42dBFS")
print("\nprobe11 WN@-42dBFS snippet:")
print(src[idx-450:idx+150])
