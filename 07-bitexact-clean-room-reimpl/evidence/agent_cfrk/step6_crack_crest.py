"""Step 6: Crack the Saturator crest-factor / RMS adaptive detector to 0 ULP."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def run_sat(sig, bs=512, max_sat=20.0, flavor=1, box="ControlFreakLF"):
    ov = [
        (box, 14, 0),
        (box, 16, 1),
        (box, 1, 0),
        (box, 19, 0),
        (box, 10, flavor),
        (box, 17, max_sat),
    ]
    return oracle.run_box(box, sig, in_ch=2, block_size=bs, overrides=ov)

# Get exact c1 and c3_max
q = array.array("f", [2.0**-14, 0.0] + [0.0]*1022)
c1 = run_sat(q, bs=512)[0] / (2.0**-14)
dc_1 = array.array("f", [1.0, 1.0] * 16)
c3_max = c1 - run_sat(dc_1, bs=16)[0]
print(f"c1 = {c1:.10f}, c3_max = {c3_max:.10f}")

print("\n=== 1. FINE PULSE-TRAIN DUTY CYCLE SWEEP (PERIOD=100, M ONES) ===")
# Period 100, duty = M/100 -> mean(|x|) = M/100, mean(x^2) = M/100, RMS = sqrt(M/100)
# Using M = 20..50 distinguishes mean(|x|) (0.25..0.333) vs RMS (0.5..0.577) vs mean(x^2) (0.25..0.333)!
# Wait: for 0/1 pulses, mean(|x|) == mean(x^2)! To distinguish |x| vs x^2 vs RMS, ALSO test 2-level wave:
# half samples = 1.0, half samples = a (0.0..1.0)!
print("  (a) 0/1 pulse train (period 100, M ones, run 24000 samples at bs=100):")
for M in [20, 24, 25, 26, 28, 30, 32, 33, 34, 35, 40, 45, 50]:
    N = 24000
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 1.0 if (i % 100) < M else 0.0
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=100)
    idx = N - 100 # first sample of last block (=1.0)
    c3 = c1 - o[idx*2]
    s_db = 10.0 * math.log10(c3 / c3_max)
    print(f"    duty={M/100:.2f} (RMS={math.sqrt(M/100):.4f}, CF={-10*math.log10(M/100):5.2f} dB): S_dB={s_db:+.6f}")

print("\n  (b) Two-level wave: 1 sample of 1.0, 9 samples of a (distinguishes mean|x| vs RMS^2):")
for a in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    N = 24000
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 1.0 if (i % 10) == 0 else a
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=100)
    idx = N - 100
    c3 = c1 - o[idx*2]
    s_db = 10.0 * math.log10(c3 / c3_max)
    mean_abs = (1.0 + 9*a) / 10.0
    mean_sq = (1.0 + 9*a*a) / 10.0
    rms = math.sqrt(mean_sq)
    print(f"    a={a:.1f}: mean|x|={mean_abs:.4f}, mean(x^2)={mean_sq:.4f}, RMS={rms:.4f} -> S_dB={s_db:+.6f}")

print("\n=== 2. CHECK RECOVERY AFTER SILENCE (PROBE ON SAMPLE 2,3,4 AFTER SILENCE!) ===")
# 2500 samples of 1.0, then W samples of 0.0, then 20 samples of 1.0 at bs=1
for W in [0, 500, 2000, 4800, 10000]:
    N = 2500 + W + 20
    s = array.array("f", [0.0] * (N * 2))
    for i in range(2500):
        s[i*2] = 1.0; s[i*2+1] = 1.0
    for i in range(2500 + W, N):
        s[i*2] = 1.0; s[i*2+1] = 1.0
    o = run_sat(s, bs=1)
    vals = []
    for k in [0, 1, 2, 5, 10]:
        c3 = c1 - o[(2500 + W + k)*2]
        vals.append(f"+{k}:{10*math.log10(c3/c3_max):+.3f}")
    print(f"  W={W:5d} zeros: " + " ".join(vals))

print("\n=== 3. CHECK STEP-DOWN RECOVERY WITH 1-OF-10 IMPULSE TRAIN (CF=10dB) ===")
# 2500 samples of DC=1.0, then 20000 samples of 1-of-10 pulses (1.0 every 10 samples) at bs=10
N = 2500 + 20000
s = array.array("f", [0.0] * (N * 2))
for i in range(2500):
    s[i*2] = 1.0; s[i*2+1] = 1.0
for i in range(2500, N, 10):
    s[i*2] = 1.0; s[i*2+1] = 1.0
o = run_sat(s, bs=10)
for t in [0, 10, 50, 100, 200, 500, 1000, 1500, 2000, 3000, 4000, 5000, 8000, 12000]:
    idx = 2500 + t
    c3 = c1 - o[idx*2]
    print(f"  t=+{t:5d} ({t/48.0:6.1f} ms): S_dB={10*math.log10(c3/c3_max):+.6f}")

print("\n=== 4. CHECK DC=1.0 WITH DIFFERENT BLOCK SIZES (bs=1, 64, 256, 512) ===")
for bs in [1, 64, 256, 512]:
    N = 4096
    s = array.array("f", [1.0] * (N * 2))
    o = run_sat(s, bs=bs)
    pts = []
    for blk in range(0, min(10, N // bs)):
        idx = blk * bs
        c3 = c1 - o[idx*2]
        pts.append(f"f={idx}:{10*math.log10(c3/c3_max):+.4f}")
    if bs == 1:
        pts = [f"f={idx}:{10*math.log10((c1-o[idx*2])/c3_max):+.4f}" for idx in [0, 512, 1024, 1404, 1536, 1792, 1971, 2048]]
    print(f"  bs={bs:3d}: " + " ".join(pts))

print("\n=== 5. CHECK STEREO DETECTOR: L=1.0, R=0.0 vs L=1.0, R=1.0 vs L=1.0, R=-1.0 ===")
for rval in [1.0, -1.0, 0.0, 0.5]:
    N = 3000
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        s[i*2] = 1.0
        s[i*2+1] = rval
    o = run_sat(s, bs=1)
    onset = next((i for i in range(1, N) if o[i*2] != o[0]), None)
    end_db = 10*math.log10((c1 - o[(N-1)*2]) / c3_max)
    print(f"  L=1.0, R={rval:+4.1f}: onset={onset}, end_S_dB={end_db:+.6f}")
