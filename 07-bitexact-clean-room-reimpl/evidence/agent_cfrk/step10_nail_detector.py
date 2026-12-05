"""Step 10: Nail down exact detector input feature and exact bs-dependence of Saturator."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def run_sat(sig, bs=64, max_sat=20.0, flavor=1, box="ControlFreakLF"):
    ov = [
        (box, 14, 0),
        (box, 16, 1),
        (box, 1, 0),
        (box, 19, 0),
        (box, 10, flavor),
        (box, 17, max_sat),
    ]
    return oracle.run_box(box, sig, in_ch=2, block_size=bs, overrides=ov)

q = array.array("f", [2.0**-14, 0.0] + [0.0]*1022)
c1 = run_sat(q, bs=512)[0] / (2.0**-14)
c3_max = c1 - run_sat(array.array("f", [1.0, 1.0]*16), bs=16)[0]

def get_s_db_at(out, sig, idx):
    x = sig[idx*2]
    c3 = (c1*x - out[idx*2]) / (x**3)
    return 10.0 * math.log10(max(c3 / c3_max, 1e-12))

print("=== 1. FINE AMPLITUDE SWEEP OF DC=1.0 + a*cos(12k) FOR TINY a ===")
N = 32000
for a in [0.0, 1e-5, 1e-4, 1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 3e-2, 5e-2, 8e-2, 1e-1]:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = (1.0 + a * math.cos(2 * math.pi * 12000.0 * i / 48000.0)) / (1.0 + a)
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=64)
    print(f"  a={a:8.5f}: end_S_dB={get_s_db_at(o, s, N-64):+9.5f}")

print("\n=== 2. TEST AMPLITUDE DEPENDENCE OF DC=A + a*cos(12k) (ABSOLUTE vs RELATIVE!) ===")
# Keep ratio a/A = 0.02 constant, vary overall scale A!
for scale in [1.0, 0.5, 0.25, 0.1, 0.05]:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = scale * (1.0 + 0.02 * math.cos(2 * math.pi * 12000.0 * i / 48000.0))
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=64)
    print(f"  scale={scale:5.2f} (a/A=0.02): end_S_dB={get_s_db_at(o, s, N-64):+9.5f}")

print("\n=== 3. FREQUENCY RESPONSE AT TINY a=0.03 (DC=1.0 + 0.03*cos(f)) ===")
for f in [100, 300, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 22000, 23000, 23500]:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.9 * (1.0 + 0.03 * math.cos(2 * math.pi * f * i / 48000.0))
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=64)
    print(f"  f={f:5d} Hz (a=0.03): end_S_dB={get_s_db_at(o, s, N-64):+9.5f}")

print("\n=== 4. DC=1.0 ACROSS POWERS OF 2 BLOCK SIZES (bs = 1..512) ===")
for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
    M = 2048
    s = array.array("f", [1.0] * (M * 2))
    o = run_sat(s, bs=bs)
    s1536 = get_s_db_at(o, s, 1536)
    # Find exact onset frame
    onset = next((i for i in range(M) if o[i*2] != o[0]), None)
    print(f"  bs={bs:3d}: onset={onset:4d}, S_dB(1536)={s1536:+9.6f}")

print("\n=== 5. TEST IMPULSE AT f=0 FOLLOWED BY DC=1.0 vs ALL ZEROS FOLLOWED BY DC=1.0 AT bs=1 ===")
# Checks initial state of the filter before signal starts!
for init_val in [0.0, 1.0, -1.0]:
    M = 2200
    s = array.array("f", [1.0] * (M * 2))
    for i in range(100):
        s[i*2] = init_val; s[i*2+1] = init_val
    o = run_sat(s, bs=1)
    onset = next((i for i in range(100, M) if o[i*2] != o[100*2]), None)
    print(f"  100 samples of {init_val:+4.1f} then DC=1.0: onset={onset}, S_dB(1536)={get_s_db_at(o, s, 1536):+9.6f}")
