"""Step 9: Map exact frequency response |H(f)| and exact state equation of Saturator detector."""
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

def get_steady_s_db(sig, bs=64):
    o = run_sat(sig, bs=bs)
    N = len(sig) // 2
    bi = max(range(N - bs, N), key=lambda i: abs(sig[i*2]))
    x = sig[bi*2]
    c3 = (c1*x - o[bi*2]) / (x**3)
    return 10.0 * math.log10(max(c3 / c3_max, 1e-12))

print("=== 1. AMPLITUDE SWEEP OF DC=1.0 + a*cos(2*pi*f*n/fs) AT f=12000 Hz ===")
# Tests whether detector uses |x| or x^2, and exact mapping from ratio -> S_dB!
N = 32000
for a in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0]:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = (1.0 + a * math.cos(2 * math.pi * 12000.0 * i / 48000.0)) / (1.0 + a)
        s[i*2] = v; s[i*2+1] = v
    s_db = get_steady_s_db(s, bs=64)
    print(f"  f=12k a={a:4.2f} (a^2/2={a*a/2:6.4f}, rms_ac/rms_dc={a/math.sqrt(2):6.4f}): S_dB={s_db:+8.5f}")

print("\n=== 2. FREQUENCY RESPONSE MAP: DC=1.0 + 0.5*cos(2*pi*f*n/fs) ACROSS 100..23900 Hz ===")
# Wait: pick a so S_dB is in (-5, 0) across passband! Let's run a=1.0 and a=0.5!
for a in [0.8]:
    print(f"  Using x = (1 + {a}*cos(2*pi*f*n/fs)) / (1 + {a}):")
    for f in [100, 300, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 21000, 22000, 23000, 23500, 23900]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = (1.0 + a * math.cos(2 * math.pi * f * i / 48000.0)) / (1.0 + a)
            s[i*2] = v; s[i*2+1] = v
        s_db = get_steady_s_db(s, bs=64)
        print(f"    f={f:5d} Hz: S_dB={s_db:+8.5f}")

print("\n=== 3. EXACT DC STEP CURVE AT bs=1 vs bs=64 vs bs=256 vs bs=512 ===")
# Print EVERY block for bs=64, 256, 512 on DC=1.0, and check exact relation to bs=1!
for bs in [1, 16, 64, 256, 512]:
    M = 3072
    s = array.array("f", [1.0] * (M * 2))
    o = run_sat(s, bs=bs)
    vals = []
    for n in [0, 512, 1024, 1404, 1408, 1472, 1536, 1600, 1792, 1971, 2048, 2560]:
        if n < M and (n % bs == 0 or bs == 1):
            c3 = c1 - o[n*2]
            s_db = 10.0 * math.log10(c3 / c3_max)
            vals.append(f"n={n}:{s_db:+.5f}")
    print(f"  bs={bs:3d}: " + " ".join(vals))

print("\n=== 4. CHECK WHETHER DETECTOR DEPENDS ON ZERO-CROSSING RATE! ===")
# Wait! Test DC=0.0 vs DC=1.0 + 0.5*cos(12k): DC=1.0 + 0.5*cos(12k) HAS ZERO ZERO-CROSSINGS!!
# If DC=1.0 + 0.5*cos(12k) gives S_dB=-5.0 while 0.0 + 0.5*cos(12k) gives S_dB=0.0 -> IT'S ZERO CROSSING RATE!!
for dc_off in [0.0, 0.2, 0.4, 0.6, 0.8, 0.99, 1.01, 1.5]:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = (dc_off + 1.0 * math.cos(2 * math.pi * 12000.0 * i / 48000.0)) / (dc_off + 1.0)
        s[i*2] = v; s[i*2+1] = v
    s_db = get_steady_s_db(s, bs=64)
    print(f"  cos(12k) + DC={dc_off:4.2f}: S_dB={s_db:+8.5f}")
