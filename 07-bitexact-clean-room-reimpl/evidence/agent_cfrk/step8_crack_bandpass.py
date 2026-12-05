"""Step 8: Frequency sweep to reveal exact transfer function / formula of Saturator detector."""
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

print("=== 1. SINE FREQUENCY SWEEP (0 to 24000 Hz, N=32000, bs=64) ===")
freqs = [0, 100, 300, 500, 800, 1000, 1200, 1400, 1500, 1600, 1800, 2000, 2500, 3000,
         15000, 18000, 20000, 21000, 22000, 22500, 23000, 23500, 23800, 24000]
N = 32000
bs = 64
for f in freqs:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = math.cos(2 * math.pi * f * i / 48000.0)
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=bs)
    # Find onset and steady-state S_dB
    onset = None
    for blk in range(N // bs):
        bi = max(range(blk*bs, (blk+1)*bs), key=lambda i: abs(s[i*2]))
        bx = s[bi*2]
        bc3 = (c1*bx - o[bi*2]) / (bx**3)
        if bc3 < 0.9999 * c3_max:
            onset = blk * bs
            break
    bi = max(range(N - bs, N), key=lambda i: abs(s[i*2]))
    bx = s[bi*2]
    bc3 = (c1*bx - o[bi*2]) / (bx**3)
    end_db = 10.0 * math.log10(max(bc3 / c3_max, 1e-12))
    # Compare with cos^2(2*pi*f/48000) and |cos(2*pi*f/48000)| (autocorrelation R(2)/R(0) or |R(1)/R(0)|!)
    r1 = abs(math.cos(2 * math.pi * f / 48000.0))
    r2 = math.cos(4 * math.pi * f / 48000.0)
    print(f"  f={f:5d} Hz: onset={str(onset):>6s} end_S_dB={end_db:+8.4f} | |cos(w)|={r1:.4f} cos^2(w)={r1*r1:.4f} cos(2w)={r2:+.4f}")

print("\n=== 2. CHECK EXACT v_inf(f) FROM ONSET TIME AT bs=1 ===")
# For frequencies where onset happens, v(n) = v_inf * (1 - exp(-n/tau)) crosses v_thresh at onset!
for f in [0, 500, 1000, 1200, 1400, 1600, 1800, 2000, 22000, 22500, 23000, 23500, 24000]:
    M = 16000
    s = array.array("f", [0.0] * (M * 2))
    for i in range(M):
        v = math.cos(2 * math.pi * f * i / 48000.0)
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=16)
    # Find onset and final S_dB
    onset = None
    for blk in range(M // 16):
        bi = max(range(blk*16, (blk+1)*16), key=lambda i: abs(s[i*2]))
        bx = s[bi*2]
        bc3 = (c1*bx - o[bi*2]) / (bx**3)
        if bc3 < 0.9999 * c3_max:
            onset = blk * 16
            break
    bi = max(range(M - 16, M), key=lambda i: abs(s[i*2]))
    bx = s[bi*2]
    bc3 = (c1*bx - o[bi*2]) / (bx**3)
    end_db = 10.0 * math.log10(max(bc3 / c3_max, 1e-12))
    # Estimate v_inf assuming v_thresh = 0.253527 and tau = 4800
    v_inf = (0.253527 / (1.0 - math.exp(-onset / 4800.0))) if onset else 0.0
    print(f"  f={f:5d} Hz: onset={str(onset):>6s} end_S_dB={end_db:+8.4f} v_inf_est={v_inf:.6f} | cos^2(w)={math.cos(2*math.pi*f/48000)**2:.6f} sin(w)={math.sin(2*math.pi*f/48000):.6f}")
