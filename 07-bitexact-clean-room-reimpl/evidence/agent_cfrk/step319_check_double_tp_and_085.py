import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]
def f32(x): return u2f(f2u(x))

box = "ControlFreakLF"
ov1 = [(box, 14, 1), (box, 16, 0), (box, 6, 1)]
T_eff = f32(10.0**(-3.0 / 20.0) * u2f(0x3f7fffd9))

# 1. Check WHY A=0.85 differed at fr=144!
x = array.array("f", [0.0] * (2 * 256))
x[2 * 100] = 0.85; x[2 * 120] = 0.5
r = oracle.run_box(box, x, 2, block_size=1, overrides=ov1)
y = Stage09ControlFreak.from_introspect(box, enable_sat=False, enable_limiter=True, true_peak=True).process_interleaved(x, 2, 1)
print("=== A=0.85 fr=120..150 ===")
for fr in range(120, 150):
    if f2u(r[2*fr]) != f2u(y[2*fr]):
        print(f"  fr={fr}: oracle={r[2*fr]:.8f} (0x{f2u(r[2*fr]):08x}) ours={y[2*fr]:.8f} (0x{f2u(y[2*fr]):08x})")

# 2. Sweep 30 amplitudes A in [0.91 .. 2.95] at bs=1 and find the EXACT real interval of h5 = pk_oracle(A) / A!
# Use TP=0 as exact whs calibration! For each A, find exact pk (float32) whose TP=0 output at fr=144 equals TP=1!
ov0 = [(box, 14, 1), (box, 16, 0), (box, 6, 0)]
As = [0.91, 0.95, 1.00, 1.07, 1.13, 1.21, 1.29, 1.37, 1.43, 1.51, 1.61, 1.73, 1.85, 1.97, 2.11, 2.33, 2.57, 2.75]
lo_h, hi_h = 0.0, 10.0
for A in As:
    Af = f32(A)
    x = array.array("f", [0.0] * (2 * 256)); x[2*100] = Af; x[2*120] = 0.5
    r1 = oracle.run_box(box, x, 2, block_size=1, overrides=ov1)
    target = f2u(r1[2*144])
    # Find pk in float32 around Af * 1.0523042 that gives target in TP=0 (exact!)
    pk0 = f32(Af * 1.0523042)
    u0 = f2u(pk0)
    hits = []
    for d in range(-6, 7):
        pkc = u2f(u0 + d)
        x0 = array.array("f", [0.0] * (2 * 256)); x0[2*106] = pkc; x0[2*120] = 0.5
        r0 = oracle.run_box(box, x0, 2, block_size=1, overrides=ov0)
        if f2u(r0[2*144]) == target:
            hits.append(pkc)
    if hits:
        p_lo = min(hits) - 0.5 * (u2f(f2u(min(hits)) + 1) - min(hits))
        p_hi = max(hits) + 0.5 * (u2f(f2u(max(hits)) + 1) - max(hits))
        h_lo, h_hi = p_lo / Af, p_hi / Af
        lo_h = max(lo_h, h_lo); hi_h = min(hi_h, h_hi)
        print(f"A={Af:6.3f}: pk_hits={[hex(f2u(v)) for v in hits]} -> h in [{h_lo:.10f}, {h_hi:.10f}]")
    else:
        print(f"A={Af:6.3f}: NO HIT around {hex(u0)}")
print(f"\nINTERSECTION of h5 across all 18 amplitudes: [{lo_h:.10f}, {hi_h:.10f}] (width = {hi_h - lo_h:+.3e})")
