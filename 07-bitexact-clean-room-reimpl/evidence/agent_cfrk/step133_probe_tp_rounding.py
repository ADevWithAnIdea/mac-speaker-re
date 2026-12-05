import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_lf = "ControlFreakLF"
N = 4 * 512
T_eff = u2f(0x3f353bd4)
local_tp0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0)

data = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin").read_bytes()
x37 = list(struct.unpack("<12ff", data[37*52:38*52])[:12])

print("=== Test 1: Shift x37 by d=0..15 samples (same block!) — does pk_oracle change?! ===")
for d in range(16):
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 + d - m] = x37[m]
    for k in range(230 + d, 250 + d): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    # Read at 256 + (d // 16)*16? No, read at fixed 256 if 256 is in plateau (229+d .. 278+d)!
    # For d=0..15, 256 is in [244..278] -> wait: delayed probe 230+d..250+d outputs at 254+d..274+d!
    # So use fixed probe 0.5 at 245..265 (outputs at 269..289) -> 272 is in [269..289] AND in plateau [229+d..278+d] for ALL d=0..15!
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 + d - m] = x37[m]
    for k in range(245, 265): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    val = out[2*(2*512 + 272)]  # 272 % 16 == 0!
    print(f"  shift d={d:2d} (peak_pos={205+d}): out[272]={val:.10f} ({hex(f2u(val))})")

print("\n=== Test 2: Block-size invariance of x37 (bs=1, 16, 64, 256, 512) ===")
L = [0.0] * N
for m in range(12): L[2*512 + 205 - m] = x37[m]
for k in range(245, 265): L[2*512 + k] = 0.5
sig = oracle.interleave([array.array("f", L), array.array("f", L)])
for bs in [1, 16, 64, 256, 512]:
    out = oracle.run_box(box_lf, sig, 2, block_size=bs, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    val = out[2*(2*512 + 272)]
    print(f"  bs={bs:3d}: out[272]={val:.10f} ({hex(f2u(val))})")

print("\n=== Test 3: Pairwise additivity on x37! Split into 2 halves (m=0..5 and m=6..11) and single pairs ===")
# Wait: check x = {5: 1.29785, m: x37[m]} for EACH m != 5!
# Compare pk_oracle(5, m) - pk_oracle(5) against x37[m] * h[m]!
# Even better: check if (s=0.875 vs s=0.8875) jitter disappears when ONLY 1 extra tap is nonzero!
xA = [0.0]*12; xA[5] = x37[5]; xA[6] = x37[6]
for extra_m in [0, 4, 7, 10]:
    print(f"  -- Only taps 5, 6, and {extra_m} (sweep s = 0.85, 0.875, 0.90, 0.95, 1.00) --")
    pts = []
    for s in [0.0, 0.25, 0.5, 0.75, 0.875, 1.0]:
        xv = list(xA)
        xv[extra_m] = f32(s * x37[extra_m])
        L = [0.0] * N
        for m in range(12): L[2*512 + 205 - m] = xv[m]
        for k in range(245, 265): L[2*512 + k] = 0.5
        sig = oracle.interleave([array.array("f", L), array.array("f", L)])
        out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
        tgt = out[2*(2*512 + 272)]
        pk_est = T_eff / (tgt / 0.5)
        uc = f2u(pk_est)
        ms = []
        for u in range(uc - 10, uc + 11):
            local_tp0.reset()
            L0 = [0.0] * N; L0[2*512 + 205] = u2f(u)
            for k in range(245, 265): L0[2*512 + k] = 0.5
            s0 = oracle.interleave([array.array("f", L0), array.array("f", L0)])
            if local_tp0.process_interleaved(s0, 2, 512)[2*(2*512 + 272)] == tgt: ms.append(u)
        pk = 0.5 * (u2f(ms[0]) + u2f(ms[-1]))
        pts.append((s, pk))
    slope = (pts[-1][1] - pts[0][1])
    max_dev = max(abs(pk - (pts[0][1] + s * slope)) for s, pk in pts)
    print(f"     slope/x[{extra_m}] = {slope/x37[extra_m]:+.10f}, max_dev_from_line = {max_dev:.3e}")
