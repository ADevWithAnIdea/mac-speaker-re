import array
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish93_hai_fullband_tf import run_vdsp, snr_db


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    b1n = [s[1] / s[0] for s in sd]

    # Exact mantissas peeled off by polish117 (4608/4608 = 100.00% bit-exact!):
    m1 = u2f(0x3fbef949)  # 1.49198258 -> s3!
    m2 = u2f(0x3f88876a)  # 1.06663251 -> s2 (0x3e08876a = m2 * 2^-3)!
    m3 = u2f(0x3f9f48a3)  # 1.24440420 -> s1 (0x3c9f48a3 = m3 * 2^-6)!
    c_last = u2f(0x3882f534)  # product of all remaining exponents * m4!
    # Wait: total product = m1 * m2 * m3 * c_last = 6 * g_tot!
    # Since b0_2 = m2 * 2^-3 and b0_1 = m3 * 2^-6, the remaining product for (b0_3 * b0_0) = m1 * c_last * 2^9!
    m4 = u2f((f2u(c_last) & 0x007fffff) | 0x3f800000)
    prod_14 = m1 * c_last * 512.0  # = b0_3 * b0_0 (if fold6) = 6 * b0_udc(3) * b0_udc(0)

    print("=== Exact peeled-off mantissas ===")
    print(f"  m1 (s3) = 0x3fbef949 ({m1:.10f})")
    print(f"  m2 (s2) = 0x3f88876a ({m2:.10f})  vs uDC s2 = {f32hex(sd[2][0])} ({sd[2][0]:.10f})  ratio={sd[2][0]/m2:.10f}")
    print(f"  m3 (s1) = 0x3f9f48a3 ({m3:.10f})  vs uDC s1 = {f32hex(sd[1][0])} ({sd[1][0]:.10f})  ratio={sd[1][0]/m3:.10f}")
    print(f"  m4 (s0) = 0x{f2u(m4):08x} ({m4:.10f})  (c_last = 0x3882f534)")
    print(f"  m1*m2*m3*c_last = {m1*m2*m3*c_last:.12e}  vs  6*g_tot = {6*g_tot:.12e}")
    print(f"  prod_14 = {prod_14:.12e}  vs  6*b0_udc(3)*b0_udc(0) = {6*sd[3][0]*sd[0][0]:.12e}")

    # Check possible power-of-2 assignments for b0_3 = m1 * 2^e3, b0_0 = prod_14 / b0_3!
    # Wait: what is b0_3 if near 6*sd[3][0] (~1.668) or sd[3][0] (~0.278)?
    for e3 in range(-4, 3):
        b3 = math.ldexp(m1, e3)
        b0 = prod_14 / b3
        print(f"  e3={e3:+2d}: b0_3={b3:.10f} ({f32hex(b3)}) | b0_0={b0:.10f} ({f32hex(b0)}) | b0_3/udc3={b3/sd[3][0]:.8f} | b0_0/udc0={b0/sd[0][0]:.8f}")

    # Check what ratio b3/sd[3][0] = 0.89423047 or 5.3653828 is!!
    r = (m1 * 0.25) / sd[3][0]
    print(f"\n  WAIT A SECOND! Check ratio r = (m1/4) / sd[3][0] = {r:.10f} (1/r = {1/r:.10f})")
    print(f"  Check m1/1 = {m1:.10f} vs 6*sd[3][0] = {6*sd[3][0]:.10f} (ratio = {m1/(6*sd[3][0]):.10f})")
    print(f"  Check 2*m4*2^-5 = {math.ldexp(m4, -5):.10f} vs sd[0][0] = {sd[0][0]:.10f} (ratio = {math.ldexp(m4,-5)/sd[0][0]:.10f})")
    print(f"  Check 10^(-Rp/20) = {10**(-1/20):.10f}")
    print(f"  Check s3 b1/b0 with m1: b1_3 = f32(m1 * b1n[3]) = {f32hex(f32(m1*b1n[3]))}, b1_3/m1 - f32(b1n[3]) = {(f32(m1*b1n[3])/m1 - f32(b1n[3]))/math.ldexp(1,-23):+.3f}u")

    # IMMEDIATELY TEST perm=(3, 2, 1, 0) with b0 = [m1*2^e3, uDC_s2, uDC_s1, prod_14/(m1*2^e3)] on Monitor=2 white noise @ bs=1 and bs=512!!
    print("\n=== TEST PEELED-OFF (b0_3, b0_2, b0_1, b0_0) ON MONITOR=2 WHITE NOISE (bs=1 AND bs=512)!! ===")
    rng = np.random.default_rng(123)
    N = 4096
    xn = array.array("f", [f32(float(v)) for v in rng.uniform(-0.5, 0.5, N)])
    inter = array.array("f", [0.0] * (2 * N))
    for i in range(N): inter[2*i] = xn[i]; inter[2*i+1] = xn[i]
    lp8 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    ora1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[("VirtBass",1,2.0)]), 2)[0], dtype=np.float32)
    ora5 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=512, overrides=[("VirtBass",1,2.0)]), 2)[0], dtype=np.float32)
    yl1 = run_vdsp(lp8, xn, 1); yl5 = run_vdsp(lp8, xn, 512)
    up1 = array.array("f", [0.0]*N); up5 = array.array("f", [0.0]*N)
    for i in range(0, N, 6): up1[i] = yl1[i]; up5[i] = yl5[i]

    # Note: power-of-2 exponent scaling of b0_3 and b0_0 doesn't change float32 rounding (exact exponent shift!)
    # Check both exact f32(b0*b1n) and +-1 ULP on b1_3, b1_2, b1_1!
    b0_3 = f32(m1)          # e.g. 1.49198258 (6.0 folded!)
    b0_2 = f32(sd[2][0])    # 0x3e08876a
    b0_1 = f32(sd[1][0])    # 0x3c9f48a3
    b0_0 = f32(prod_14 / b0_3)  # 0x3d02f534 (~0.031972)

    for label, d3, d2, d1 in [
        ("exact f32(b0*b1n)", 0, 0, 0),
        ("d3=-1", -1, 0, 0), ("d3=+1", +1, 0, 0),
        ("d2=-1", 0, -1, 0), ("d2=+1", 0, +1, 0),
        ("d1=-1", 0, 0, -1), ("d1=+1", 0, 0, +1),
    ]:
        b1_3 = u2f(f2u(f32(b0_3 * b1n[3])) + d3)
        b1_2 = u2f(f2u(f32(b0_2 * b1n[2])) + d2)
        b1_1 = u2f(f2u(f32(b0_1 * b1n[1])) + d1)
        sos = [
            (b0_3, b1_3, b0_3, f32(sd[3][3]), f32(sd[3][4])),
            (b0_2, b1_2, b0_2, f32(sd[2][3]), f32(sd[2][4])),
            (b0_1, b1_1, b0_1, f32(sd[1][3]), f32(sd[1][4])),
            (b0_0, b0_0, 0.0,  f32(sd[0][3]), 0.0),
        ]
        m1_out = np.array(run_vdsp(sos, up1, 1), dtype=np.float32)
        m5_out = np.array(run_vdsp(sos, up5, 512), dtype=np.float32)
        df1 = int(np.sum(np.frombuffer(m1_out.tobytes(), np.uint32) != np.frombuffer(ora1.tobytes(), np.uint32)))
        df5 = int(np.sum(np.frombuffer(m5_out.tobytes(), np.uint32) != np.frombuffer(ora5.tobytes(), np.uint32)))
        s1 = snr_db(m1_out.astype(np.float64), ora1.astype(np.float64))
        s5 = snr_db(m5_out.astype(np.float64), ora5.astype(np.float64))
        print(f"  {label:18s}: bs1={s1:7.2f} dB (diffs={df1:4d}/{N}) | bs512={s5:7.2f} dB (diffs={df5:4d}/{N})")


if __name__ == "__main__":
    main()
