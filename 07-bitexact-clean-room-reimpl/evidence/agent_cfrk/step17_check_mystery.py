"""Step 17: Crack (1) the i=397..399 ramp quirk, (2) exact c1 & c3 to 0 ULP, (3) exact eps/floor on system_sounds."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

print("=== 1. TEST i=397..399 QUIRK: POSITION vs VALUE vs LENGTH ===")
# Put x=0.985, 0.990, 0.995, 1.000 at positions 0..3 and 100..103 in a 512-frame buffer!
s512 = array.array("f", [0.0] * (512 * 2))
test_vals = [0.980, 0.985, 0.990, 0.995, 1.000, -0.985, -0.990, -0.995, -1.000]
for k, v in enumerate(test_vals):
    s512[k*2] = v; s512[k*2+1] = v
    s512[(100+k)*2] = v; s512[(100+k)*2+1] = v
    s512[(500+k)*2] = v; s512[(500+k)*2+1] = v
o512 = oracle.run_box("ControlFreakLF", s512, in_ch=2, block_size=512, overrides=ov)
for k, v in enumerate(test_vals):
    print(f"  v={v:+6.3f}: pos0={o512[k*2]:+12.9f}  pos100={o512[(100+k)*2]:+12.9f}  pos500={o512[(500+k)*2]:+12.9f}")

# Also test why Step 16 had i=397,398,399 different! Check 0.980..1.000 in 401-frame vs 512-frame ramp
xs = [0.001 * k for k in range(-1000, 1001, 5)]
sig_pad = array.array("f", [0.0] * (512 * 2))
for i, x in enumerate(xs):
    sig_pad[i*2] = x; sig_pad[i*2+1] = x
o_pad = oracle.run_box("ControlFreakLF", sig_pad, in_ch=2, block_size=512, overrides=ov)
print("  Padded to 512 frames, check i=395..400:")
for i in range(395, 401):
    print(f"    i={i} x={xs[i]:+.3f}: y={o_pad[i*2]:+12.9f}")

print("\n=== 2. CHECK EXACT c1 & c3 ON CLEAN 512-FRAME BUFFER ===")
# Put 512 clean values in [-1, 1]
xs2 = [(i - 256) / 256.0 for i in range(512)]
s2 = array.array("f", [0.0] * (512 * 2))
for i, x in enumerate(xs2):
    s2[i*2] = x; s2[i*2+1] = x
ref2 = oracle.run_box("ControlFreakLF", s2, in_ch=2, block_size=512, overrides=ov)
# Check exact c1 and c3 at x = 2^-10, 0.25, 0.5, 0.75, -1.0
for idx in [0, 64, 128, 192, 255, 257, 320, 384, 448, 511]:
    x = xs2[idx]; y = ref2[idx*2]
    print(f"  i={idx:3d} x={x:+10.6f} y={y:+12.9f}")

# Solve exact c1, c3 from ref2!
# Use x=1/256 and x=-1.0
x_small = 1.0 / 256.0
y_small = ref2[257*2]
y_m1 = ref2[0]
# y(-1) = -c1 + c3 -> c3 = c1 + y(-1)
c1_raw = (y_small + (y_small - y_m1) * 0.0) / x_small
# Solve 2x2: c1*x1 - c3*x1^3 = y1, c1*x2 - c3*x2^3 = y2
x1, y1 = 1.0/256.0, ref2[257*2]
x2, y2 = -1.0, ref2[0]
c3_exact = (y1/x1 - y2/x2) / (x2**2 - x1**2)
c1_exact = y1/x1 + c3_exact * x1**2
print(f"  Solved: c1 = {c1_exact:.12f}, c3 = {c3_exact:.12f}, c3/c1^3 = {c3_exact/(c1_exact**3):.12f} (4/27={4/27:.12f})")
# Check if y(x) = a*x - b*x^3 with f32(c1), f32(c3) or f64 matches ALL 512 points to 0 ULP!
c1f = f32(c1_exact)
c3f = f32(c3_exact)
for delta_c1 in [-1, 0, 1]:
    c1_try = struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", c1f))[0] + delta_c1))[0]
    for delta_c3 in [-2, -1, 0, 1, 2]:
        c3_try = struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", c3f))[0] + delta_c3))[0]
        # Test 3 evaluation orders
        for ename, fn in [
            ("x*(c1 - c3*x*x)", lambda x, a=c1_try, b=c3_try: f32(x * f32(a - f32(b * f32(x*x))))),
            ("fma(-c3*x*x, x, c1*x)", lambda x, a=c1_try, b=c3_try: f32(-float(f32(b*f32(x*x)))*float(x) + float(f32(a*x)))),
            ("x*fma(-c3, x*x, c1)", lambda x, a=c1_try, b=c3_try: f32(x * f32(-float(b)*float(f32(x*x)) + float(a)))),
            ("c1*x - c3*x*x*x", lambda x, a=c1_try, b=c3_try: f32(f32(a*x) - f32(f32(b*x)*f32(x*x)))),
        ]:
            pred = array.array("f", [0.0] * len(ref2))
            for i, x in enumerate(xs2):
                y = fn(f32(x))
                pred[i*2] = y; pred[i*2+1] = y
            res = oracle.compare_f32(ref2, pred)
            if res["diffs"] < 200:
                print(f"  dc1={delta_c1:+d} dc3={delta_c3:+d} {ename:22s}: {oracle.fmt_cmp('', res)}")

print("\n=== 3. FIND EXACT NOISE FLOOR / eps ON SILENCE FOR DETECTOR ===")
# Feed constant tiny amplitude A (1e-10 .. 1e-2) of 10kHz sine for 32000 samples!
# If e_full has + eps, then when A^2 ~ eps, D drops from -0.89 dB toward -120 dB!
N = 24000
for exp10 in [-1, -2, -3, -4, -5, -6, -7, -8, -9]:
    A = 10.0 ** exp10
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N - 64):
        v = A * math.cos(2 * math.pi * 10000.0 * i / 48000.0)
        s[i*2] = v; s[i*2+1] = v
    # Put probe 1.0 in last block (note: last block is 1/375 of signal, only shifts D slightly)
    for i in range(N - 64, N):
        s[i*2] = 1.0; s[i*2+1] = 1.0
    o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=64, overrides=ov)
    c3_obs = c1_exact - o[(N-1)*2]
    sdb = 10.0 * math.log10(max(c3_obs / c3_exact, 1e-12))
    print(f"  10kHz sine A=1e{exp10:+d}: end_S_dB={sdb:+9.5f}")
