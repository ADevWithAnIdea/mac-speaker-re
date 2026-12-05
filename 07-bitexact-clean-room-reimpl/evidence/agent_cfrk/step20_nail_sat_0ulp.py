"""Step 20: Crack exact pre/post gain & cubic evaluation AND the last 2.2e-5 on system_sounds."""
import array
import math
import random
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

print("=== 1. TEST 200 TINY RANDOM FLOATS (~1e-10) TO CRACK LINEAR GAIN MULTIPLY CHAIN ===")
rng = random.Random(123)
xs = [f32(rng.uniform(0.5, 1.0) * 2.0**-30) for _ in range(512)]
sig = array.array("f", [0.0] * (512 * 2))
for i, x in enumerate(xs):
    sig[i*2] = x; sig[i*2+1] = x
ref = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=512, overrides=ov)

c1_0 = u2f(0x3f818043)
for dc in [-2, -1, 0, 1, 2]:
    c = u2f(0x3f818043 + dc)
    diffs = sum(1 for i, x in enumerate(xs) if f2u(f32(c * x)) != f2u(ref[i*2]))
    print(f"  single mul c={hex(f2u(c))} ({c:.10f}): diffs={diffs}/512")

# Test 2-multiply: (x * g_pre) * g_post for candidate pairs!
# What could g_pre, g_post be?
# Candidate A: g_pre = 1/1.5 = 2/3, g_post = 1.5*c1? Or g_pre = c1/1.5, g_post = 1.5?
# Candidate B: g_pre = 10^(dB/20), g_post = 10^(dB2/20)?
# Candidate C: look at ref[i*2] / xs[i] in f64 across all 512 tiny floats!
ratios = [ref[i*2] / xs[i] for i in range(512)]
print(f"  f64 ratio min={min(ratios):.12f}, max={max(ratios):.12f}, mean={sum(ratios)/len(ratios):.12f}")
print(f"  compare 0x3f818042={u2f(0x3f818042):.12f}, 0x3f818043={u2f(0x3f818043):.12f}")

# Test u = x * k -> y = 1.5 * u, and u = x * (2/3) -> y = ...
k_f32 = f32(c1_0 / 1.5)
for dk in range(-3, 4):
    k = u2f(f2u(k_f32) + dk)
    diffs = sum(1 for i, x in enumerate(xs) if f2u(f32(1.5 * f32(k * x))) != f2u(ref[i*2]))
    if diffs < 100:
        print(f"  1.5*(k*x) k={hex(f2u(k))} ({k:.10f}): diffs={diffs}/512")

# Test g_out * (g_in * x) where g_in = 1.0117267... or g_out = 1/g_in?
# Wait: what if g_pre = S * k1 and g_post = (1/S) * k2, AND at S=1.0 what is S?
# Check with S = 10^(-5/20) (after 2560 zeros!) on the same 512 tiny floats!
sig2 = array.array("f", [0.0] * ((2560 + 512) * 2))
for i, x in enumerate(xs):
    sig2[(2560+i)*2] = x; sig2[(2560+i)*2+1] = x
ref_s5 = oracle.run_box("ControlFreakLF", sig2, in_ch=2, block_size=512, overrides=ov)
ref_s5_tail = ref_s5[2560*2:]
print("  S=1.0 vs S=-5dB on tiny floats:", oracle.fmt_cmp("1v-5", oracle.compare_f32(ref, ref_s5_tail)))
ratios_s5 = [ref_s5_tail[i*2] / xs[i] for i in range(512)]
print(f"  S=-5dB f64 ratio mean={sum(ratios_s5)/len(ratios_s5):.12f}")

# Test g_in = f32(10^(-5/20)), g_out = f32(10^(+5/20)) or 1/g_in!
for mode, g_in, g_out in [
    ("S=f32(10^-5/20), inv=f32(1/S), y=(c1*x*S)*inv", f32(10**(-5/20)), f32(1.0/f32(10**(-5/20)))),
    ("S=f32(10^-5/20), inv=f32(10^+5/20)", f32(10**(-5/20)), f32(10**(5/20))),
    ("S=expf(-5*ln10/20), inv=1/S", libm.expf(f32(-5*math.log(10)/20)), f32(1.0/libm.expf(f32(-5*math.log(10)/20)))),
]:
    diffs1 = sum(1 for i, x in enumerate(xs) if f2u(f32(f32(c1_0 * f32(x * g_in)) * g_out)) != f2u(ref_s5_tail[i*2]))
    diffs2 = sum(1 for i, x in enumerate(xs) if f2u(f32(f32(x * f32(c1_0 * g_in)) * g_out)) != f2u(ref_s5_tail[i*2]))
    diffs3 = sum(1 for i, x in enumerate(xs) if f2u(f32(f32(x * g_in) * f32(c1_0 * g_out))) != f2u(ref_s5_tail[i*2]))
    print(f"  {mode}: d1={diffs1} d2={diffs2} d3={diffs3}")

# Also check why system_sounds k=1 (-1.314e-20) differed by 1 ULP!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
lf_sub = oracle.interleave([chs_in[0][:16384], chs_in[1][:16384]])
ov_lf = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
ref_lf = oracle.run_box("ControlFreakLF", lf_sub, in_ch=2, block_size=512, overrides=ov_lf)
print("\n  Check first 10 nonzero samples of system_sounds LF sat_only_os0:")
cnt = 0
for i in range(1000):
    x = lf_sub[i]; y = ref_lf[i]
    if x != 0.0:
        r = y / x
        print(f"    idx={i:3d}: x={x:+.9e} ({hex(f2u(x))}) y={y:+.9e} ({hex(f2u(y))}) y/x={r:.10f} ({hex(f2u(r))}) f32(c1*x)={hex(f2u(f32(c1_0*x)))}")
        cnt += 1
        if cnt >= 8: break

print("\n=== 2. CHECK EXACT D_mod vs D_obs ON system_sounds WITH per_samp_2ch eps=1e-12 ===")
def butter_biquad_sections(order, fc, fs, btype):
    K = math.tan(math.pi * fc / fs); K2 = K*K; secs = []
    for k in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*k + 1) / (2*order))
        norm = 1.0 / (1.0 + c*K + K2)
        b0 = (K2 if btype == "lp" else 1.0) * norm
        b1 = (2.0 if btype == "lp" else -2.0) * b0
        secs.append((b0, b1, b0, 2.0*(K2 - 1.0)*norm, (1.0 - c*K + K2)*norm))
    return secs

def run_biquad_f64(secs, x):
    y = list(x)
    for b0, b1, b2, a1, a2 in secs:
        s1 = s2 = 0.0; out = [0.0]*len(y)
        for i, xi in enumerate(y):
            yi = b0*xi + s1; s1 = b1*xi - a1*yi + s2; s2 = b2*xi - a2*yi; out[i] = yi
        y = out
    return y

secs = butter_biquad_sections(4, 7000.0, 48000.0, "hp") + butter_biquad_sections(2, 13000.0, 48000.0, "lp")
L_in = list(chs_in[0][:16384]); R_in = list(chs_in[1][:16384])
L_bp = run_biquad_f64(secs, L_in); R_bp = run_biquad_f64(secs, R_in)
D = 0.0; r_blk = math.exp(-512.0 / 4800.0)
for blk in range(16):
    pos = blk * 512
    e_full = sum(L_in[k]**2 + R_in[k]**2 for k in range(pos, pos+512))
    e_bp = sum(L_bp[k]**2 + R_bp[k]**2 for k in range(pos, pos+512))
    rat = (e_bp / 1024.0) / (e_full / 1024.0 + 1e-12)
    d_blk = max(-120.0, 10.0 * math.log10(max(rat, 1e-12)))
    D = r_blk * D + (1.0 - r_blk) * d_blk
    bi = max(range(pos, pos+512), key=lambda k: abs(L_in[k]))
    x = L_in[bi]; y = ref_lf[bi*2]
    if abs(x) > 0.05:
        c3_obs = (c1_0*x - y) / (x**3)
        sdb = 10.0 * math.log10(max(c3_obs / 0.1534217, 1e-12))
        D_obs = -30.0 + 2.0 * sdb
        print(f"  blk {blk:2d}: d_blk={d_blk:+8.4f} D_mod={D:+8.4f} D_obs={D_obs:+8.4f} err={D-D_obs:+8.5f}")
    else:
        print(f"  blk {blk:2d}: d_blk={d_blk:+8.4f} D_mod={D:+8.4f}")
