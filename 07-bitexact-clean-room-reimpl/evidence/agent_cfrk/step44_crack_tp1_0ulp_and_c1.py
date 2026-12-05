"""Step 44: (1) Test binary-exact TP1 taps + vDSP_conv on LF lim_only TP=1,
(2) Crack exact c1/c3 arithmetic via inspecting the 76/512 diffs,
(3) Test 3-point magnitude matching (0, pi/3, 2pi/3) on DeEsser!"""
import array
import cmath
import math
import random
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, libm, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

print("=== 1. TEST NEW BINARY-EXACT TP1 TAPS + vDSP_conv ON LF ACTIVE SLICE ===")
# New binary-exact taps from Step 43 (T=0 dB, a=2, b=0.5/1.75, eps=0.25):
p18_new = [
    -0.0089848771, 0.0161195396, -0.0288048088, 0.0515321124,
    -0.1107271646, 1.0523043759,  0.1486494226, -0.0643489354,
     0.0359403550, -0.0212732532, 0.0118914397,  0.0018493301,
]
p38_new = [
    -0.0204802807, 0.0358081340, -0.0630273264, 0.1099341269,
    -0.2168297557, 0.8440639728,  0.5034254924, -0.1802290034,
     0.0964570888, -0.0560240715, 0.0317120362, -0.0315794616,
]
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

# Build 4 causal 12-tap kernels (for vDSP_conv and scalar fmaf!)
# Recall: causal y[i] = sum_{m=0..11} hp[m] * x[i - m]
phases = [
    array.array("f", [f32(p18_new[11 - m]) for m in range(12)]),
    array.array("f", [f32(p38_new[11 - m]) for m in range(12)]),
    array.array("f", [f32(p38_new[m])      for m in range(12)]),
    array.array("f", [f32(p18_new[m])      for m in range(12)]),
]
# Half-sine 24-tap w_hs
w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])
T_eff_lf = u2f(0x3f353bd4)

for conv_mode in ["vdsp", "scalar_fma", "scalar_nofma"]:
    pk = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
    for ch_arr in (L_sl, R_sl):
        pad = array.array("f", [0.0]*11 + list(ch_arr))
        for hp in phases:
            if conv_mode == "vdsp":
                out_p = array.array("f", [0.0]*M)
                prim.mac_conv_vdsp(as_f32_ptr(pad), len(pad), as_f32_ptr(hp), 12, as_f32_ptr(out_p), M)
                for i in range(M):
                    a = abs(out_p[i])
                    if a > pk[i]: pk[i] = a
            elif conv_mode == "scalar_fma":
                for i in range(M):
                    acc = 0.0
                    for m in range(12):
                        acc = f32(float(hp[m]) * float(pad[11 + i - m]) + float(acc))
                    a = abs(acc)
                    if a > pk[i]: pk[i] = a
            else:
                for i in range(M):
                    acc = 0.0
                    for m in range(12):
                        acc = f32(acc + f32(hp[m] * pad[11 + i - m]))
                    a = abs(acc)
                    if a > pk[i]: pk[i] = a
    g_inst = [f32(T_eff_lf / pk[i]) if pk[i] > T_eff_lf else 1.0 for i in range(M)]
    g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
    g_in = array.array("f", [1.0]*23 + g_hold)
    g_sm = array.array("f", [0.0]*M)
    prim.mac_conv_vdsp(as_f32_ptr(g_in), len(g_in), as_f32_ptr(wf), 24, as_f32_ptr(g_sm), M)
    pred = array.array("f", [0.0]*(M*2))
    # Match exact 1-block idle bypass: blocks 0,1 active (init), block 2 active, block 3 flush, block 4 bypass!
    for blk in range(M // 512):
        st = blk * 512
        run_c = (blk < 2) or any(g_hold[st+k] < 1.0 for k in range(512)) or (blk == 3)
        for i in range(max(24, st), st + 512):
            if run_c:
                pred[i*2] = f32(L_sl[i-24] * g_sm[i])
                pred[i*2+1] = f32(R_sl[i-24] * g_sm[i])
            else:
                pred[i*2] = L_sl[i-24]
                pred[i*2+1] = R_sl[i-24]
    print(f"  TP1 ({conv_mode:12s}): {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")

# Also check if scaling p18_new by (1.0841481214 / sum(p18_new)) drops it even further!
scale18 = 1.0841481214 / sum(p18_new)
print(f"  Note: scale18 = {scale18:.10f} (diff = {scale18 - 1.0:+.3e})")

print("\n=== 2. INSPECT THE 76/512 DIFFS OF c1 ON RANDOM TINY FLOATS ===")
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
# First check f32(1.0117267482 * x) on consecutive mantissas m=0..511!
base_u = f2u(2.0**-20)
s_con = array.array("f", [0.0]*(512*2))
for m in range(512):
    x = u2f(base_u + m)
    s_con[m*2] = x; s_con[m*2+1] = x
o_con = oracle.run_box("ControlFreakLF", s_con, 2, block_size=512, overrides=ov_sat)
for c_try in [1.0117267480, 1.0117267482, 1.0117267485, 1.0117267490]:
    d = sum(1 for m in range(512) if f2u(f32(c_try * u2f(base_u + m))) != f2u(o_con[m*2]))
    print(f"  consec m=0..511 f64({c_try:.10f}*x): diffs={d}/512")

# Now inspect the 76/512 diffs on random floats in [0.5, 1.0] * 2^-30!
rng = random.Random(123)
xs = [f32(rng.uniform(0.5, 1.0) * 2.0**-30) for _ in range(512)]
sig = array.array("f", [0.0] * (512 * 2))
for i, x in enumerate(xs):
    sig[i*2] = x; sig[i*2+1] = x
ref = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
# Group diffs by x range (e.g. [0.5, 0.9884) vs [0.9884, 1.0)) and check ratio y/x!
c_f64 = 1.0117267482
diffs_lo = []; diffs_hi = []
for i, x in enumerate(xs):
    p = f32(c_f64 * float(x))
    r = ref[i*2]
    if f2u(p) != f2u(r):
        du = f2u(r) - f2u(p)
        xm = x * (2.0**30)
        if xm < 0.9884: diffs_lo.append((xm, du, r / x))
        else: diffs_hi.append((xm, du, r / x))
print(f"  Random xs in [0.5, 1.0]*2^-30 vs f64({c_f64}*x): lo(<0.9884)={len(diffs_lo)}, hi(>=0.9884)={len(diffs_hi)}")
# Plot histogram of xm for diffs_lo (is it clustered at specific x values?!)
for b in range(5, 10):
    cnt_p = sum(1 for xm, du, _ in diffs_lo if b/10 <= xm < (b+1)/10 and du > 0)
    cnt_m = sum(1 for xm, du, _ in diffs_lo if b/10 <= xm < (b+1)/10 and du < 0)
    print(f"    xm in [{b/10:.1f}, {(b+1)/10:.1f}): +1ulp={cnt_p:2d}, -1ulp={cnt_m:2d}")
# WAIT A SECOND! Check x = 0.5, 0.5000001, ..., 1.0 with 1000 points across the WHOLE mantissa [0.5, 1.0]!
# Compute r / x as a function of xm in [0.5, 1.0] — is it PIECEWISE CONSTANT or TWO MULTIPLIES?!
# Check (x * k1) * k2 where k1 is tested on a grid of simple fractions/constants:
# Wait: what IS 1.0117267482?!
# Check (a/b), 1 + ..., exp(...), 10^(...), 1/cos(...), 1/0.98840917...!
print(f"  1 / 1.0117267482 = {1.0/1.0117267482:.12f}")
print(f"  20*log10(1.0117267482) = {20*math.log10(1.0117267482):.10f} dB")
print(f"  ln(1.0117267482) = {math.log(1.0117267482):.12f}")
# Check if y(x) = g_post * (u - (4/27)*u^3) with u = g_pre * x, OR y(x) = x + ...
# WAIT A SECOND! What is 1.0117267482 / (3/2) = 0.6744844988 -> check 1/0.6744844988 = 1.4826137!
# WAIT!! Earlier we found y(x) = g_out * f(g_in * x)!
# What if f(u) = (3*u - u^3) / 2 (classic cubic soft clip), OR f(u) = u - u^3 / 3?!
# Wait: if f(u) = u - u^3/3, at u = 1.0, f(1.0) = 2/3, so to normalize peak to 1.0 -> (3/2)*(u - u^3/3) = 1.5*u - 0.5*u^3!
# Look at 1.0117267482 / 1.5 = 0.6744844988!
# Check f32(1.5 * f32(0.6744845 * x)) on ALL 512 random floats AND on consec m=0..511!
for dk in range(-3, 4):
    k = u2f(f2u(1.0117267482 / 1.5) + dk)
    d_r = sum(1 for i, x in enumerate(xs) if f2u(f32(1.5 * f32(k * x))) != f2u(ref[i*2]))
    d_c = sum(1 for m in range(512) if f2u(f32(1.5 * f32(k * u2f(base_u + m)))) != f2u(o_con[m*2]))
    print(f"  1.5 * (k * x), k={hex(f2u(k))} ({k:.10f}): rand_diffs={d_r}/512, consec_diffs={d_c}/512")

print("\n=== 3. TEST APPLE'S 3-POINT MAGNITUDE MATCHING (0, pi/3, 2pi/3) ON DE-ESSER ===")
# Clue from Tone3: Apple tmst Peaking EQ uses 3-point magnitude matching at w = 0, pi/3, 2pi/3 + exact algebraic inverse for cuts!
# Wait: let's check our exact recovered DeEsser boost filter at f0=10000, Q=1, G=+12 dB!
# Recovered: a_boost = [1.0, -0.4398470926, +0.2699687118], b_boost = [+2.5807255342, -1.5723907720, -0.1782131431]
# Compare |H_boost(w)|^2 at w = 0, pi/3 (8 kHz), 2*pi/3 (16 kHz), pi (24 kHz), w0 (10 kHz) vs analog peaking!
a_rec = [1.0, -0.4398470926, 0.2699687118]
b_rec = [2.5807255342, -1.5723907720, -0.1782131431]
w0 = 2.0 * math.pi * 10000.0 / 48000.0
Q = 1.0; Gb = 10.0 ** (12.0 / 20.0)
print("  Compare recovered |H_boost(w)| vs analog H_a(s)=(s^2 + Gb*w0/Q*s + w0^2)/(s^2 + w0/Q*s + w0^2):")
for name, f in [("DC (0)", 0.0), ("pi/3 (8k)", 8000.0), ("w0 (10k)", 10000.0), ("2pi/3 (16k)", 16000.0), ("pi (24k)", 24000.0)]:
    w = 2.0 * math.pi * f / 48000.0
    z = cmath.exp(-1j * w)
    Hd = abs((b_rec[0] + b_rec[1]*z + b_rec[2]*z*z) / (a_rec[0] + a_rec[1]*z + a_rec[2]*z*z))
    if f == 0:
        Ha = 1.0
    else:
        x = w0*w0 - w*w
        Ha = math.sqrt((x*x + (Gb * w * w0 / Q)**2) / (x*x + (w * w0 / Q)**2))
    print(f"    {name:12s}: |H_rec|={20*math.log10(Hd):+8.4f} dB  |H_analog|={20*math.log10(Ha):+8.4f} dB  diff={20*math.log10(Hd/Ha):+.4f} dB")
