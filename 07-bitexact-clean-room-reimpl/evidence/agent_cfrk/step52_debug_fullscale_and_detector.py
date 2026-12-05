"""Step 52:
1) Inspect exact diffs of full_[-3.5, +3.5] at S=1.0 AND S=-5 dB -> find 0 ULP waveshaper!
2) Probe stereo detector combination (L=R vs L-only vs anti-phase) at steady state (D in (-40,-30))!
3) Dump exact S_ref vs S_pred on system_sounds LF blocks 0..25!
"""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

S_safe = f32(1.0 + f32(1e-6))       # 0x3f800008
inv_S  = f32(1.0 / S_safe)          # 0x3f7ffff0
c1     = u2f(0x3f818043)

ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# =========================================================================
# 1. INSPECT FULL-SCALE [-3.5, +3.5] AT S=1.0 AND S=-5 dB!
# =========================================================================
print("=== 1. FULL-SCALE [-3.5, +3.5] AT S=1.0 & S=-5 dB ===")
xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
s_fs = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_fs): s_fs[i*2] = x; s_fs[i*2+1] = x
r_fs = oracle.run_box("ControlFreakLF", s_fs, 2, block_size=512, overrides=ov_sat)

cl = f32(2.965)
for c3_hex in [0x3e1d1a80, 0x3e1d1a81, 0x3e1d1a84, 0x3e1d1a85]:
    c3 = u2f(c3_hex)
    for use_fma in [False, True]:
        p = array.array("f", [0.0]*(512*2))
        for i, x in enumerate(xs_fs):
            u = f32(x * S_safe)
            if u > cl: u = cl
            elif u < -cl: u = -cl
            u2 = f32(u * u)
            if use_fma:
                w = f32(u * f32(-float(c3)*float(u2) + float(c1)))
            else:
                w = f32(u * f32(c1 - f32(c3 * u2)))
            y = f32(w * inv_S)
            p[i*2] = y; p[i*2+1] = y
        cmp = oracle.compare_f32(r_fs, p)
        print(f"  S=1 c3={hex(c3_hex)} fma={int(use_fma)}: {oracle.fmt_cmp('', cmp)}")

# Print 10 sample diffs of c3=0x3e1d1a80 fma=0 on full_[-3.5, +3.5]!
c3 = u2f(0x3e1d1a80)
print("  Sample diffs (c3=0x3e1d1a80, fma=0, clamp=2.965):")
for idx in [0, 38, 39, 40, 100, 150, 200, 250, 260, 300, 350, 400, 470, 471, 472, 511]:
    x = xs_fs[idx]
    u = f32(x * S_safe)
    if u > cl: u = cl
    elif u < -cl: u = -cl
    w = f32(u * f32(c1 - f32(c3 * f32(u * u))))
    y = f32(w * inv_S)
    r = r_fs[idx*2]
    print(f"    i={idx:3d} x={x:+9.5f} u={u:+9.5f}: ref={r:+.10f} ({hex(f2u(r))})  pred={y:+.10f} ({hex(f2u(y))})  du={f2u(r)-f2u(y):+d}")

# Now test S = -5 dB (8192 zeros + ramp)!
s_m5 = array.array("f", [0.0]*((8192 + 512)*2))
for i, x in enumerate(xs_fs):
    s_m5[(8192 + i)*2] = x; s_m5[(8192 + i)*2 + 1] = x
r_m5 = oracle.run_box("ControlFreakLF", s_m5, 2, block_size=512, overrides=ov_sat)[8192*2:]

# Test BOTH S*S_safe (multiplicative 1+1e-6f) AND S + 0.5e-6f AND find exact S_m5 hex!
S_m5_raw = f32(10.0 ** (-5.0 / 20.0))
for label, s_val, is_val in [
    ("S*S_safe, 1/(S*S_safe)", f32(S_m5_raw * S_safe), f32(1.0 / f32(S_m5_raw * S_safe))),
    ("S/inv_S, inv_S/S",       f32(S_m5_raw / inv_S),  f32(inv_S / S_m5_raw)),
    ("S_f64*S_safe",           f32((10.0**(-5.0/20.0)) * float(S_safe)), f32(1.0 / ((10.0**(-5.0/20.0)) * float(S_safe)))),
    ("S_raw + 0.5e-6",         f32(S_m5_raw + f32(0.5e-6)), f32(1.0 / f32(S_m5_raw + f32(0.5e-6)))),
]:
    p = array.array("f", [0.0]*(512*2))
    for i, x in enumerate(xs_fs):
        u = f32(x * s_val)
        if u > cl: u = cl
        elif u < -cl: u = -cl
        w = f32(u * f32(c1 - f32(c3 * f32(u * u))))
        y = f32(w * is_val)
        p[i*2] = y; p[i*2+1] = y
    print(f"  S=-5dB {label:24s}: {oracle.fmt_cmp('', oracle.compare_f32(r_m5, p))}")

# Also test S=-5 dB on tiny floats (base 0.9884 * 2^-20) to see exact S_m5 * inv_S_m5!
bu = f2u(f32(0.9884 * 2.0**-20))
s_m5_tiny = array.array("f", [0.0]*((8192 + 512)*2))
for m in range(512):
    x = u2f(bu + m)
    s_m5_tiny[(8192+m)*2] = x; s_m5_tiny[(8192+m)*2+1] = x
r_m5_t = oracle.run_box("ControlFreakLF", s_m5_tiny, 2, block_size=512, overrides=ov_sat)[8192*2:]
# Search S_m5 around S_m5_raw * S_safe (±32 ULP) on BOTH r_m5 and r_m5_t!
best_m5 = (999999, 0, 0)
base_s_u = f2u(f32(S_m5_raw * S_safe))
for ds in range(-32, 33):
    sv = u2f(base_s_u + ds)
    isv = f32(1.0 / sv)
    d = 0
    for i in range(512):
        x = xs_fs[i]
        u = f32(x * sv)
        if u > cl: u = cl
        elif u < -cl: u = -cl
        w = f32(u * f32(c1 - f32(c3 * f32(u * u))))
        if f2u(f32(w * isv)) != f2u(r_m5[i*2]): d += 1
    if d < best_m5[0]:
        best_m5 = (d, f2u(sv), f2u(isv))
print(f"  Best S_m5 sweep: diffs={best_m5[0]}/512, S={hex(best_m5[1])} ({u2f(best_m5[1]):.10f}), inv_S={hex(best_m5[2])} ({u2f(best_m5[2]):.10f})")
print(f"    (Note: 10^(-5/20) = {10.0**(-5.0/20.0):.10f} ({hex(f2u(S_m5_raw))}), ratio S/raw = {u2f(best_m5[1])/(10.0**(-5.0/20.0)):.10f})")

# =========================================================================
# 2. STEREO DETECTOR COMBINATION AT STEADY STATE (N = 28672 frames = 0.6 s)!
# =========================================================================
print("\n=== 2. STEREO DETECTOR COMBINATION AT STEADY STATE (D in (-40,-30)) ===")
N_ss = 28672 # 56 blocks of 512 (~6 time constants!)
for name in ["A_L=R", "B_bpL_sqrt2", "C_bp_anti", "D_L_only", "E_bpL_1x"]:
    s = array.array("f", [0.0]*(N_ss*2))
    for i in range(N_ss):
        s500 = math.sin(2*math.pi*500.0*i/48000.0)
        s10k = math.sin(2*math.pi*10000.0*i/48000.0)
        if name == "A_L=R":
            xl = 0.5*s500 + 0.01*s10k; xr = 0.5*s500 + 0.01*s10k
        elif name == "B_bpL_sqrt2":
            xl = 0.5*s500 + 0.01*math.sqrt(2)*s10k; xr = 0.5*s500
        elif name == "C_bp_anti":
            xl = 0.5*s500 + 0.01*s10k; xr = 0.5*s500 - 0.01*s10k
        elif name == "D_L_only":
            xl = 0.5*math.sqrt(2)*s500 + 0.01*math.sqrt(2)*s10k; xr = 0.0
        elif name == "E_bpL_1x":
            xl = 0.5*s500 + 0.01*s10k; xr = 0.5*s500
        s[i*2] = f32(xl); s[i*2+1] = f32(xr)
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_sat)
    st = (N_ss - 512)
    ss = []
    for i in range(st, N_ss):
        for c in (0, 1):
            x = s[i*2+c]; y = r[i*2+c]
            if abs(x) > 0.2:
                v = (c1*x - y) / (c3*(x**3))
                if v > 0: ss.append(math.sqrt(v))
    S_ss = sum(ss)/len(ss)
    s_db = 20*math.log10(S_ss / float(S_safe))
    print(f"  {name:14s}: S_blk55 = {S_ss:.9f} (s_db = {s_db:+.6f} dB, D_eff = {2*s_db - 30:+.6f} dB)")

# =========================================================================
# 3. SYSTEM_SOUNDS LF BLOCKS 0..25: ORACLE S_ref vs STAGE09 S_pred
# =========================================================================
print("\n=== 3. SYSTEM_SOUNDS LF BLOCKS 0..25 ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
in_lf = oracle.interleave([chs_in[0][:16384], chs_in[1][:16384]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_lf = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=512, overrides=ov_lf_sat)

st_lf = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_limiter=0, enable_sat=1, os_mode=0, deesser_strength=0.0)
p_lf = st_lf.process_interleaved(in_lf, block_size=512)
for blk in range(25):
    st_i = blk * 512
    sub_r = r_lf[st_i*2:(st_i+512)*2]
    sub_p = p_lf[st_i*2:(st_i+512)*2]
    cmp = oracle.compare_f32(sub_r, sub_p)
    ss = []; pk_blk = 0.0
    for i in range(st_i, st_i + 512):
        for c in (0, 1):
            x = in_lf[i*2 + c]; y = r_lf[i*2 + c]
            if abs(x) > pk_blk: pk_blk = abs(x)
            if abs(x) > 0.05:
                v = (c1 * x - y) / (c3 * (x**3))
                if v > 0: ss.append(math.sqrt(v))
    S_est = sum(ss)/len(ss) if ss else float("nan")
    if cmp["diffs"] > 0 or pk_blk > 0.01:
        print(f"  blk {blk:2d}: pk={pk_blk:.5f}, diffs={cmp['diffs']:4d}, max_ulp={cmp['max_ulp']:3d}, max_abs={cmp['max_abs']:.2e}, S_ref_est={S_est:.8f}")
