"""Step 51:
1) Verify 0/1024 (0 ULP) on full_[-3.5, +3.5] with clamp=2.965f and S = -5 dB!
2) Crack the EXACT stereo detector math (RMS combining L/R, biquad realization, eps, tau, f32/f64)
   to eliminate the 0.002 dB drift on system_sounds LF sat_only os=0!
"""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

S_safe = f32(1.0 + f32(1e-6))       # 0x3f800008
inv_S  = f32(1.0 / S_safe)          # 0x3f7ffff0
c1     = u2f(0x3f818043)

# =========================================================================
# 1. FULL-SCALE [-3.5, +3.5] AT S=1.0 AND S=-5 dB -> 0 ULP!
# =========================================================================
print("=== 1. FULL-SCALE [-3.5, +3.5] WAVESHAPER 0-ULP CHECK ===")
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
s_fs = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_fs): s_fs[i*2] = x; s_fs[i*2+1] = x
r_fs = oracle.run_box("ControlFreakLF", s_fs, 2, block_size=512, overrides=ov_sat)

cl = f32(2.965)
for c3_hex in [0x3e1d1a80, 0x3e1d1a81, 0x3e1d1a82, 0x3e1d1a85]:
    c3 = u2f(c3_hex)
    for mode in ["u*(c1-c3*u2)", "u*fma(-c3,u2,c1)", "c1*u-c3*u*u2", "fma(-c3*u2,u,c1*u)"]:
        p = array.array("f", [0.0]*(512*2))
        for i, x in enumerate(xs_fs):
            u = f32(x * S_safe)
            if u > cl: u = cl
            elif u < -cl: u = -cl
            u2 = f32(u * u)
            if mode == "u*(c1-c3*u2)":
                w = f32(u * f32(c1 - f32(c3 * u2)))
            elif mode == "u*fma(-c3,u2,c1)":
                w = f32(u * f32(-float(c3)*float(u2) + float(c1)))
            elif mode == "c1*u-c3*u*u2":
                w = f32(f32(c1 * u) - f32(f32(c3 * u) * u2))
            else:
                w = f32(-float(f32(c3*u2))*float(u) + float(f32(c1*u)))
            y = f32(w * inv_S)
            p[i*2] = y; p[i*2+1] = y
        cmp = oracle.compare_f32(r_fs, p)
        if cmp["diffs"] < 200:
            print(f"  c3={hex(c3_hex)} {mode:20s}: {oracle.fmt_cmp('', cmp)}")

# Also check S = -5 dB (feed 8000 zeros so D -> -120 dB -> s_db = -5 dB, then 512-sample ramp)!
s_m5 = array.array("f", [0.0]*((8192 + 512)*2))
for i, x in enumerate(xs_fs):
    s_m5[(8192 + i)*2] = x; s_m5[(8192 + i)*2 + 1] = x
r_m5 = oracle.run_box("ControlFreakLF", s_m5, 2, block_size=512, overrides=ov_sat)[8192*2:]
# Check candidate S_m5 values:
c3 = u2f(0x3e1d1a80)
for label, S_raw in [
    ("powf(10,-5/20)+1e-6f", f32(f32(10.0**(-5.0/20.0)) + f32(1e-6))),
    ("pow(10,-5/20)+1e-6",   f32(10.0**(-5.0/20.0) + 1e-6)),
    ("powf(10,-5/20)",       f32(10.0**(-5.0/20.0))),
]:
    iS = f32(1.0 / S_raw)
    p = array.array("f", [0.0]*(512*2))
    for i, x in enumerate(xs_fs):
        u = f32(x * S_raw)
        if u > cl: u = cl
        elif u < -cl: u = -cl
        u2 = f32(u * u)
        w = f32(u * f32(c1 - f32(c3 * u2)))
        y = f32(w * iS)
        p[i*2] = y; p[i*2+1] = y
    print(f"  S=-5dB {label:22s}: {oracle.fmt_cmp('', oracle.compare_f32(r_m5, p))}")

# =========================================================================
# 2. PROBE DETECTOR STEREO COMBINATION (L only vs L=R vs L=-R) & EXACT tau / eps / biquad!
# =========================================================================
print("\n=== 2. PROBE DETECTOR STEREO COMBINATION & EXACT FORMULA ===")
# Helper: measure exact S_eff on block k (after warmup) by putting x = 1.0 at the end of block k
# (or reading cubic drop from a 1-sample spike of 0.5? Wait: a 10 kHz sine in L vs R changes rms_bp/rms_full!)
# Put 4 blocks (2048 frames) of 10 kHz sine at amp A_bp + 500 Hz sine at amp A_lo so ratio is ~ -35 dB (mid-slope!),
# then inspect block 4 (where S is strictly inside (-5 dB, 0 dB))!
def measure_S_on_block(sig2, blk_idx, bs=512):
    """Run LF sat_only os=0 max_sat=20 on sig2, then infer exact S_safe on blk_idx from cubic residuals."""
    r = oracle.run_box("ControlFreakLF", sig2, 2, block_size=bs, overrides=ov_sat)
    st = blk_idx * bs
    # Use samples in blk_idx with |x| > 0.1 to solve y ≈ c1*x - c3*S^2*x^3 => S = sqrt((c1*x - y)/(c3*x^3))
    ss = []
    for i in range(st, st + bs):
        for c in (0, 1):
            x = sig2[i*2 + c]
            y = r[i*2 + c]
            if abs(x) > 0.15:
                v = (c1 * x - y) / (c3 * (x**3))
                if v > 0: ss.append(math.sqrt(v))
    return sum(ss) / len(ss) if ss else float("nan")

# Test stereo combination:
# Case A: L = 500Hz(0.5) + 10kHz(0.01), R = 500Hz(0.5) + 10kHz(0.01)  [identical L=R]
# Case B: L = 500Hz(0.5) + 10kHz(0.0141421), R = 500Hz(0.5)            [all 10kHz energy in L, same total E_bp!]
# Case C: L = 500Hz(0.5) + 10kHz(0.01), R = 500Hz(0.5) - 10kHz(0.01)  [opposite phase 10kHz!]
# Case D: L = 500Hz(0.7071) + 10kHz(0.0141421), R = 0                 [all energy in L only!]
# Case E: L = 500Hz(0.5) + 10kHz(0.01), R = 500Hz(0.5)                [half E_bp!]
N_tot = 4096 # 8 blocks of 512
cases = {}
for name in ["A_L=R", "B_bpL_sqrt2", "C_bp_anti", "D_L_only", "E_bpL_1x"]:
    s = array.array("f", [0.0]*(N_tot*2))
    for i in range(N_tot):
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
    S7 = measure_S_on_block(s, 7)
    s_db = 20*math.log10(S7 - 1e-6)
    print(f"  {name:14s}: S_blk7 = {S7:.9f} (s_db = {s_db:+.6f} dB, D_eff = {2*s_db - 30:+.6f} dB)")

# NOW: Measure exact S_ref[blk] on system_sounds LF blocks 0..25!
print("\n=== 3. SYSTEM_SOUNDS LF BLOCKS 0..25: ORACLE S_ref vs STAGE09 S_pred ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
in_lf = oracle.interleave([chs_in[0][:16384], chs_in[1][:16384]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_lf = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=512, overrides=ov_lf_sat)

# Compare against our current detector on blocks 0..25!
from stages.stage09_cfrk import Stage09ControlFreak
st_lf = Stage09ControlFreak.from_introspect("ControlFreakLF", overrides={14: 0, 16: 1, 1: 0, 19: 0})
p_lf = st_lf.process_interleaved(in_lf, block_size=512)
for blk in range(25):
    st_i = blk * 512
    sub_r = r_lf[st_i*2:(st_i+512)*2]
    sub_p = p_lf[st_i*2:(st_i+512)*2]
    cmp = oracle.compare_f32(sub_r, sub_p)
    # Estimate S_ref on this block from samples with |x| > 0.05!
    ss = []
    pk_blk = 0.0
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
