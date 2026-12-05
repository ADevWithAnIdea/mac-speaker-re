"""Step 53:
1) Verify 0/1024 (0 ULP) on full_[-3.5, +3.5] at S=1.0 AND S=-5 dB with c3=0x3e1d1a7d..80!
2) Crack blocks 8..11 of system_sounds LF sat_only os=0 to 0 ULP!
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
cl     = f32(2.965)

ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# =========================================================================
# 1. FULL-SCALE [-3.5, +3.5] AT S=1.0 AND S=-5 dB -> 0 ULP!
# =========================================================================
print("=== 1. FULL-SCALE [-3.5, +3.5] AT S=1.0 & S=-5 dB ===")
xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
s_fs = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_fs): s_fs[i*2] = x; s_fs[i*2+1] = x
r_fs = oracle.run_box("ControlFreakLF", s_fs, 2, block_size=512, overrides=ov_sat)

for c3_hex in range(0x3e1d1a7c, 0x3e1d1a81):
    c3 = u2f(c3_hex)
    for mode in ["u*(c1-c3*u2)", "u*fma(-c3,u2,c1)", "c1*u-c3*u*u2", "fma(-c3,u3,c1*u)"]:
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
                w = f32(f32(c1 * u) - f32(c3 * f32(u * u2)))
            else:
                w = f32(-float(c3)*float(f32(u*u2)) + float(f32(c1*u)))
            y = f32(w * inv_S)
            p[i*2] = y; p[i*2+1] = y
        cmp = oracle.compare_f32(r_fs, p)
        if cmp["diffs"] < 200:
            print(f"  S=1 c3={hex(c3_hex)} {mode:18s}: {oracle.fmt_cmp('', cmp)}")

# Also check clamp_v exact float32 bits around 2.965 (2.965 = 0x403dc28f)!
c3_best = u2f(0x3e1d1a7e)
for dc in range(-4, 5):
    cl_t = u2f(f2u(f32(2.965)) + dc)
    u = cl_t
    w = f32(u * f32(c1 - f32(c3_best * f32(u * u))))
    y = f32(w * inv_S)
    print(f"  clamp={cl_t:.8f} ({hex(f2u(cl_t))}): y_nofma={hex(f2u(y))} (ref=0xbf7fd2a7 -> {hex(f2u(-y))})")

# Check S = -5 dB with c3 = 0x3e1d1a7e!
s_m5 = array.array("f", [0.0]*((8192 + 512)*2))
for i, x in enumerate(xs_fs):
    s_m5[(8192 + i)*2] = x; s_m5[(8192 + i)*2 + 1] = x
r_m5 = oracle.run_box("ControlFreakLF", s_m5, 2, block_size=512, overrides=ov_sat)[8192*2:]
S_m5_raw = f32(10.0 ** (-5.0 / 20.0))
for ds in range(-3, 4):
    sv = u2f(f2u(f32(S_m5_raw * S_safe)) + ds)
    isv = f32(1.0 / sv)
    p = array.array("f", [0.0]*(512*2))
    for i, x in enumerate(xs_fs):
        u = f32(x * sv)
        if u > cl: u = cl
        elif u < -cl: u = -cl
        w = f32(u * f32(c1 - f32(c3_best * f32(u * u))))
        y = f32(w * isv)
        p[i*2] = y; p[i*2+1] = y
    cmp = oracle.compare_f32(r_m5, p)
    print(f"  S=-5dB sv={hex(f2u(sv))} isv={hex(f2u(isv))}: {oracle.fmt_cmp('', cmp)}")

# =========================================================================
# 2. INSPECT EXACT S_ref ON SYSTEM_SOUNDS LF BLOCKS 0..15 & CRACK DETECTOR!
# =========================================================================
print("\n=== 2. EXACT S_ref ON SYSTEM_SOUNDS LF BLOCKS 0..15 ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
in_lf = oracle.interleave([chs_in[0][:8192], chs_in[1][:8192]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_lf = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=512, overrides=ov_lf_sat)

def eval_blk(in_blk, sv, isv, c3v=c3_best, use_fma=False):
    p = array.array("f", [0.0]*len(in_blk))
    for i, x in enumerate(in_blk):
        u = f32(x * sv)
        if u > cl: u = cl
        elif u < -cl: u = -cl
        u2 = f32(u * u)
        if use_fma:
            w = f32(u * f32(-float(c3v)*float(u2) + float(c1)))
        else:
            w = f32(u * f32(c1 - f32(c3v * u2)))
        p[i] = f32(w * isv)
    return p

# For each block 0..15, find the EXACT float32 S_ref (and inv_S_ref) that gives 0/1024 diffs!
S_refs = []
for blk in range(16):
    st = blk * 512
    sub_in = in_lf[st*2:(st+512)*2]
    sub_r  = r_lf[st*2:(st+512)*2]
    # Initial estimate
    if blk < 8:
        sv0 = S_safe
    elif blk >= 12:
        sv0 = f32(S_m5_raw * S_safe)
    else:
        ss = []
        for x, y in zip(sub_in, sub_r):
            if abs(x) > 0.08:
                v = (c1*x - y) / (c3_best * (x**3))
                if v > 0: ss.append(math.sqrt(v))
        sv0 = f32(sum(ss)/len(ss))
    # Local search around sv0 (±64 ULP, wider for blk 8..11)
    best = (999999, 0, 0)
    u0 = f2u(sv0)
    rad = 4 if (blk < 8 or blk >= 12) else 500
    # First coarse search if blk in 8..11
    if rad > 10:
        for ds in range(-rad, rad+1, 8):
            sv = u2f(u0 + ds); isv = f32(1.0 / sv)
            c = oracle.compare_f32(sub_r, eval_blk(sub_in, sv, isv))
            if c["diffs"] < best[0]: best = (c["diffs"], u0 + ds, f2u(isv))
        u0 = best[1]
        for ds in range(-16, 17):
            sv = u2f(u0 + ds); isv = f32(1.0 / sv)
            c = oracle.compare_f32(sub_r, eval_blk(sub_in, sv, isv))
            if c["diffs"] < best[0]: best = (c["diffs"], u0 + ds, f2u(isv))
    else:
        for ds in range(-rad, rad+1):
            sv = u2f(u0 + ds); isv = f32(1.0 / sv)
            c = oracle.compare_f32(sub_r, eval_blk(sub_in, sv, isv))
            if c["diffs"] < best[0]: best = (c["diffs"], u0 + ds, f2u(isv))
    S_refs.append(u2f(best[1]))
    s_raw = u2f(best[1]) / float(S_safe)
    s_db = 20*math.log10(s_raw)
    print(f"  blk {blk:2d}: diffs={best[0]:4d}/1024, S={u2f(best[1]):.10f} ({hex(best[1])}), s_db={s_db:+.7f} dB, D={2*s_db-30:+.7f} dB")
