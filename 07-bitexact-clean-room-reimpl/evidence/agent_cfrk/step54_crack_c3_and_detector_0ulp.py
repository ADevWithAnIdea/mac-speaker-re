"""Step 54:
1) Crack the exact 0-ULP Flavor 1 expression on full_[-3.5, +3.5] AND blk 7 / blk 12!
2) Crack the exact 0-ULP detector formula matching D_ref[8..11] = [-30.2347356, -32.8305013, -35.3305210, -37.7012440]!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

S_safe = f32(1.0 + f32(1e-6))       # 0x3f800008
inv_S  = f32(1.0 / S_safe)          # 0x3f7ffff0
c1     = u2f(0x3f818043)

# =========================================================================
# 1. INSPECT EXACT RESIDUAL (c1*u - w_ref) / u^3 ON full_[-3.5, +3.5]!
# =========================================================================
print("=== 1. EXACT (c1*u - w_ref) / u^3 ON full_[-3.5, +3.5] ===")
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
s_fs = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_fs): s_fs[i*2] = x; s_fs[i*2+1] = x
r_fs = oracle.run_box("ControlFreakLF", s_fs, 2, block_size=512, overrides=ov_sat)

# Check if (c1*u - w_ref)/u^3 is CONSTANT or varies with u (e.g. c5*u^5 or different formula!)
for idx in [50, 100, 150, 180, 200, 220, 240, 280, 300, 330, 360, 400, 440, 470]:
    x = xs_fs[idx]
    u = f32(x * S_safe)
    y = r_fs[idx*2]
    w = y / float(inv_S)
    c3_eff = (float(c1) * float(u) - w) / (float(u)**3)
    print(f"  i={idx:3d} u={u:+8.5f}: w={w:+.10f}, c3_eff={c3_eff:.10f} ({hex(f2u(f32(c3_eff)))})")

# Also inspect ALL diffs of c3=0x3e1d1a7f vs 0x3e1d1a80 on full_[-3.5, +3.5] AND on blk 7!
for c3_hex in [0x3e1d1a7d, 0x3e1d1a7e, 0x3e1d1a7f, 0x3e1d1a80]:
    c3 = u2f(c3_hex)
    # Test on [-2.9, +2.9] ONLY (no clamp!)
    for mode in ["u*(c1-c3*u2)", "u*fma(-c3,u2,c1)", "c1*u-c3*(u*u2)", "fma(-c3,u*u2,c1*u)", "c1*u-(c3*u)*u2"]:
        d_cnt = 0; max_u = 0
        for idx in range(42, 470):
            x = xs_fs[idx]
            u = f32(x * S_safe)
            u2 = f32(u * u)
            if mode == "u*(c1-c3*u2)":
                w = f32(u * f32(c1 - f32(c3 * u2)))
            elif mode == "u*fma(-c3,u2,c1)":
                w = f32(u * f32(-float(c3)*float(u2) + float(c1)))
            elif mode == "c1*u-c3*(u*u2)":
                w = f32(f32(c1 * u) - f32(c3 * f32(u * u2)))
            elif mode == "fma(-c3,u*u2,c1*u)":
                w = f32(-float(c3)*float(f32(u*u2)) + float(f32(c1*u)))
            else:
                w = f32(f32(c1 * u) - f32(f32(c3 * u) * u2))
            y = f32(w * inv_S)
            du = abs(f2u(y) - f2u(r_fs[idx*2]))
            if du > 0: d_cnt += 1
            if du > max_u: max_u = du
        if d_cnt < 100 or max_u <= 3:
            print(f"  [-2.9,2.9] c3={hex(c3_hex)} {mode:18s}: diffs={d_cnt:3d}/428, max_ulp={max_u}")

# WAIT A SECOND! Check if c1*x - c3*x^3 is actually evaluated as `y = x * (c1 - c3*x^2)` in DOUBLE or `x * c1 - x^3 * c3` or `vDSP`!
# Test DOUBLE evaluation of polynomial (w = f32(c1*u - c3*u^3))!
for c3_hex in [0x3e1d1a7e, 0x3e1d1a7f, 0x3e1d1a80]:
    c3 = u2f(c3_hex)
    d_cnt = 0; max_u = 0
    for idx in range(42, 470):
        u = f32(xs_fs[idx] * S_safe)
        w = f32(float(c1)*float(u) - float(c3)*(float(u)**3))
        y = f32(w * inv_S)
        du = abs(f2u(y) - f2u(r_fs[idx*2]))
        if du > 0: d_cnt += 1
        if du > max_u: max_u = du
    print(f"  [-2.9,2.9] f64 poly c3={hex(c3_hex)}: diffs={d_cnt:3d}/428, max_ulp={max_u}")

# Also test: what if waveshaper is `w = f32(a * v - b * v^3)` where `v = clamp(u, -2.965, 2.965)`?
# Wait: what if `u = x * S_safe` is ALREADY multiplied by `1/1.4825`? No, we proved `c1 = 0x3f818043` to 0/8192 on tiny floats!
# Wait: inspect the 2 diffs on blk 7!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
in_lf = oracle.interleave([chs_in[0][:8192], chs_in[1][:8192]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_lf = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=512, overrides=ov_lf_sat)

print("\n  Check blk 7 diffs across c3=0x3e1d1a7e..80 & modes:")
st7 = 7 * 512
for c3_hex in [0x3e1d1a7d, 0x3e1d1a7e, 0x3e1d1a7f, 0x3e1d1a80]:
    c3 = u2f(c3_hex)
    for mode in ["u*(c1-c3*u2)", "u*fma(-c3,u2,c1)", "c1*u-c3*(u*u2)", "fma(-c3,u*u2,c1*u)"]:
        d_cnt = 0
        for i in range(st7*2, (st7+512)*2):
            u = f32(in_lf[i] * S_safe)
            u2 = f32(u * u)
            if mode == "u*(c1-c3*u2)": w = f32(u * f32(c1 - f32(c3 * u2)))
            elif mode == "u*fma(-c3,u2,c1)": w = f32(u * f32(-float(c3)*float(u2) + float(c1)))
            elif mode == "c1*u-c3*(u*u2)": w = f32(f32(c1 * u) - f32(c3 * f32(u * u2)))
            else: w = f32(-float(c3)*float(f32(u*u2)) + float(f32(c1*u)))
            if f2u(f32(w * inv_S)) != f2u(r_lf[i]): d_cnt += 1
        print(f"    blk7 c3={hex(c3_hex)} {mode:18s}: diffs={d_cnt}/1024")

# =========================================================================
# 2. CRACK DETECTOR D_ref[8..11] TO 0 ULP!
# =========================================================================
print("\n=== 2. CRACK DETECTOR D_ref[8..11] TO 0 ULP ===")
# Exact oracle targets from Step 53:
D_refs = {8: -30.2347356, 9: -32.8305013, 10: -35.3305210, 11: -37.7012440}
S_refs = {8: 0x3f7c9077, 9: 0x3f598262, 10: 0x3f3c5ae7, 11: 0x3f2453bf}

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t,
]

def butter_coeffs(order, sec_idx, fc, fs, is_lp, tone3_norm=False):
    K = math.tan(math.pi * fc / fs)
    K2 = K * K
    c = 2.0 * math.sin(math.pi * (2 * sec_idx + 1) / (2.0 * order))
    d = 1.0 + c * K + K2
    a1 = 2.0 * (K2 - 1.0) / d
    a2 = (1.0 - c * K + K2) / d
    if tone3_norm:
        a1f = f32(a1); a2f = f32(a2)
        s = f32(1.0 + a2f)
        b0f = f32((s + a1f) * 0.25) if is_lp else f32((s - a1f) * 0.25)
        b1f = f32(2.0 * b0f) if is_lp else f32(-2.0 * b0f)
        return (float(b0f), float(b1f), float(b0f), float(a1f), float(a2f))
    b0 = (K2 if is_lp else 1.0) / d
    b1 = (2.0 if is_lp else -2.0) * b0
    return (b0, b1, b0, a1, a2)

# Run our current detector and print d_blk & D for blocks 0..12!
def sim_detector(bq_mode="vdsp", tau=0.1, r_mode="exp", d_floor=-120.0, eps_bp=1e-12, eps_full=1e-6, rms_mode="stereo_f64", use_f32_D=False, fc_hp=7000.0, fc_lp=13000.0, hp_order=4, lp_order=2):
    L = list(chs_in[0][:6144]); R = list(chs_in[1][:6144])
    secs = []
    for s in range(hp_order // 2):
        secs.append(butter_coeffs(hp_order, s, fc_hp, 48000.0, False))
    for s in range(lp_order // 2):
        secs.append(butter_coeffs(lp_order, s, fc_lp, 48000.0, True))
    # Filter L and R with vDSP_biquad (or float64!)
    def filt_all(x_arr):
        if bq_mode == "vdsp":
            c = (ctypes.c_double * (5 * len(secs)))(*[v for sec in secs for v in sec])
            setup = acc.vDSP_biquad_CreateSetup(c, len(secs))
            delay = (ctypes.c_float * (2 * len(secs) + 2))()
            xa = array.array("f", x_arr); ya = array.array("f", [0.0]*len(x_arr))
            acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_arr))
            acc.vDSP_biquad_DestroySetup(setup)
            return list(ya)
        else:
            y = list(x_arr)
            for b0, b1, b2, a1, a2 in secs:
                z1 = z2 = 0.0
                out = []
                for xi in y:
                    o = b0 * xi + z1
                    z1 = b1 * xi - a1 * o + z2
                    z2 = b2 * xi - a2 * o
                    out.append(o)
                y = out
            return y
    bL = filt_all(L); bR = filt_all(R)

    D = 0.0
    n = 512
    if r_mode == "exp":
        r = math.exp(-n / (tau * 48000.0))
    elif r_mode == "expf":
        r = float(f32(math.exp(-n / (tau * 48000.0))))
    elif r_mode == "pow_1samp":
        r1 = math.exp(-1.0 / (tau * 48000.0))
        r = r1 ** n
    elif r_mode == "pow_1samp_f32":
        r1 = float(f32(math.exp(-1.0 / (tau * 48000.0))))
        r = r1 ** n
    elif r_mode == "1_minus_a":
        r = 1.0 - n / (tau * 48000.0)
    elif r_mode == "exp_ln10":
        # maybe tau = 0.1 / ln(10) or tau = 0.1 * ln(10)? No, we know tau ≈ 0.1!
        r = math.exp(-n / (tau * 48000.0))

    Ds = {}
    for blk in range(12):
        st = blk * n
        if rms_mode == "stereo_f64":
            ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
            eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
            rf = math.sqrt(ef / (2*n)); rb = math.sqrt(eb / (2*n))
        elif rms_mode == "stereo_f32":
            ef = 0.0; eb = 0.0
            for i in range(st, st+n):
                ef = f32(ef + f32(f32(L[i]*L[i]) + f32(R[i]*R[i])))
                eb = f32(eb + f32(f32(bL[i]*bL[i]) + f32(bR[i]*bR[i])))
            rf = f32(math.sqrt(f32(ef / (2*n))))
            rb = f32(math.sqrt(f32(eb / (2*n))))
        elif rms_mode == "sum_e_no_div":
            ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n))
            eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n))
            rf = math.sqrt(ef); rb = math.sqrt(eb)
        elif rms_mode == "power_ratio":
            ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+n)) / (2*n)
            eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+n)) / (2*n)
            rat = (eb + eps_bp) / (ef + eps_full)
            d_blk = max(d_floor, 10.0 * math.log10(max(rat, 1e-12)))
            D = r * D + (1.0 - r) * d_blk
            if use_f32_D: D = float(f32(D))
            Ds[blk] = (d_blk, D)
            continue
        rat = (rb + eps_bp) / (rf + eps_full)
        d_blk = max(d_floor, 20.0 * math.log10(max(rat, 1e-6)))
        if use_f32_D:
            D = float(f32(f32(r * D) + f32(f32(1.0 - r) * f32(d_blk))))
        else:
            D = r * D + (1.0 - r) * d_blk
        Ds[blk] = (d_blk, D)
    return Ds

Ds0 = sim_detector()
print("  Baseline detector (tau=0.1, eps_bp=1e-12, eps_full=1e-6, d_floor=-120):")
for blk in range(12):
    db, D = Ds0[blk]
    ref_s = f"  ref={D_refs[blk]:+.7f}  err={D - D_refs[blk]:+.7f} dB" if blk in D_refs else ""
    print(f"    blk {blk:2d}: d_blk={db:+9.4f} dB, D={D:+11.7f} dB{ref_s}")

# Sweep detector parameters to see WHICH ONE kills the err on blk 8..11 to 0.0000000 dB!
print("\n  Test detector hypotheses on blk 8..11 error (max |D - D_ref|):")
for label, kw in [
    ("baseline (tau=0.1, -120, 1e-6)", {}),
    ("eps_full=0, eps_bp=0 (clamped)", dict(eps_bp=0.0, eps_full=1e-12)),
    ("eps_full=1e-5", dict(eps_full=1e-5)),
    ("eps_full=1e-7", dict(eps_full=1e-7)),
    ("eps_full=1e-12, eps_bp=1e-12", dict(eps_bp=1e-12, eps_full=1e-12)),
    ("d_floor=-100", dict(d_floor=-100.0)),
    ("d_floor=-96", dict(d_floor=-96.0)),
    ("d_floor=-140", dict(d_floor=-140.0)),
    ("power_ratio (1e-12/1e-12)", dict(rms_mode="power_ratio", eps_bp=1e-12, eps_full=1e-12)),
    ("sum_e_no_div", dict(rms_mode="sum_e_no_div")),
    ("r_mode=1_minus_a", dict(r_mode="1_minus_a")),
    ("r_mode=expf, f32_D", dict(r_mode="expf", use_f32_D=True)),
    ("f64 biquad", dict(bq_mode="f64")),
]:
    Ds = sim_detector(**kw)
    errs = [Ds[b][1] - D_refs[b] for b in (8, 9, 10, 11)]
    print(f"    {label:34s}: errs={[round(e, 6) for e in errs]}")
