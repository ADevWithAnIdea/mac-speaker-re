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
_local_tp0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0)

def oracle_tp1_out(wave_dict):
    L = [0.0] * N
    for idx, val in wave_dict.items():
        L[2*512 + idx] = val
    for k in range(230, 250):
        L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    return out[2*(2*512 + 256)]

def tp0_out_for_pk(pk_f):
    _local_tp0.reset()
    L = [0.0] * N
    L[2*512 + 205] = pk_f
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    return _local_tp0.process_interleaved(sig, 2, 512)[2*(2*512 + 256)]

def invert_pk_range(target_out, pk_est):
    uc = f2u(pk_est)
    matches = []
    for u in range(uc - 30, uc + 31):
        if tp0_out_for_pk(u2f(u)) == target_out:
            matches.append(u)
    return matches

def find_jump_point(base_dict, n_peak, m, approx_h, D_init):
    idx = n_peak - m
    sgn = 1.0 if approx_h >= 0 else -1.0
    D0 = f32(sgn * D_init)
    wd = dict(base_dict)
    wd[idx] = f32(base_dict.get(idx, 0.0) + D0)
    out0 = oracle_tp1_out(wd)
    T_eff = u2f(0x3f353bd4)
    ms0 = invert_pk_range(out0, T_eff / (out0 / 0.5))
    step_D = max(abs(D0) * 1e-6, 1.5e-7 / max(abs(approx_h), 1e-4))
    u_lo = f2u(D0)
    D_hi = f32(D0 + sgn * 3.0 * step_D)
    wd[idx] = f32(base_dict.get(idx, 0.0) + D_hi)
    out_hi = oracle_tp1_out(wd)
    for _ in range(10):
        if out_hi < out0: break
        D_hi = f32(D_hi + sgn * 3.0 * step_D)
        wd[idx] = f32(base_dict.get(idx, 0.0) + D_hi)
        out_hi = oracle_tp1_out(wd)
    u_hi = f2u(D_hi)
    while u_hi - u_lo > 1:
        u_mid = (u_lo + u_hi) // 2
        D_mid = u2f(u_mid)
        wd[idx] = f32(base_dict.get(idx, 0.0) + D_mid)
        om = oracle_tp1_out(wd)
        if om == out0:
            u_lo = u_mid
        else:
            u_hi = u_mid
            out_hi = om
    ms_hi = invert_pk_range(out_hi, T_eff / (out_hi / 0.5))
    pk_mid = 0.5 * (u2f(ms0[-1]) + u2f(ms_hi[0]))
    D_star = 0.5 * (u2f(u_lo) + u2f(u_hi))
    return D_star, pk_mid, ms0[-1], ms_hi[0]

p18_est = [
    -0.0089848936, +0.0161199290, -0.0288047511, +0.0515317619,
    -0.1107268035, +1.0523042679, +0.1486491859, -0.0643486530,
    +0.0359402373, -0.0212730877, +0.0118918130, +0.0018495027,
]
p38_est = [
    -0.0204803217, +0.0358078703, -0.0630270094, +0.1099341065,
    -0.2168295383, +0.8440628052, +0.5034244657, -0.1802288741,
    +0.0964567587, -0.0560242422, +0.0317116790, -0.0315795541,
]

# 2-point base-cancelling extraction for ALL 24 taps!
# For p18 (base={200:1.0, 199:0.25}): D1=0.05, D2=0.30 (for m!=5,6); for m=6 use base={200:1.0}, D1=0.05, D2=0.30!
print("=== 2-point base-cancelling extraction: TP_P18_K ===")
p18_exact = list(p18_est)
for m in range(12):
    if m == 5:
        print(f"  p18[{m:2d}] = {p18_exact[m]:+.10f}f  ({hex(f2u(p18_exact[m]))})  [exact solo impulse]")
        continue
    bd = {200: 1.0} if m == 6 else {200: 1.0, 199: 0.25}
    d1, pk1, _, _ = find_jump_point(bd, 205, m, p18_est[m], 0.05)
    d2, pk2, _, _ = find_jump_point(bd, 205, m, p18_est[m], 0.35)
    h = (pk2 - pk1) / (d2 - d1)
    p18_exact[m] = f32(h)
    print(f"  p18[{m:2d}] = {h:+.10f}  -> f32 {p18_exact[m]:+.10f}f ({hex(f2u(p18_exact[m]))}) | d1={d1:+.7f} d2={d2:+.7f}")

print("\n=== 2-point base-cancelling extraction: TP_P38_K ===")
p38_exact = list(p38_est)
for m in range(12):
    bd = {200: 1.0, 199: 0.75}
    D1, D2 = (0.05, 0.25) if m in (5, 6) else (0.05, 0.45)
    d1, pk1, _, _ = find_jump_point(bd, 205, m, p38_est[m], D1)
    d2, pk2, _, _ = find_jump_point(bd, 205, m, p38_est[m], D2)
    h = (pk2 - pk1) / (d2 - d1)
    p38_exact[m] = f32(h)
    print(f"  p38[{m:2d}] = {h:+.10f}  -> f32 {p38_exact[m]:+.10f}f ({hex(f2u(p38_exact[m]))}) | d1={d1:+.7f} d2={d2:+.7f}")

print(f"\nSum(p18) = {sum(p18_exact):.10f}, Sum(p38) = {sum(p38_exact):.10f}")
print("\nstatic const float TP_P18_K[12] = {")
for m in range(12): print(f"    {p18_exact[m]:+.10f}f, /* {hex(f2u(p18_exact[m]))} */")
print("};")
print("static const float TP_P38_K[12] = {")
for m in range(12): print(f"    {p38_exact[m]:+.10f}f, /* {hex(f2u(p38_exact[m]))} */")
print("};")
