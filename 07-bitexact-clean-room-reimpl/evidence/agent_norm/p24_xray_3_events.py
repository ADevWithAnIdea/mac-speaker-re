import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0 / 3.0) - a * a + 0.5 * a * a * a
    elif a < 2.0: t = 2.0 - a; return (t * t * t) / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_curve(L):
    k0 = math.floor((L + 12.0) / 5.5)
    return sum(pwl_gain(-12.0 + k * 5.5) * bspline3((L - (-12.0 + k * 5.5)) / 5.5) for k in range(k0 - 1, k0 + 3))

def inv_curve(gdb):
    lo, hi = -45.0, 20.0
    if gdb >= 8.0 - 1e-12: return -45.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def dump_range(clip, b_start, b_end):
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    ref = oracle.read_f32(cap_dir / "01_Norm.f32")
    pred = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 512)
    n = len(xin) // 2
    print(f"\n=== {clip} blks {b_start}..{b_end} ===")
    for b in range(b_start, b_end + 1):
        i0 = b * 512
        best_i, best_x = -1, 0.0
        for i in range(max(144, i0 + 256), min(n, i0 + 512)):
            ax = abs(xin[2 * (i - 144)])
            if ax > best_x: best_x, best_i = ax, i
        rms = math.sqrt(sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(i0, min(n, i0+512))) / 512.0)
        in_db = 20.0 * math.log10(max(rms, 1e-9))
        if best_x > 1e-5:
            xv = xin[2 * (best_i - 144)]
            Lr = inv_curve(20.0 * math.log10(ref[2 * best_i] / xv))
            Lp = inv_curve(20.0 * math.log10(pred[2 * best_i] / xv))
            print(f"  b={b:4d} (t={b*512/SR:5.2f}s, %8={b%8}): in={in_db:6.1f} | L_ref={Lr:8.4f} L_mod={Lp:8.4f} dL={Lr-Lp:+8.4f}")
        else:
            print(f"  b={b:4d} (t={b*512/SR:5.2f}s, %8={b%8}): in={in_db:6.1f} | (silent)")

dump_range("system_sounds", 42, 90)
dump_range("speech", 76, 120)
dump_range("speech", 422, 460)
dump_range("step_transients", 192, 260)
