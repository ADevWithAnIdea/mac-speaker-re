import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC_PROBE = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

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

def run_L(x, bs=512, L_init=-15.0):
    ov = [("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, L_init)]
    ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=ov)
    n = len(x) // 2
    L_arr = []
    for b in range(n // bs):
        i0 = b * bs
        g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
        g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
        u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        L_arr.append(inv_curve(20.0 * math.log10(u)))
    return L_arr

def test_case(db_on, db_sil, db_new, L_init):
    n_on = 200 * 512; n_sil = 30 * 512; n_q = 20 * 512
    n = n_on + n_sil + n_q
    x = array.array("f", [0.0] * (2 * n))
    a1 = 10.0 ** (db_on / 20.0)
    asil = 0.0 if db_sil < -150 else 10.0 ** (db_sil / 20.0)
    a2 = 10.0 ** (db_new / 20.0)
    for i in range(n):
        a = a1 if i < n_on else (asil if i < n_on + n_sil else a2)
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=L_init)
    b_res = (n_on + n_sil) // 512
    L_pre = La[b_res - 1]
    trig = next(((b - b_res, round(La[b] - L_pre, 4)) for b in range(b_res, b_res + 15) if La[b] < L_pre - 0.1), None)
    return L_pre, trig

print("=== 1. GAP LEVEL THRESHOLD AT db_on = -10 (L_pre=-11.4) vs db_on = -20 (L_pre=-21.4) ===")
for db_on, Li in [(-10.0, -15.0), (-20.0, -25.0)]:
    print(f"  -- db_on={db_on:.0f} --")
    for rel_sil in (-15, -20, -22, -24, -26, -28, -30, -35):
        L_pre, trig = test_case(db_on, db_on + rel_sil, db_on - 18.0, Li)
        print(f"    db_sil={db_on+rel_sil:5.1f} (rel={rel_sil:+3d}): L_pre={L_pre:7.3f} trig={trig}")

print("\n=== 2. NEW LEVEL UPPER & LOWER THRESHOLD AT db_on = -10 vs db_on = -20 ===")
for db_on, Li in [(-10.0, -15.0), (-20.0, -25.0)]:
    print(f"  -- db_on={db_on:.0f} (upper bound: rel = -10..-15) --")
    for rel_new in (-10, -11, -12, -13, -14, -15):
        L_pre, trig = test_case(db_on, -200.0, db_on + rel_new, Li)
        print(f"    db_new={db_on+rel_new:5.1f} (rel={rel_new:+3d}): L_pre={L_pre:7.3f} trig={trig}")
    print(f"  -- db_on={db_on:.0f} (lower bound: rel = -25..-45) --")
    for rel_new in (-25, -30, -33, -35, -37, -40, -45):
        L_pre, trig = test_case(db_on, -200.0, db_on + rel_new, Li)
        print(f"    db_new={db_on+rel_new:5.1f} (rel={rel_new:+3d}): L_pre={L_pre:7.3f} trig={trig}")
