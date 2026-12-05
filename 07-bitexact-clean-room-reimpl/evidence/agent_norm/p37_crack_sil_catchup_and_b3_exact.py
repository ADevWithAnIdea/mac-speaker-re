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

# 1. Exact silence duration (in 512-sample blocks: 15..22) and exact silence level (-40..-75 dBFS)!
print("=== 1. EXACT SILENCE DURATION (15..21 blks of 512) ===")
for n_sil in range(15, 22):
    n_on = 200 * 512; n_q = 20 * 512
    n = n_on + n_sil * 512 + n_q
    x = array.array("f", [0.0] * (2 * n))
    a1 = 10.0 ** (-10.0 / 20.0); a2 = 10.0 ** (-28.0 / 20.0)
    for i in range(n):
        a = a1 if i < n_on else (0.0 if i < n_on + n_sil*512 else a2)
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-15.0)
    b_res = (n_on + n_sil * 512) // 512
    L_pre = La[b_res - 1]
    trig = next(((b - b_res, La[b] - L_pre) for b in range(b_res, b_res + 15) if La[b] < L_pre - 0.1), None)
    print(f"  n_sil={n_sil:2d} ({n_sil*512/SR*1000:5.1f}ms): trig={trig}")

print("\n=== 2. EXACT SILENCE LEVEL THRESHOLD (-45..-75 dBFS during 30-blk gap) ===")
for db_sil in (-45, -50, -55, -58, -60, -62, -65, -70, -75):
    n_on = 200 * 512; n_sil = 30 * 512; n_q = 20 * 512
    n = n_on + n_sil + n_q
    x = array.array("f", [0.0] * (2 * n))
    a1 = 10.0 ** (-10.0 / 20.0); asil = 10.0 ** (db_sil / 20.0); a2 = 10.0 ** (-28.0 / 20.0)
    for i in range(n):
        a = a1 if i < n_on else (asil if i < n_on + n_sil else a2)
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-15.0)
    b_res = (n_on + n_sil) // 512
    L_pre = La[b_res - 1]
    trig = next(((b - b_res, La[b] - L_pre) for b in range(b_res, b_res + 15) if La[b] < L_pre - 0.1), None)
    print(f"  db_sil={db_sil:4d} dBFS (L_1770={db_sil+0.34:6.2f}): trig={trig}")

print("\n=== 3. EXACT DROP MAGNITUDE vs NEW LEVEL (-12, -14, -16, -18, -20, -25, -30, -40, -55, -65 dBFS) ===")
for db_new in (-10, -12, -14, -15, -16, -18, -20, -25, -35, -50, -60, -65):
    n_on = 200 * 512; n_sil = 30 * 512; n_q = 20 * 512
    n = n_on + n_sil + n_q
    x = array.array("f", [0.0] * (2 * n))
    a1 = 10.0 ** (-10.0 / 20.0); a2 = 10.0 ** (db_new / 20.0)
    for i in range(n):
        a = a1 if i < n_on else (0.0 if i < n_on + n_sil else a2)
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-15.0)
    b_res = (n_on + n_sil) // 512
    L_pre = La[b_res - 1]
    trig = next(((b - b_res, La[b] - L_pre) for b in range(b_res, b_res + 15) if abs(La[b] - L_pre) > 0.05), None)
    print(f"  db_new={db_new:4d} dBFS (L_pre={L_pre:7.3f}): trig={trig}")

print("\n=== 4. REPEATED SILENCE GAPS! (2s@-10dB -> [0.4s sil -> 0.2s@-28dB] x 4!) ===")
# Check if EACH silence gap drops by another -1.5 dB, and what happens if we resume -10 dB afterwards!
n_on = 200 * 512
segs = [(200, -10.0), (40, -200.0), (24, -28.0), (40, -200.0), (24, -28.0), (40, -200.0), (24, -28.0), (160, -10.0)]
tot_b = sum(s[0] for s in segs)
x = array.array("f", [0.0] * (2 * tot_b * 512))
pos = 0
for nb, db in segs:
    a = 0.0 if db < -150 else 10.0 ** (db / 20.0)
    for i in range(nb * 512):
        idx = pos + i
        x[2 * idx] = a * math.sin(2.0 * math.pi * 12000.0 * idx / SR)
        x[2 * idx + 1] = DC_PROBE
    pos += nb * 512
La = run_L(x, bs=512, L_init=-15.0)
b = 0
for si, (nb, db) in enumerate(segs):
    print(f"  seg {si} (len={nb:3d}, db={db:6.1f}): start={La[b]:8.4f}  +4={La[b+4]:8.4f}  end={La[b+nb-1]:8.4f}")
    b += nb
