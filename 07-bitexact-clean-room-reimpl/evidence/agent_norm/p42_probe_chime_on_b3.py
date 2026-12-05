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

def run_L(x, bs=512, L_init=-25.0):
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

# Warm up 5s @ -24 dB (so tau1 is fast 0.064s AND L_det3 = -24.97 dB),
# then a burst of length L_chime (in 4096-sample blocks: 1, 2, 3, 4, 5, 6, 8, 12) at -10 dB,
# then 2.0s of silence (or -24 dB)! Read L_det3 at end (after D1 finishes releasing in 0.25s!)
print("=== 1. CHIME LENGTH SWEEP (5s@-24dB -> chime@-10dB -> 2s silence): EFFECT ON D3 ===")
for n_chime in (1, 2, 3, 4, 5, 6, 8, 12):
    n_w = 60 * 4096    # 5.12 s
    n_c = n_chime * 4096
    n_p = 24 * 4096    # 2.05 s silence
    n = n_w + n_c + n_p
    x = array.array("f", [0.0] * (2 * n))
    aw = 10.0 ** (-24.0 / 20.0)
    ac = 10.0 ** (-10.0 / 20.0)
    for i in range(n):
        a = aw if i < n_w else (ac if i < n_w + n_c else 0.0)
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-25.0)
    L_before = La[59 * 8]
    L_after = La[-1]
    print(f"  chime={n_chime:2d} blk4k ({n_chime*4096/SR*1000:6.1f}ms) -> silence: L_before={L_before:8.4f}  L_after={L_after:8.4f}  dL_D3={L_after - L_before:+8.4f} dB")

print("\n=== 2. SAME CHIME LENGTH SWEEP -> -24 dB (NOT SILENCE!) ===")
for n_chime in (1, 2, 3, 4, 5, 6, 8, 12):
    n_w = 60 * 4096
    n_c = n_chime * 4096
    n_p = 24 * 4096
    n = n_w + n_c + n_p
    x = array.array("f", [0.0] * (2 * n))
    aw = 10.0 ** (-24.0 / 20.0)
    ac = 10.0 ** (-10.0 / 20.0)
    for i in range(n):
        a = ac if (n_w <= i < n_w + n_c) else aw
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-25.0)
    L_before = La[59 * 8]
    L_after = La[(60 + n_chime + 8) * 8]
    L_end = La[-1]
    print(f"  chime={n_chime:2d} blk4k ({n_chime*4096/SR*1000:6.1f}ms) -> -24 dB : L_before={L_before:8.4f}  @+8={L_after:8.4f}  L_end={L_end:8.4f}  dL_D3={L_after - L_before:+8.4f} dB")
