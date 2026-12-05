"""p304: Nail the exact non-512 quiet-onset -3.0 dB -> -1.5 dB overshoot condition and verify speech bs=256 -> ~70 dB!"""
import array
import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SRC_C = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

def inv_curve_L(g_lin: float, T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5) -> float:
    gdb = 20.0 * math.log10(max(g_lin, 1e-12))
    def pwl(L):
        if L <= T - (M + U): return M
        if L <= T: return -(M / (M + U)) * (L - T)
        return -((abs(T) - D) / abs(T)) * (L - T)
    def bs3(u):
        a = abs(u)
        if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
        if a < 2.0: t = 2.0 - a; return t*t*t/6.0
        return 0.0
    def f(L):
        k0 = int(math.floor((L - T) / h))
        return sum(pwl(T + k*h) * bs3((L - (T + k*h))/h) for k in range(k0-1, k0+3))
    lo, hi = -70.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def gain_L_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
    n_blk = (len(x) // 2) // bs
    out = []
    for b in range(n_blk):
        s0 = max(144, b * bs + bs // 2)
        s1 = (b + 1) * bs
        num = den = 0.0
        for i in range(s0, s1):
            xl, xr = x[2 * (i - 144)], x[2 * (i - 144) + 1]
            yl, yr = y[2 * i], y[2 * i + 1]
            num += yl * xl + yr * xr
            den += xl * xl + xr * xr
        out.append(inv_curve_L(num / den) if den > 1e-14 else float("nan"))
    return out

# 1. Vary n_loud = 0, 5, 10, 20, 35 blocks before 12 blocks silence -> -28 dBFS at bs=256!
print("=== 1. Overshoot at dt=1280 vs dt=1536 (bs=256) as a function of n_loud (history before silence) ===")
a14 = 10.0 ** (-14.0 / 20.0)
a28 = 10.0 ** (-28.0 / 20.0)
for n_loud_k in (0, 2, 5, 10, 20, 35):
    n_loud = n_loud_k * 4096
    n_sil = 12 * 4096
    n_q = 6 * 4096
    x = array.array("f", [0.0] * (2 * (n_loud + n_sil + n_q)))
    for i in range(n_loud):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a14
        x[2 * i] = s; x[2 * i + 1] = s
    s_on = n_loud + n_sil
    for i in range(n_q):
        idx = s_on + i
        s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * a28
        x[2 * idx] = s; x[2 * idx + 1] = s
    ref = oracle.run_box("Norm", x, 2, block_size=256)
    L = gain_L_by_block(ref, x, 256)
    b0 = s_on // 256
    print(f"  n_loud={n_loud_k:2d}k: pre={L[b0+4]:9.4f} | dt=1280:{L[b0+5]:9.4f} (d={L[b0+5]-L[b0+4]:+7.4f}) | dt=1536:{L[b0+6]:9.4f} (d={L[b0+6]-L[b0+4]:+7.4f})")

# 2. Also check n_sil = 6, 12, 24, 48 blocks after n_loud=35k!
print("\n=== 2. Overshoot at dt=1280 vs dt=1536 (bs=256) as a function of n_sil ===")
for n_sil_k in (6, 12, 24, 48):
    n_loud = 35 * 4096
    n_sil = n_sil_k * 4096
    n_q = 6 * 4096
    x = array.array("f", [0.0] * (2 * (n_loud + n_sil + n_q)))
    for i in range(n_loud):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a14
        x[2 * i] = s; x[2 * i + 1] = s
    s_on = n_loud + n_sil
    for i in range(n_q):
        idx = s_on + i
        s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * a28
        x[2 * idx] = s; x[2 * idx + 1] = s
    ref = oracle.run_box("Norm", x, 2, block_size=256)
    L = gain_L_by_block(ref, x, 256)
    b0 = s_on // 256
    print(f"  n_sil={n_sil_k:2d}k: pre={L[b0+4]:9.4f} | dt=1280:{L[b0+5]:9.4f} (d={L[b0+5]-L[b0+4]:+7.4f}) | dt=1536:{L[b0+6]:9.4f} (d={L[b0+6]-L[b0+4]:+7.4f})")
