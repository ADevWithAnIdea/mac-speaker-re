"""p289: Exact algebraic inversion of Oracle's tau(R) curve using exact C L_m[k] (zero offset error!),
plus check exact sample index of step_4096 at bs=16 and exact vDSP_biquadm p_fast phase!"""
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
DT4K = 4096.0 / SR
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

# --- 1. Exact algebraic inversion of tau(R) on -14 -> -28 dBFS (p28=-14) ---
n1 = 150 * 4096
n2 = 160 * 4096
a14 = 10.0 ** (-14.0 / 20.0)
a28 = 10.0 ** (-28.0 / 20.0)
x2b = array.array("f", [0.0] * (2 * (n1 + n2)))
for i in range(n1 + n2):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * (a14 if i < n1 else a28)
    x2b[2 * i] = s
    x2b[2 * i + 1] = s

ref2b = oracle.run_box("Norm", x2b, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
L2b = gain_L_by_block(ref2b, x2b, 512)

# Dump exact L_m[k] from our C code!
HOOK = """    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;
    fprintf(stderr, "LM %d %.9f\\n", st->det3_k, L_m);"""
cpath = SCRATCH / "tmp_lm289.c"
dpath = SCRATCH / "tmp_lm289.dylib"
cpath.write_text("#include <stdio.h>\n" + SRC_C.replace("    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;", HOOK))
subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)

# Save x2b to temp file for subprocess
xpath = SCRATCH / "tmp_x2b.f32"
with open(xpath, "wb") as f:
    x2b.tofile(f)

runner = f"""
import array, ctypes
lib = ctypes.CDLL("{dpath}")
lib.norm_create.restype = ctypes.c_void_p
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_int]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
lib.norm_destroy.argtypes = [ctypes.c_void_p]
x = array.array("f")
with open("{xpath}", "rb") as f:
    x.frombytes(f.read())
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -14.0, 3.0, 0.0, 0.0, 0)
out = array.array("f", [0.0] * len(x))
lib.norm_process_interleaved(st, x.buffer_info()[0], out.buffer_info()[0], len(x)//2, 512)
lib.norm_destroy(st)
"""
p = subprocess.run(["python3", "-c", runner], capture_output=True, text=True, check=True)
Lm_map = {}
for line in p.stderr.splitlines():
    if line.startswith("LM "):
        _, ks, vs = line.split()
        Lm_map[int(ks)] = float(vs)
os.remove(cpath)
os.remove(dpath)
os.remove(xpath)

def l2bin(L):
    return max(0, min(700, 700 + int(round(L * 10.01))))

bin_p = [10.0 ** ((-70.0 + 0.1 * j + 0.691) / 10.0) for j in range(701)]
hist_w = [0.0] * 701
hist_w[l2bin(-14.0)] = 0.960 / DT4K
L_I = -14.0
print("=== 1. Direct closed-form inversion of Oracle tau(R) on -14 -> -28 dBFS (p28=-14) ===")
print(f"  {'k':>4s} {'Lm':>8s} {'L_ref':>9s} {'R=Wlt/Wgt':>9s} {'cdf':>7s} {'tau_obs':>8s} {'1/tau':>8s}")
rows = []
for k in range(4, 305):
    Lm = Lm_map[k]
    bm = l2bin(Lm)
    b_I = l2bin(L_I)
    Wlt = sum(hist_w[:b_I])
    Wgt = sum(hist_w[b_I+1:])
    P_old = sum(hist_w[j] * bin_p[j] for j in range(701))
    W_old = sum(hist_w)
    L_ref = L2b[8 * k]
    P_ref = 10.0 ** ((L_ref + 0.691) / 10.0)

    if k <= 154:
        dec_use = math.exp(-DT4K / 5.0)
        tau_obs = 5.0
    else:
        denom = P_old - P_ref * W_old
        if abs(denom) > 1e-14:
            dec = (P_ref - bin_p[bm]) / denom
            tau_obs = -DT4K / math.log(dec) if (0.5 < dec < 0.99999) else float("nan")
            dec_use = dec if (0.92 < dec < 0.995) else math.exp(-DT4K / 5.0)
        else:
            dec_use = math.exp(-DT4K / 5.0)
            tau_obs = float("nan")

    for j in range(701):
        hist_w[j] *= dec_use
    hist_w[bm] += 1.0
    P_new = sum(hist_w[j] * bin_p[j] for j in range(701))
    W_new = sum(hist_w)
    L_I = 10.0 * math.log10(P_new / W_new) - 0.691
    R = Wlt / Wgt if Wgt > 1e-12 else 999.0
    cdf = Wlt / (Wlt + Wgt) if (Wlt + Wgt) > 1e-12 else 0.0
    if k >= 164 and k <= 290:
        rows.append((k, Lm, L_ref, R, cdf, tau_obs))
        if k % 2 == 0 or (1.0 < R < 3.6):
            print(f"  {k:4d} {Lm:8.3f} {L_ref:9.5f} {R:9.5f} {cdf:7.4f} {tau_obs:8.4f} {1.0/tau_obs:8.4f}")
