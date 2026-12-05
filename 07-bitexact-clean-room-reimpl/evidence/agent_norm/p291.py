"""p291: Invert Oracle's EXACT tau(R) directly inside the exact C histogram loop!"""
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

# Use -14 -> -28 dBFS (p28=-14)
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

# Write L_ref[k] into a C array and let the C code solve exact dec[k] at each k >= 175!
lref_list = [L2b[8 * k] if 8 * k < len(L2b) else -14.0 for k in range(315)]
lref_c = "static const double LREF[315] = {" + ",".join(f"{v:.9f}" for v in lref_list) + "};\n"

OLD_DEC = """        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[det3_l2bin(L_m)] += 1.0;"""

NEW_DEC = """        double dec = exp(-dt4k / tau);
        if (st->det3_k >= 175 && st->det3_k < 300) {
            double P_old = 0.0, W_old = 0.0;
            for (int j = b_min; j < DET3_HIST_BINS; j++) {
                W_old += st->hist_w[j];
                P_old += st->hist_w[j] * st->bin_p[j];
            }
            int bm = det3_l2bin(L_m);
            double P_ref = pow(10.0, (LREF[st->det3_k] + 0.691) / 10.0);
            double denom = P_old - P_ref * W_old;
            double dec_obs = (bm >= b_min && fabs(denom) > 1e-16) ? (P_ref - st->bin_p[bm]) / denom : dec;
            double tau_obs = (dec_obs > 0.5 && dec_obs < 0.99999) ? -dt4k / log(dec_obs) : -1.0;
            double R = (Wgt > 1e-12) ? (Wlt / Wgt) : 999.0;
            double W_bi = st->hist_w[b_I];
            double cdf_skip = (Wlt + Wgt > 1e-12) ? Wlt / (Wlt + Wgt) : 0.0;
            double cdf_all = (Wlt + Wgt + W_bi > 1e-12) ? Wlt / (Wlt + Wgt + W_bi) : 0.0;
            double cdf_le = (Wlt + Wgt + W_bi > 1e-12) ? (Wlt + W_bi) / (Wlt + Wgt + W_bi) : 0.0;
            fprintf(stderr, "INV k=%3d Lref=%8.5f LI=%8.5f R=%8.5f c_sk=%7.4f c_lt=%7.4f c_le=%7.4f tau_obs=%7.4f tau_m=%7.4f\\n",
                    st->det3_k, LREF[st->det3_k], st->L_I, R, cdf_skip, cdf_all, cdf_le, tau_obs, tau);
            if (dec_obs > 0.90 && dec_obs < 0.995) dec = dec_obs;
        }
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[det3_l2bin(L_m)] += 1.0;"""

assert OLD_DEC in SRC_C
code = "#include <stdio.h>\n" + lref_c + SRC_C.replace(OLD_DEC, NEW_DEC)
cpath = SCRATCH / "tmp_inv291.c"
dpath = SCRATCH / "tmp_inv291.dylib"
xpath = SCRATCH / "tmp_x291.f32"
cpath.write_text(code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)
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
for line in p.stderr.splitlines():
    if line.startswith("INV "):
        parts = line.split()
        k = int(parts[1].split("=")[1])
        if k <= 275 and (k < 200 and k % 4 == 0 or 200 <= k <= 265 or k % 4 == 0):
            print("  " + line)
os.remove(cpath)
os.remove(dpath)
os.remove(xpath)
