"""p299: Expose Oracle's exact L_det3[dk] from dk=4..28 (using k_sil=20 so L_det2 is out of the way!)
and compare every single k against our C model's L_m, L_I, hist_w, tau!"""
import array
import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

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

# Test k_sil = 20 before -14 dBFS (note: quiet-onset won't fire because -13.3 > -18 - 8 = -26!)
# AND also test k_sil = 20 before -24 dBFS (quiet-onset won't fire because -23.3 > -26!)
for tone_db in (-14.0, -24.0):
    k_sil = 20
    k_on = 30
    amp = 10.0 ** (tone_db / 20.0)
    x = array.array("f", [0.0] * (2 * (k_sil + k_on) * 4096))
    for i in range(k_on * 4096):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
        x[2 * (k_sil * 4096 + i)] = s
        x[2 * (k_sil * 4096 + i) + 1] = s
    ref = oracle.run_box("Norm", x, 2, block_size=512)
    prd = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, 512)
    Lr = gain_L_by_block(ref, x, 512)
    Lp = gain_L_by_block(prd, x, 512)
    print(f"\n=== k_sil=20 -> {tone_db} dBFS (p28=-18): dk=1..28 ===")
    for dk in range(1, 29):
        b = 8 * (k_sil + dk)
        print(f"  dk={dk:2d}: ref={Lr[b]:10.6f}  prd={Lp[b]:10.6f}  diff={Lp[b]-Lr[b]:+9.6f} dB")

# Now trace internal C values on k_sil=20 -> -14 dBFS!
HOOK = """        if (wg > 1e-9) {
            double L_I_old = st->L_I;
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            if (st->det3_k >= 20 && st->det3_k <= 45) {
                fprintf(stderr, "dk=%2d Lm=%7.3f b=%3d Lgr=%7.3f bmin=%3d Wlt=%6.3f Wgt=%6.3f R=%6.3f tau=%5.3f LI=%9.5f\\n",
                        st->det3_k - 20, L_m, det3_l2bin(L_m), L_gate_ref, b_min, Wlt, Wgt, Wgt>1e-12?Wlt/Wgt:99.0, tau, st->L_I);
            }"""
OLD_SNIP = """        if (wg > 1e-9) {
            double L_I_old = st->L_I;
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;"""
cpath = SCRATCH / "tmp_tr299.c"
dpath = SCRATCH / "tmp_tr299.dylib"
xpath = SCRATCH / "tmp_x299.f32"
cpath.write_text("#include <stdio.h>\n" + SRC_C.replace(OLD_SNIP, HOOK))
subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)

k_sil = 20
k_on = 28
amp = 10.0 ** (-14.0 / 20.0)
x14 = array.array("f", [0.0] * (2 * (k_sil + k_on) * 4096))
for i in range(k_on * 4096):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
    x14[2 * (k_sil * 4096 + i)] = s
    x14[2 * (k_sil * 4096 + i) + 1] = s
with open(xpath, "wb") as f:
    x14.tofile(f)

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
with open("{xpath}", "rb") as f: x.frombytes(f.read())
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
out = array.array("f", [0.0] * len(x))
lib.norm_process_interleaved(st, x.buffer_info()[0], out.buffer_info()[0], len(x)//2, 512)
lib.norm_destroy(st)
"""
p = subprocess.run(["python3", "-c", runner], capture_output=True, text=True, check=True)
print("\n=== Internal trace k_sil=20 -> -14 dBFS ===")
print(p.stderr)
os.remove(cpath)
os.remove(dpath)
os.remove(xpath)
