"""p286: Three surgical 1-shot measurements:
  1. Match p_fast[k*4096 + offset] - 2.0 (offset = 0..23) to Oracle's exact 6-decimal lock values:
     k%3==0 -> -15.322349, k%3==1 -> -15.335061, k%3==2 -> -15.342078!
  2. Compare step_transients k=0..45 with W_init=11.25 vs 11.71875 vs Oracle!
  3. Print L_det1, L_det2, L_det3, L_I, L_fast on speech around s=215040..220160 (bs=256) to crack the -3 dB -> -1.5 dB snap!
"""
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

# --- 1. Exact sample offset of p_fast inside 24-sample (2 kHz) period ---
print("=== 1. Exact p_fast[i] - 2.0 across phase i % 24 (for -14 dBFS 1000 Hz stereo sine) ===")
# Simulate exact BS.1770 Stage1 + 80Hz HPF + 30ms p_fast in Python double (close enough to 1e-6 dB)
b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
a1 = [1.0, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
b2 = [n80, -2*n80, n80]
a2 = [1.0, 2*(k80*k80-1)*n80, (1 - math.sqrt(2.0)*k80 + k80*k80)*n80]
apf = math.exp(-1.0 / (SR * 0.030))
bpf = 1.0 - apf
amp14 = 10.0 ** (-14.0 / 20.0)

z11 = z12 = z21 = z22 = 0.0
pf = 0.0
vals = [0.0] * 24
for i in range(48000):
    x = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp14
    y1 = b1[0]*x + z11
    z11 = b1[1]*x - a1[1]*y1 + z12
    z12 = b1[2]*x - a1[2]*y1
    y2 = b2[0]*y1 + z21
    z21 = b2[1]*y1 - a2[1]*y2 + z22
    z22 = b2[2]*y1 - a2[2]*y2
    p = 2.0 * y2 * y2
    pf = apf * pf + bpf * p
    if i >= 48000 - 24:
        vals[i % 24] = 10.0 * math.log10(pf) - 2.0

targets = (-15.322349, -15.335061, -15.342078)
# Note: (k*4096) % 24 = (k * 16) % 24 -> k%3==0: 0, k%3==1: 16, k%3==2: 8
print("  Oracle targets: k%3==0 (s%24=0): -15.322349 | k%3==1 (s%24=16): -15.335061 | k%3==2 (s%24=8): -15.342078")
for off in range(24):
    v0 = vals[(0 + off) % 24]
    v1 = vals[(16 + off) % 24]
    v2 = vals[(8 + off) % 24]
    err = abs(v0 - targets[0]) + abs(v1 - targets[1]) + abs(v2 - targets[2])
    if err < 0.005:
        print(f"  MATCH offset={off:2d} (or -{24-off:2d}): k%3=0:{v0:11.6f} (e={v0-targets[0]:+.6f}) | k%3=1:{v1:11.6f} (e={v1-targets[1]:+.6f}) | k%3=2:{v2:11.6f} (e={v2-targets[2]:+.6f})")

# --- 2. step_transients k=0..45 with W_init=11.25 vs 11.71875 vs Oracle ---
print("\n=== 2. step_transients k=0..50: Oracle vs W_init=11.25 vs W_init=11.71875 ===")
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

cd = oracle.CAPTURES_DIR / "step_transients_v100_Poff"
xin_st = oracle.read_f32(cd / "00_in.f32")
ref_st = oracle.read_f32(cd / "01_Norm.f32")
prd1125 = Stage01Norm.from_introspect("Norm").process_interleaved(xin_st, 2, 512)

OLD_WINIT = "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 0.960 / dt4k; /* W_init = 0.960 s / (4096/sr) = 11.25 */"
cpath = SCRATCH / "tmp_286_w1.c"
dpath = SCRATCH / "tmp_286_w1.dylib"
cpath.write_text(SRC_C.replace(OLD_WINIT, "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k;"))
subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)
lib = ctypes.CDLL(str(dpath))
lib.norm_create.restype = ctypes.c_void_p
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_int]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
lib.norm_destroy.argtypes = [ctypes.c_void_p]
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
prd1172 = array.array("f", [0.0] * len(xin_st))
lib.norm_process_interleaved(st, xin_st.buffer_info()[0], prd1172.buffer_info()[0], len(xin_st)//2, 512)
lib.norm_destroy(st)
os.remove(cpath)
os.remove(dpath)

Lr = gain_L_by_block(ref_st, xin_st, 512)
L1 = gain_L_by_block(prd1125, xin_st, 512)
L2 = gain_L_by_block(prd1172, xin_st, 512)
for k in range(0, 70, 2):
    b = 8 * k
    if b < len(Lr) and not math.isnan(Lr[b]):
        print(f"  k={k:2d} (b={b:3d}): ref={Lr[b]:9.5f} | w11.25={L1[b]:9.5f} (e={L1[b]-Lr[b]:+.5f}) | w11.72={L2[b]:9.5f} (e={L2[b]-Lr[b]:+.5f})")

# --- 3. Trace L_det1, L_det2, L_det3, L_I, L_fast on speech bs=256 around b=840..860 ---
print("\n=== 3. Trace speech bs=256 around b=842..860 ===")
HOOK = """            if (pos >= 215040 && pos <= 220160) {
                fprintf(stderr, "pos=%6zu L1=%7.3f L2=%7.3f L3=%7.3f LI=%7.3f Ltr=%7.3f Lf=%7.3f min=%7.3f arm=%d\\n",
                        pos, st->L_det1, st->L_det2, st->L_det3, st->L_I, st->L_d3_track,
                        10.0*log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12),
                        st->onset_L_min, st->onset_armed);
            }
            st->L_eff = m;"""
code3 = "#include <stdio.h>\n" + SRC_C.replace("            st->L_eff = m;", HOOK)
cpath3 = SCRATCH / "tmp_286_sp.c"
dpath3 = SCRATCH / "tmp_286_sp.dylib"
cpath3.write_text(code3)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath3), "-o", str(dpath3)], check=True)
runner = f"""
import array, ctypes, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
lib = ctypes.CDLL("{dpath3}")
lib.norm_create.restype = ctypes.c_void_p
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_int]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
lib.norm_destroy.argtypes = [ctypes.c_void_p]
xin = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Poff" / "00_in.f32")
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
out = array.array("f", [0.0] * len(xin))
lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, 256)
lib.norm_destroy(st)
"""
p = subprocess.run(["python3", "-c", runner], capture_output=True, text=True, check=True)
print(p.stderr)
os.remove(cpath3)
os.remove(dpath3)
