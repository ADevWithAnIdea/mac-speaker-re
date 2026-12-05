"""p303:
  1. Reproduce speech bs=256 b=851 (-3.0 dB -> -1.5 dB snap at %512==0) on a clean synthetic signal!
  2. Test whether 1-pole LPF on tau or small multi-bin W_init explains sd dk=4..20 without hurting 3l/up/x240/5trk!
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

# --- 1. Synthetic reproduction of bs=256/128/64 quiet-onset overshoot ---
print("=== 1. Synthetic: 3.0 s @ -14 dBFS -> 1.0 s silence -> 0.5 s @ -28 dBFS across bs=64..512 ===")
n_loud = 35 * 4096
n_sil = 12 * 4096
n_q = 6 * 4096
a14 = 10.0 ** (-14.0 / 20.0)
a28 = 10.0 ** (-28.0 / 20.0)
x_rep = array.array("f", [0.0] * (2 * (n_loud + n_sil + n_q)))
for i in range(n_loud):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a14
    x_rep[2 * i] = s; x_rep[2 * i + 1] = s
for i in range(n_q):
    idx = n_loud + n_sil + i
    s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * a28
    x_rep[2 * idx] = s; x_rep[2 * idx + 1] = s

s_onset = n_loud + n_sil
for bs in (64, 128, 256, 512):
    ref = oracle.run_box("Norm", x_rep, 2, block_size=bs)
    L = gain_L_by_block(ref, x_rep, bs)
    b0 = s_onset // bs
    b1 = (s_onset + 3072) // bs
    seq = [(b*bs - s_onset, round(L[b], 4)) for b in range(b0, b1) if not math.isnan(L[b])]
    comp = []
    for dt, lv in seq:
        if not comp or abs(lv - comp[-1][1]) > 0.02:
            comp.append((dt, lv))
    print(f"  bs={bs:3d}: {comp[:12]}")

# Also test with s_onset shifted by +256 samples (so onset starts at %512 == 256!)
print("\n=== 1b. Same synthetic, s_onset shifted +256 samples ===")
x_rep2 = array.array("f", [0.0] * (2 * (n_loud + n_sil + n_q)))
for i in range(n_loud):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a14
    x_rep2[2 * i] = s; x_rep2[2 * i + 1] = s
s_onset2 = n_loud + n_sil + 256
for i in range(n_q - 256):
    idx = s_onset2 + i
    s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * a28
    x_rep2[2 * idx] = s; x_rep2[2 * idx + 1] = s
for bs in (64, 128, 256, 512):
    ref = oracle.run_box("Norm", x_rep2, 2, block_size=bs)
    L = gain_L_by_block(ref, x_rep2, bs)
    b0 = s_onset2 // bs
    b1 = (s_onset2 + 3072) // bs
    seq = [(b*bs - s_onset2, round(L[b], 4)) for b in range(b0, b1) if not math.isnan(L[b])]
    comp = []
    for dt, lv in seq:
        if not comp or abs(lv - comp[-1][1]) > 0.02:
            comp.append((dt, lv))
    print(f"  bs={bs:3d}: {comp[:12]}")

# --- 2. Test smoothed tau (1-pole LPF on tau) on sd, rg, 3l, up, x240, 5trk ---
print("\n=== 2. Test 1-pole smoothed tau on sd/rg/3l/up/x240/5trk ===")
def make_sine_seg(segs):
    tot = sum(n for n, _ in segs)
    x = array.array("f", [0.0] * (2 * tot))
    idx = 0
    for n, db in segs:
        amp = 10.0 ** (db / 20.0) if db > -200 else 0.0
        for _ in range(n):
            s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * amp
            x[2 * idx] = s; x[2 * idx + 1] = s
            idx += 1
    return x

x_sd = make_sine_seg([(120 * 4096, -14.0), (120 * 4096, -34.0)])
x_rg = make_sine_seg([(47 * 4096, -14.0), (94 * 4096, -54.0)])
x_3l = make_sine_seg([(96 * 4096, -14.0), (48 * 4096, -20.0), (96 * 4096, -30.0)])
x_up = make_sine_seg([(120 * 4096, -28.0), (120 * 4096, -22.0)])
x_240 = make_sine_seg([(240 * 4096, -14.0), (120 * 4096, -24.0)])
ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
ref_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
ref_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
ref_240 = oracle.run_box("Norm", x_240, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_512 = [(c, oracle.read_f32(oracle.CAPTURES_DIR / f"{c}_v100_Poff/00_in.f32"),
             oracle.read_f32(oracle.CAPTURES_DIR / f"{c}_v100_Poff/01_Norm.f32")) for c in clips]

for idx, alpha in enumerate([1.0, 0.7, 0.5, 0.3, 0.2]):
    code = (
        SRC_C
        .replace("    double L_det3;", "    double L_det3;\n    double det3_tau_sm;")
        .replace("    st->L_det3 = st->exp_reset_lkfs;", "    st->L_det3 = st->exp_reset_lkfs;\n    st->det3_tau_sm = 5.0;")
        .replace("        double dec = exp(-dt4k / tau);",
                 f"        st->det3_tau_sm += {alpha} * (tau - st->det3_tau_sm);\n        double dec = exp(-dt4k / st->det3_tau_sm);")
    )
    cpath = SCRATCH / f"tmp_303_{idx}.c"
    dpath = SCRATCH / f"tmp_303_{idx}.dylib"
    cpath.write_text(code)
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)
    lib = ctypes.CDLL(str(dpath))
    lib.norm_create.restype = ctypes.c_void_p
    lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_int]
    lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.norm_destroy.argtypes = [ctypes.c_void_p]
    def run_one(xin, p28=-18.0):
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(xin))
        lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, 512)
        lib.norm_destroy(st)
        return out
    s_sd = oracle.compare_f32(ref_sd, run_one(x_sd, -18.0))["snr_db"]
    s_rg = oracle.compare_f32(ref_rg, run_one(x_rg, -18.0))["snr_db"]
    s_3l = oracle.compare_f32(ref_3l, run_one(x_3l, -14.0))["snr_db"]
    s_up = oracle.compare_f32(ref_up, run_one(x_up, -28.0))["snr_db"]
    s_240 = oracle.compare_f32(ref_240, run_one(x_240, -14.0))["snr_db"]
    s5 = [oracle.compare_f32(ref, run_one(xin, -18.0))["snr_db"] for _, xin, ref in clip_512]
    print(f"  tau_sm alpha={alpha:.1f} | sd={s_sd:5.2f} rg={s_rg:5.2f} 3l={s_3l:5.2f} up={s_up:6.2f} x240={s_240:5.2f} | 512={sum(s5)/5:5.2f} ({','.join(f'{v:.1f}' for v in s5)})")
    os.remove(cpath)
    os.remove(dpath)
