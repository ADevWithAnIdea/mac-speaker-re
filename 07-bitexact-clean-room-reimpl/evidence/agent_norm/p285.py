"""p285: Two surgical experiments:
  1. Measure Oracle's exact W_init vs initial silence length k_sil = 0, 1, 2, 4, 8, 16, 32, 64 blocks!
  2. Test the exact L_I_old rise-unlock + clamp rule (and gated p_gate) on sd, rg, 3l, up, and 5 real tracks!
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

# --- 1. Measure L_ref(k_sil + 12, +16, +20) vs k_sil = 0, 1, 2, 4, 8, 16, 32, 64 ---
print("=== 1. Effect of initial silence k_sil (in 4096-sample blocks) on W_init ===")
# Use p28 = -18.0, tone = -14.0 dBFS 1 kHz (so quiet-onset -1.5 dB does NOT fire, because -13.3 > -18 - 8 = -26!)
amp14 = 10.0 ** (-14.0 / 20.0)
for k_sil in (0, 1, 2, 4, 8, 16, 32, 64):
    n_sil = k_sil * 4096
    n_on = 25 * 4096
    x = array.array("f", [0.0] * (2 * (n_sil + n_on)))
    for i in range(n_on):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp14
        x[2 * (n_sil + i)] = s
        x[2 * (n_sil + i) + 1] = s
    ref = oracle.run_box("Norm", x, 2, block_size=512)
    L = gain_L_by_block(ref, x, 512)
    # print L at dk = 11, 12, 13, 16, 20 after k_sil
    vals = [L[8 * (k_sil + dk)] for dk in (10, 11, 12, 13, 16, 20)]
    print(f"  k_sil={k_sil:2d}: dk=10:{vals[0]:8.4f}  dk=11:{vals[1]:8.4f}  dk=12:{vals[2]:8.4f}  dk=13:{vals[3]:8.4f}  dk=16:{vals[4]:8.4f}  dk=20:{vals[5]:8.4f}")

# --- 2. Test exact L_I_old clamp rule + W_init variants + gated p_gate ---
print("\n=== 2. Test L_I_old rise-unlock clamp + W_init + gated p_gate ===")
def make_sine_seg(segs):
    tot = sum(n for n, _ in segs)
    x = array.array("f", [0.0] * (2 * tot))
    idx = 0
    for n, db in segs:
        amp = 10.0 ** (db / 20.0) if db > -200 else 0.0
        for _ in range(n):
            s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * amp
            x[2 * idx] = s
            x[2 * idx + 1] = s
            idx += 1
    return x

x_sd = make_sine_seg([(120 * 4096, -14.0), (120 * 4096, -34.0)])
x_rg = make_sine_seg([(47 * 4096, -14.0), (94 * 4096, -54.0)])
x_3l = make_sine_seg([(96 * 4096, -14.0), (48 * 4096, -20.0), (96 * 4096, -30.0)])
x_up = make_sine_seg([(120 * 4096, -28.0), (120 * 4096, -22.0)])
ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
ref_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
ref_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_data = []
for clip in clips:
    cd = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    clip_data.append((clip, oracle.read_f32(cd / "00_in.f32"), oracle.read_f32(cd / "01_Norm.f32")))

OLD_PGATE = """    /* 1.000 s relative-gate reference LPF directly on delayed p_m (initialized at 0.0) */
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""
GATED_PGATE = """    if (st->det3_k >= 4 && L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""

OLD_LI_BLOCK = """        if (wg > 1e-9) {
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
        }"""

NEW_LI_CLAMP_OLD = """        if (wg > 1e-9) {
            double L_I_old = st->L_I;
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                } else if ((L_fast - 2.0) > st->L_d3_track && L_I_old <= (L_fast - 2.0)) {
                    st->L_d3_track = L_fast - 2.0;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
        }"""

NEW_LI_CLAMP_OLD_MAX8 = """        if (wg > 1e-9) {
            double L_I_old = st->L_I;
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            double pmax = (double)st->p_fast;
            for (int jj = 0; jj < 8; jj++) {
                double v = st->pf64_ring[(st->pf64_idx - 1 - jj) & (DET3_PF64_RING - 1)];
                if (v > pmax) pmax = v;
            }
            double L_fast8 = 10.0 * log10(pmax > 1e-18 ? pmax : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast8 - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                } else if ((L_fast - 2.0) > st->L_d3_track && L_I_old <= (L_fast - 2.0)) {
                    st->L_d3_track = L_fast - 2.0;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
        }"""

def eval_c(idx, tag, code):
    cpath = SCRATCH / f"tmp_285_{idx}.c"
    dpath = SCRATCH / f"tmp_285_{idx}.dylib"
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
    snrs = [oracle.compare_f32(ref, run_one(xin, -18.0))["snr_db"] for _, xin, ref in clip_data]
    print(f"  {tag:44s} | sd={s_sd:5.2f} rg={s_rg:5.2f} 3l={s_3l:5.2f} up={s_up:5.2f} | 5trk={sum(snrs)/5:5.2f} ({', '.join(f'{v:.1f}' for v in snrs)})")
    os.remove(cpath)
    os.remove(dpath)

base_g = SRC_C.replace(OLD_PGATE, GATED_PGATE)
eval_c(0, "gated p_gate baseline", base_g)
eval_c(1, "gated + L_I_old clamp (inst)", base_g.replace(OLD_LI_BLOCK, NEW_LI_CLAMP_OLD))
eval_c(2, "gated + L_I_old clamp + max8 unlock", base_g.replace(OLD_LI_BLOCK, NEW_LI_CLAMP_OLD_MAX8))
