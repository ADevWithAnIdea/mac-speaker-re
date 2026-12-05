"""p300:
  1. Inspect startup dk=4..20 across tone levels -40, -30, -24, -14, -10 dBFS (k_sil=20) to solve exact W_init & dk=4..15!
  2. Inspect speech (bs=256) worst blocks with current libstage01.dylib (64.64 dB) to see why it's still 64.64 vs 70.22!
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

def gain_db_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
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
        out.append(20.0 * math.log10(max(num / den, 1e-12)) if den > 1e-14 else float("nan"))
    return out

# --- 1. Inspect speech bs=256 with current libstage01.dylib ---
print("=== 1. speech (bs=256) worst blocks & b=846..858 with current libstage01.dylib ===")
cap = oracle.CAPTURES_DIR / "speech_v100_Poff"
xin = oracle.read_f32(cap / "00_in.f32")
ref256 = oracle.run_box("Norm", xin, 2, block_size=256)
prd256 = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 256)
res = oracle.compare_f32(ref256, prd256)
print(f"Overall speech bs=256: SNR={res['snr_db']:.2f} dB, max_abs={res['max_abs']:.4e}")
gr = gain_db_by_block(ref256, xin, 256)
gp = gain_db_by_block(prd256, xin, 256)
n_blk = (len(xin) // 2) // 256
errs = []
for b in range(n_blk):
    s0, s1 = b * 256, (b + 1) * 256
    e2 = sum((ref256[i] - prd256[i])**2 for i in range(2*s0, 2*s1))
    errs.append((e2, b))
errs.sort(reverse=True)
tot = sum(e for e, _ in errs)
for e2, b in errs[:8]:
    print(f"  b={b:4d} (s={b*256:6d}, %512={(b*256)%512:3d}): share={100*e2/tot:5.2f}%, G_ref={gr[b]:8.5f}, G_prd={gp[b]:8.5f}, dG={gp[b]-gr[b]:+8.5f}")
print("Zoom b=846..858:")
for b in range(846, 859):
    print(f"  b={b:4d} (s={b*256:6d}, %512={(b*256)%512:3d}): G_ref={gr[b]:8.5f}, G_prd={gp[b]:8.5f}, dG={gp[b]-gr[b]:+8.5f}")

# --- 2. Test startup W_init / update-order / tau-after-add hypotheses on sd, rg, 3l, up, x240, 5trk ---
print("\n=== 2. Startup W_init & histogram order tests ===")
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
x_240 = make_sine_seg([(240 * 4096, -14.0), (120 * 4096, -24.0)])
ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
ref_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
ref_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
ref_240 = oracle.run_box("Norm", x_240, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_512 = [(c, oracle.read_f32(oracle.CAPTURES_DIR / f"{c}_v100_Poff/00_in.f32"),
             oracle.read_f32(oracle.CAPTURES_DIR / f"{c}_v100_Poff/01_Norm.f32")) for c in clips]

OLD_DEC_BLOCK = """        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[det3_l2bin(L_m)] += 1.0;"""

OLD_WINIT = "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 0.960 / dt4k; /* W_init = 0.960 s / (4096/sr) = 11.25 */"
OLD_BI = "int b_I = det3_l2bin(st->L_I);"

# Also check: what if tau is computed using Wlt/Wgt AFTER adding +1.0? Or using L_d3_track instead of L_I?
# Or what if W_init is 11.55 (1.0/dt4k * exp(-dt4k/5.0))?
# Or what if hist_w adds +1.0 BEFORE multiplying by dec (with W_init = 0.96/dt4k or 11.36)?
variants = [
    ("baseline (W=11.25, dec then +1)", SRC_C),
    ("W=11.55 (1/dt*exp(-dt/5))", SRC_C.replace(OLD_WINIT, "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = (1.0 / dt4k) * exp(-dt4k / 5.0);")),
    ("W=11.36 (+1 then dec!)", SRC_C.replace(OLD_WINIT, "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 11.36;")
                                    .replace(OLD_DEC_BLOCK, """        double dec = exp(-dt4k / tau);
        st->hist_w[det3_l2bin(L_m)] += 1.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }""")),
    ("W=11.25, b_I = det3_l2bin(L_d3_track)", SRC_C.replace(OLD_BI, "int b_I = det3_l2bin(st->L_d3_track);")),
    ("W=11.55, b_I = det3_l2bin(L_d3_track)", SRC_C.replace(OLD_WINIT, "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = (1.0 / dt4k) * exp(-dt4k / 5.0);").replace(OLD_BI, "int b_I = det3_l2bin(st->L_d3_track);")),
    ("W=11.71875 (1/dt), b_I = det3_l2bin(L_d3_track)", SRC_C.replace(OLD_WINIT, "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k;").replace(OLD_BI, "int b_I = det3_l2bin(st->L_d3_track);")),
    # What if tau is computed AFTER adding +1.0 to hist_w?
    ("W=11.25, +1 BEFORE tau & dec", SRC_C.replace("""        int b_I = det3_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;""", """        st->hist_w[det3_l2bin(L_m)] += 1.0;
        int b_I = det3_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;""").replace("        st->hist_w[det3_l2bin(L_m)] += 1.0;\n\n        double wg", "        double wg")),
    ("W=11.55, +1 BEFORE tau & dec", SRC_C.replace(OLD_WINIT, "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = (1.0 / dt4k) * exp(-dt4k / 5.0);")
        .replace("""        int b_I = det3_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;""", """        st->hist_w[det3_l2bin(L_m)] += 1.0;
        int b_I = det3_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;""").replace("        st->hist_w[det3_l2bin(L_m)] += 1.0;\n\n        double wg", "        double wg")),
    # What if tau uses W_lt / W_gt ONLY for bins >= b_min (gated)? No, we already tested that (dropped 22 dB).
    # What if tau is ONLY computed when det3_k >= 5 (tau=5.0 at k=4)?
    ("W=11.55, tau=5.0 for k<=12? (test LPF tau alpha=0.5)", SRC_C),
]

for idx, (tag, code) in enumerate(variants[:-1]):
    cpath = SCRATCH / f"tmp_300_{idx}.c"
    dpath = SCRATCH / f"tmp_300_{idx}.dylib"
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
    print(f"  {tag:46s} | sd={s_sd:5.2f} rg={s_rg:5.2f} 3l={s_3l:5.2f} up={s_up:6.2f} x240={s_240:5.2f} | 512={sum(s5)/5:5.2f} ({','.join(f'{v:.1f}' for v in s5)})")
    os.remove(cpath)
    os.remove(dpath)
