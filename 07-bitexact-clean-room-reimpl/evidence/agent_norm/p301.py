"""p301: Test adding +1.0 to W_lt/W_gt (for tau) WITHOUT decaying the new +1.0,
and check W_init = 11.25 vs 11.55 vs 11.71875 + fine (R0, R1) grid!"""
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

OLD_WINIT = "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 0.960 / dt4k; /* W_init = 0.960 s / (4096/sr) = 11.25 */"
OLD_TAU_BLOCK = """        int b_I = det3_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (j < b_I) Wlt += st->hist_w[j];
            else if (j > b_I) Wgt += st->hist_w[j];
        }
        double tau = 5.0;
        if (Wgt <= 1e-12) {
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = Wlt / Wgt;
            if (R >= 3.18) {
                tau = 2.0;
            } else if (R > 1.29) {
                tau = 5.0 - 3.0 * (R - 1.29) / (3.18 - 1.29);
            }
        }
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[det3_l2bin(L_m)] += 1.0;"""

assert OLD_TAU_BLOCK in SRC_C

def make_variant(winit_expr, add_bm_to_W, dec_order, r0, r1, use_L_I_new=False):
    # dec_order: "dec_then_add" or "add_then_dec"
    bm_inc = """        int b_m = det3_l2bin(L_m);
        if (b_m < b_I) Wlt += 1.0;
        else if (b_m > b_I) Wgt += 1.0;""" if add_bm_to_W else "        int b_m = det3_l2bin(L_m);"
    if use_L_I_new:
        # First add +1.0 to temp or compute new b_I? Let's test computing tau with new b_I!
        block = f"""        int b_m = det3_l2bin(L_m);
        double dec5 = exp(-dt4k / 5.0);
        double w_tmp = 0.0, p_tmp = 0.0;
        for (int j = b_min; j < DET3_HIST_BINS; j++) {{
            double wj = st->hist_w[j] * dec5 + (j == b_m ? 1.0 : 0.0);
            if (wj > 0.0) {{ w_tmp += wj; p_tmp += wj * st->bin_p[j]; }}
        }}
        double LI_est = (w_tmp > 1e-9) ? (10.0 * log10((p_tmp / w_tmp) > 1e-18 ? (p_tmp / w_tmp) : 1e-18) - 0.691) : st->L_I;
        int b_I = det3_l2bin(LI_est);
        double Wlt = 0.0, Wgt = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {{
            double wj = st->hist_w[j] + (j == b_m ? 1.0 : 0.0);
            if (j < b_I) Wlt += wj;
            else if (j > b_I) Wgt += wj;
        }}
        double tau = 5.0;
        if (Wgt <= 1e-12) tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        else {{
            double R = Wlt / Wgt;
            if (R >= {r1}) tau = 2.0;
            else if (R > {r0}) tau = 5.0 - 3.0 * (R - {r0}) / ({r1} - {r0});
        }}
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {{
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }}
        st->hist_w[b_m] += 1.0;"""
    else:
        if dec_order == "dec_then_add":
            upd = """        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[b_m] += 1.0;"""
        else:
            upd = """        st->hist_w[b_m] += 1.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }"""
        block = f"""        int b_I = det3_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {{
            if (j < b_I) Wlt += st->hist_w[j];
            else if (j > b_I) Wgt += st->hist_w[j];
        }}
{bm_inc}
        double tau = 5.0;
        if (Wgt <= 1e-12) tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        else {{
            double R = Wlt / Wgt;
            if (R >= {r1}) tau = 2.0;
            else if (R > {r0}) tau = 5.0 - 3.0 * (R - {r0}) / ({r1} - {r0});
        }}
        double dec = exp(-dt4k / tau);
{upd}"""
    return SRC_C.replace(OLD_WINIT, f"st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = {winit_expr};").replace(OLD_TAU_BLOCK, block)

tests = [
    ("baseline (W=11.25, no bm, [1.29,3.18])", "0.960 / dt4k", False, "dec_then_add", 1.29, 3.18, False),
    ("W=11.25 +bm in W, dec_then_add [1.29,3.18]", "0.960 / dt4k", True, "dec_then_add", 1.29, 3.18, False),
    ("W=11.25 +bm in W, dec_then_add [1.33,3.30]", "0.960 / dt4k", True, "dec_then_add", 1.33, 3.30, False),
    ("W=11.25 +bm in W, dec_then_add [1.35,3.35]", "0.960 / dt4k", True, "dec_then_add", 1.35, 3.35, False),
    ("W=11.25 +bm in W, dec_then_add [1.40,3.40]", "0.960 / dt4k", True, "dec_then_add", 1.40, 3.40, False),
    ("W=11.55 +bm in W, dec_then_add [1.33,3.30]", "(1.0 / dt4k) * exp(-dt4k / 5.0)", True, "dec_then_add", 1.33, 3.30, False),
    ("W=11.71875 +bm in W, dec_then_add [1.33,3.30]", "1.0 / dt4k", True, "dec_then_add", 1.33, 3.30, False),
    ("W=11.55 +bm in W, dec_then_add [1.29,3.18]", "(1.0 / dt4k) * exp(-dt4k / 5.0)", True, "dec_then_add", 1.29, 3.18, False),
    ("W=11.25 +bm + LI_est [1.33,3.30]", "0.960 / dt4k", True, "dec_then_add", 1.33, 3.30, True),
    ("W=11.55 +bm + LI_est [1.33,3.30]", "(1.0 / dt4k) * exp(-dt4k / 5.0)", True, "dec_then_add", 1.33, 3.30, True),
    # Also test: W_init = 11.25 with add_then_dec AND +bm, with adjusted [R0, R1]!
    ("W=11.25 +bm, add_then_dec [1.35,3.40]", "0.960 / dt4k", True, "add_then_dec", 1.35, 3.40, False),
    ("W=11.55 +bm, add_then_dec [1.35,3.40]", "(1.0 / dt4k) * exp(-dt4k / 5.0)", True, "add_then_dec", 1.35, 3.40, False),
]

for idx, (tag, w, ab, do, r0, r1, li) in enumerate(tests):
    code = make_variant(w, ab, do, r0, r1, li)
    cpath = SCRATCH / f"tmp_301_{idx}.c"
    dpath = SCRATCH / f"tmp_301_{idx}.dylib"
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
