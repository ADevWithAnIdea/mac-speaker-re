"""p298: Final tuning check combining:
  - gated p_gate (L_m > -70)
  - Wgt <= 1e-12 && Wlt > 1e-12 -> tau = 2.0
  - R0/R1 in {[1.27,3.18], [1.28,3.18], [1.29,3.17], [1.30,3.18]}
  - max8 binary + L_I_old clamp (L_fast_prev vs L_fast8 vs only when L_d3_track == L_I_old!)
  - per-chunk quiet-onset (slope < 1.0 * (n/512.0), plus check 0.8..1.2 * (n/512.0))
  - f32 log10f in Branch 1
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

n_sil = 100 * 512
n_q = 50 * 512
a40 = 10.0 ** (-40.0 / 20.0)
x_on = array.array("f", [0.0] * (2 * (n_sil + n_q)))
for i in range(n_sil, n_sil + n_q):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a40
    x_on[2 * i] = s
    x_on[2 * i + 1] = s
refs_on = {bs: oracle.run_box("Norm", x_on, 2, block_size=bs) for bs in (64, 128, 256, 512)}

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_512 = []
clip_256 = []
for clip in clips:
    cd = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cd / "00_in.f32")
    clip_512.append((clip, xin, oracle.read_f32(cd / "01_Norm.f32")))
    clip_256.append((clip, xin, oracle.run_box("Norm", xin, 2, block_size=256)))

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

OLD_PGATE = """    /* 1.000 s relative-gate reference LPF directly on delayed p_m (initialized at 0.0) */
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""
GATED_PGATE = """    if (st->det3_k >= 4 && L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""

OLD_TAU = """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            if (R >= 3.18) {
                tau = 2.0;
            } else if (R > 1.27) {
                tau = 5.0 - 3.0 * (R - 1.27) / (3.18 - 1.27);
            }
        }"""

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

OLD_ACC512 = """                st->acc512_cnt++;
                if (st->acc512_cnt == 512) {
                    step_512_end(st);
                    st->acc512_cnt = 0;
                }"""
OLD_COMBINE = """            double m = st->L_det1;
            if (st->L_det2 > m) m = st->L_det2;
            if (st->L_det3 > m) m = st->L_det3;
            st->L_eff = m;"""

def build_code(r0, r1, clamp_mode, onset_slope=1.0):
    tau_c = f"""        double tau = 5.0;
        if (Wgt <= 1e-12) {{
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        }} else {{
            double R = Wlt / Wgt;
            if (R >= {r1}) tau = 2.0;
            else if (R > {r0}) tau = 5.0 - 3.0 * (R - {r0}) / ({r1} - {r0});
        }}"""
    if clamp_mode == "max8_prev_eq":
        # Only clamp if we were unlocked (fabs(L_d3_track - L_I_old) < 1e-9) AND crossed ceiling!
        li_c = """        if (wg > 1e-9) {
            double L_I_old = st->L_I;
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double pmax = (double)st->p_fast;
            for (int jj = 0; jj < 8; jj++) {
                double v = st->pf64_ring[(st->pf64_idx - 1 - jj) & (DET3_PF64_RING - 1)];
                if (v > pmax) pmax = v;
            }
            double L_fast8 = 10.0 * log10(pmax > 1e-18 ? pmax : 1e-18);
            double pf_prev = st->pf64_ring[(st->pf64_idx - 9) & (DET3_PF64_RING - 1)];
            double L_fast_prev = 10.0 * log10(pf_prev > 1e-18 ? pf_prev : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast8 - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                } else if (fabs(st->L_d3_track - L_I_old) < 1e-9 && (L_fast_prev - 2.0) > st->L_d3_track) {
                    st->L_d3_track = L_fast_prev - 2.0;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
        }"""
    elif clamp_mode == "max8_prev":
        li_c = """        if (wg > 1e-9) {
            double L_I_old = st->L_I;
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double pmax = (double)st->p_fast;
            for (int jj = 0; jj < 8; jj++) {
                double v = st->pf64_ring[(st->pf64_idx - 1 - jj) & (DET3_PF64_RING - 1)];
                if (v > pmax) pmax = v;
            }
            double L_fast8 = 10.0 * log10(pmax > 1e-18 ? pmax : 1e-18);
            double pf_prev = st->pf64_ring[(st->pf64_idx - 9) & (DET3_PF64_RING - 1)];
            double L_fast_prev = 10.0 * log10(pf_prev > 1e-18 ? pf_prev : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast8 - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                } else if ((L_fast_prev - 2.0) > st->L_d3_track && L_I_old <= (L_fast_prev - 2.0)) {
                    st->L_d3_track = L_fast_prev - 2.0;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
        }"""
    elif clamp_mode == "max8_only":
        li_c = """        if (wg > 1e-9) {
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double pmax = (double)st->p_fast;
            for (int jj = 0; jj < 8; jj++) {
                double v = st->pf64_ring[(st->pf64_idx - 1 - jj) & (DET3_PF64_RING - 1)];
                if (v > pmax) pmax = v;
            }
            double L_fast8 = 10.0 * log10(pmax > 1e-18 ? pmax : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast8 - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
        }"""
    code = (
        SRC_C
        .replace(OLD_PGATE, GATED_PGATE)
        .replace(OLD_TAU, tau_c)
        .replace(OLD_LI_BLOCK, li_c)
        .replace("static void step_512_end(NormState *st) {", "static void step_512_end(NormState *st, double slope_thr) {")
        .replace("if (st->onset_armed && (L_fast - st->onset_L_prev) < 1.0) {", "if (st->onset_armed && (L_fast - st->onset_L_prev) < slope_thr) {")
        .replace(OLD_ACC512, "/* quiet-onset runs per render chunk */")
        .replace(OLD_COMBINE, f"            step_512_end(st, {onset_slope} * ((double)n / 512.0));\n" + OLD_COMBINE)
        .replace("double Lf1 = 10.0 * log10(pf > 1e-12 ? pf : 1e-12) - 1.0;",
                 "double Lf1 = (double)(10.0f * log10f(pf_hop_max > 1e-12f ? pf_hop_max : 1e-12f) - 1.0f);")
    )
    return code

configs = [
    ("1.27..3.18 max8_prev_eq", 1.27, 3.18, "max8_prev_eq", 1.0),
    ("1.28..3.18 max8_prev_eq", 1.28, 3.18, "max8_prev_eq", 1.0),
    ("1.29..3.18 max8_prev_eq", 1.29, 3.18, "max8_prev_eq", 1.0),
    ("1.30..3.18 max8_prev_eq", 1.30, 3.18, "max8_prev_eq", 1.0),
    ("1.28..3.16 max8_prev_eq", 1.28, 3.16, "max8_prev_eq", 1.0),
    ("1.29..3.17 max8_prev_eq", 1.29, 3.17, "max8_prev_eq", 1.0),
    ("1.27..3.18 max8_only", 1.27, 3.18, "max8_only", 1.0),
    ("1.29..3.18 max8_prev_eq sl=0.8", 1.29, 3.18, "max8_prev_eq", 0.8),
    ("1.29..3.18 max8_prev_eq sl=1.2", 1.29, 3.18, "max8_prev_eq", 1.2),
]

for idx, (tag, r0, r1, cm, sl) in enumerate(configs):
    code = build_code(r0, r1, cm, sl)
    cpath = SCRATCH / f"tmp_298_{idx}.c"
    dpath = SCRATCH / f"tmp_298_{idx}.dylib"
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
    def run_one(xin, p28=-18.0, bs=512):
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(xin))
        lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, bs)
        lib.norm_destroy(st)
        return out
    s_sd = oracle.compare_f32(ref_sd, run_one(x_sd, -18.0))["snr_db"]
    s_rg = oracle.compare_f32(ref_rg, run_one(x_rg, -18.0))["snr_db"]
    s_3l = oracle.compare_f32(ref_3l, run_one(x_3l, -14.0))["snr_db"]
    s_up = oracle.compare_f32(ref_up, run_one(x_up, -28.0))["snr_db"]
    s_240 = oracle.compare_f32(ref_240, run_one(x_240, -14.0))["snr_db"]
    s_on = [oracle.compare_f32(refs_on[bs], run_one(x_on, -18.0, bs))["snr_db"] for bs in (64, 128, 256, 512)]
    s5 = [oracle.compare_f32(ref, run_one(xin, -18.0, 512))["snr_db"] for _, xin, ref in clip_512]
    s2 = [oracle.compare_f32(ref, run_one(xin, -18.0, 256))["snr_db"] for _, xin, ref in clip_256]
    print(f"  {tag:32s} | sd={s_sd:5.2f} rg={s_rg:5.2f} 3l={s_3l:5.2f} up={s_up:5.2f} x240={s_240:5.2f} | 4c256={s_on[2]:4.1f} | 512={sum(s5)/5:5.2f} ({','.join(f'{v:.1f}' for v in s5)}) | 256={sum(s2)/5:5.2f} ({','.join(f'{v:.1f}' for v in s2)})")
    os.remove(cpath)
    os.remove(dpath)
