"""p297:
  1. Test quiet-onset detector running ONCE PER RENDER CHUNK (bs) on 4c (bs=64,128,256,512) & all 5 tracks (bs=256,512)!
  2. Test 3-tier NormBiquad vs vDSP_biquad vs vDSP_biquadm for sidechain weighting & p_fast on 80 Hz / 1 kHz / 4 kHz!
  3. Test our combined best Branch 3 improvements (gated p_gate + Wgt==0&&Wlt>0->2.0 + R lin [1.30,3.18] vs [1.27,3.18]
     + max8/L_I_old rise-unlock) on ALL synthetics + 5 tracks at bs=512 & bs=256!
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
DC_PROBE = 1.0 / 65536.0
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SRC_C = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# --- 1. Branch 1: test vDSP_biquad vs 3-tier NormBiquad vs vDSP_biquadm for p_fast & sc ---
print("=== 1. BRANCH 1 REALIZATION (vDSP_biquadm vs 3-tier NormBiquad for p_fast) ===")
n4k = 4096
x_onsets = {}
ref_onsets = {}
for freq in (80.0, 1000.0, 4000.0):
    xf = array.array("f", [0.0] * (2 * n4k))
    for i in range(n4k):
        xf[2 * i] = math.sin(2.0 * math.pi * freq * i / SR)
        xf[2 * i + 1] = DC_PROBE
    x_onsets[freq] = xf
    ref_onsets[freq] = oracle.run_box("Norm", xf, 2, block_size=512)

def run_b1_test(idx, tag, code):
    cpath = SCRATCH / f"tmp_297b_{idx}.c"
    dpath = SCRATCH / f"tmp_297b_{idx}.dylib"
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
    parts = []
    for freq in (80.0, 1000.0, 4000.0):
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(x_onsets[freq]))
        lib.norm_process_interleaved(st, x_onsets[freq].buffer_info()[0], out.buffer_info()[0], n4k, 512)
        lib.norm_destroy(st)
        r = oracle.compare_f32(ref_onsets[freq], out)
        parts.append(f"{int(freq)}Hz:{r['snr_db']:6.2f}dB({r['max_ulp']:2d}u)")
    print(f"  {tag:48s} | " + " | ".join(parts))
    os.remove(cpath)
    os.remove(dpath)

# Test scalar f32 p_fast recurrence (no biquadm) & 3-tier NormBiquad p_fast!
OLD_PF_CALL = """            const float *pf_in[1] = { p_buf };
            float *pf_out[1] = { pf_buf };
            vDSP_biquadm(st->pf_setup, pf_in, 1, pf_out, 1, n);"""
SCALAR_PF = """            float apf_s = (float)exp(-1.0 / (st->sr * 0.030));
            float bpf_s = 1.0f - apf_s;
            float pfv = st->p_fast;
            for (size_t i = 0; i < n; i++) {
                pfv = apf_s * pfv + bpf_s * p_buf[i];
                pf_buf[i] = pfv;
            }"""
SCALAR_PF_FMA = """            float apf_s = (float)exp(-1.0 / (st->sr * 0.030));
            float bpf_s = 1.0f - apf_s;
            float pfv = st->p_fast;
            for (size_t i = 0; i < n; i++) {
                pfv = fmaf(apf_s, pfv, bpf_s * p_buf[i]);
                pf_buf[i] = pfv;
            }"""
SCALAR_PF_DIFF = """            float apf_s = (float)exp(-1.0 / (st->sr * 0.030));
            float bpf_s = 1.0f - apf_s;
            float pfv = st->p_fast;
            for (size_t i = 0; i < n; i++) {
                pfv = pfv + bpf_s * (p_buf[i] - pfv);
                pf_buf[i] = pfv;
            }"""
# Also test p_buf computed via vDSP_vsq + vDSP_vadd (no FMA!) vs FMA!
run_b1_test(0, "baseline vDSP_biquadm p_fast", SRC_C)
run_b1_test(1, "scalar f32: apf*pf + bpf*p", SRC_C.replace(OLD_PF_CALL, SCALAR_PF))
run_b1_test(2, "scalar f32 FMA: fmaf(apf, pf, bpf*p)", SRC_C.replace(OLD_PF_CALL, SCALAR_PF_FMA))
run_b1_test(3, "scalar f32 diff: pf + bpf*(p - pf)", SRC_C.replace(OLD_PF_CALL, SCALAR_PF_DIFF))
# Test p_fast with a_pf = expf(-1.0f / (float)(st->sr * 0.030))
run_b1_test(4, "vDSP_biquadm p_fast with expf(-1/(sr*0.03))",
            SRC_C.replace("float a_pf_f = (float)exp(-1.0 / (st->sr * 0.030));",
                          "float a_pf_f = expf(-1.0f / ((float)st->sr * 0.030f));"))
# Test 64-hop sampling at i % 64 == 63 instead of i % 64 == 0? No, we proved 0 earlier, let's check max over ALL samples vs i%64==0!
run_b1_test(5, "Branch 1 max over ALL n samples (not i%64==0)",
            SRC_C.replace("if ((st->sample_idx & 63ULL) == 0ULL) {\n                    if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;",
                          "if (st->p_fast > pf_hop_max) pf_hop_max = st->p_fast;\n                if ((st->sample_idx & 63ULL) == 0ULL) {"))
# Test f32 L_det1 + f32 log10f + f32 bspline?
run_b1_test(6, "f32 log10f in Branch 1",
            SRC_C.replace("double Lf1 = 10.0 * log10(pf > 1e-12 ? pf : 1e-12) - 1.0;",
                          "double Lf1 = (double)(10.0f * log10f(pf_hop_max > 1e-12f ? pf_hop_max : 1e-12f) - 1.0f);"))

# --- 2. Quiet-onset per chunk (bs) vs per 512 on 4c (bs=64,128,256,512) & 5 tracks (bs=256, 512) ---
print("\n=== 2. QUIET-ONSET PER-CHUNK (bs) & COMBINED BEST BRANCH 3 ===")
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

NEW_TAU_130 = """        double tau = 5.0;
        if (Wgt <= 1e-12) {
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = Wlt / Wgt;
            if (R >= 3.18) {
                tau = 2.0;
            } else if (R > 1.30) {
                tau = 5.0 - 3.0 * (R - 1.30) / (3.18 - 1.30);
            }
        }"""

NEW_TAU_128 = """        double tau = 5.0;
        if (Wgt <= 1e-12) {
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = Wlt / Wgt;
            if (R >= 3.16) {
                tau = 2.0;
            } else if (R > 1.28) {
                tau = 5.0 - 3.0 * (R - 1.28) / (3.16 - 1.28);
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

# Combined rise-unlock:
#   - max8 (512 samp) binary check for >= L_I (fixes music_synth +8.4 dB and speech +0.6 dB!)
#   - p_fast[s-512] (ring[-9]) L_I_old clamp when crossing ceiling (fixes up +33.9 dB -> 96.7 dB!)
NEW_LI_BEST = """        if (wg > 1e-9) {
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

# Quiet-onset per chunk (bs) with slope scaled by (n / 512.0) vs fixed 1.0 dB/chunk!
OLD_ACC512 = """                st->acc512_cnt++;
                if (st->acc512_cnt == 512) {
                    step_512_end(st);
                    st->acc512_cnt = 0;
                }"""
OLD_COMBINE = """            double m = st->L_det1;
            if (st->L_det2 > m) m = st->L_det2;
            if (st->L_det3 > m) m = st->L_det3;
            st->L_eff = m;"""

def eval_combo(idx, tag, code):
    cpath = SCRATCH / f"tmp_297c_{idx}.c"
    dpath = SCRATCH / f"tmp_297c_{idx}.dylib"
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
    print(f"  {tag:40s}")
    print(f"    B3 synth: sd={s_sd:5.2f} rg={s_rg:5.2f} 3l={s_3l:5.2f} up={s_up:5.2f} x240={s_240:5.2f} | 4c(64..512)=[{', '.join(f'{v:.1f}' for v in s_on)}]")
    print(f"    bs=512: {sum(s5)/5:5.2f} ({', '.join(f'{v:.1f}' for v in s5)}) | bs=256: {sum(s2)/5:5.2f} ({', '.join(f'{v:.1f}' for v in s2)})")
    os.remove(cpath)
    os.remove(dpath)

c_best_128 = SRC_C.replace(OLD_PGATE, GATED_PGATE).replace(OLD_TAU, NEW_TAU_128).replace(OLD_LI_BLOCK, NEW_LI_BEST)
c_best_130 = SRC_C.replace(OLD_PGATE, GATED_PGATE).replace(OLD_TAU, NEW_TAU_130).replace(OLD_LI_BLOCK, NEW_LI_BEST)

eval_combo(0, "baseline (stage01_norm.c)", SRC_C)
eval_combo(1, "gated + [1.28,3.16] + max8/L_I_old", c_best_128)
eval_combo(2, "gated + [1.30,3.18] + max8/L_I_old", c_best_130)

# Per-chunk quiet-onset with slope < 1.0 * (n/512.0) vs fixed < 1.0!
c_chunk_scaled = (
    c_best_128
    .replace("static void step_512_end(NormState *st) {", "static void step_512_end(NormState *st, double slope_thr) {")
    .replace("if (st->onset_armed && (L_fast - st->onset_L_prev) < 1.0) {", "if (st->onset_armed && (L_fast - st->onset_L_prev) < slope_thr) {")
    .replace(OLD_ACC512, "/* moved per chunk */")
    .replace(OLD_COMBINE, "            step_512_end(st, 1.0 * ((double)n / 512.0));\n" + OLD_COMBINE)
)
c_chunk_fixed = (
    c_best_128
    .replace("static void step_512_end(NormState *st) {", "static void step_512_end(NormState *st, double slope_thr) {")
    .replace("if (st->onset_armed && (L_fast - st->onset_L_prev) < 1.0) {", "if (st->onset_armed && (L_fast - st->onset_L_prev) < slope_thr) {")
    .replace(OLD_ACC512, "/* moved per chunk */")
    .replace(OLD_COMBINE, "            step_512_end(st, 1.0);\n" + OLD_COMBINE)
)
eval_combo(3, "best_128 + per-chunk onset (slope*n/512)", c_chunk_scaled)
eval_combo(4, "best_128 + per-chunk onset (slope=1.0)", c_chunk_fixed)
