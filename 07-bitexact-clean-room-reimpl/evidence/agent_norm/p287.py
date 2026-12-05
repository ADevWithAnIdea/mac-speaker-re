"""p287: Two laser-focused probes:
  1. Test exact sample offset (+16 mod 24: -512, +64, +256, +448) for step_4096's p_fast rise-unlock + L_I_old clamp!
  2. Directly invert Oracle's exact tau(R) curve from clean 2-bin / 3-bin histograms across R = 0.5..5.0!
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

# Test offsets of step_4096 & its p_fast lookup (all == 16 mod 24!):
# Note: in our loop, sample_idx==k*4096 is i=0 of chunk 8*k.
# pf64_ring[(pf64_idx - 1)] is sample_idx = k*4096 (i=0)
# pf64_ring[(pf64_idx - 9)] is sample_idx = k*4096 - 512 (start of prev 512 block!) -> -512 % 24 == 16!
# sample_idx = k*4096 + 448 is the LAST 64-hop of chunk 8*k! -> 448 % 24 == 16!
# sample_idx = k*4096 + 64 is the SECOND 64-hop of chunk 8*k! -> 64 % 24 == 16!
# sample_idx = k*4096 + 256 -> 256 % 24 == 16!
# Also test sample_idx = k*4096 + 448 for BOTH step_4096 AND 512-rise-unlock (at i % 512 == 448!)

def eval_c(idx, tag, code):
    cpath = SCRATCH / f"tmp_287_{idx}.c"
    dpath = SCRATCH / f"tmp_287_{idx}.dylib"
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
    print(f"  {tag:48s} | sd={s_sd:5.2f} rg={s_rg:5.2f} 3l={s_3l:5.2f} up={s_up:5.2f} | 5trk={sum(snrs)/5:5.2f} ({', '.join(f'{v:.1f}' for v in snrs)})")
    os.remove(cpath)
    os.remove(dpath)

base = SRC_C.replace(OLD_PGATE, GATED_PGATE)

print("=== 1. Exact offset (+16 mod 24) & L_I_old clamp tests ===")
# Variant A: p_fast at k*4096 - 512 (ring[-9]), L_I_old clamp
c_a = base.replace(OLD_LI_BLOCK, """        if (wg > 1e-9) {
            double L_I_old = st->L_I;
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double pf_prev = st->pf64_ring[(st->pf64_idx - 9) & (DET3_PF64_RING - 1)];
            double L_fast = 10.0 * log10(pf_prev > 1e-18 ? pf_prev : 1e-18);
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
        }""")
eval_c(0, "p_fast at s-512 (ring[-9]) + L_I_old clamp", c_a)

# Variant B: step_4096 runs at sample_idx % 4096 == 448 (last 64-hop of chunk 8*k) + L_I_old clamp
c_b = base.replace(OLD_LI_BLOCK, """        if (wg > 1e-9) {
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
        }""")
OLD_CALL_4096 = "if (st->sample_idx > 0ULL && (st->sample_idx & 4095ULL) == 0ULL) {"
eval_c(1, "step_4096 at %4096==448 + L_I_old clamp", c_b.replace(OLD_CALL_4096, "if (st->sample_idx >= 4096ULL && (st->sample_idx & 4095ULL) == 448ULL) {"))
eval_c(2, "step_4096 at %4096==64 + L_I_old clamp", c_b.replace(OLD_CALL_4096, "if (st->sample_idx >= 4096ULL && (st->sample_idx & 4095ULL) == 64ULL) {"))
eval_c(3, "step_4096 at %4096==256 + L_I_old clamp", c_b.replace(OLD_CALL_4096, "if (st->sample_idx >= 4096ULL && (st->sample_idx & 4095ULL) == 256ULL) {"))

# Variant C: What if step_4096 runs at %4096==0, AND 512 rise-unlock ALSO uses %512==448 or %512==0?
OLD_512_BLOCK = """                if ((st->sample_idx & 511ULL) == 0ULL) {
                    if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double L_fast = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);
                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }
                    step_b2_512(st, (double)st->p_fast);
                }"""
NEW_512_SEP = """                if ((st->sample_idx & 511ULL) == 0ULL) {
                    step_b2_512(st, (double)st->p_fast);
                }
                if ((st->sample_idx & 511ULL) == 448ULL) {
                    if (st->sample_idx > 512ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double L_fast = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);
                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }
                }"""
eval_c(4, "4096@448 + 512_unlock@448 + L_I_old clamp", c_b.replace(OLD_CALL_4096, "if (st->sample_idx >= 4096ULL && (st->sample_idx & 4095ULL) == 448ULL) {").replace(OLD_512_BLOCK, NEW_512_SEP))

# Variant D: What if L_d3_track clamp uses L_fast at %4096==0 with pf_prev = ring[-9] (s-512), AND 512_unlock uses ring[-9] too?
NEW_512_PREV = """                if ((st->sample_idx & 511ULL) == 0ULL) {
                    if (st->sample_idx > 512ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double pf_prev = st->pf64_ring[(st->pf64_idx - 9) & (DET3_PF64_RING - 1)];
                        double L_fast = 10.0 * log10(pf_prev > 1e-12 ? pf_prev : 1e-12);
                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }
                    step_b2_512(st, (double)st->p_fast);
                }"""
eval_c(5, "p_fast at s-512 in BOTH 4096 & 512 + clamp", c_a.replace(OLD_512_BLOCK, NEW_512_PREV))

# Variant E: What if BOTH 4096 & 512 use L_fast = 10*log10(p_fast[s-512]) AND clamp ONLY when L_d3_track < L_fast - 2.0 (WITHOUT L_I_old check) vs WITH L_I_old check?
c_e = base.replace(OLD_LI_BLOCK, """        if (wg > 1e-9) {
            double L_I_old = st->L_I;
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double pf_prev = st->pf64_ring[(st->pf64_idx - 9) & (DET3_PF64_RING - 1)];
            double L_fast = 10.0 * log10(pf_prev > 1e-18 ? pf_prev : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                } else if ((L_fast - 2.0) > st->L_d3_track) {
                    st->L_d3_track = L_fast - 2.0;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
        }""")
eval_c(6, "p_fast at s-512 in 4096 (uncond clamp)", c_e)

# Variant F: What if step_4096 runs at s-512 (i.e. 4096-512 = 3584)? No, that would shift by 1 block (we know k*4096 is exact).
# What about pf_prev = p_fast at s - 128 (ring[-3], -128%24=16)? or s - 320 (ring[-6], -320%24=16)?
for back, lbl in [(3, "s-128"), (6, "s-320"), (9, "s-512"), (12, "s-704")]:
    c_x = c_a.replace("st->pf64_idx - 9", f"st->pf64_idx - {back}")
    eval_c(10 + back, f"p_fast at {lbl} (ring[-{back}]) + L_I_old clamp", c_x)
