"""p281: Test (1) gated p_gate / p_gate variants on system_sounds & 5-track suite,
(2) exact B3 rise-unlock timing (end-of-512 vs start-of-512, clamp vs binary) on sd, up, 3l, 5-track,
(3) exact speech bs=256/128/64 quiet-onset mechanism."""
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

# --- Part 1: Test p_gate variants ---
OLD_PGATE = """    /* 1.000 s relative-gate reference LPF directly on delayed p_m (initialized at 0.0) */
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""

OLD_AGATE = "st->a_gate = exp(-dt4k / 1.0);"

assert OLD_PGATE in SRC_C
assert OLD_AGATE in SRC_C

pg_variants = [
    ("baseline (ungated p_gate on p_m, tau=1.0)", OLD_PGATE, OLD_AGATE),
    ("gated p_gate (only when L_m > -70, tau=1.0)", """    if (st->det3_k >= 4 && L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;""", OLD_AGATE),
    ("gated p_gate (k>=1, L_m > -70, tau=1.0)", """    if (L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;""", OLD_AGATE),
    ("p_gate on p_m_now (undelayed), tau=1.0", """    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m_now;
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;""", OLD_AGATE),
    ("gated p_gate on p_m_now, tau=1.0", """    if (10.0 * log10(p_m_now > 1e-18 ? p_m_now : 1e-18) - 0.691 > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m_now;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;""", OLD_AGATE),
    ("ungated p_gate on p_m, tau=0.8", OLD_PGATE, "st->a_gate = exp(-dt4k / 0.8);"),
    ("ungated p_gate on p_m, tau=0.6", OLD_PGATE, "st->a_gate = exp(-dt4k / 0.6);"),
    ("ungated p_gate on p_m, tau=1.2", OLD_PGATE, "st->a_gate = exp(-dt4k / 1.2);"),
    ("gated p_gate on p_m, tau=0.8", """    if (st->det3_k >= 4 && L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;""", "st->a_gate = exp(-dt4k / 0.8);"),
    ("gated p_gate on p_m, init p_init", """    if (st->det3_k >= 4 && L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;""", "st->a_gate = exp(-dt4k / 1.0); st->p_gate = pow(10.0, (st->exp_reset_lkfs + 0.691) / 10.0);"),
    ("L_gate_ref = ungated hist mean (ITU-1770!)", """    double uw = 0.0, up = 0.0;
    for (int jj = 0; jj < DET3_HIST_BINS; jj++) { uw += st->hist_w[jj]; up += st->hist_w[jj] * st->bin_p[jj]; }
    double L_gate_ref = (uw > 1e-9) ? (10.0 * log10(up / uw > 1e-18 ? up / uw : 1e-18) - 0.691) : -70.0;""", OLD_AGATE),
]

print("=== 1. P_GATE VARIANTS ===")
for idx, (tag, pgc, agc) in enumerate(pg_variants):
    code = SRC_C.replace(OLD_PGATE, pgc).replace(OLD_AGATE, agc)
    cpath = SCRATCH / f"tmp_281_{idx}.c"
    dpath = SCRATCH / f"tmp_281_{idx}.dylib"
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
