"""p305: Test exact non-512 quiet-onset -1.5 dB sub-512 dip & slope threshold across bs=64, 128, 256, 512!"""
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

# Build synthetic p304 (35k @ -14 -> 12k silence -> 6k @ -28)
n_loud, n_sil, n_q = 35 * 4096, 12 * 4096, 6 * 4096
a14, a28 = 10.0 ** (-14.0 / 20.0), 10.0 ** (-28.0 / 20.0)
x_rep = array.array("f", [0.0] * (2 * (n_loud + n_sil + n_q)))
for i in range(n_loud):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a14
    x_rep[2 * i] = s; x_rep[2 * i + 1] = s
for i in range(n_q):
    idx = n_loud + n_sil + i
    s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * a28
    x_rep[2 * idx] = s; x_rep[2 * idx + 1] = s
refs_rep = {bs: oracle.run_box("Norm", x_rep, 2, block_size=bs) for bs in (64, 128, 256, 512)}

# Build 4c
n_sil4, n_q4 = 100 * 512, 50 * 512
a40 = 10.0 ** (-40.0 / 20.0)
x_4c = array.array("f", [0.0] * (2 * (n_sil4 + n_q4)))
for i in range(n_sil4, n_sil4 + n_q4):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a40
    x_4c[2 * i] = s; x_4c[2 * i + 1] = s
refs_4c = {bs: oracle.run_box("Norm", x_4c, 2, block_size=bs) for bs in (64, 128, 256, 512)}

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_512 = []
clip_256 = []
for c in clips:
    xin = oracle.read_f32(oracle.CAPTURES_DIR / f"{c}_v100_Poff/00_in.f32")
    clip_512.append((c, xin, oracle.read_f32(oracle.CAPTURES_DIR / f"{c}_v100_Poff/01_Norm.f32")))
    clip_256.append((c, xin, oracle.run_box("Norm", xin, 2, block_size=256)))

# Test slope_thr = 1.0 * (n/512) vs 1.15 * (n/512) vs sqrt(n/512) (note: at bs=512 -> 1.0, at bs=256 -> 0.707, at bs=128 -> 0.50, at bs=64 -> 0.354!)
# Wait: check 1.0 * pow(n/512, p) for p = 1.0, 0.75, 0.5!
def build_c(slope_expr, use_dip):
    code = SRC_C
    code = code.replace(
        "    int onset_armed;",
        "    int onset_armed;\n    int det3_has_run;\n    double onset_sub512_dip;"
    )
    code = code.replace(
        "    st->onset_armed = 0;",
        "    st->onset_armed = 0;\n    st->det3_has_run = 0;\n    st->onset_sub512_dip = 0.0;"
    )
    code = code.replace(
        "            if (st->det3_k >= 5) {\n                st->L_det3 = st->L_d3_track;\n            }",
        "            if (st->det3_k >= 5) {\n                st->L_det3 = st->L_d3_track;\n                st->det3_has_run = 1;\n            }"
    )
    code = code.replace(
        "                if ((st->sample_idx & 511ULL) == 0ULL) {",
        "                if ((st->sample_idx & 511ULL) == 0ULL) {\n                    st->onset_sub512_dip = 0.0;"
    )
    code = code.replace(
        "static void step_quiet_onset(NormState *st, double slope_thr) {",
        "static void step_quiet_onset(NormState *st, double slope_thr, int sub512) {"
    )
    if use_dip:
        code = code.replace(
            "            st->L_I -= drop;\n            st->L_det3 = st->L_d3_track;",
            "            st->L_I -= drop;\n            st->L_det3 = st->L_d3_track;\n            if (sub512 && st->det3_has_run) st->onset_sub512_dip = drop;"
        )
        code = code.replace(
            "            if (st->L_det3 > m) m = st->L_det3;",
            "            double L3_eff = st->L_det3 - st->onset_sub512_dip;\n            if (L3_eff > m) m = L3_eff;"
        )
    else:
        code = code.replace(
            "static void step_quiet_onset(NormState *st, double slope_thr, int sub512) {",
            "static void step_quiet_onset(NormState *st, double slope_thr, int sub512) {\n    (void)sub512;"
        )
    code = code.replace(
        "            step_quiet_onset(st, 1.0 * ((double)n / 512.0));",
        f"            step_quiet_onset(st, {slope_expr}, (int)((pos & 511ULL) != 0ULL));"
    )
    return code

configs = [
    ("baseline (slope*n/512, no dip)", "1.0 * ((double)n / 512.0)", False),
    ("slope*n/512 + sub512 dip", "1.0 * ((double)n / 512.0)", True),
    ("slope*pow(n/512, 0.75) + dip", "1.0 * pow((double)n / 512.0, 0.75)", True),
    ("slope*pow(n/512, 0.65) + dip", "1.0 * pow((double)n / 512.0, 0.65)", True),
    ("slope*sqrt(n/512) + dip", "1.0 * sqrt((double)n / 512.0)", True),
    ("slope*sqrt(n/512), NO dip", "1.0 * sqrt((double)n / 512.0)", False),
]

for idx, (tag, se, ud) in enumerate(configs):
    code = build_c(se, ud)
    cpath = SCRATCH / f"tmp_305_{idx}.c"
    dpath = SCRATCH / f"tmp_305_{idx}.dylib"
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
    def run_one(xin, bs=512):
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(xin))
        lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, bs)
        lib.norm_destroy(st)
        return out
    r_rep = [oracle.compare_f32(refs_rep[bs], run_one(x_rep, bs))["snr_db"] for bs in (64, 128, 256, 512)]
    r_4c = [oracle.compare_f32(refs_4c[bs], run_one(x_4c, bs))["snr_db"] for bs in (64, 128, 256, 512)]
    s5 = [oracle.compare_f32(ref, run_one(xin, 512))["snr_db"] for _, xin, ref in clip_512]
    s2 = [oracle.compare_f32(ref, run_one(xin, 256))["snr_db"] for _, xin, ref in clip_256]
    print(f"  {tag:32s}")
    print(f"    rep(64..512)=[{', '.join(f'{v:.1f}' for v in r_rep)}] | 4c(64..512)=[{', '.join(f'{v:.1f}' for v in r_4c)}]")
    print(f"    bs=512: {sum(s5)/5:5.2f} ({','.join(f'{v:.1f}' for v in s5)}) | bs=256: {sum(s2)/5:5.2f} ({','.join(f'{v:.1f}' for v in s2)})")
    os.remove(cpath)
    os.remove(dpath)
