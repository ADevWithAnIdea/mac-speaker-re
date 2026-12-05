"""p307: Check why p306 row 4 gave 67.8 dB on speech bs=256 (print b=848..856 & worst blocks)!"""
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

code = SRC_C
code = code.replace("    int onset_armed;", "    int onset_armed;\n    int det3_has_run;\n    double onset_sub512_dip;")
code = code.replace("    st->onset_armed = 0;", "    st->onset_armed = 0;\n    st->det3_has_run = 0;\n    st->onset_sub512_dip = 0.0;")
code = code.replace("            if (st->det3_k >= 5) {\n                st->L_det3 = st->L_d3_track;\n            }",
                    "            if (st->det3_k >= 5) {\n                st->L_det3 = st->L_d3_track;\n                st->det3_has_run = 1;\n            }")
assert "det3_has_run = 1" in code
code = code.replace("                if ((st->sample_idx & 511ULL) == 0ULL) {",
                    "                if ((st->sample_idx & 511ULL) == 0ULL) {\n                    st->onset_sub512_dip = 0.0;")
code = code.replace("static void step_quiet_onset(NormState *st, double slope_thr) {",
                    "static void step_quiet_onset(NormState *st, double slope_thr, int sub512) {")
code = code.replace("            st->L_I -= drop;\n            st->L_det3 = st->L_d3_track;",
                    "            st->L_I -= drop;\n            st->L_det3 = st->L_d3_track;\n            if (sub512 && st->det3_has_run) st->onset_sub512_dip = drop;")
code = code.replace("            st->L_eff = m;", "            st->L_eff = m - st->onset_sub512_dip;")
code = code.replace("            step_quiet_onset(st, 1.0 * ((double)n / 512.0));",
                    "            step_quiet_onset(st, 1.0 * pow((double)n / 512.0, 0.80), (int)((pos & 511ULL) != 0ULL));")

assert "onset_sub512_dip = drop" in code
assert "st->L_eff = m - st->onset_sub512_dip;" in code
assert "onset_sub512_dip = 0.0;" in code

cpath = SCRATCH / "tmp_307.c"
dpath = SCRATCH / "tmp_307.dylib"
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

xin = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Poff/00_in.f32")
ref = oracle.run_box("Norm", xin, 2, block_size=256)
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
prd = array.array("f", [0.0] * len(xin))
lib.norm_process_interleaved(st, xin.buffer_info()[0], prd.buffer_info()[0], len(xin)//2, 256)
lib.norm_destroy(st)
os.remove(cpath)
os.remove(dpath)

def gdb(y, b):
    s0, s1 = max(144, b*256 + 128), (b+1)*256
    num = sum(y[2*i]*xin[2*(i-144)] + y[2*i+1]*xin[2*(i-144)+1] for i in range(s0, s1))
    den = sum(xin[2*(i-144)]**2 + xin[2*(i-144)+1]**2 for i in range(s0, s1))
    return 20.0*math.log10(max(num/den, 1e-12)) if den > 1e-14 else float("nan")

print("SNR:", oracle.compare_f32(ref, prd)["snr_db"])
for b in range(848, 857):
    gr, gp = gdb(ref, b), gdb(prd, b)
    print(f"  b={b:4d} (s={b*256:6d}): G_ref={gr:8.5f}  G_prd={gp:8.5f}  dG={gp-gr:+8.5f}")
