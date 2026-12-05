"""p302_portable.py: Verify ZERO-Accelerate portability of Stage 01 (01_Norm) against Half-2 primitives/.

Compiles a portable scratch copy of stage01_norm.c that:
  - Has ZERO #include <Accelerate/Accelerate.h> and ZERO -framework Accelerate linkage
  - Replaces vDSP_biquadm_* with Half-2 primitives/vdsp_biquadm.{h,c} (cr_vDSP_biquadm_*)
  - Replaces expf / log10f with Half-2 primitives/apple_libm.{h,c} (cr_expf / cr_log10f)
  - Verifies literal 0 / N (0 ULP, memcmp == 0) bit-for-bit parity against native Accelerate
    stages/libstage01.dylib across ALL 5 real tracks at BOTH bs=512 and bs=256, plus quiet DC
    (bs=1..512) and all 13 static B-spline knots!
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

ROOT = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl")
PRIM = ROOT / "primitives"
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SRC_C = (ROOT / "stages/stage01_norm.c").read_text()

# Create portable C source with ZERO Accelerate dependency
portable_c = (
    SRC_C
    .replace("#include <Accelerate/Accelerate.h>",
             '#include "vdsp_biquadm.h"\n#include "apple_libm.h"')
    .replace("vDSP_biquadm_Setup", "cr_vDSP_biquadm_Setup")
    .replace("vDSP_biquadm_CreateSetup", "cr_vDSP_biquadm_CreateSetup")
    .replace("vDSP_biquadm_DestroySetup", "cr_vDSP_biquadm_DestroySetup")
    .replace("vDSP_biquadm_ResetState", "cr_vDSP_biquadm_ResetState")
    .replace("vDSP_biquadm(", "cr_vDSP_biquadm(")
    .replace("expf(", "cr_expf(")
    .replace("log10f(", "cr_log10f(")
)
assert "#include <Accelerate" not in portable_c

cpath = SCRATCH / "stage01_norm_portable.c"
dpath = SCRATCH / "libstage01_portable.dylib"
cpath.write_text(portable_c)

cmd = [
    "clang", "-Wall", "-Wextra", "-O2", "-fPIC", "-shared",
    f"-I{PRIM}",
    str(cpath),
    str(PRIM / "vdsp_biquadm.c"),
    str(PRIM / "apple_libm.c"),
    "-lm",
    "-o", str(dpath),
]
print("Compiling zero-Accelerate portable build (NO -framework Accelerate):")
print(" ", " ".join(cmd))
res_cc = subprocess.run(cmd, capture_output=True, text=True)
if res_cc.returncode != 0:
    print("COMPILE FAILED:\n", res_cc.stderr)
    sys.exit(1)
print(f"Compile OK (warnings: {len(res_cc.stderr.strip().splitlines())})")
if res_cc.stderr.strip():
    print(res_cc.stderr)

# Confirm otool/linkage is NOT needed — we already compiled WITHOUT -framework Accelerate!
lib = ctypes.CDLL(str(dpath))
lib.norm_create.restype = ctypes.c_void_p
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_int]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
lib.norm_destroy.argtypes = [ctypes.c_void_p]

def run_portable(xin, p28=-18.0, bs=512):
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    out = array.array("f", [0.0] * len(xin))
    lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, bs)
    lib.norm_destroy(st)
    return out

all_zero = True
print("\n=== 1. Quiet DC across bs = 1, 4, 8, 16, 64, 256, 512 (Portable vs Native Accelerate) ===")
x_dc = array.array("f", [1.0 / 65536.0] * (2 * 512))
for bs in (1, 4, 8, 16, 64, 256, 512):
    nat = Stage01Norm.from_introspect("Norm").process_interleaved(x_dc, 2, bs)
    prt = run_portable(x_dc, -18.0, bs)
    r = oracle.compare_f32(nat, prt)
    if r["diffs"] != 0: all_zero = False
    print("  " + oracle.fmt_cmp(f"quiet DC bs={bs:3d}", r))

print("\n=== 2. Static curve 13 knots (-40..0 dB, Portable vs Native Accelerate) ===")
for L in (-40, -34, -30, -29, -28, -24, -20, -18, -14, -12, -10, -6, 0):
    nat = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, 512)
    prt = run_portable(x_dc, float(L), 512)
    r = oracle.compare_f32(nat, prt)
    if r["diffs"] != 0: all_zero = False
    if r["diffs"] != 0 or L in (-40, -29, -18, -12, 0):
        print("  " + oracle.fmt_cmp(f"knot L={L:3d}", r))

print("\n=== 3. ALL 5 REAL TRACKS at bs=512 AND bs=256 (Portable vs Native Accelerate) ===")
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for bs in (512, 256):
    print(f"--- bs={bs} ---")
    for clip in clips:
        xin = oracle.read_f32(oracle.CAPTURES_DIR / f"{clip}_v100_Poff/00_in.f32")
        nat = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, bs)
        prt = run_portable(xin, -18.0, bs)
        r = oracle.compare_f32(nat, prt)
        if r["diffs"] != 0: all_zero = False
        print("  " + oracle.fmt_cmp(f"{clip:16s}", r))

print(f"\nZERO-ACCELERATE PORTABILITY VERDICT: {'100% BIT-EXACT (0 ULP / memcmp == 0)' if all_zero else 'DIFFS FOUND'}")
