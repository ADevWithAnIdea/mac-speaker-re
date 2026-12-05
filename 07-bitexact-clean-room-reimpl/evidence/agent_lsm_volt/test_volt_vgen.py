import array
import ctypes
import math
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_lsm_volt")

# Write tiny C helper with vDSP_vgen and 3-tier 1-pole smoother
c_src = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#pragma STDC FP_CONTRACT OFF

void run_vdsp_vgen(float a, float b, float *out, size_t n) {
    vDSP_vgen(&a, &b, out, 1, n);
}

void run_vdsp_vramp(float a, float step, float *out, size_t n) {
    vDSP_vramp(&a, &step, out, 1, n);
}
"""
(SCRATCH / "vgen_helper.c").write_text(c_src)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "vgen_helper.c"),
                "-framework", "Accelerate", "-o", str(SCRATCH / "libvgen.dylib")], check=True)
vgen_lib = ctypes.CDLL(str(SCRATCH / "libvgen.dylib"))
vgen_lib.run_vdsp_vgen.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
vgen_lib.run_vdsp_vramp.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

_libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_libm.fmaf.restype = ctypes.c_float
fmaf = _libm.fmaf

def vdsp_vgen(a, b, n):
    out = array.array("f", [0.0]) * n
    ptr = (ctypes.c_float * n).from_buffer(out)
    vgen_lib.run_vdsp_vgen(a, b, ptr, n)
    return out

def build_tables_1pole(b, r):
    b0 = b
    a1 = f32(-r)
    hd = [0.0] * 8
    C1d = [0.0] * 8
    z1d = 0.0
    for i in range(8):
        xi = 1.0 if i == 0 else 0.0
        out = float(b0) * xi + z1d
        z1d = -float(a1) * out
        hd[i] = out
    C1d[0] = 1.0
    C1d[1] = -float(a1)
    for i in range(2, 8):
        C1d[i] = -float(a1) * C1d[i - 1]
    return [f32(v) for v in hd], [f32(v) for v in C1d]

def smooth_block_3tier(ramp, z1, b, r, H, C1):
    n = len(ramp)
    y = array.array("f", [0.0]) * n
    i = 0
    while i + 8 <= n:
        x0, x1, x2, x3, x4, x5, x6, x7 = ramp[i:i+8]
        xs = (x0, x1, x2, x3, x4, x5, x6, x7)
        for k in range(4):
            acc = f32(H[k] * x0)
            for j in range(1, k + 1):
                acc = fmaf(H[k - j], xs[j], acc)
            acc = fmaf(C1[k], z1, acc)
            y[i + k] = acc
        for k in range(4, 8):
            A = f32(H[k] * x0)
            A = fmaf(H[k - 1], x1, A)
            A = fmaf(H[k - 2], x2, A)
            A = fmaf(H[k - 3], x3, A)
            A = fmaf(C1[k], z1, A)
            B = f32(H[k - 4] * x4)
            if k >= 5: B = fmaf(H[k - 5], x5, B)
            if k >= 6: B = fmaf(H[k - 6], x6, B)
            if k >= 7: B = fmaf(H[k - 7], x7, B)
            y[i + k] = f32(A + B)
        z1 = f32(r * y[i + 7])
        i += 8
    while i + 4 <= n:
        x0, x1, x2, x3 = ramp[i:i+4]
        xs = (x0, x1, x2, x3)
        for k in range(4):
            acc = f32(H[k] * x0)
            for j in range(1, k + 1):
                acc = fmaf(H[k - j], xs[j], acc)
            acc = fmaf(C1[k], z1, acc)
            y[i + k] = acc
        z1 = f32(r * y[i + 3])
        i += 4
    while i < n:
        out = fmaf(b, ramp[i], z1)
        z1 = f32(r * out)
        y[i] = out
        i += 1
    return y, z1

r = libm.expf(f32(-1.0 / 80.0))
b = f32(1.0 - r)
H, C1 = build_tables_1pole(b, r)

ones2 = array.array("f", [1.0] * (1024 * 2))
g_start = f32(1.0)
g_end = libm.expf(f32(-6.0 * math.log(10.0) / 20.0))

print("=== Test PreGain=-6.0 with vDSP_vgen on Block 0 and inspect snap-to-target ===")
for bs in [1, 2, 3, 4, 5, 7, 8, 16, 512]:
    ref = oracle.run_box("AUVolumeTaper", ones2, in_ch=2, mvsc=1.0, block_size=bs,
                         overrides=[("AUVolumeTaper", 5, -6.0)])[0::2]
    # Check Block 0 ONLY first!
    z1 = f32(r * g_start)
    if bs == 1:
        ramp0 = [g_start]
    else:
        ramp0 = list(vdsp_vgen(g_start, g_end, bs))
    y0, z1 = smooth_block_3tier(ramp0, z1, b, r, H, C1)
    res0 = oracle.compare_f32(ref[:bs], y0)
    # Find where ref snaps to exact g_end!
    u_end = struct.unpack("I", struct.pack("f", g_end))[0]
    snap_idx = next((i for i, v in enumerate(ref) if struct.unpack("I", struct.pack("f", v))[0] == u_end), -1)
    # Compute y[snap_idx - 1] - g_end
    diff_before = ref[snap_idx - 1] - g_end if snap_idx > 0 else 0.0
    print(f"  bs={bs:3d}: Block0={oracle.fmt_cmp('', res0):40s} | snap_idx={snap_idx:4d} (blk {snap_idx//bs:3d}), ref[snap-1]-g_end={diff_before:.6e}")
