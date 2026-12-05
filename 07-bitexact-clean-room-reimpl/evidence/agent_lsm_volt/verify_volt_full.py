import array
import ctypes
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm, vsmul

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_lsm_volt")
vgen_lib = ctypes.CDLL(str(SCRATCH / "libvgen.dylib"))
vgen_lib.run_vdsp_vgen.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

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

# 1. Verify PreGain = -6.0 across ALL bs = 1, 2, 3, 4, 5, 7, 8, 16, 512 on 2048 frames!
print("=== 1) Full 2048-frame PreGain=-6.0 across bs=1..512 ===")
ones2 = array.array("f", [1.0] * (2048 * 2))
g_start = f32(1.0)
g_end = libm.expf(f32(-6.0 * math.log(10.0) / 20.0))
for bs in [1, 2, 3, 4, 5, 7, 8, 16, 512]:
    ref = oracle.run_box("AUVolumeTaper", ones2, in_ch=2, mvsc=1.0, block_size=bs,
                         overrides=[("AUVolumeTaper", 5, -6.0)])[0::2]
    z1 = f32(r * g_start)
    y_last = g_start
    g_cur = g_start
    pred = array.array("f")
    pos = 0
    blk = 0
    while pos < 2048:
        n = min(bs, 2048 - pos)
        # Check if still smoothing: block 0 OR g_cur != g_end OR |20*log10(y_last / g_end)| >= 0.01
        if blk == 0 or g_cur != g_end or abs(20.0 * math.log10(y_last / g_end)) >= 0.01:
            if n == 1:
                ramp = [g_cur]
            elif g_cur == g_end:
                ramp = [g_end] * n
            else:
                ramp = list(vdsp_vgen(g_cur, g_end, n))
            g_cur = g_end
            y_blk, z1 = smooth_block_3tier(ramp, z1, b, r, H, C1)
            y_last = y_blk[-1]
            pred.extend(y_blk)
        else:
            pred.extend([g_end] * n)
        pos += n
        blk += 1
    res = oracle.compare_f32(ref, pred)
    print(f"  PreGain=-6 bs={bs:3d}: {oracle.fmt_cmp('2048f', res)}")

# 2. Verify FULL system_sounds (613,134 frames x 2 ch = 1,226,268 floats!) across mvsc = 0.25, 0.37, 0.5, 0.75, 1.0!
print("\n=== 2) FULL system_sounds (1,226,268 floats) for mvsc = 0.25, 0.37, 0.5, 0.75, 1.0 ===")
params = oracle.get_box_params_by_name("AID37_general", "AUVolumeTaper")
curve_db = [params[f"CustomCurve_{i}"] for i in range(17)]
in_sys = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32")
half1 = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc")

for v in [0.25, 0.37, 0.5, 0.75, 1.0]:
    ref = oracle.read_f32(half1 / f"volt_{v}.f32")
    vf = f32(v)
    scaled = vf * 16.0
    idx = min(max(int(math.floor(scaled)), 0), 15)
    frac = scaled - idx
    db_f64 = curve_db[idx] + frac * (curve_db[idx + 1] - curve_db[idx])
    g = f32(libm.pow(10.0, db_f64 / 20.0))

    # Block 0 (512 frames): smoothed gain; Block 1+: vsmul(sl, g)
    z1 = f32(r * g)
    g0, z1 = smooth_block_3tier([g] * 512, z1, b, r, H, C1)
    pred = array.array("f", [0.0]) * len(in_sys)
    for k in range(512):
        gk = g0[k]
        pred[2 * k] = f32(in_sys[2 * k] * gk)
        pred[2 * k + 1] = f32(in_sys[2 * k + 1] * gk)
    pred[1024:] = vsmul(in_sys[1024:], g)
    res = oracle.compare_f32(ref, pred)
    print(f"  mvsc={v:4.2f}: {oracle.fmt_cmp('system_sounds', res)}")
