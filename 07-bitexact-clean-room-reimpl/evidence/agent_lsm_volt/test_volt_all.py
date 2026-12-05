import array
import json
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

# Load CustomCurve_0..16 from AID37_general
params = oracle.get_box_params_by_name("AID37_general", "AUVolumeTaper")
curve_db = [params[f"CustomCurve_{i}"] for i in range(17)]
print("Loaded CustomCurve_0..16:", [round(x, 4) for x in curve_db[:5]], "...")

def eval_curve_gain_f32(mvsc):
    v = f32(mvsc)
    scaled = v * 16.0
    idx = min(max(int(math.floor(scaled)), 0), 15)
    frac = scaled - idx
    db_f64 = curve_db[idx] + frac * (curve_db[idx + 1] - curve_db[idx])
    return f32(libm.pow(10.0, db_f64 / 20.0))

def eval_pregain_f32(pg):
    if pg == 0.0:
        return f32(1.0)
    return libm.expf(f32(pg * math.log(10.0) / 20.0))

# Exact C-equivalent fmaf helper using ctypes or math.fma (Python 3.13 has math.fma? Let's check!)
import ctypes
_libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_libm.fmaf.restype = ctypes.c_float
fmaf = _libm.fmaf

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

# 1. Test mvsc=1.0, 0.5, 0.25, 0.37, 0.75 on ones across bs = 1, 2, 3, 4, 5, 7, 8, 9, 16, 512!
print("\n=== Test 1: AUVolumeTaper on ones (all mvsc & bs) ===")
ones = array.array("f", [1.0] * (512 * 2))
for v in [0.25, 0.37, 0.5, 0.75, 1.0]:
    g = eval_curve_gain_f32(v)
    all_ok = True
    for bs in [1, 2, 3, 4, 5, 7, 8, 9, 16, 512]:
        ref = oracle.run_box("AUVolumeTaper", ones, in_ch=2, mvsc=v, block_size=bs)[0::2]
        # Block 0 smoothed, Block 1+ constant g!
        z1 = f32(r * g)
        g0, z1 = smooth_block_3tier([g] * bs, z1, b, r, H, C1)
        pred = array.array("f", list(g0) + [g] * (512 - bs))
        res = oracle.compare_f32(ref, pred)
        if not res["exact"]:
            all_ok = False
            print(f"  mvsc={v} bs={bs}: {oracle.fmt_cmp('DIFF', res)}")
    if all_ok:
        print(f"  mvsc={v}: ALL bs in [1,2,3,4,5,7,8,9,16,512] -> 0/512 diffs (0 ULP BYTE-EXACT!)")

# 2. Test PreGain = -6.0 across bs = 1, 2, 3, 4, 5, 7, 8, 16, 512 on ones (2048 frames!)
print("\n=== Test 2: AUVolumeTaper PreGain=-6.0 (bs=1,2,3,4,5,7,8,16,512) ===")
ones2 = array.array("f", [1.0] * (1024 * 2))
g_start = f32(1.0)
g_end = eval_pregain_f32(-6.0)
for bs in [1, 2, 3, 4, 5, 7, 8, 16, 512]:
    ref = oracle.run_box("AUVolumeTaper", ones2, in_ch=2, mvsc=1.0, block_size=bs,
                         overrides=[("AUVolumeTaper", 5, -6.0)])[0::2]
    z1 = f32(r * g_start)
    pred = array.array("f")
    pos = 0
    blk = 0
    while pos < 1024:
        n = min(bs, 1024 - pos)
        if blk == 0 and n > 1:
            # vDSP_vgen(g_start, g_end, n)
            step = f32((g_end - g_start) / f32(n - 1))
            ramp = [f32(g_start + f32(i) * step) for i in range(n - 1)] + [g_end]
        else:
            ramp = [g_end] * n
        y_blk, z1 = smooth_block_3tier(ramp, z1, b, r, H, C1)
        pred.extend(y_blk)
        pos += n
        blk += 1
    res = oracle.compare_f32(ref, pred)
    print(f"  PreGain=-6 bs={bs:3d}: {oracle.fmt_cmp('res', res)}")
