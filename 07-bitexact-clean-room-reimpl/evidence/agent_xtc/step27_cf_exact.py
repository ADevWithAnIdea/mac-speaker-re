"""Step 27: Pin down the exact crossfade ramp (vDSP_vramp vs vDSP_vgen vs bs=256 vs bs=512) and test full 0..20479 XTC!"""
import array
import ctypes
import math
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

# 1. Check if g(t) at t=4608, 4799, 4800 is IDENTICAL for bs=512, bs=256, bs=64!
rng = random.Random(42)
M = 5632
x_noise = array.array("f", [0.0]) * (M * 2)
for i in range(M):
    v = rng.uniform(-1.0, 1.0)
    x_noise[i * 2] = v
    x_noise[i * 2 + 1] = -v

x_pad = array.array("f", [0.0]) * (10240 * 2) + x_noise
def_ov = [
    ("XTC", 4, 10000.0), ("XTC", 5, 4.0), ("XTC", 6, 900.0), ("XTC", 7, 2.0),
    ("XTC", 13, 1.0), ("XTC", 14, 50.0), ("XTC", 18, 75.0), ("XTC", 20, 75.0),
]

for bs in [512, 256, 64]:
    y_cf, _ = oracle.deinterleave(oracle.run_box("XTC", x_noise, in_ch=2, block_size=bs), 2)
    y_new, _ = oracle.deinterleave(oracle.run_box("XTC", x_pad, in_ch=2, block_size=bs), 2)
    y_old, _ = oracle.deinterleave(oracle.run_box("XTC", x_pad, in_ch=2, block_size=bs, overrides=def_ov), 2)
    y_new = y_new[10240:]
    y_old = y_old[10240:]
    print(f"\n=== Crossfade g(t) for bs={bs} ===")
    for t in [511, 512, 1023, 1024, 2401, 4607, 4608, 4798, 4799, 4800, 4801]:
        g = (y_cf[t] - y_old[t]) / (y_new[t] - y_old[t])
        print(f"  t={t:4d}: g={g:.9f}  err={g - min(1.0, t/4800.0):+.3e}")
    # Also test exact blend formulas on 0..4800 using Oracle's own y_old and y_new!
    # Check: (1 - g)*y_old + g*y_new vs y_old + g*(y_new - y_old) using vDSP_vramp vs vDSP_vgen!
    if bs == 512:
        # Save y_cf, y_old, y_new for C exact-ULP crossfade test!
        oracle.write_f32(SCRATCH / "cf_ycf.f32", y_cf)
        oracle.write_f32(SCRATCH / "cf_yold.f32", y_old)
        oracle.write_f32(SCRATCH / "cf_ynew.f32", y_new)

# Test C crossfade formulas (vDSP_vramp, vDSP_vgen, vDSP_vintb, vDSP_vrampmul, scalar, etc.) on cf_ycf/cf_yold/cf_ynew!
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void cmp(const char *name, const float *ref, const float *pred, int n) {
    int diffs = 0, max_ulp = 0;
    float mx = 0;
    int first_i = -1;
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &pred[i], 4);
        if (ua != ub) {
            diffs++;
            if (first_i < 0) first_i = i;
            if ((ua >> 31) == (ub >> 31)) {
                int u = abs((int)ua - (int)ub);
                if (u > max_ulp) max_ulp = u;
            }
            float d = fabsf(ref[i] - pred[i]); if (d > mx) mx = d;
        }
    }
    printf("  %-42s diffs=%4d/%d max_ulp=%4d max_abs=%.3e first=%d\n", name, diffs, n, max_ulp, mx, first_i);
}

void test_cf_blend(const float *ycf, const float *yold, const float *ynew) {
    float ramp_up[4801], ramp_dn[4801], pred[4801], t1[4801], t2[4801];
    float z = 0.0f, one = 1.0f, step = 1.0f / 4800.0f, mstep = -1.0f / 4800.0f;

    /* 1. vDSP_vramp(0, 1/4800, 4801) and (1-g)*yold + g*ynew */
    vDSP_vramp(&z, &step, ramp_up, 1, 4801);
    for (int i = 0; i < 4801; i++) ramp_dn[i] = 1.0f - ramp_up[i];
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 4801);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 4801);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4801);
    cmp("1. vramp(4801) (1-g)*old + g*new", ycf, pred, 4800);

    /* 2. vDSP_vramp(0, 1/4800) + vDSP_vramp(1, -1/4800) */
    vDSP_vramp(&one, &mstep, ramp_dn, 1, 4801);
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 4801);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 4801);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4801);
    cmp("2. vramp_up + vramp_dn", ycf, pred, 4800);

    /* 3. vDSP_vgen(0, 1, 4801) */
    vDSP_vgen(&z, &one, ramp_up, 1, 4801);
    vDSP_vgen(&one, &z, ramp_dn, 1, 4801);
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 4801);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 4801);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4801);
    cmp("3. vgen(4801) up + dn", ycf, pred, 4800);

    /* 4. vDSP_vramp(0, 1/4800, 4801) + vDSP_vma(ynew, ramp_up, t1) */
    for (int i = 0; i < 4801; i++) ramp_dn[i] = 1.0f - ramp_up[i];
    vDSP_vramp(&z, &step, ramp_up, 1, 4801);
    for (int i = 0; i < 4801; i++) ramp_dn[i] = 1.0f - ramp_up[i];
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 4801);
    vDSP_vma(ynew, 1, ramp_up, 1, t1, 1, pred, 1, 4801);
    cmp("4. vramp(4801) vma(new, g, old*(1-g))", ycf, pred, 4800);

    /* 5. Block-wise vDSP_vrampmul(ynew, &gu, &step) + vDSP_vrampmul(yold, &gd, &mstep) */
    float gu = 0.0f, gd = 1.0f;
    for (int pos = 0; pos < 4800; pos += 512) {
        int n = (4800 - pos) < 512 ? (4800 - pos) : 512;
        vDSP_vrampmul(yold + pos, 1, &gd, &mstep, t1 + pos, 1, n);
        vDSP_vrampmul(ynew + pos, 1, &gu, &step, t2 + pos, 1, n);
        vDSP_vadd(t1 + pos, 1, t2 + pos, 1, pred + pos, 1, n);
    }
    cmp("5. block vrampmul(old)+vrampmul(new)", ycf, pred, 4800);

    /* 6. Single-call vDSP_vrampmul(4800) */
    gu = 0.0f; gd = 1.0f;
    vDSP_vrampmul(yold, 1, &gd, &mstep, t1, 1, 4800);
    vDSP_vrampmul(ynew, 1, &gu, &step, t2, 1, 4800);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4800);
    cmp("6. single vrampmul(4800)", ycf, pred, 4800);

    /* 7. Exact float64 linear interpolation (1 - t/4800)*old + (t/4800)*new */
    for (int i = 0; i < 4800; i++) {
        double g = (double)i / 4800.0;
        pred[i] = (float)((1.0 - g) * (double)yold[i] + g * (double)ynew[i]);
    }
    cmp("7. f64 (1 - t/4800)*old + (t/4800)*new", ycf, pred, 4800);

    /* 8. f32 g = (float)i / 4800.0f */
    for (int i = 0; i < 4800; i++) {
        float g = (float)i / 4800.0f;
        pred[i] = (1.0f - g) * yold[i] + g * ynew[i];
    }
    cmp("8. f32 (i/4800.0f) linear", ycf, pred, 4800);

    /* 9. Block-wise vDSP_vramp(4801) where ramp_up[4800] -> test ONLY 0..511 (block 0) where there is NO drift! */
    printf("\n--- Block 0 ONLY (0..511) ---\n");
    vDSP_vramp(&z, &step, ramp_up, 1, 512);
    for (int i = 0; i < 512; i++) ramp_dn[i] = 1.0f - ramp_up[i];
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 512);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 512);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 512);
    cmp("blk0 vramp (1-g)*old + g*new", ycf, pred, 512);

    vDSP_vramp(&one, &mstep, ramp_dn, 1, 512);
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 512);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 512);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 512);
    cmp("blk0 vramp_up + vramp_dn", ycf, pred, 512);

    for (int i = 0; i < 512; i++) {
        float g = ramp_up[i];
        pred[i] = yold[i] + g * (ynew[i] - yold[i]);
    }
    cmp("blk0 old + g*(new - old)", ycf, pred, 512);

    fflush(stdout);
}
"""
(SCRATCH / "step27_cf.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step27_cf.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep27.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep27.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_cf_blend.argtypes = [_fp, _fp, _fp]

ycf = oracle.read_f32(SCRATCH / "cf_ycf.f32")
yold = oracle.read_f32(SCRATCH / "cf_yold.f32")
ynew = oracle.read_f32(SCRATCH / "cf_ynew.f32")
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
print("\n=== Testing exact crossfade blend formulas (using Oracle's own y_old, y_new) ===")
lib.test_cf_blend(ptr(ycf), ptr(yold), ptr(ynew))
