import array
import ctypes
import math
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")

C_SRC = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

void run_bqm_c2(const double *sos5, int n_sec, const float *x, float *y, size_t n, size_t bs) {
    double *c2 = (double *)malloc((size_t)(n_sec * 10) * sizeof(double));
    for (int s = 0; s < n_sec; s++) {
        for (int ch = 0; ch < 2; ch++) {
            for (int k = 0; k < 5; k++) c2[s * 10 + ch * 5 + k] = sos5[s * 5 + k];
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c2, (vDSP_Length)n_sec, 2);
    float *y2 = (float *)malloc(n * sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        const float *ins[2] = { x + pos, x + pos };
        float *outs[2] = { y + pos, y2 + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    vDSP_biquadm_DestroySetup(setup);
    free(y2);
    free(c2);
}

void run_bq_single(const double *sos5, int n_sec, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(sos5, (vDSP_Length)n_sec);
    float *delay = (float *)calloc((size_t)(2 * n_sec + 2), sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        vDSP_biquad(setup, delay, x + pos, 1, y + pos, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    vDSP_biquad_DestroySetup(setup);
    free(delay);
}

// Test DF-II / TDF-II with double state / TDF-II with non-FMA / etc.
void run_tdf2_subnorm_modes(const float *sos5, int n_sec, const float *x, float *y, size_t n, int mode) {
    float *bufA = (float *)malloc(n * sizeof(float));
    float *bufB = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) bufA[i] = x[i];
    const float *in = bufA;
    float *out = bufB;
    for (int s = 0; s < n_sec; s++) {
        float b0 = sos5[5*s+0], b1 = sos5[5*s+1], b2 = sos5[5*s+2], a1 = sos5[5*s+3], a2 = sos5[5*s+4];
        if (mode == 0) {
            // Standard f32 TDF-II with FMA
            float z1 = 0, z2 = 0;
            for (size_t i = 0; i < n; i++) {
                float xi = in[i];
                float o = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, o, fmaf(b1, xi, z2));
                z2 = fmaf(b2, xi, -a2 * o);
                out[i] = o;
            }
        } else if (mode == 1) {
            // Double z1, z2 state, f32 output
            double z1 = 0, z2 = 0;
            for (size_t i = 0; i < n; i++) {
                double xi = (double)in[i];
                float o = (float)((double)b0 * xi + z1);
                z1 = (double)b1 * xi - (double)a1 * (double)o + z2;
                z2 = (double)b2 * xi - (double)a2 * (double)o;
                out[i] = o;
            }
        } else if (mode == 2) {
            // Flush subnormal inputs/outputs only when |v| < FLT_MIN -> NO, test FTZ ONLY on z2!
            float z1 = 0, z2 = 0;
            for (size_t i = 0; i < n; i++) {
                float xi = in[i];
                float o = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, o, fmaf(b1, xi, z2));
                z2 = fmaf(-a2, o, b2 * xi);
                out[i] = o;
            }
        }
        const float *tmp = in; in = out; out = (float *)tmp;
    }
    for (size_t i = 0; i < n; i++) y[i] = in[i];
    free(bufA); free(bufB);
}
"""

cf = SCRATCH / "subnorm_test.c"; sf = SCRATCH / "libsubnorm_test.dylib"
cf.write_text(C_SRC)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(cf), "-framework", "Accelerate", "-lm", "-o", str(sf)], check=True)
lib = ctypes.CDLL(str(sf))
_fp = ctypes.POINTER(ctypes.c_float); _dp = ctypes.POINTER(ctypes.c_double)
lib.run_bqm_c2.argtypes = [_dp, ctypes.c_int, _fp, _fp, ctypes.c_size_t, ctypes.c_size_t]
lib.run_bq_single.argtypes = [_dp, ctypes.c_int, _fp, _fp, ctypes.c_size_t, ctypes.c_size_t]
lib.run_tdf2_subnorm_modes.argtypes = [_fp, ctypes.c_int, _fp, _fp, ctypes.c_size_t, ctypes.c_int]


def run_fn(fn, sos, x, bs, is_f64=True):
    n = len(x)
    out = array.array("f", [0.0] * n)
    flat = [float(f32(v)) for s in sos for v in s]
    if is_f64:
        c = (ctypes.c_double * len(flat))(*flat)
        fn(c, len(sos), (ctypes.c_float * n).from_buffer(x), (ctypes.c_float * n).from_buffer(out), n, bs)
    else:
        c = (ctypes.c_float * len(flat))(*flat)
        fn(c, len(sos), (ctypes.c_float * n).from_buffer(x), (ctypes.c_float * n).from_buffer(out), n, bs)
    return out


def main():
    N = 40
    x = array.array("f", [0.0] * (2 * N)); x[0] = 1e-35; x[1] = 1e-35
    ov = [("VirtBass",1,2.0),("VirtBass",2,230.0),("VirtBass",3,4.0)]
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=ov), 2)[0]
    mono = array.array("f", [0.0] * N); mono[0] = f32(1e-35)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ai48 = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    for nm, fn, bs, is64 in [
        ("vDSP_biquadm(C=2) bs=1", lib.run_bqm_c2, 1, True),
        ("vDSP_biquad(1ch)  bs=1", lib.run_bq_single, 1, True),
        ("tdf2 f32 FMA",           lib.run_tdf2_subnorm_modes, 0, False),
        ("tdf2 f64 state",         lib.run_tdf2_subnorm_modes, 1, False),
    ]:
        yl = run_fn(fn, lp4, mono, bs, is64)
        up = array.array("f", [yl[i] if i % 6 == 0 else 0.0 for i in range(N)])
        ya = run_fn(fn, ai48, up, bs, is64)
        print(f"  {nm:26s}: {oracle.fmt_cmp('', oracle.compare_f32(ora, ya))}")

    # ALSO test vDSP_biquadm(C=2) on bass_sines[:120k] Mon=2 @ bs=512!!
    print("\n=== TEST vDSP_biquadm(C=2) on bass_sines[:120k] Mon=2 (bs=512 AND bs=1)!! ===")
    xin = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:240000]
    Nb = len(xin) // 2
    monob = array.array("f", [f32(0.5 * f32(xin[2*i] + xin[2*i+1])) for i in range(Nb)])
    lp8 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    for bs in [1, 512]:
        ob = oracle.deinterleave(oracle.run_box("VirtBass", xin, block_size=bs, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
        yl = run_fn(lib.run_bqm_c2, lp8, monob, bs, True)
        up = array.array("f", [yl[i] if i % 6 == 0 else 0.0 for i in range(Nb)])
        ya = run_fn(lib.run_bqm_c2, ai48, up, bs, True)
        print(f"  vDSP_biquadm(C=2) bs={bs:3d}: {oracle.fmt_cmp('', oracle.compare_f32(ob, ya))}")


if __name__ == "__main__":
    main()
