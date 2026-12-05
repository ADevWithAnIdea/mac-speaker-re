import array
import ctypes
import math
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Fast scalar TDF-II (exact bs=1 vDSP_biquadm) for 4 sections
static void run_bs1_4sec(const float *sos20, const float *x, float *y, int n) {
    float buf0[2048], buf1[2048];
    const float *src = x;
    for (int s = 0; s < 4; s++) {
        float *dst = (s == 3) ? y : ((s & 1) ? buf1 : buf0);
        float b0 = sos20[s*5+0], b1 = sos20[s*5+1], b2 = sos20[s*5+2];
        float a1 = sos20[s*5+3], a2 = sos20[s*5+4];
        float z1 = 0.0f, z2 = 0.0f;
        for (int i = 0; i < n; i++) {
            float xi = src[i];
            float yi = fmaf(b0, xi, z1);
            z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
            z2 = fmaf(-a2, yi, b2 * xi);
            dst[i] = yi;
        }
        src = dst;
    }
}

// 4D grid search over (d_g, d_b1_s1, d_b1_s2, d_b1_s3) in [-r, +r]^4
// Returns best MSE and exact match count on N samples!
void grid_4d_bs1(
    const float *base_sos20, // ordered as [secA, secB, secC, secD]
    int idx_s0, int idx_s1, int idx_s2, int idx_s3,
    int post6,
    const float *up, const float *ora, int n,
    int r_g, int r_b,
    double *out_best_snr, int *out_best_exact, int *out_best_d // [4]
) {
    double sig_e = 0.0;
    for (int i = 0; i < n; i++) sig_e += (double)ora[i] * (double)ora[i];

    double best_err = 1e300;
    int best_ex = -1;
    int bd[4] = {0, 0, 0, 0};

    float sos[20];
    float y[2048];
    uint32_t u_g  = f2u(base_sos20[idx_s0 * 5 + 0]);
    uint32_t u_b1 = f2u(base_sos20[idx_s1 * 5 + 1]);
    uint32_t u_b2 = f2u(base_sos20[idx_s2 * 5 + 1]);
    uint32_t u_b3 = f2u(base_sos20[idx_s3 * 5 + 1]);

    for (int dg = -r_g; dg <= r_g; dg++) {
        for (int d1 = -r_b; d1 <= r_b; d1++) {
            for (int d2 = -r_b; d2 <= r_b; d2++) {
                for (int d3 = -r_b; d3 <= r_b; d3++) {
                    memcpy(sos, base_sos20, sizeof(sos));
                    float g = u2f(u_g + (uint32_t)dg);
                    sos[idx_s0 * 5 + 0] = g;
                    sos[idx_s0 * 5 + 1] = g;
                    sos[idx_s1 * 5 + 1] = u2f(u_b1 + (uint32_t)d1);
                    sos[idx_s2 * 5 + 1] = u2f(u_b2 + (uint32_t)d2);
                    sos[idx_s3 * 5 + 1] = u2f(u_b3 + (uint32_t)d3);

                    run_bs1_4sec(sos, up, y, n);
                    if (post6) {
                        for (int i = 0; i < n; i++) y[i] *= 6.0f;
                    }
                    double err = 0.0;
                    int ex = 0;
                    for (int i = 0; i < n; i++) {
                        double d = (double)y[i] - (double)ora[i];
                        err += d * d;
                        if (f2u(y[i]) == f2u(ora[i])) ex++;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_ex = ex;
                        bd[0] = dg; bd[1] = d1; bd[2] = d2; bd[3] = d3;
                    }
                }
            }
        }
    }
    *out_best_snr = (best_err == 0.0) ? 999.0 : 10.0 * log10(sig_e / best_err);
    *out_best_exact = best_ex;
    for (int k = 0; k < 4; k++) out_best_d[k] = bd[k];
}
"""

cf = SCRATCH / "hai_4d_grid.c"
sf = SCRATCH / "libhai_4d_grid.dylib"
cf.write_text(C_SRC)
subprocess.run(["clang", "-O3", "-ffp-contract=off", "-fPIC", "-shared", str(cf), "-framework", "Accelerate", "-lm", "-o", str(sf)], check=True)
lib = ctypes.CDLL(str(sf))
_f32p = ctypes.POINTER(ctypes.c_float)
lib.grid_4d_bs1.argtypes = [
    _f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, _f32p, _f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
]

lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
lib_v.run_vdsp_biquadm1.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    # 1. Quick check: dm counts at fc=230 for pre6/post6/fold6/unity_DC/eq_g!
    print("=== 1. Compare dm counts at fc=230.0 Hz (a = 1.0 + k*2^-23, k=0..128) ===")
    lp4_230 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    b0_230 = lp4_230[0][0]
    base_a = f32_to_hex(1.0)
    amps = [hex_to_f32(base_a + k) for k in range(129)]
    yl0s = [f32(f32(a * b0_230) * b0_230) for a in amps]
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    u = [f32(s[0]) for s in sd]
    eq = f32(g_tot ** 0.25)
    for nm, seq in [
        ("pre6 + on_s0 (e5)",      [f32(6.0), hex_to_f32(0x37ace4e5)]),
        ("post6 + on_s0 (e5)",     [hex_to_f32(0x37ace4e5), f32(6.0)]),
        ("fold6 (abac)",           [hex_to_f32(0x3901abac)]),
        ("pre6 + unity_DC (2310)", [f32(6.0), u[2], u[3], u[1], u[0]]),
        ("post6 + unity_DC",       [u[2], u[3], u[1], u[0], f32(6.0)]),
        ("pre6 + eq_g",            [f32(6.0), eq, eq, eq, eq]),
    ]:
        hm = []
        for y in yl0s:
            v = y
            for c in seq: v = f32(v * c)
            hm.append(f32_to_hex(v))
        dm = np.diff(np.array(hm, dtype=np.int64))
        print(f"  {nm:24s}: cnts={ {int(k): int(np.sum(dm==k)) for k in sorted(set(dm))} }")
    print("  ORACLE (fc=230)         : cnts={0: 12, 1: 56, 2: 27, 3: 27, 4: 6}")

    # 2. 4D grid search over (d_g, d_b1_s1, d_b1_s2, d_b1_s3) in [-3, +3]^4 across perms & pre6/post6/fold6!
    print("\n=== 2. 4D ULP grid search [-3,+3]^4 (2401 pts/cfg) on white noise N=1024, fc=230, p3=4, bs=1 ===")
    N = 1024
    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(N) * 0.25])
    inter = array.array("f", [0.0] * (2 * N))
    for i in range(N): inter[2*i] = wn[i]; inter[2*i+1] = wn[i]
    ora = array.array("f", oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0])

    # Run LR4_LP(230) at bs=1
    flat_lp = array.array("d", [float(f32(v)) for s in lp4_230 for v in s])
    yl = array.array("f", [0.0] * N)
    lib_v.run_vdsp_biquadm1((ctypes.c_double * len(flat_lp)).from_buffer(flat_lp), len(lp4_230),
                            (ctypes.c_float * N).from_buffer(wn), (ctypes.c_float * N).from_buffer(yl), N, 1)
    up_pre6 = array.array("f", [0.0] * N)
    up_no6 = array.array("f", [0.0] * N)
    for i in range(0, N, 6):
        up_pre6[i] = f32(6.0 * yl[i])
        up_no6[i] = yl[i]

    unit_b = [(1.0, f32(s[1]/s[0]), 0.0 if i == 0 else 1.0, f32(s[3]), f32(s[4])) for i, s in enumerate(sd)]
    for perm in [(2, 3, 1, 0), (3, 2, 1, 0), (3, 1, 2, 0), (2, 1, 3, 0), (1, 2, 3, 0), (1, 3, 2, 0)]:
        for mode in ["pre6", "post6", "fold6"]:
            g_use = f32(6.0 * g_tot) if mode == "fold6" else f32(g_tot)
            sos = []
            for idx in perm:
                ub = unit_b[idx]
                if idx == 0:
                    sos.extend([g_use, g_use, 0.0, ub[3], 0.0])
                else:
                    sos.extend([1.0, ub[1], 1.0, ub[3], ub[4]])
            c_sos = (ctypes.c_float * 20)(*sos)
            up_use = up_pre6 if mode == "pre6" else up_no6
            snr_out = ctypes.c_double()
            ex_out = ctypes.c_int()
            bd = (ctypes.c_int * 4)()
            lib.grid_4d_bs1(
                c_sos, perm.index(0), perm.index(1), perm.index(2), perm.index(3),
                1 if mode == "post6" else 0,
                (ctypes.c_float * N).from_buffer(up_use),
                (ctypes.c_float * N).from_buffer(ora), N,
                3, 3, ctypes.byref(snr_out), ctypes.byref(ex_out), bd
            )
            print(f"  perm={perm} {mode:5s}: best_SNR={snr_out.value:7.2f} dB exact={ex_out.value:4d}/{N} d(g,b1,b2,b3)={list(bd)}")


if __name__ == "__main__":
    main()
