import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt, freqz

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex

lib = ctypes.CDLL(str(SCRATCH / "libhai_4d_grid.dylib"))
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
def add_ulp(x, d): return hex_to_f32(f32_to_hex(x) + d)


def main():
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    unit_b = [(1.0, f32(s[1]/s[0]), 0.0 if i == 0 else 1.0, f32(s[3]), f32(s[4])) for i, s in enumerate(sd)]

    # 1. Print exact Jacobian of h[1..5]/h[0] w.r.t. +1 ULP on s1.b1, s2.b1, s3.b1!
    print("=== 1. Exact dr(h[1..5]/h[0]) for +1 ULP (more negative) on s1.b1, s2.b1, s3.b1 ===")
    target = np.array([-1.206730e-07, -3.166900e-07, -7.891650e-07, -1.623951e-06, -1.765463e-06])
    base = [list(unit_b[i]) for i in (2, 3, 1, 0)]
    base[3][0] = base[3][1] = f32(g_tot)
    def get_r(sos):
        s_np = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sos], dtype=np.float64)
        h = sosfilt(s_np, [1.0, 0, 0, 0, 0, 0])
        return h[1:] / h[0]
    r0 = get_r(base)
    print(f"  TARGET: {np.array2string(target, precision=3)}")
    for idx, nm in [(2, "s1.b1"), (0, "s2.b1"), (1, "s3.b1")]:
        c = [list(s) for s in base]
        c[idx][1] = add_ulp(c[idx][1], +1)
        dr = get_r(c) - r0
        print(f"  {nm} +1: {np.array2string(dr, precision=3)} | err={np.linalg.norm(dr - target):.3e}")
    # Also check linear combination of (s1.b1, s2.b1, s3.b1) + (s0.a1, s1.a1, s2.a1, s3.a1, s1.a2, s2.a2, s3.a2)!
    #Wait: look at ratio dr[k]/dr[0] for s1.b1, s2.b1, s3.b1 vs TARGET!
    print(f"  TARGET/TARGET[0]: {np.round(target / target[0], 3)}")
    for idx, nm in [(2, "s1.b1"), (0, "s2.b1"), (1, "s3.b1")]:
        c = [list(s) for s in base]; c[idx][1] = add_ulp(c[idx][1], +1)
        dr = get_r(c) - r0
        print(f"  {nm}/dr[0]      : {np.round(dr / dr[0], 3)}")

    # 2. Test on_pos0, on_pos1, on_pos2 (putting g_tot on s2, s3, s1!) with 4D grid search!
    # Note: in grid_4d_bs1, idx_s0 modifies b0 and b1=b0 (1st order!). For 2nd-order g_tot, let's test directly in Python/C!
    print("\n=== 2. Test ALL 24 perms x {on_pos0, on_pos1, on_pos2, on_pos3, unity_DC, eq_g, cum_inf, cum_l2} on N=1024 wn bs=1 AND bs=8! ===")
    # Wait: let's test moving g_tot to pos 0, 1, 2, 3 AND +-2 ULP on g_tot and b1_1,2,3 on (2,3,1,0) and (3,2,1,0)!
    N = 1024
    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(N) * 0.25])
    inter = array.array("f", [0.0] * (2 * N))
    for i in range(N): inter[2*i] = wn[i]; inter[2*i+1] = wn[i]
    ora1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0], dtype=np.float32)

    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    flat_lp = array.array("d", [float(f32(v)) for s in lp4 for v in s])
    yl = array.array("f", [0.0] * N)
    lib_v.run_vdsp_biquadm1((ctypes.c_double * len(flat_lp)).from_buffer(flat_lp), len(lp4),
                            (ctypes.c_float * N).from_buffer(wn), (ctypes.c_float * N).from_buffer(yl), N, 1)
    up_pre6 = array.array("f", [0.0] * N)
    up_no6 = array.array("f", [0.0] * N)
    for i in range(0, N, 6):
        up_pre6[i] = f32(6.0 * yl[i])
        up_no6[i] = yl[i]

    # Check if moving b1 of s1, s2, s3 on unity_DC or on_pos0 jumps!
    # Quick C runner for general 4-section b0,b1,b2 with dg on section `gpos` (scaling b0,b1,b2!)
    import subprocess
    C_G = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static void run_bs1(const float *sos20, const float *x, float *y, int n) {
    float b0a[1024], b1a[1024];
    const float *src = x;
    for (int s = 0; s < 4; s++) {
        float *dst = (s == 3) ? y : ((s & 1) ? b1a : b0a);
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
void grid_gen(const float *base20, int gpos, int p1, int p2, int p3, int post6,
              const float *up, const float *ora, int n, int r,
              double *best_snr, int *best_ex, int *bd) {
    double se = 0.0;
    for (int i = 0; i < n; i++) se += (double)ora[i] * (double)ora[i];
    double be = 1e300; int bex = -1;
    float sos[20], y[1024];
    uint32_t ug = f2u(base20[gpos*5+0]);
    uint32_t u1 = f2u(base20[p1*5+1]), u2 = f2u(base20[p2*5+1]), u3 = f2u(base20[p3*5+1]);
    int is_1st = (base20[gpos*5+2] == 0.0f);
    for (int dg = -r; dg <= r; dg++) {
        for (int d1 = -r; d1 <= r; d1++) {
            for (int d2 = -r; d2 <= r; d2++) {
                for (int d3 = -r; d3 <= r; d3++) {
                    memcpy(sos, base20, sizeof(sos));
                    float g = u2f(ug + (uint32_t)dg);
                    sos[gpos*5+0] = g;
                    if (is_1st) sos[gpos*5+1] = g;
                    else sos[gpos*5+2] = g;
                    sos[p1*5+1] = u2f(u1 + (uint32_t)d1);
                    sos[p2*5+1] = u2f(u2 + (uint32_t)d2);
                    sos[p3*5+1] = u2f(u3 + (uint32_t)d3);
                    run_bs1(sos, up, y, n);
                    if (post6) for (int i = 0; i < n; i++) y[i] *= 6.0f;
                    double err = 0.0; int ex = 0;
                    for (int i = 0; i < n; i++) {
                        double d = (double)y[i] - (double)ora[i];
                        err += d * d;
                        if (f2u(y[i]) == f2u(ora[i])) ex++;
                    }
                    if (err < be) { be = err; bex = ex; bd[0]=dg; bd[1]=d1; bd[2]=d2; bd[3]=d3; }
                }
            }
        }
    }
    *best_snr = (be == 0.0) ? 999.0 : 10.0 * log10(se / be);
    *best_ex = bex;
}
"""
    cf = SCRATCH / "hai_grid_gen.c"; sf = SCRATCH / "libhai_grid_gen.dylib"
    cf.write_text(C_G)
    subprocess.run(["clang", "-O3", "-ffp-contract=off", "-fPIC", "-shared", str(cf), "-lm", "-o", str(sf)], check=True)
    lg = ctypes.CDLL(str(sf))
    lg.grid_gen.argtypes = [_f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            _f32p, _f32p, ctypes.c_int, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]

    for perm in [(2, 3, 1, 0), (3, 2, 1, 0)]:
        for gm in ["on_pos0", "on_pos1", "on_pos2", "unity_DC", "eq_g"]:
            for mode in ["pre6", "post6", "fold6"]:
                g_scale = 6.0 if mode == "fold6" else 1.0
                sos = []
                gpos = 3
                for pos, idx in enumerate(perm):
                    ub = unit_b[idx]
                    if gm == "on_pos0": g = (g_tot * g_scale) if pos == 0 else 1.0; gpos = 0
                    elif gm == "on_pos1": g = (g_tot * g_scale) if pos == 1 else 1.0; gpos = 1
                    elif gm == "on_pos2": g = (g_tot * g_scale) if pos == 2 else 1.0; gpos = 2
                    elif gm == "unity_DC": g = sd[idx][0] * (g_scale if pos == 3 else 1.0); gpos = 3
                    elif gm == "eq_g": g = (g_tot ** 0.25) * (g_scale if pos == 3 else 1.0); gpos = 3
                    sos.extend([f32(g*ub[0]), f32(g*ub[1]), f32(g*ub[2]), ub[3], ub[4]])
                c_sos = (ctypes.c_float * 20)(*sos)
                up_use = up_pre6 if mode == "pre6" else up_no6
                so, eo, bd = ctypes.c_double(), ctypes.c_int(), (ctypes.c_int * 4)()
                lg.grid_gen(c_sos, gpos, perm.index(1), perm.index(2), perm.index(3),
                            1 if mode == "post6" else 0,
                            (ctypes.c_float * N).from_buffer(up_use),
                            (ctypes.c_float * N).from_buffer(array.array("f", ora1)),
                            N, 2, ctypes.byref(so), ctypes.byref(eo), bd)
                print(f"  perm={perm} {gm:8s} {mode:5s}: SNR={so.value:7.2f} dB exact={eo.value:4d}/{N} d={list(bd)}")


if __name__ == "__main__":
    main()
