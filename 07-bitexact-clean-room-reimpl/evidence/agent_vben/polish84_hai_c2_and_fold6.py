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

C_CODE = r"""
#include <Accelerate/Accelerate.h>
#include <stdlib.h>

void run_bqm_nch(const double *c5m, int M, int C, const float *x, float *y, size_t n, size_t bs) {
    // Expand 1ch coeffs to C identical channels
    double *cc = (double *)malloc((size_t)(5 * M * C) * sizeof(double));
    for (int s = 0; s < M; s++) {
        for (int ch = 0; ch < C; ch++) {
            for (int k = 0; k < 5; k++) {
                cc[(s * C + ch) * 5 + k] = c5m[s * 5 + k];
            }
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(cc, (vDSP_Length)M, (vDSP_Length)C);
    float *y2 = (float *)malloc(n * sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        const float *ins[2] = { x + pos, x + pos };
        float *outs[2] = { y + pos, y2 + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    free(y2); free(cc);
    vDSP_biquadm_DestroySetup(setup);
}
"""
cf = SCRATCH / "bqm_nch.c"
sf = SCRATCH / "libbqm_nch.dylib"
cf.write_text(C_CODE)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(cf), "-framework", "Accelerate", "-o", str(sf)], check=True)
lib2 = ctypes.CDLL(str(sf))
_f32p, _f64p = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
lib2.run_bqm_nch.argtypes = [_f64p, ctypes.c_int, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def snr_db(a, b):
    e = np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if e == 0 else 10.0 * math.log10(np.sum(b.astype(np.float64) ** 2) / e)


def run_bqm(sos, x_arr, bs, C=1):
    n = len(x_arr)
    flat = array.array("d", [float(f32(v)) for s in sos for v in s])
    out = array.array("f", [0.0] * n)
    lib2.run_bqm_nch((ctypes.c_double * len(flat)).from_buffer(flat), len(sos), C,
                     (ctypes.c_float * n).from_buffer(x_arr),
                     (ctypes.c_float * n).from_buffer(out), n, bs)
    return np.array(out, dtype=np.float32)


def run_m2_ora(x_mono, fc=230.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n): inter[2*i] = x_mono[i]; inter[2*i+1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def main():
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    sos_on0 = [
        (1.0, f32(sd[2][1]/sd[2][0]), 1.0, f32(sd[2][3]), f32(sd[2][4])),
        (1.0, f32(sd[3][1]/sd[3][0]), 1.0, f32(sd[3][3]), f32(sd[3][4])),
        (1.0, f32(sd[1][1]/sd[1][0]), 1.0, f32(sd[1][3]), f32(sd[1][4])),
        (f32(g_tot), f32(g_tot), 0.0, f32(sd[0][3]), 0.0),
    ]

    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(4096) * 0.25])
    o1 = run_m2_ora(wn, 230.0, 4.0, 1)
    o4 = run_m2_ora(wn, 230.0, 4.0, 4)
    o8 = run_m2_ora(wn, 230.0, 4.0, 8)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2

    print("=== 1. Check vDSP_biquadm C=1 vs C=2 on H_AI and LR4_LP ===")
    for bs, o in [(1, o1), (4, o4), (8, o8)]:
        yl1 = run_bqm(lp4, wn, bs, C=1)
        yl2 = run_bqm(lp4, wn, bs, C=2)
        up = array.array("f", [0.0] * len(wn))
        for i in range(0, len(wn), 6): up[i] = f32(6.0 * float(yl1[i]))
        m1 = run_bqm(sos_on0, up, bs, C=1)
        m2 = run_bqm(sos_on0, up, bs, C=2)
        print(f"  bs={bs}: LP4 C1!=C2={int(np.sum(yl1!=yl2))}, H_AI C1!=C2={int(np.sum(m1!=m2))} | C1 SNR={snr_db(m1, o):.2f} C2 SNR={snr_db(m2, o):.2f}")

    print("\n=== 2. Check folding 6.0f into H_AI sections (no *6 on zero-stuff!) ===")
    for bs, o in [(1, o1), (4, o4), (8, o8)]:
        yl = run_bqm(lp4, wn, bs, C=1)
        up_no6 = array.array("f", [0.0] * len(wn))
        for i in range(0, len(wn), 6): up_no6[i] = float(yl[i])
        # Fold 6 into s0, or s2, or s3, or unity_dc*6
        s_f0 = list(sos_on0); s_f0[3] = (f32(6.0*g_tot), f32(6.0*g_tot), 0.0, f32(sd[0][3]), 0.0)
        s_u6 = [tuple(f32(v) for v in sd[i]) for i in (2, 3, 1, 0)]
        s_u6[3] = (f32(6.0*sd[0][0]), f32(6.0*sd[0][0]), 0.0, f32(sd[0][3]), 0.0)
        s_u6_0 = [tuple(f32(v) for v in sd[i]) for i in (2, 3, 1, 0)]
        s_u6_0[0] = (f32(6.0*sd[2][0]), f32(6.0*sd[2][1]), f32(6.0*sd[2][2]), f32(sd[2][3]), f32(sd[2][4]))
        print(f"  bs={bs}: fold6_s0={snr_db(run_bqm(s_f0, up_no6, bs), o):.2f} udc_6s0={snr_db(run_bqm(s_u6, up_no6, bs), o):.2f} udc_6s2={snr_db(run_bqm(s_u6_0, up_no6, bs), o):.2f}")

    print("\n=== 3. Impulse m2[0..5] diffs between bs=1, bs=4, bs=8 for Oracle vs Model ===")
    x = [0.0] * 16; x[0] = 1.0
    oi1, oi4, oi8 = run_m2_ora(x, 230.0, 4.0, 1), run_m2_ora(x, 230.0, 4.0, 4), run_m2_ora(x, 230.0, 4.0, 8)
    b0_lp = lp4[0][0]
    yl0 = f32(b0_lp * b0_lp)
    up = array.array("f", [0.0] * 16); up[0] = f32(6.0 * yl0)
    mi1, mi4, mi8 = run_bqm(sos_on0, up, 1), run_bqm(sos_on0, up, 4), run_bqm(sos_on0, up, 8)
    print("  Oracle (bs4-bs1) ulps [0..5]:", [ulp_diff(oi4[k], oi1[k]) for k in range(6)])
    print("  Model  (bs4-bs1) ulps [0..5]:", [ulp_diff(mi4[k], mi1[k]) for k in range(6)])
    print("  Oracle (bs8-bs4) ulps [0..5]:", [ulp_diff(oi8[k], oi4[k]) for k in range(6)])
    print("  Model  (bs8-bs4) ulps [0..5]:", [ulp_diff(mi8[k], mi4[k]) for k in range(6)])
    print("  Model  vs Oracle bs1  [0..5]:", [ulp_diff(mi1[k], oi1[k]) for k in range(6)])
    print("  Model  vs Oracle bs4  [0..5]:", [ulp_diff(mi4[k], oi4[k]) for k in range(6)])
    print("  Model  vs Oracle bs8  [0..5]:", [ulp_diff(mi8[k], oi8[k]) for k in range(6)])


if __name__ == "__main__":
    main()
