import array
import ctypes
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

# Compile a tiny C helper for vDSP_biquad (single-channel!) and vDSP_biquadm (1ch) and 1-pole DF1/TDF2
C_CODE = r"""
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <string.h>

void run_vdsp_biquad(const double *coeffs_5m, int M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(coeffs_5m, (vDSP_Length)M);
    float *delay = (float *)calloc((size_t)(2 * M + 2), sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        vDSP_biquad(setup, delay, x + pos, 1, y + pos, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    free(delay);
    vDSP_biquad_DestroySetup(setup);
}

void run_vdsp_biquadm1(const double *coeffs_5m, int M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs_5m, (vDSP_Length)M, 1);
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos < bs) ? (n - pos) : bs;
        const float *in_p[1] = { x + pos };
        float *out_p[1] = { y + pos };
        vDSP_biquadm(setup, in_p, 1, out_p, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    vDSP_biquadm_DestroySetup(setup);
}
"""

c_path = SCRATCH / "vdsp_bq1_test.c"
so_path = SCRATCH / "libvdsp_bq1_test.dylib"
c_path.write_text(C_CODE)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-o", str(so_path)], check=True)
lib_v = ctypes.CDLL(str(so_path))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
for fn in (lib_v.run_vdsp_biquad, lib_v.run_vdsp_biquadm1):
    fn.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def snr_db(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = np.sum((a - b) ** 2)
    return float("inf") if err == 0.0 else 10.0 * math.log10(np.sum(b ** 2) / err)


def run_m2_oracle(x_mono, fc=230.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        inter[2 * i] = x_mono[i]
        inter[2 * i + 1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def run_vdsp(fn, sos, x_arr, bs, quant_f32=True):
    n = len(x_arr)
    flat = array.array("d")
    for s in sos:
        for v in s:
            flat.append(float(f32(v)) if quant_f32 else float(v))
    out = array.array("f", [0.0] * n)
    c_in = (ctypes.c_float * n).from_buffer(x_arr)
    c_out = (ctypes.c_float * n).from_buffer(out)
    c_c = (ctypes.c_double * len(flat)).from_buffer(flat)
    fn(c_c, len(sos), c_in, c_out, n, bs)
    return np.array(out, dtype=np.float32)


def main():
    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(4096) * 0.25])

    # 1. Check oracle(bs) transitions across bs = 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 48, 512!
    print("=== 1. Oracle Monitor=2 block-size transitions (diffs vs bs=1) ===")
    o = {}
    for bs in [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 48, 512]:
        o[bs] = run_m2_oracle(wn, fc=230.0, p3=4.0, bs=bs)
    for bs in [2, 3, 4, 5, 6, 7, 8, 9, 16, 48, 512]:
        d = int(np.sum(o[bs] != o[1]))
        print(f"  bs={bs:3d} vs bs=1: diffs={d:4d}/4096, SNR={snr_db(o[bs], o[1]):7.2f} dB, rms_diff={np.sqrt(np.mean((o[bs].astype(np.float64)-o[1].astype(np.float64))**2)):.3e}")

    # 2. Check vDSP_biquad vs vDSP_biquadm1 on H_AI!
    print("\n=== 2. Test vDSP_biquad vs vDSP_biquadm1 on H_AI (both on_s0 and unity_dc, all 24 perms for best!) ===")
    lp4 = butt_lp_exact(230.0, 2) * 2
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)

    # First check vDSP_biquad bs transitions on H_AI alone!
    yl1 = run_vdsp(lib_v.run_vdsp_biquadm1, lp4, wn, 1, True)
    up1 = array.array("f", [0.0] * len(wn))
    for i in range(0, len(wn), 6):
        up1[i] = f32(6.0 * float(yl1[i]))

    sos_on0 = [
        (1.0, sd[2][1]/sd[2][0], 1.0, sd[2][3], sd[2][4]),
        (1.0, sd[3][1]/sd[3][0], 1.0, sd[3][3], sd[3][4]),
        (1.0, sd[1][1]/sd[1][0], 1.0, sd[1][3], sd[1][4]),
        (g_tot, g_tot, 0.0, sd[0][3], 0.0),
    ]
    sos_udc = [sd[2], sd[3], sd[1], sd[0]]

    for nm, fn in [("vDSP_biquad", lib_v.run_vdsp_biquad), ("vDSP_biquadm1", lib_v.run_vdsp_biquadm1)]:
        for gn, sos in [("on_s0", sos_on0), ("unity_dc", sos_udc)]:
            for qf in [True, False]:
                y1 = run_vdsp(fn, sos, up1, 1, qf)
                # For bs=4 and 512, also run LR4_LP at matching bs!
                yl4 = run_vdsp(lib_v.run_vdsp_biquadm1, lp4, wn, 4, True)
                up4 = array.array("f", [0.0] * len(wn))
                for i in range(0, len(wn), 6): up4[i] = f32(6.0 * float(yl4[i]))
                y4 = run_vdsp(fn, sos, up4, 4, qf)
                yl5 = run_vdsp(lib_v.run_vdsp_biquadm1, lp4, wn, 512, True)
                up5 = array.array("f", [0.0] * len(wn))
                for i in range(0, len(wn), 6): up5[i] = f32(6.0 * float(yl5[i]))
                y5 = run_vdsp(fn, sos, up5, 512, qf)

                # Correlations of (bs4 - bs1) and (bs512 - bs1)
                do41 = o[4].astype(np.float64) - o[1].astype(np.float64)
                dm41 = y4.astype(np.float64) - y1.astype(np.float64)
                c41 = np.corrcoef(do41, dm41)[0, 1] if np.std(dm41) > 0 else 0.0
                do51 = o[512].astype(np.float64) - o[1].astype(np.float64)
                dm51 = y5.astype(np.float64) - y1.astype(np.float64)
                c51 = np.corrcoef(do51, dm51)[0, 1] if np.std(dm51) > 0 else 0.0

                print(f"  {nm:13s} {gn:8s} qf={int(qf)} | bs1={snr_db(y1, o[1]):7.2f} bs4={snr_db(y4, o[4]):7.2f} bs512={snr_db(y5, o[512]):7.2f} | c41={c41:+.4f} c51={c51:+.4f}")

    # 3. Check HOW MUCH of oracle(bs4)-oracle(bs1) is from LR4_LP vs H_AI!
    print("\n=== 3. Decompose oracle(bs4)-oracle(bs1) into LR4_LP vs H_AI ===")
    # Run H_AI in float64 on up1 vs up4 vs up512!
    sos_f64 = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sos_on0], dtype=np.float64)
    y_lp1_ai64 = sosfilt(sos_f64, np.array(up1, dtype=np.float64))
    yl4 = run_vdsp(lib_v.run_vdsp_biquadm1, lp4, wn, 4, True)
    up4 = array.array("f", [0.0] * len(wn))
    for i in range(0, len(wn), 6): up4[i] = f32(6.0 * float(yl4[i]))
    y_lp4_ai64 = sosfilt(sos_f64, np.array(up4, dtype=np.float64))
    yl5 = run_vdsp(lib_v.run_vdsp_biquadm1, lp4, wn, 512, True)
    up5 = array.array("f", [0.0] * len(wn))
    for i in range(0, len(wn), 6): up5[i] = f32(6.0 * float(yl5[i]))
    y_lp5_ai64 = sosfilt(sos_f64, np.array(up5, dtype=np.float64))

    do41 = o[4].astype(np.float64) - o[1].astype(np.float64)
    do51 = o[512].astype(np.float64) - o[1].astype(np.float64)
    dlp41 = y_lp4_ai64 - y_lp1_ai64
    dlp51 = y_lp5_ai64 - y_lp1_ai64
    print(f"  RMS(ora4 - ora1) = {np.sqrt(np.mean(do41**2)):.3e}, RMS(LR4_LP_only 4-1) = {np.sqrt(np.mean(dlp41**2)):.3e}, corr = {np.corrcoef(do41, dlp41)[0,1]:+.4f}")
    print(f"  RMS(ora5 - ora1) = {np.sqrt(np.mean(do51**2)):.3e}, RMS(LR4_LP_only 5-1) = {np.sqrt(np.mean(dlp51**2)):.3e}, corr = {np.corrcoef(do51, dlp51)[0,1]:+.4f}")

    # 4. Also check H_AI ONLY (keep up1 fixed!) bs=4 vs bs=1 and bs=512 vs bs=1!
    y_ai1 = run_vdsp(lib_v.run_vdsp_biquadm1, sos_on0, up1, 1, True)
    y_ai4 = run_vdsp(lib_v.run_vdsp_biquadm1, sos_on0, up1, 4, True)
    y_ai5 = run_vdsp(lib_v.run_vdsp_biquadm1, sos_on0, up1, 512, True)
    dai41 = y_ai4.astype(np.float64) - y_ai1.astype(np.float64)
    dai51 = y_ai5.astype(np.float64) - y_ai1.astype(np.float64)
    print(f"  RMS(H_AI_only 4-1) = {np.sqrt(np.mean(dai41**2)):.3e}, corr(ora4-ora1 - dlp41, dai41) = {np.corrcoef(do41 - dlp41, dai41)[0,1]:+.4f}")
    print(f"  RMS(H_AI_only 5-1) = {np.sqrt(np.mean(dai51**2)):.3e}, corr(ora5-ora1 - dlp51, dai51) = {np.corrcoef(do51 - dlp51, dai51)[0,1]:+.4f}")


if __name__ == "__main__":
    main()
