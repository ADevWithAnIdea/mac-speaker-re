import array
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt
from scipy.optimize import least_squares

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish93_hai_fullband_tf import run_vdsp, snr_db


def ulp_of(x):
    ax = abs(x)
    return math.ldexp(1.0, math.floor(math.log2(ax)) - 23) if ax > 0 else 0.0


def main():
    sr = 48000.0
    N = 16384
    lp4 = design_butt_lp_f32(230.0, 2, sr) * 2
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    b1n = [s[1] / s[0] for s in sd]

    # Collect 8 white-noise runs (131,072 samples!) with known EXACT up[n] at bs=1!
    # Also run unity_DC and on_s0 as CONTROLS to verify exact 0.01-ULP readout accuracy!
    def mk_sos(b0s, perm=(2, 3, 1, 0)):
        out = []
        for i in perm:
            b0 = f32(b0s[i]); b1 = f32(b0s[i] * b1n[i]); b2 = 0.0 if i == 0 else b0
            out.append((b0, b1, b2, f32(sd[i][3]), f32(sd[i][4])))
        return out

    sos_udc = mk_sos([sd[i][0] for i in range(4)], (2, 3, 1, 0))
    sos_ons0 = mk_sos([g_tot, 1.0, 1.0, 1.0], (2, 3, 1, 0))

    ups = []
    oras = []
    udcs = []
    ons0s = []
    rng = np.random.default_rng(2026)
    n_runs = 6
    for r in range(n_runs):
        x = array.array("f", [f32(float(v)) for v in rng.standard_normal(N) * 0.5])
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]
        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float64)
        yl = run_vdsp(lp4, x, 1)
        up = array.array("f", [0.0] * N)
        for i in range(0, N, 6): up[i] = f32(6.0 * yl[i])
        udc = np.array(run_vdsp(sos_udc, up, 1), dtype=np.float64)
        on0 = np.array(run_vdsp(sos_ons0, up, 1), dtype=np.float64)
        ups.append(np.array(up, dtype=np.float64))
        oras.append(ora); udcs.append(udc); ons0s.append(on0)

    # First: 11-parameter fit (g_tot, s0.a1, s1.{b1,a1,a2}, s2.{b1,a1,a2}, s3.{b1,a1,a2})
    # Reference = f32 quantized Antoniou on_s0 params!
    p_ref = np.array([
        f32(g_tot), f32(sd[0][3]),
        f32(b1n[1]), f32(sd[1][3]), f32(sd[1][4]),
        f32(b1n[2]), f32(sd[2][3]), f32(sd[2][4]),
        f32(b1n[3]), f32(sd[3][3]), f32(sd[3][4]),
    ], dtype=np.float64)
    p_f64 = np.array([
        g_tot, sd[0][3],
        b1n[1], sd[1][3], sd[1][4],
        b1n[2], sd[2][3], sd[2][4],
        b1n[3], sd[3][3], sd[3][4],
    ], dtype=np.float64)
    # Exact unity_DC effective f32 transfer function params:
    sos_udc_by_id = {2: sos_udc[0], 3: sos_udc[1], 1: sos_udc[2], 0: sos_udc[3]}
    p_udc_true = np.array([
        math.prod(sos_udc_by_id[i][0] for i in range(4)), sos_udc_by_id[0][3],
        sos_udc_by_id[1][1]/sos_udc_by_id[1][0], sos_udc_by_id[1][3], sos_udc_by_id[1][4],
        sos_udc_by_id[2][1]/sos_udc_by_id[2][0], sos_udc_by_id[2][3], sos_udc_by_id[2][4],
        sos_udc_by_id[3][1]/sos_udc_by_id[3][0], sos_udc_by_id[3][3], sos_udc_by_id[3][4],
    ], dtype=np.float64)

    names = ["g_tot", "s0.a1", "s1.b1n", "s1.a1", "s1.a2", "s2.b1n", "s2.a1", "s2.a2", "s3.b1n", "s3.a1", "s3.a2"]

    def eval_sos11(p, up_arr):
        s_np = np.array([
            [1.0, p[5], 1.0, 1.0, p[6], p[7]],
            [1.0, p[8], 1.0, 1.0, p[9], p[10]],
            [1.0, p[2], 1.0, 1.0, p[3], p[4]],
            [p[0], p[0], 0.0, 1.0, p[1], 0.0],
        ], dtype=np.float64)
        return sosfilt(s_np, up_arr)

    # Also fit with 15 params (allowing s0.b1n, s1.b2n, s2.b2n, s3.b2n free!)
    def fit_11(label, ys_list, true_p=None):
        def resid(dp):
            p = p_ref + dp * np.array([ulp_of(v) for v in p_ref])
            out = []
            for u, y in zip(ups, ys_list):
                out.append((eval_sos11(p, u) - y) * 1e6)
            return np.concatenate(out)
        r0 = resid(np.zeros(11))
        snr0 = 10.0 * math.log10(sum(np.sum(y**2) for y in ys_list) / (np.sum(r0**2) * 1e-12))
        res = least_squares(resid, np.zeros(11), ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=200)
        snr1 = 10.0 * math.log10(sum(np.sum(y**2) for y in ys_list) / (np.sum(res.fun**2) * 1e-12))
        print(f"\n=== 11-param fit: {label} | SNR: {snr0:.3f} -> {snr1:.3f} dB ===")
        for i, nm in enumerate(names):
            u = ulp_of(p_ref[i])
            du_f64 = (p_f64[i] - p_ref[i]) / u
            extra = f" | true={(true_p[i]-p_ref[i])/u:+7.3f}u (err={res.x[i]-(true_p[i]-p_ref[i])/u:+.3f}u)" if true_p is not None else ""
            print(f"  {nm:6s}: fit_du={res.x[i]:+8.3f}u | f64_du={du_f64:+7.3f}u | ref={f32hex(p_ref[i])}{extra}")
        return res.x

    fit_11("CONTROL on_s0", ons0s, p_ref)
    fit_11("CONTROL unity_DC", udcs, p_udc_true)
    ora_x = fit_11("ORACLE (bs=1, 6x16384)", oras, None)

    # Also test 15-param fit on ORACLE (allowing s0.b1n, s1.b2n, s2.b2n, s3.b2n free)!
    p15_ref = np.array([
        f32(g_tot), 1.0, f32(sd[0][3]),
        f32(b1n[1]), 1.0, f32(sd[1][3]), f32(sd[1][4]),
        f32(b1n[2]), 1.0, f32(sd[2][3]), f32(sd[2][4]),
        f32(b1n[3]), 1.0, f32(sd[3][3]), f32(sd[3][4]),
    ], dtype=np.float64)
    n15 = ["g_tot","s0.b1n","s0.a1","s1.b1n","s1.b2n","s1.a1","s1.a2","s2.b1n","s2.b2n","s2.a1","s2.a2","s3.b1n","s3.b2n","s3.a1","s3.a2"]
    def eval_sos15(p, up_arr):
        s_np = np.array([
            [1.0, p[7], p[8], 1.0, p[9], p[10]],
            [1.0, p[11], p[12], 1.0, p[13], p[14]],
            [1.0, p[3], p[4], 1.0, p[5], p[6]],
            [p[0], p[0]*p[1], 0.0, 1.0, p[2], 0.0],
        ], dtype=np.float64)
        return sosfilt(s_np, up_arr)
    def resid15(dp):
        p = p15_ref + dp * np.array([ulp_of(v) for v in p15_ref])
        return np.concatenate([(eval_sos15(p, u) - y) * 1e6 for u, y in zip(ups, oras)])
    res15 = least_squares(resid15, np.zeros(15), ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=200)
    snr15 = 10.0 * math.log10(sum(np.sum(y**2) for y in oras) / (np.sum(res15.fun**2) * 1e-12))
    print(f"\n=== 15-param fit: ORACLE (free b1_0, b2_1..3) | SNR = {snr15:.3f} dB ===")
    for i, nm in enumerate(n15):
        print(f"  {nm:6s}: fit_du={res15.x[i]:+8.3f}u")


if __name__ == "__main__":
    main()
