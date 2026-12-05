import array
import ctypes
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
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff
from polish93_hai_fullband_tf import run_vdsp, snr_db
from polish99_hai_exact_zero_annihilator import make_exact_annihilator


def main():
    N = 512
    rng = np.random.default_rng(31415)
    scales = [float(f32(v)) for v in rng.uniform(8192.0, 16384.0, 48)]

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    sos_ref = [
        (1.0, f32(sd[2][1]/sd[2][0]), 1.0, f32(sd[2][3]), f32(sd[2][4])),
        (1.0, f32(sd[3][1]/sd[3][0]), 1.0, f32(sd[3][3]), f32(sd[3][4])),
        (1.0, f32(sd[1][1]/sd[1][0]), 1.0, f32(sd[1][3]), f32(sd[1][4])),
        (f32(g_tot), f32(g_tot), 0.0, f32(sd[0][3]), 0.0),
    ]
    sos_d = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sos_ref], dtype=np.float64)

    up_list, ora_list, mod_list = [], [], []
    for sc in scales:
        x, yl = make_exact_annihilator(230.0, sc, N)
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]
        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float32)
        up = array.array("f", [0.0] * N)
        for i in range(0, N, 6): up[i] = f32(6.0 * float(yl[i]))
        mod = np.array(run_vdsp(sos_ref, up, 1), dtype=np.float32)
        d = 6.0 * float(yl[0])
        up_list.append(np.array(up, dtype=np.float64) / d)
        ora_list.append(ora.astype(np.float64) / d)
        mod_list.append(mod.astype(np.float64) / d)

    up_m = np.mean(up_list, axis=0)
    ora_m = np.mean(ora_list, axis=0)
    mod_m = np.mean(mod_list, axis=0)
    y64_m = sosfilt(sos_d, up_m)

    print(f"48-avg: ora_m vs y64_m SNR = {snr_db(ora_m, y64_m):.2f} dB")
    print(f"48-avg: mod_m vs y64_m SNR = {snr_db(mod_m, y64_m):.2f} dB")
    print(f"48-avg: ora_m vs mod_m SNR = {snr_db(ora_m, mod_m):.2f} dB")

    # Print relative diff (ora_m - y64_m) / y64_m vs (mod_m - y64_m) / y64_m for n=0..25!
    print("\n=== First 25 samples: (ora_m - y64)/y64 vs (mod_m - y64)/y64 (in ppm) ===")
    for k in range(25):
        po = (ora_m[k] - y64_m[k]) / (y64_m[k] + 1e-30) * 1e6
        pm = (mod_m[k] - y64_m[k]) / (y64_m[k] + 1e-30) * 1e6
        print(f"  n={k:2d}: y64={y64_m[k]:+.6e} | ora-y64={po:+7.3f} ppm | mod-y64={pm:+7.3f} ppm | ora-mod={po-pm:+7.3f} ppm")

    # Fit ALL 11 parameters of H_AI to BOTH mod_m (control) AND ora_m (oracle) using exact up_m!
    p_init = np.array([
        f32(g_tot), f32(sd[0][3]),
        f32(sd[1][1]/sd[1][0]), f32(sd[1][3]), f32(sd[1][4]),
        f32(sd[2][1]/sd[2][0]), f32(sd[2][3]), f32(sd[2][4]),
        f32(sd[3][1]/sd[3][0]), f32(sd[3][3]), f32(sd[3][4]),
    ], dtype=np.float64)
    names = ["g_tot", "s0.a1", "s1.b1", "s1.a1", "s1.a2", "s2.b1", "s2.a1", "s2.a2", "s3.b1", "s3.a1", "s3.a2"]

    for label, tgt in [("CONTROL mod_m (48-avg)", mod_m), ("ORACLE  ora_m (48-avg)", ora_m)]:
        def resid(p):
            s_np = np.array([
                [1.0, p[5], 1.0, 1.0, p[6], p[7]],
                [1.0, p[8], 1.0, 1.0, p[9], p[10]],
                [1.0, p[2], 1.0, 1.0, p[3], p[4]],
                [p[0], p[0], 0.0, 1.0, p[1], 0.0],
            ], dtype=np.float64)
            return (sosfilt(s_np, up_m) - tgt) * 1e6
        res = least_squares(resid, p_init, ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=1500)
        print(f"\n=== {label}: fit SNR = {snr_db(tgt + res.fun*1e-6, tgt):.2f} dB (init = {snr_db(y64_m, tgt):.2f} dB) ===")
        for nm, v0, vf in zip(names, p_init, res.x):
            step = abs(math.ldexp(1.0, math.frexp(abs(v0))[1] - 24))
            du = (vf - v0) / step
            print(f"  {nm:6s}: ref={f32hex(v0)} | fit={f32hex(vf)} | delta_f32_ulp={du:+9.3f}")

    # ALSO: Weighted fit (emphasize n=0..30 AND stopband notches!)
    def resid_w(p):
        s_np = np.array([
            [1.0, p[5], 1.0, 1.0, p[6], p[7]],
            [1.0, p[8], 1.0, 1.0, p[9], p[10]],
            [1.0, p[2], 1.0, 1.0, p[3], p[4]],
            [p[0], p[0], 0.0, 1.0, p[1], 0.0],
        ], dtype=np.float64)
        y = sosfilt(s_np, up_m)
        # Time residual + relative early-sample residual (n=0..25)
        r_t = (y - ora_m) * 1e6
        r_e = ((y[:25] - ora_m[:25]) / (np.abs(ora_m[:25]) + 1e-10)) * 1e4
        return np.concatenate([r_t, r_e])
    res_w = least_squares(resid_w, p_init, ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=1500)
    print(f"\n=== ORACLE weighted fit (time + relative n=0..24) ===")
    for nm, v0, vf in zip(names, p_init, res_w.x):
        step = abs(math.ldexp(1.0, math.frexp(abs(v0))[1] - 24))
        du = (vf - v0) / step
        print(f"  {nm:6s}: ref={f32hex(v0)} | fit={f32hex(vf)} | delta_f32_ulp={du:+9.3f}")


if __name__ == "__main__":
    main()
