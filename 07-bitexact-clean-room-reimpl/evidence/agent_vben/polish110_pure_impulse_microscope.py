import array
import itertools
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff
from polish93_hai_fullband_tf import run_vdsp, snr_db
from polish99_hai_exact_zero_annihilator import make_exact_annihilator


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def main():
    N = 256
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    b1n = [s[1] / s[0] for s in sd]
    g4 = g_tot ** 0.25

    def mk_sos(b0s, perm=(2, 3, 1, 0)):
        out = []
        for i in perm:
            b0 = f32(b0s[i]); b1 = f32(b0s[i] * b1n[i]); b2 = 0.0 if i == 0 else b0
            out.append((b0, b1, b2, f32(sd[i][3]), f32(sd[i][4])))
        return out

    models = [
        ("on_s0 (2,3,1,0)",    mk_sos([g_tot, 1.0, 1.0, 1.0], (2,3,1,0)), False),
        ("on_s0 (3,2,1,0)",    mk_sos([g_tot, 1.0, 1.0, 1.0], (3,2,1,0)), False),
        ("on_s0 (1,2,3,0)",    mk_sos([g_tot, 1.0, 1.0, 1.0], (1,2,3,0)), False),
        ("on_s0 (0,1,2,3)",    mk_sos([g_tot, 1.0, 1.0, 1.0], (0,1,2,3)), False),
        ("unity_DC (2,3,1,0)", mk_sos([sd[i][0] for i in range(4)], (2,3,1,0)), False),
        ("unity_DC (3,2,1,0)", mk_sos([sd[i][0] for i in range(4)], (3,2,1,0)), False),
        ("unity_DC (1,2,3,0)", mk_sos([sd[i][0] for i in range(4)], (1,2,3,0)), False),
        ("unity_DC (0,1,2,3)", mk_sos([sd[i][0] for i in range(4)], (0,1,2,3)), False),
        ("eq_g (2,3,1,0)",     mk_sos([g4]*4, (2,3,1,0)), False),
        ("eq_g (3,2,1,0)",     mk_sos([g4]*4, (3,2,1,0)), False),
        ("eq_g+f6_s3(2,3,1,0)",mk_sos([g4, g4, g4, 6*g4], (2,3,1,0)), True),
        ("udc+f6_s0 (2,3,1,0)",mk_sos([6*sd[0][0], sd[1][0], sd[2][0], sd[3][0]], (2,3,1,0)), True),
    ]

    # Single pure impulse at bs=1, bs=4, bs=8!
    x, yl = make_exact_annihilator(230.0, 10000.0, N)
    inter = array.array("f", [0.0] * (2 * N))
    for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]

    ora = {}
    for bs in [1, 4, 8]:
        ora[bs] = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float32)

    print("=== 1. Pure impulse: Oracle bs4-bs1 and bs8-bs1 ULP diffs for n=0..23 ===")
    print("  ora(bs4) - ora(bs1):", [ulp_diff(ora[4][k], ora[1][k]) for k in range(24)])
    print("  ora(bs8) - ora(bs1):", [ulp_diff(ora[8][k], ora[1][k]) for k in range(24)])

    # Check exact bs4-bs1 and bs8-bs1 on models!
    up6 = array.array("f", [0.0] * N); up1 = array.array("f", [0.0] * N)
    for i in range(0, N, 6): up6[i] = f32(6.0 * float(yl[i])); up1[i] = float(yl[i])

    # Wait: yl was made for bs=1! Does LR4_LP(230) differ at bs=4/8 on x? Let's use exact run_vdsp(lp4, x, bs)!
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ups = {}
    for bs in [1, 4, 8]:
        yl_b = run_vdsp(lp4, x, bs)
        u6 = array.array("f", [0.0] * N); u1 = array.array("f", [0.0] * N)
        for i in range(0, N, 6): u6[i] = f32(6.0 * float(yl_b[i])); u1[i] = float(yl_b[i])
        ups[bs] = (u6, u1)
        if bs > 1:
            print(f"  yl_b(bs={bs}) max leak = {max(abs(yl_b[k]) for k in range(6, N, 6)):.3e}, yl_b[0] diff vs bs1 = {ulp_diff(yl_b[0], yl[0])}")

    print("\n=== 2. Model bs4-bs1 and bs8-bs1 ULP diffs (n=0..15) AND correlation with Oracle ===")
    o41 = ora[4].astype(np.float64) - ora[1].astype(np.float64)
    o81 = ora[8].astype(np.float64) - ora[1].astype(np.float64)
    for nm, sos, is_f6 in models:
        m = {bs: np.array(run_vdsp(sos, ups[bs][1 if is_f6 else 0], bs), dtype=np.float32) for bs in [1, 4, 8]}
        d41 = [ulp_diff(m[4][k], m[1][k]) for k in range(16)]
        d81 = [ulp_diff(m[8][k], m[1][k]) for k in range(16)]
        m41 = m[4].astype(np.float64) - m[1].astype(np.float64)
        m81 = m[8].astype(np.float64) - m[1].astype(np.float64)
        c4 = float(np.corrcoef(o41, m41)[0, 1])
        c8 = float(np.corrcoef(o81, m81)[0, 1])
        s1 = snr_db(m[1], ora[1]); s8 = snr_db(m[8], ora[8])
        print(f"  {nm:21s}: snr1={s1:6.2f} snr8={s8:6.2f} c41={c4:+.4f} c81={c8:+.4f} | m41[0..11]={d41[:12]}")

    # 3. Also print Oracle vs f64_Antoniou on 64-scale averaged pure impulse for n=0..31!
    print("\n=== 3. 64-scale averaged pure impulse h_ora[0..31] vs f64_Antoniou ===")
    rng = np.random.default_rng(777)
    scales = [float(f32(v)) for v in rng.uniform(4096.0, 16384.0, 64)]
    sos_f64 = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sd], dtype=np.float64)
    imp = np.zeros(N, dtype=np.float64); imp[0] = 1.0
    h64 = sosfilt(sos_f64, imp)
    hs_ora = []; hs_udc = []; hs_ons0 = []
    sos_udc = mk_sos([sd[i][0] for i in range(4)], (2,3,1,0))
    sos_ons0 = mk_sos([g_tot, 1.0, 1.0, 1.0], (2,3,1,0))
    for sc in scales:
        xs, yls = make_exact_annihilator(230.0, sc, N)
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N): inter[2*i] = xs[i]; inter[2*i+1] = xs[i]
        oo = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float64)
        u6 = array.array("f", [0.0] * N)
        for i in range(0, N, 6): u6[i] = f32(6.0 * float(yls[i]))
        mu = np.array(run_vdsp(sos_udc, u6, 1), dtype=np.float64)
        mo = np.array(run_vdsp(sos_ons0, u6, 1), dtype=np.float64)
        den = 6.0 * float(yls[0])
        hs_ora.append(oo / den); hs_udc.append(mu / den); hs_ons0.append(mo / den)
    ho = np.mean(hs_ora, axis=0); hu = np.mean(hs_udc, axis=0); hm = np.mean(hs_ons0, axis=0)
    print("   n |   h64[n]       | (Ora/h64-1)ppm | (uDC/h64-1)ppm | (onS0/h64-1)ppm | (Ora/uDC-1)ppm")
    for n in range(25):
        ro = (ho[n]/h64[n] - 1.0)*1e6
        ru = (hu[n]/h64[n] - 1.0)*1e6
        rm = (hm[n]/h64[n] - 1.0)*1e6
        rou = (ho[n]/hu[n] - 1.0)*1e6
        print(f"  {n:2d} | {h64[n]:+14.7e} | {ro:+14.4f} | {ru:+14.4f} | {rm:+15.4f} | {rou:+14.4f}")

    # Compare full-length (N=256) 64-avg SNR!
    print(f"\n64-avg N=256 SNR: Ora vs h64 = {snr_db(ho, h64):.2f} dB | uDC vs h64 = {snr_db(hu, h64):.2f} dB | onS0 vs h64 = {snr_db(hm, h64):.2f} dB | Ora vs uDC = {snr_db(ho, hu):.2f} dB | Ora vs onS0 = {snr_db(ho, hm):.2f} dB")


if __name__ == "__main__":
    main()
