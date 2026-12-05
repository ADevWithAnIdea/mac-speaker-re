"""Probe 10: Black-box characterization & clean-room verification of Stage 01 AULoudnessNormalizer (ldnm).

Strict clean-room methodology (only public CoreAudio AU APIs via universal_host and
public parameter introspection in AID37_general.json).

Discoveries verified by this probe:
  1. Volume invariance (`mvsc`):
       - 0 ULP byte-exact identical across mvsc = 0.25, 0.5, 0.75, 1.0.
  2. Audio path, latency & 200 Hz 3-tier TDF-II gain smoother (0 ULP):
       - Exact 144-sample stereo lookahead delay (lookahead delay = 3 ms @ 48 kHz).
       - Pure broadband L/R-linked scalar multiplier: y_L[i] = g[i] * x_L[i - 144],
         y_R[i] = g[i] * x_R[i - 144].
       - Per-sample gain smoother is a 200.0 Hz 1st-order bilinear Butterworth LPF
         in Apple's 3-tier vectorized TDF-II biquad (8-wide -> 4-wide -> scalar),
         b0 = b1 = f32(k/(1+k)), b2 = 0, a1 = f32((k-1)/(1+k)), a2 = 0,
         k = tan(pi * 200 / 48000), initialized at z1 = f32(g_init * (1 - b0)).
       - Verified 0 ULP across bs = 1, 4, 8, 16, 64, 512 (reproducing the exact
         scalar/4-wide/8-wide DC gain fingerprints 0x4020c2bf / 0x4020c2b8 / 0x4020c2ba
         at +8 dB and 0x3fb12b21 / 0x3fb12b20 / 0x3fb12b1c at L = -18 LKFS), and
         0/512 diffs (0 ULP) on gain-step transitions.
       - Block-size dependence (35.7 dB between bs=512 and bs=256 on system_sounds):
         each render call is sliced at max 512 samples; the sidechain detector runs
         over all n samples of the chunk, evaluates ONE target linear gain u at the
         end of the chunk, and feeds constant u for all n samples into the 200 Hz LPF.
  3. Static gain curve f(L) (9/13 knots literal 0 ULP, max 1 ULP across [-40, 0] dB):
       - AID37_general runs enable AGC = 0, enable compressor = 1, gain curve = 0,
         target T = -12 LKFS, max gain M = 8 dB, upwards range U = 9 dB,
         downward range D = 10 dB, expected reset loudness = -18 LKFS.
       - Exact uniform cubic B-spline on knots L_k = T + 5.5*k sampled from the
         piecewise-linear asymptote (ceiling +M below T-(M+U)=-29, upward slope
         -M/(M+U) = -8/17 on [-29, -12], downward slope -(|T|-D)/|T| = -1/6 above -12),
         converted via float32 expf((float)gdb * (float)(M_LN10 / 20.0)).
  4. Sidechain weighting filter & shared 30.0 ms power LPF (vDSP_biquadm):
       - ITU-R BS.1770-4 Stage 1 high-shelf -> Stage 2 (2nd-order Butterworth HPF
         at 80 Hz when enable side-chain high pass = 1, replacing BS.1770 RLB HPF),
         realized via native Accelerate vDSP_biquadm (2 sections x 2 channels,
         f32-quantized coefficients).
       - Stereo power sum p[n] = w_L[n]^2 + w_R[n]^2 -> shared 30.0 ms 1-pole LPF
         p_fast via native Accelerate vDSP_biquadm (1 section x 1 channel, pre-charged
         at reset to exact -70.0 LKFS = 1.17246e-7).
  5. 3-branch loudness estimator L_eff = max(L_det1, L_det2, L_det3):
       - Det 1 (max(p_fast) over sample_idx % 64 == 0 per render chunk, evaluated
         once per chunk with dt_c): -8.0 dB attack / -1.0 dB release target
         (48.35 ms hysteresis), Forward-Euler adaptive release tau (64.0 s -> 0.064 s,
         T_adapt = 0.64 s while L_f8 > -70 dB), empirical chunk_idx == 1 sidechain
         biquadm reset. Verified 130.2-145.4 dB SNR (2-13 ULP) across 80 Hz / 1 kHz /
         4 kHz onset, cold release, and mid-adaptation across bs=32..512.
       - Det 2 (512-sample hop): 95-block (1.013 s) sliding median directly on
         p_fast initialized to p_init_b2 = 10^(L_init/10) -> -5.0 dB attack /
         0.0 dB release target with tau_b2 = 2.31601 s (138.9 dB / 13 ULP attack,
         132.9 dB / 13 ULP release).
       - Det 3 (4096-sample hop at sample_idx % 4096 == 0, push k>=4, out k>=5):
         exact 0.8000 s (600 x 64-sample hops) boxcar directly on p_fast -> 3-slot
         4096-sample FIFO (pm_fifo[3]) -> ITU-R BS.1770 (-0.691 dB) 701-bin 0.1 dB
         leaky histogram [-70.0, 0.0] LKFS (bin = 700 + round(L * 10.01),
         bin_p[j] = 10^((-70 + 0.1*j + 0.691)/10), W_init = 0.960/(4096/sr) = 11.25),
         absolute gate Lm > -70.0 LKFS, gated relative gate p_gate (init 0.0,
         1.000 s LPF on delayed p_m updated only when Lm > -70.0 LKFS, -20.0 dB
         summation gate), ungated-CDF adaptive tau(R) skipping bin b_I itself
         (W_gt == 0 && W_lt > 0 -> tau = 2.0 s, else R = W_lt / W_gt ramping
         linearly on [1.29, 3.18] from 5.0 s -> 2.0 s), rise-unlock guard
         (512-sample max8 binary unlock + s-512 crossing clamp when
         L_d3_track == L_I_old), and per-chunk valley-to-onset -1.500 dB
         quiet-onset detector (slope < (n/512)^0.80) shifting L_d3_track, L_I,
         L_det3, hist_w (15 bins), and pm_fifo[0..2] by -1.500 dB (with
         transient sub-512 -1.500 dB L_eff dip cleared at %512 == 0).
"""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DC_PROBE = 1.0 / 65536.0


def _rfft_power_pure(buf: list[float]) -> list[float]:
    """Pure-Python Cooley-Tukey radix-2 FFT returning one-sided power spectrum."""
    n = len(buf)
    re = list(buf)
    im = [0.0] * n
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
    # Butterfly stages
    size = 2
    while size <= n:
        half = size >> 1
        ang = -2.0 * math.pi / size
        w_step_r = math.cos(ang)
        w_step_i = math.sin(ang)
        for start in range(0, n, size):
            wr, wi = 1.0, 0.0
            for k in range(half):
                u_r = re[start + k]
                u_i = im[start + k]
                v_r = re[start + k + half] * wr - im[start + k + half] * wi
                v_i = re[start + k + half] * wi + im[start + k + half] * wr
                re[start + k] = u_r + v_r
                im[start + k] = u_i + v_i
                re[start + k + half] = u_r - v_r
                im[start + k + half] = u_i - v_i
                wr, wi = wr * w_step_r - wi * w_step_i, wr * w_step_i + wi * w_step_r
        size <<= 1
    return [re[k] * re[k] + im[k] * im[k] for k in range(n // 2 + 1)]


def third_octave_err_db(ref: array.array, pred: array.array, sr: int = SR) -> tuple[float, float]:
    """Compute mean and worst 1/3-octave band magnitude error (dB) over 50 Hz - 16 kHz."""
    nfft = 1024
    hop = 2048
    n_frames = len(ref) // 2
    if n_frames < nfft + 144:
        return 0.0, 0.0
    win = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (nfft - 1)) for i in range(nfft)]
    pr = [0.0] * (nfft // 2 + 1)
    pp = [0.0] * (nfft // 2 + 1)
    for start in range(144, n_frames - nfft + 1, hop):
        for ch in range(2):
            xr = [ref[2 * (start + i) + ch] * win[i] for i in range(nfft)]
            xp = [pred[2 * (start + i) + ch] * win[i] for i in range(nfft)]
            sr_p = _rfft_power_pure(xr)
            sp_p = _rfft_power_pure(xp)
            for k in range(nfft // 2 + 1):
                pr[k] += sr_p[k]
                pp[k] += sp_p[k]
    df = sr / nfft
    centers = [50.0 * (2.0 ** (k / 3.0)) for k in range(26)]
    errs = []
    for fc in centers:
        if fc > 16000.0:
            break
        lo = fc / (2.0 ** (1.0 / 6.0))
        hi = fc * (2.0 ** (1.0 / 6.0))
        k0 = max(1, int(math.ceil(lo / df)))
        k1 = min(nfft // 2, int(math.floor(hi / df)))
        if k1 < k0:
            continue
        er = sum(pr[k0 : k1 + 1])
        ep = sum(pp[k0 : k1 + 1])
        if er > 1e-18:
            errs.append(abs(10.0 * math.log10((ep + 1e-30) / (er + 1e-30))))
    if not errs:
        return 0.0, 0.0
    return sum(errs) / len(errs), max(errs)


def probe_mvsc_invariance() -> None:
    print("=== 1. MVSC INVARIANCE (0.25, 0.5, 0.75 vs 1.0) ===")
    n = 4096
    x = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        s = 0.25 * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2 * i] = s
        x[2 * i + 1] = s
    y100 = oracle.run_box("Norm", x, 2, mvsc=1.0, block_size=512)
    for v in (0.25, 0.5, 0.75):
        yv = oracle.run_box("Norm", x, 2, mvsc=v, block_size=512)
        print("  " + oracle.fmt_cmp(f"mvsc={v} vs 1.0", oracle.compare_f32(y100, yv)))


def probe_quiet_and_smoother_0ulp() -> None:
    print("\n=== 2. QUIET DC / 3-TIER TDF-II 200 Hz SMOOTHER (0 ULP ACROSS BLOCK SIZES) ===")
    n = 512
    x_dc = array.array("f", [DC_PROBE] * (2 * n))
    for bs in (1, 4, 8, 16, 64, 256, 512):
        ref = oracle.run_box("Norm", x_dc, 2, block_size=bs)
        pred = Stage01Norm.from_introspect("Norm").process_interleaved(x_dc, 2, bs)
        print("  " + oracle.fmt_cmp(f"L=-18 quiet DC bs={bs:3d}", oracle.compare_f32(ref, pred)))

    print("\n--- Static cubic B-spline gain curve sweep (param 28 = -40..0 dB, bs=512) ---")
    max_err_db = 0.0
    max_ulp_all = 0
    for L in (-40, -34, -30, -29, -28, -24, -20, -18, -14, -12, -10, -6, 0):
        ref = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, float(L))])
        pred = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, 512)
        res = oracle.compare_f32(ref, pred)
        g_ref = ref[2 * 511] / DC_PROBE
        g_prd = pred[2 * 511] / DC_PROBE
        err_db = abs(20.0 * math.log10(g_prd / g_ref))
        max_err_db = max(max_err_db, err_db)
        max_ulp_all = max(max_ulp_all, res["max_ulp"])
        print(f"  L={L:3d}: {oracle.fmt_cmp('curve', res)} (dB_err={err_db:.7f})")
    print(f"  Summary: max_err_db={max_err_db:.7f} dB, max_ulp={max_ulp_all}")


def probe_stereo_power_and_step() -> None:
    print("\n=== 3. STEREO POWER SUM & STEP TRANSIENT (bs=64, 256, 512) ===")
    n = 4096
    x_mono = array.array("f", [0.0] * (2 * n))
    x_dual = array.array("f", [0.0] * (2 * n))
    x_inv = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x_mono[2 * i] = s
        x_mono[2 * i + 1] = DC_PROBE
        x_dual[2 * i] = math.sqrt(0.5) * s
        x_dual[2 * i + 1] = math.sqrt(0.5) * s
        x_inv[2 * i] = math.sqrt(0.5) * s
        x_inv[2 * i + 1] = -math.sqrt(0.5) * s
    ym = oracle.run_box("Norm", x_mono, 2, block_size=512)
    yd = oracle.run_box("Norm", x_dual, 2, block_size=512)
    yi = oracle.run_box("Norm", x_inv, 2, block_size=512)
    gm = ym[2 * (n - 1) + 1] / DC_PROBE
    gd = yd[2 * (n - 1)] / x_dual[2 * (n - 1 - 144)]
    gi = yi[2 * (n - 1)] / x_inv[2 * (n - 1 - 144)]
    print(f"  L=1,R=0 g={gm:.8f} | L=R=1/s2 g={gd:.8f} | L=-R=1/s2 g={gi:.8f} (diff={abs(gm-gd):.2e})")

    # Compare model vs oracle on 0 dBFS onset at bs=64, 256, 512
    for bs in (64, 256, 512):
        ref = oracle.run_box("Norm", x_mono, 2, block_size=bs)
        pred = Stage01Norm.from_introspect("Norm").process_interleaved(x_mono, 2, bs)
        print("  " + oracle.fmt_cmp(f"1kHz 0dBFS onset (bs={bs:3d})", oracle.compare_f32(ref, pred)))

    # Compare model vs oracle on 80 Hz and 4 kHz 0 dBFS onset (verifying vDSP_biquadm weighting + p_fast)
    for freq in (80.0, 4000.0):
        x_f = array.array("f", [0.0] * (2 * n))
        for i in range(n):
            x_f[2 * i] = math.sin(2.0 * math.pi * freq * i / SR)
            x_f[2 * i + 1] = DC_PROBE
        ref_f = oracle.run_box("Norm", x_f, 2, block_size=512)
        pred_f = Stage01Norm.from_introspect("Norm").process_interleaved(x_f, 2, 512)
        print("  " + oracle.fmt_cmp(f"{int(freq):4d}Hz 0dBFS onset (vDSP_biquadm, bs=512)", oracle.compare_f32(ref_f, pred_f)))

    # Compare model vs oracle on Branch 1 release transient (0.2 s 0 dBFS burst -> 0.4 s -60 dBFS probe)
    n_rel = int(SR * 0.6)
    n_burst = int(SR * 0.2)
    a_probe = 10.0 ** (-60.0 / 20.0)
    x_rel = array.array("f", [0.0] * (2 * n_rel))
    for i in range(n_rel):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR)
        amp = 1.0 if i < n_burst else a_probe
        x_rel[2 * i] = s * amp
        x_rel[2 * i + 1] = s * amp
    for bs in (64, 512):
        ref_rel = oracle.run_box("Norm", x_rel, 2, block_size=bs)
        pred_rel = Stage01Norm.from_introspect("Norm").process_interleaved(x_rel, 2, bs)
        print("  " + oracle.fmt_cmp(f"1kHz 0->-60dBFS release (cold, bs={bs:3d})", oracle.compare_f32(ref_rel, pred_rel)))

    # Compare model vs oracle on Branch 1 mid-adaptation release (0.1 s 0 dBFS -> 0.5 s -24 dBFS)
    n_mid_on = int(SR * 0.1)
    a24 = 10.0 ** (-24.0 / 20.0)
    x_mid = array.array("f", [0.0] * (2 * n_rel))
    for i in range(n_rel):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR)
        amp = 1.0 if i < n_mid_on else a24
        x_mid[2 * i] = s * amp
        x_mid[2 * i + 1] = s * amp
    for bs in (32, 64, 256, 512):
        ref_mid = oracle.run_box("Norm", x_mid, 2, block_size=bs)
        pred_mid = Stage01Norm.from_introspect("Norm").process_interleaved(x_mid, 2, bs)
        print("  " + oracle.fmt_cmp(f"1kHz 0->-24dBFS mid-adapt (bs={bs:3d})", oracle.compare_f32(ref_mid, pred_mid)))

    # Compare model vs oracle on Branch 2 isolated attack (-12 dBFS stereo sine, 0..1.35 s, where B1 < -18 and B2 wins)
    n_b2 = 64 * 512
    a12 = 0.25
    x_b2 = array.array("f", [0.0] * (2 * n_b2))
    for i in range(n_b2):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a12
        x_b2[2 * i] = s
        x_b2[2 * i + 1] = s
    ref_b2 = oracle.run_box("Norm", x_b2, 2, block_size=512)
    pred_b2 = Stage01Norm.from_introspect("Norm").process_interleaved(x_b2, 2, 512)
    print("  " + oracle.fmt_cmp("Branch 2 -12dBFS attack (bs=512)", oracle.compare_f32(ref_b2, pred_b2)))

    # Compare model vs oracle on Branch 2 isolated release (-12 dBFS 75 blks -> -36 dBFS 150 blks, p28=-36)
    n1_b2r = 75 * 512
    n2_b2r = 150 * 512
    a12_r = 10.0 ** (-12.0 / 20.0)
    a36_r = 10.0 ** (-36.0 / 20.0)
    x_b2r = array.array("f", [0.0] * (2 * (n1_b2r + n2_b2r)))
    for i in range(n1_b2r + n2_b2r):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * (a12_r if i < n1_b2r else a36_r)
        x_b2r[2 * i] = s
        x_b2r[2 * i + 1] = s
    ref_b2r = oracle.run_box("Norm", x_b2r, 2, block_size=512, overrides=[("Norm", 28, -36.0)])
    pred_b2r = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=-36.0).process_interleaved(x_b2r, 2, 512)
    print(
        "  "
        + oracle.fmt_cmp(
            "Branch 2 -12->-36dBFS release (b=120..170, bs=512)",
            oracle.compare_f32(ref_b2r[2 * 120 * 512 : 2 * 170 * 512], pred_b2r[2 * 120 * 512 : 2 * 170 * 512]),
        )
    )


def probe_branch3_isolation() -> None:
    print("\n=== 4. BRANCH 3 ISOLATION (ADAPTIVE tau(CDF), RELATIVE GATE, QUIET-ONSET -1.5 dB) ===")
    # 4a. Adaptive tau(CDF) step-down: 10.24 s @ -14 dBFS -> 10.24 s @ -34 dBFS (stereo 1 kHz)
    n_seg = 120 * 4096
    a14 = 10.0 ** (-14.0 / 20.0)
    a34 = 10.0 ** (-34.0 / 20.0)
    x_b3 = array.array("f", [0.0] * (2 * 2 * n_seg))
    for i in range(2 * n_seg):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * (a14 if i < n_seg else a34)
        x_b3[2 * i] = s
        x_b3[2 * i + 1] = s
    ref_b3 = oracle.run_box("Norm", x_b3, 2, block_size=512)
    pred_b3 = Stage01Norm.from_introspect("Norm").process_interleaved(x_b3, 2, 512)
    print("  " + oracle.fmt_cmp("B3 step-down -14->-34 dBFS (tau(CDF))", oracle.compare_f32(ref_b3, pred_b3)))

    # 4b. Relative gate unfreeze: 4.0 s @ -14 dBFS -> 8.0 s @ -54 dBFS (p_gate 1.0 s LPF, G=20 dB)
    n1 = 47 * 4096
    n2 = 94 * 4096
    a54 = 10.0 ** (-54.0 / 20.0)
    x_rg = array.array("f", [0.0] * (2 * (n1 + n2)))
    for i in range(n1 + n2):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * (a14 if i < n1 else a54)
        x_rg[2 * i] = s
        x_rg[2 * i + 1] = s
    ref_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
    pred_rg = Stage01Norm.from_introspect("Norm").process_interleaved(x_rg, 2, 512)
    print("  " + oracle.fmt_cmp("B3 relative gate -14->-54 dBFS", oracle.compare_f32(ref_rg, pred_rg)))

    # 4c. Quiet-onset -1.500 dB drop: 1.07 s silence -> 0.53 s @ -40 dBFS
    n_sil = 100 * 512
    n_q = 50 * 512
    a40 = 10.0 ** (-40.0 / 20.0)
    x_on = array.array("f", [0.0] * (2 * (n_sil + n_q)))
    for i in range(n_sil, n_sil + n_q):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a40
        x_on[2 * i] = s
        x_on[2 * i + 1] = s
    for bs_on in (512, 256):
        ref_on = oracle.run_box("Norm", x_on, 2, block_size=bs_on)
        pred_on = Stage01Norm.from_introspect("Norm").process_interleaved(x_on, 2, bs_on)
        print("  " + oracle.fmt_cmp(f"B3 quiet-onset -1.500 dB drop (bs={bs_on})", oracle.compare_f32(ref_on, pred_on)))

    # 4d. B3 3-level adaptive forgetting: 96k @ -14 -> 48k @ -20 -> 96k @ -30 dBFS (p28=-14)
    n3_1 = 96 * 4096
    n3_2 = 48 * 4096
    n3_3 = 96 * 4096
    a20 = 10.0 ** (-20.0 / 20.0)
    a30 = 10.0 ** (-30.0 / 20.0)
    x_3l = array.array("f", [0.0] * (2 * (n3_1 + n3_2 + n3_3)))
    for i in range(n3_1 + n3_2 + n3_3):
        amp = a14 if i < n3_1 else (a20 if i < n3_1 + n3_2 else a30)
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
        x_3l[2 * i] = s
        x_3l[2 * i + 1] = s
    ref_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    pred_3l = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=-14.0).process_interleaved(x_3l, 2, 512)
    print("  " + oracle.fmt_cmp("B3 3-level -14->-20->-30 dBFS (b_I skip)", oracle.compare_f32(ref_3l, pred_3l)))

    # 4e. B3 step-up adaptive forgetting: 120k @ -28 -> 120k @ -22 dBFS (p28=-28)
    n_up = 120 * 4096
    a28 = 10.0 ** (-28.0 / 20.0)
    a22 = 10.0 ** (-22.0 / 20.0)
    x_up = array.array("f", [0.0] * (2 * 2 * n_up))
    for i in range(2 * n_up):
        amp = a28 if i < n_up else a22
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
        x_up[2 * i] = s
        x_up[2 * i + 1] = s
    ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
    pred_up = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=-28.0).process_interleaved(x_up, 2, 512)
    print("  " + oracle.fmt_cmp("B3 step-up -28->-22 dBFS (b_I skip + clamp)", oracle.compare_f32(ref_up, pred_up)))

    # 4f. B3 long-steady step-down: 240k @ -14 -> 120k @ -24 dBFS (p28=-14; exercises W_gt==0 && W_lt>0 -> tau=2.0 s)
    n_ls1 = 240 * 4096
    n_ls2 = 120 * 4096
    a24 = 10.0 ** (-24.0 / 20.0)
    x_ls = array.array("f", [0.0] * (2 * (n_ls1 + n_ls2)))
    for i in range(n_ls1 + n_ls2):
        amp = a14 if i < n_ls1 else a24
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
        x_ls[2 * i] = s
        x_ls[2 * i + 1] = s
    ref_ls = oracle.run_box("Norm", x_ls, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    pred_ls = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=-14.0).process_interleaved(x_ls, 2, 512)
    print("  " + oracle.fmt_cmp("B3 long-steady -14(240k)->-24 dBFS (Wgt==0->2s)", oracle.compare_f32(ref_ls, pred_ls)))


def probe_real_audio_suite() -> None:
    print("\n=== 5. FULL REAL AUDIO VERIFICATION (bs=512 AND bs=256) ===")
    clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
    for bs in (512, 256):
        print(f"\n--- Block size bs={bs} ---")
        snrs = []
        for clip in clips:
            cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
            xin = oracle.read_f32(cap_dir / "00_in.f32")
            if bs == 512:
                ref = oracle.read_f32(cap_dir / "01_Norm.f32")
            else:
                ref = oracle.run_box("Norm", xin, 2, block_size=bs)
            pred = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, bs)
            res = oracle.compare_f32(ref, pred)
            snrs.append(res["snr_db"])
            m_oct, w_oct = third_octave_err_db(ref, pred)
            print(
                f"  {clip:16s}: SNR={res['snr_db']:6.2f} dB, max_abs={res['max_abs']:.3e}, "
                f"1/3-oct mean={m_oct:.4f} dB, worst={w_oct:.4f} dB, "
                f"diffs={res['diffs']}/{res['n']} ({100.0*res['diffs']/res['n']:.2f}%)"
            )
        print(f"  5-track mean SNR (bs={bs}): {sum(snrs)/len(snrs):.2f} dB")


if __name__ == "__main__":
    probe_mvsc_invariance()
    probe_quiet_and_smoother_0ulp()
    probe_stereo_power_and_step()
    probe_branch3_isolation()
    probe_real_audio_suite()
