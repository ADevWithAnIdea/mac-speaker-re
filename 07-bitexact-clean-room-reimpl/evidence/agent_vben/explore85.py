import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from explore73 import butt_hp_48k_exact, butt_ap_exact, run_bqm_2ch, lib_bq, f32


def main():
    # 1. Check sensitivity of ellip(7, Rp, Rs, Wn) around (1.0, 100.0, 1/12) for h[0] and h[1]/h[0]!
    sos0 = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    h0 = sosfilt(sos0, np.array([1.0] + [0.0] * 10))
    # Measured from explore84:
    #   h_AI[0] = 2.0610586942e-05  (rel +1.133e-6 vs scipy 2.0610563582e-05)
    #   h[1]/h[0] = 3.1153267581    (diff -5.269e-7 vs scipy 3.1153272850)
    #   h[2]/h[0] = 6.8470608165    (diff -2.365e-6 vs scipy 6.8470631810)
    print("=== 1. Check ellip(7, Rp, Rs, Wn) Jacobian vs measured h[0..5] ===")
    for name, (rp, rs, wn) in [
        ("f32(1/12)", (1.0, 100.0, f32(1.0 / 12.0))),
        ("0.0833333", (1.0, 100.0, 0.0833333)),
        ("0.08333333", (1.0, 100.0, 0.08333333)),
        ("0.08333334", (1.0, 100.0, 0.08333334)),
        ("fp=2000.0003", (1.0, 100.0, 2000.0003 / 24000.0)),
        ("Rs=99.9999", (1.0, 99.9999, 1.0 / 12.0)),
        ("Rp=1.00001", (1.00001, 100.0, 1.0 / 12.0)),
    ]:
        s = ellip(7, rp, rs, wn, output="sos")
        h = sosfilt(s, np.array([1.0] + [0.0] * 10))
        print(f"  {name:14s}: h0_rel={(h[0]-2.0610586942e-5)/2.0610586942e-5:+.3e}  r1_diff={h[1]/h[0]-3.1153267581:+.3e}  r2_diff={h[2]/h[0]-6.8470608165:+.3e}")

    # 2. Check Dry_full (Monitor=1, p7=-100dB, p8=0dB) on white noise across bs=1, 2, 4, 8, 48, 512!
    print("\n=== 2. Probe Dry_full (p7=-100, p8=0) on white noise across block sizes ===")
    rng = np.random.default_rng(42)
    N = 1024
    s = array.array("f", [float(rng.uniform(-0.5, 0.5)) for _ in range(N * 2)])
    inL, inR = oracle.deinterleave(s, 2)
    xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])

    fc = 119.65323638916016; f_hi = 374.98126220703125
    hp4 = butt_hp_48k_exact(fc, 4, 48000.0)
    ap_lo_48 = butt_ap_exact(fc, 3, 48000.0, exact_119_fix=True)
    ap_hi_48 = butt_ap_exact(f_hi, 3, 48000.0)
    dry_sos = hp4 + hp4 + ap_lo_48 + ap_hi_48
    lp4 = butt_lp_exact(fc, 4) * 2
    ap_lo_8k = butt_ap_exact(fc, 3, 8000.0)
    ap_hi_8k = butt_ap_exact(f_hi, 3, 8000.0)

    # Use scipy ellip(7, 1, 100, 1/12) with perm=(2, 3, 1, 0) (all gain on s0 -> 121.12 dB)
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    ell_secs = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos_sc]
    ell_ord = [ell_secs[2], ell_secs[3], ell_secs[1], ell_secs[0]]

    # First check oracle block-size behavior on Dry_low = Dry_full - Dry_HP!
    for bs in (1, 2, 4, 8, 24, 48, 512):
        # Set p7 = -200 dB? Check min of p7! In AID37, p7 min might be -96 or -100, let's check p7=-100 & p0=0!
        # Wait: even cleaner, subtract Stereo Dry HP (which we know to 0 ULP!) from Dry_full!
        o_full = oracle.run_box("VirtBass", s, block_size=bs, overrides=[
            ("VirtBass", 1, 1.0), ("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0), ("VirtBass", 0, 0.0)
        ])
        oL, oR = oracle.deinterleave(o_full, 2)
        dL, dR = run_bqm_2ch(dry_sos, inL, inR, bs)
        # Check L - dL vs R - dR! They MUST be identical (mono low-end added equally to L and R!)
        lowL = array.array("f", [oL[i] - dL[i] for i in range(N)])
        lowR = array.array("f", [oR[i] - dR[i] for i in range(N)])

        # Our model of low-end:
        y_lp = run_t3(lib_bq, lp4, xm, bs)
        K = (N + 5) // 6
        y_8k = array.array("f", [y_lp[6 * k] for k in range(K)])
        # Run AP_8k with bs_8k = max(1, bs//6) (wait: exact block sizes at 8kHz!)
        # For exact chunking: simulate per-block decimation!
        dl_8k = run_t3(lib_bq, ap_lo_8k + ap_hi_8k, y_8k, max(1, bs // 6))
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6 * k] = f32(6.0 * dl_8k[k])
        low_pred = run_t3(lib_bq, ell_ord, up, bs)

        predL = array.array("f", [f32(dL[i] + low_pred[i]) for i in range(N)])
        predR = array.array("f", [f32(dR[i] + low_pred[i]) for i in range(N)])
        c_full = oracle.compare_f32(oL, predL)
        c_low = oracle.compare_f32(lowL, low_pred)
        print(f"  bs={bs:3d}: full_L SNR={c_full['snr_db']:6.2f}dB (ulp={c_full['max_ulp']:5d}) | low_only SNR={c_low['snr_db']:6.2f}dB (max_abs={c_low['max_abs']:.3e})")

    # 3. Check EXACT p7 (Harmonic Gain) and p8 (Low End Blend In Gain) and p13/p14 (Input/Output Gain)!
    print("\n=== 3. Check p7, p8, p13, p14 dB-to-linear gain behavior ===")
    # Check p8 = -6.0 dB vs p8 = 0.0 dB on Dry_low (with p7=-100, ALC=0)
    o0 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 1.0), ("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0), ("VirtBass", 0, 0.0)
    ]), 2)[0]
    o6 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 1.0), ("VirtBass", 7, -100.0), ("VirtBass", 8, -6.0), ("VirtBass", 0, 0.0)
    ]), 2)[0]
    dL, _ = run_bqm_2ch(dry_sos, inL, inR, 512)
    l0 = np.array([o0[i] - dL[i] for i in range(N)])
    l6 = np.array([o6[i] - dL[i] for i in range(N)])
    rat = np.sum(l6 * l0) / np.sum(l0**2)
    print(f"  p8=-6 dB ratio: meas={rat:.10f}, 10^(-6/20)={10**(-6/20):.10f}")
    # Also check p8 = -100 dB (is it 10^(-5) or muted?)
    o100 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
        ("VirtBass", 1, 1.0), ("VirtBass", 7, -100.0), ("VirtBass", 8, -100.0), ("VirtBass", 0, 0.0)
    ]), 2)[0]
    l100 = np.array([o100[i] - dL[i] for i in range(N)])
    print(f"  p8=-100 dB max|low|: {np.max(np.abs(l100)):.4e} (vs p8=0: {np.max(np.abs(l0)):.4e}, ratio={np.max(np.abs(l100))/np.max(np.abs(l0)):.4e})")


if __name__ == "__main__":
    main()
