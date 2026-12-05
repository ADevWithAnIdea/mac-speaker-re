import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def main():
    # Use a long white noise N=32768 at fc=230, p3=4 (Mon=2) at BOTH bs=1 and bs=512!
    rng = np.random.default_rng(12345)
    N = 32768
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    lp4 = butt_lp_exact(230.0, 2) * 2
    _, sd_nv = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd_nv)
    s_all0 = [(f32(g_tot), f32(g_tot), f32(0.0), f32(sd_nv[0][3]), f32(0.0))] + [
        (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd_nv[1:]
    ]
    cand = [s_all0[i] for i in (2, 3, 1, 0)]

    for bs in [1, 512]:
        m2 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=bs, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float64)
        yl = run_t3(lib_bq, lp4, xm, bs)
        up = array.array("f", [0.0]) * N
        for k in range(0, N, 6): up[k] = f32(6.0 * yl[k])
        pr = np.array(run_t3(lib_bq, cand, up, bs), dtype=np.float64)

        err = m2 - pr
        snr = 10 * np.log10(np.sum(m2**2) / np.sum(err**2))
        # Decompose err into: (a) coherent transfer function error vs (b) incoherent rounding noise!
        # Use Welch cross-spectral density over 4096-pt Hann blocks!
        M_blk = 4096; hop = 2048
        win = np.hanning(M_blk)
        P_pp = np.zeros(M_blk // 2 + 1)
        P_ee = np.zeros(M_blk // 2 + 1)
        P_ep = np.zeros(M_blk // 2 + 1, dtype=np.complex128)
        for start in range(2048, N - M_blk, hop):
            P = np.fft.rfft(pr[start:start+M_blk] * win)
            E = np.fft.rfft(err[start:start+M_blk] * win)
            P_pp += np.abs(P)**2
            P_ee += np.abs(E)**2
            P_ep += E * np.conj(P)
        freqs = np.fft.rfftfreq(M_blk, 1.0 / 48000.0)
        H_err = P_ep / np.maximum(P_pp, 1e-30)  # (H_ora - H_pred) / H_pred
        coh2 = (np.abs(P_ep)**2) / np.maximum(P_pp * P_ee, 1e-30)

        # Total coherent vs incoherent error power in [0..2200 Hz]!
        mask = freqs <= 2200.0
        p_coh = np.sum(coh2[mask] * P_ee[mask])
        p_inc = np.sum((1.0 - coh2[mask]) * P_ee[mask])
        p_sig = np.sum(P_pp[mask])
        print(f"=== Monitor=2 (fc=230, p3=4, bs={bs:3d}): total SNR={snr:.2f} dB ===")
        print(f"  In [0..2200 Hz]: coherent(TF) SNR = {10*np.log10(p_sig/p_coh):.2f} dB ({100*p_coh/(p_coh+p_inc):.1f}% of err) | incoherent(round) SNR = {10*np.log10(p_sig/p_inc):.2f} dB ({100*p_inc/(p_coh+p_inc):.1f}% of err)")
        for f in [0, 50, 100, 200, 300, 500, 800, 1000, 1200, 1500, 1800, 1950, 2000, 2100]:
            idx = np.argmin(np.abs(freqs - f))
            print(f"    f={freqs[idx]:6.1f} Hz: Re(dH/H)={H_err[idx].real*1e6:+7.3f} ppm | Im(dH/H)={H_err[idx].imag*1e6:+7.3f} ppm | coh^2={coh2[idx]:.3f} | E_rms/P_rms={np.sqrt(P_ee[idx]/max(P_pp[idx],1e-30))*1e6:6.2f} ppm")


if __name__ == "__main__":
    main()
