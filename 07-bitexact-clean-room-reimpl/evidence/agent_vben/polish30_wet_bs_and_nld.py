import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib_w = ctypes.CDLL(str(SCRATCH / "libwet_probe.dylib"))
for fn in ("apply_nld3_tanhf", "apply_nld3_vvtanhf", "apply_nld3_f64"):
    getattr(lib_w, fn).argtypes = [_f32p, _f32p, ctypes.c_int]


def main():
    N = 12000
    s60 = array.array("f", [0.0] * (N * 2))
    s80 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v6 = f32(0.4 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        v8 = f32(0.9 * math.sin(2.0 * math.pi * 80.0 * i / 48000.0))
        s60[2 * i] = v6; s60[2 * i + 1] = v6
        s80[2 * i] = v8; s80[2 * i + 1] = v8

    # 1. Check bs = 48 vs 96 vs 192 vs 384 vs 480 (all multiples of 48 = 6*8!) on Mon=3, ALC=0!
    print("=== 1. Check bs multiples of 48 (n8 = multiple of 8!) on Mon=3, ALC=0, 60Hz ===")
    ref48 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=48, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
    for bs in [48, 96, 192, 384, 480, 512]:
        o = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=bs, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
        st = oracle.compare_f32(ref48, o)
        print(f"  bs={bs:3d} vs 48: diffs={st['diffs']:5d}/{N}, snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    # 2. Check our model at bs=48 (where BOTH 48k AND 8k are exact multiples of 8!) on 60Hz & 80Hz!
    #    Test BOTH p5=4,p6=4 (no Butt1) AND stock p5=6,p6=6!
    #    AND test BOTH LR4_LP (p3=4) AND stock LR8_LP (p3=8)!
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]

    print("\n=== 2. Check bs=48 AND bs=1 with p3=4, p5=4, p6=4 (cleanest possible Mon=3 ALC=0!) ===")
    lp4_48 = butt_lp_exact(fc, 2) * 2
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    for bs in [1, 48]:
        for tname, sig in [("60Hz_0.4", s60), ("80Hz_0.9", s80)]:
            oo = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
                ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0),
                ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
            ]), 2)[0]
            inL, inR = oracle.deinterleave(sig, 2)
            N_ = len(inL); K_ = (N_ + 5) // 6
            xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N_)])
            yl = run_t3(lib_bq, lp4_48, xm, bs)
            y8 = array.array("f", [yl[6 * k] for k in range(K_)])
            bs8 = 1 if bs == 1 else (bs // 6)
            for nld_name in ["apply_nld3_tanhf", "apply_nld3_vvtanhf", "apply_nld3_f64"]:
                w8 = array.array("f", [0.0]) * K_
                getattr(lib_w, nld_name)((ctypes.c_float * K_).from_buffer(y8), (ctypes.c_float * K_).from_buffer(w8), K_)
                w_bp = run_t3(lib_bq, hp8_2 + hp8_2 + lp8_2 + lp8_2, w8, bs8)
                up = array.array("f", [0.0]) * N_
                for k in range(K_): up[6 * k] = f32(6.0 * w_bp[k])
                pred = run_t3(lib_bq, ell, up, bs)
                st = oracle.compare_f32(oo, pred)
                print(f"  bs={bs:2d} {tname:8s} {nld_name[11:]:8s}: snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    # 3. WAIT A SECOND! Why was 60Hz_0.4 ONLY ~90 dB on p5=4, p6=4?!
    #    CHECK THE DIFFERENCE SPECTRUM (oo - pred) on 60Hz_0.4 (p3=4, p5=4, p6=4, bs=48)!!
    oo = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    inL, inR = oracle.deinterleave(s60, 2)
    N_ = len(inL); K_ = (N_ + 5) // 6
    xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N_)])
    yl = run_t3(lib_bq, lp4_48, xm, 48)
    y8 = array.array("f", [yl[6 * k] for k in range(K_)])
    w8 = array.array("f", [0.0]) * K_
    lib_w.apply_nld3_tanhf((ctypes.c_float * K_).from_buffer(y8), (ctypes.c_float * K_).from_buffer(w8), K_)
    w_bp = run_t3(lib_bq, hp8_2 + hp8_2 + lp8_2 + lp8_2, w8, 8)
    up = array.array("f", [0.0]) * N_
    for k in range(K_): up[6 * k] = f32(6.0 * w_bp[k])
    pred = run_t3(lib_bq, ell, up, 48)
    err = np.array(oo, dtype=np.float64) - np.array(pred, dtype=np.float64)
    sig_np = np.array(oo, dtype=np.float64)
    # Check harmonics at 60, 120, 180, 240, 300, 360, 420 Hz (steady state [4000:12000])
    E = np.fft.rfft(err[4000:12000])
    S = np.fft.rfft(sig_np[4000:12000])
    freqs = np.fft.rfftfreq(8000, 1.0 / 48000.0)
    print("\n=== 3. Harmonic spectrum of (oo - pred) on 60Hz_0.4 (p3=4, p5=4, p6=4, bs=48) ===")
    for h in [1, 2, 3, 4, 5, 6, 7]:
        f = 60.0 * h
        idx = np.argmin(np.abs(freqs - f))
        sm = abs(S[idx]) / 4000.0; em = abs(E[idx]) / 4000.0
        rel_db = 20 * np.log10(em / max(sm, 1e-15))
        ratio = E[idx] / S[idx] if sm > 1e-9 else 0.0
        print(f"  {f:5.0f} Hz (h={h}): |S|={sm:.4e}, |E|={em:.4e}, E/S={rel_db:+6.2f} dB, Re(E/S)={ratio.real:+.3e}, Im(E/S)={ratio.imag:+.3e}")
    # Also check DC and time-domain envelope of err!
    print(f"  DC: |S|={abs(S[0])/8000:.3e}, |E|={abs(E[0])/8000:.3e}")
    print(f"  First 10 non-zero err samples: {[(n, float(err[n])) for n in range(200) if abs(err[n]) > 1e-7][:8]}")


if __name__ == "__main__":
    main()
