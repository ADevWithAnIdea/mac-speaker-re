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
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1
from polish34_alc_bass_sines import lib_sm, flat_f32


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp8_48 = butt_lp_exact(fc, 4) * 2
    hp8 = design_butt_hp_exact1(fc, 3, 8000.0, exact_1st=True)
    lp8 = design_butt_lp_exact1(f_hi, 3, 8000.0, exact_1st=True)
    k_hp = math.tan(math.pi * fc / 8000.0); a1_hp = f32((k_hp - 1.0) / (k_hp + 1.0)); b0_hp = f32(f32(1.0 - a1_hp) * 0.5)
    k_lp = math.tan(math.pi * f_hi / 8000.0); a1_lp = f32((k_lp - 1.0) / (k_lp + 1.0)); b0_lp = f32(f32(1.0 + a1_lp) * 0.5)
    hp8[1] = (b0_hp, f32(-b0_hp), f32(0.0), a1_hp, f32(0.0))
    lp8[1] = (b0_lp, b0_lp, f32(0.0), a1_lp, f32(0.0))
    pre = hp8 + hp8 + lp8; post = lp8
    fl = flat_f32(lp8_48); fpr = flat_f32(pre); fpo = flat_f32(post); fel = flat_f32(ell)

    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    oo_bas = oracle.deinterleave(oracle.run_box("VirtBass", x_bas, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
    x_mus = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    oo_mus = oracle.deinterleave(oracle.run_box("VirtBass", x_mus, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]

    def run_p(x, a_att, a_rel, H=4001, th=0.9, init_val=0.001, floor_val=0.05):
        n_fr = len(x) // 2
        out = array.array("f", [0.0]) * n_fr
        lib_sm.run_sm(
            (ctypes.c_float * len(x)).from_buffer(x), (ctypes.c_float * n_fr).from_buffer(out), n_fr, 512,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp8_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(pre),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(post),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            f32(a_att), f32(1.0 - a_att), f32(a_rel), f32(1.0 - a_rel),
            H, f32(th), f32(init_val), f32(floor_val), 0, 2,
        )
        return out

    # 1. Inspect the input waveform of bass_sines around t=0.5..1.1s AND check oo/pred correlation!
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)
    p0 = run_p(x_bas, aa_f, ar_f)
    o_np = np.array(oo_bas, dtype=np.float64); p_np = np.array(p0, dtype=np.float64)
    err = o_np - p_np
    print("=== 1. Check whether bass_sines error is proportional to signal (gain error) or orthogonal ===")
    for w in range(5, 12):
        a, b = w * 4800, (w + 1) * 4800
        g_rel = np.dot(err[a:b], p_np[a:b]) / np.dot(p_np[a:b], p_np[a:b])
        res = err[a:b] - g_rel * p_np[a:b]
        snr_before = 10 * np.log10(np.sum(o_np[a:b]**2) / np.sum(err[a:b]**2))
        snr_after = 10 * np.log10(np.sum(o_np[a:b]**2) / np.sum(res**2))
        print(f"  t=[{w*0.1:3.1f},{(w+1)*0.1:3.1f}s]: g_rel={g_rel*1e6:+8.2f} ppm | snr_before={snr_before:6.2f} -> after_gain={snr_after:6.2f} dB")

    # 2. Check a pure constant-amplitude 60 Hz sine (amp=0.3, N=48000 = 1.0s) with Mon=3, ALC=1!
    print("\n=== 2. Pure 60 Hz sine (amp=0.3, 1.0s) on Mon=3, ALC=1 ===")
    N = 48000
    s60 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = f32(0.3 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        s60[2 * i] = v; s60[2 * i + 1] = v
    oo60 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
    p60 = run_p(s60, aa_f, ar_f)
    o6 = np.array(oo60, dtype=np.float64); p6 = np.array(p60, dtype=np.float64)
    print(f"  Full 1.0s SNR = {oracle.compare_f32(oo60, p60)['snr_db']:.2f} dB, max_abs = {oracle.compare_f32(oo60, p60)['max_abs']:.3e}")
    for w in range(10):
        a, b = w * 4800, (w + 1) * 4800
        e = o6[a:b] - p6[a:b]
        g_rel = np.dot(e, p6[a:b]) / np.dot(p6[a:b], p6[a:b])
        snr = 10 * np.log10(np.sum(o6[a:b]**2) / np.sum(e**2))
        print(f"    t=[{w*0.1:3.1f},{(w+1)*0.1:3.1f}s]: g_rel={g_rel*1e6:+8.2f} ppm | snr={snr:6.2f} dB | max_err={np.max(np.abs(e)):.3e}")

    # 3. Sweep a_att (tau_att in ms), a_rel (tau_rel in ms), and th on bass_sines & music_synth & s60!
    print("\n=== 3. Sweep a_att on bass_sines, music_synth, 60Hz ===")
    for k_att in [1.0, 2.0, 2.2, 2.302585, 2.4, 2.45, 2.5, 2.55, 2.6, 3.0, 4.0, 5.0]:
        aa = f32(1.0 - libm.expf(ctypes.c_float(-k_att)))
        sb = oracle.compare_f32(oo_bas, run_p(x_bas, aa, ar_f))["snr_db"]
        sm = oracle.compare_f32(oo_mus, run_p(x_mus, aa, ar_f))["snr_db"]
        s6 = oracle.compare_f32(oo60, run_p(s60, aa, ar_f))["snr_db"]
        print(f"  k_att={k_att:8.5f} (a_att={aa:.7f}): bass={sb:6.2f} | music={sm:6.2f} | 60Hz={s6:6.2f}")

    print("\n=== 4. Sweep a_rel around 1/4000 on bass_sines, music_synth, 60Hz ===")
    for denom in [3800, 3900, 3990, 4000, 4010, 4100, 4200]:
        ar = f32(1.0 - libm.expf(ctypes.c_float(f32(-1.0 / denom))))
        sb = oracle.compare_f32(oo_bas, run_p(x_bas, aa_f, ar))["snr_db"]
        sm = oracle.compare_f32(oo_mus, run_p(x_mus, aa_f, ar))["snr_db"]
        s6 = oracle.compare_f32(oo60, run_p(s60, aa_f, ar))["snr_db"]
        print(f"  denom={denom:4d} (a_rel={ar:.8f}): bass={sb:6.2f} | music={sm:6.2f} | 60Hz={s6:6.2f}")

    print("\n=== 5. Sweep th (hold-reset threshold) on bass_sines, music_synth, 60Hz ===")
    for th in [0.0, 0.5, 0.8, 0.85, 0.89, 0.9, 0.91, 0.95, 0.99, 1.0]:
        sb = oracle.compare_f32(oo_bas, run_p(x_bas, aa_f, ar_f, th=th))["snr_db"]
        sm = oracle.compare_f32(oo_mus, run_p(x_mus, aa_f, ar_f, th=th))["snr_db"]
        s6 = oracle.compare_f32(oo60, run_p(s60, aa_f, ar_f, th=th))["snr_db"]
        print(f"  th={th:4.2f}: bass={sb:6.2f} | music={sm:6.2f} | 60Hz={s6:6.2f}")


if __name__ == "__main__":
    main()
