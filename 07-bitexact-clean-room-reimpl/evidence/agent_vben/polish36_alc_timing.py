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
from polish31_wet_exact import run_m3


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

    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)

    N = 48000
    s60 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = f32(0.3 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
        s60[2 * i] = v; s60[2 * i + 1] = v
    x_bas = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    x_mus = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    x_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    x_spc = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Poff" / "01_Norm.f32")[:96000 * 2]

    sigs = {}
    for nm, sig in [("60Hz", s60), ("bass", x_bas), ("mus ", x_mus), ("sys ", x_sys), ("spc ", x_spc)]:
        oo = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
        sigs[nm] = (sig, oo)

    # 1. Check z_pre placement (pre_dly=1,post_dly=1 vs pre_dly=0,post_dly=2!)
    #    Wait: run_m3 only supports post_dly in {0,1}, so let's also check if p5=4, p6=4 (NO z^-1 AT ALL!)
    #    STILL has the 95 dB onset error on 60Hz and 85 dB error on bass_sines!!
    print("=== 1. Isolate ALC=1 with p3=4, p5=4, p6=4 (ZERO z^-1 delays, ZERO Butt1!) ===")
    lp4_48 = butt_lp_exact(fc, 2) * 2
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    for nm, sig in [("60Hz", s60), ("bass", x_bas), ("mus ", x_mus), ("sys ", x_sys)]:
        oo = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=48, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        pred = run_m3(sig, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                      nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                      a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
        st = oracle.compare_f32(oo, pred)
        print(f"  p3=4,p5=4,p6=4 (bs=48) {nm}: snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    # 2. Check block-size dependence of ALC=1 on 60Hz (bs=6, 24, 48, 96, 480, 512)!
    print("\n=== 2. Check bs=48 vs 96 vs 480 on Mon=3, ALC=1, 60Hz (is ALC sample-by-sample or block-based?!) ===")
    ref48 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=48, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
    for bs in [48, 96, 192, 480, 512]:
        o = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=bs, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
        st = oracle.compare_f32(ref48, o)
        print(f"  bs={bs:3d} vs 48: diffs={st['diffs']:5d}/{N}, snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}")

    # 3. Inspect EXACT sample-by-sample error at onset of 60Hz (p3=4, p5=4, p6=4, bs=48) AND compare ALC=0 vs ALC=1!
    print("\n=== 3. Fine sweep of k_att, init_val, floor_val, AND check WHERE 60Hz onset error peaks! ===")
    oo60_4 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    p60_4 = run_m3(s60, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                   nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                   a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001)
    o_np = np.array(oo60_4, dtype=np.float64); p_np = np.array(p60_4, dtype=np.float64)
    err = o_np - p_np
    for w in range(10):
        a, b = w * 480, (w + 1) * 480  # 10 ms windows in first 100 ms!
        print(f"  t=[{w*10:3d},{(w+1)*10:3d}ms]: sig_max={np.max(np.abs(o_np[a:b])):.4f} err_max={np.max(np.abs(err[a:b])):.3e} snr={10*np.log10(np.sum(o_np[a:b]**2)/max(np.sum(err[a:b]**2),1e-30)):6.2f} dB")

    # Test init_val and floor_val and fine k_att!
    print("\n  Sweep init_val on 60Hz (p3=4,p5=4,p6=4, bs=48):")
    for iv in [0.0, 1e-6, 1e-4, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.05]:
        p = run_m3(s60, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0,
                   nld_mode=1, alc_on=1, alc_mode=0, div_mode=2,
                   a_att=aa_f, b_att=ba_f, a_rel=ar_f, b_rel=br_f, H=4001, init_val=iv)
        print(f"    init={iv:8.6f}: snr={oracle.compare_f32(oo60_4, p)['snr_db']:6.2f} dB, max_abs={oracle.compare_f32(oo60_4, p)['max_abs']:.3e}")

    print("\n  Sweep k_att fine [2.49..2.51] on 60Hz & bass_sines (p3=4,p5=4,p6=4, bs=48):")
    oob_4 = oracle.deinterleave(oracle.run_box("VirtBass", x_bas, block_size=48, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0),
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    for ka in [2.495, 2.498, 2.499, 2.500, 2.501, 2.502, 2.505]:
        aa = f32(1.0 - libm.expf(ctypes.c_float(-ka)))
        s6 = oracle.compare_f32(oo60_4, run_m3(s60, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0, nld_mode=1, alc_on=1, alc_mode=0, div_mode=2, a_att=aa, b_att=f32(1-aa), a_rel=ar_f, b_rel=br_f, H=4001))["snr_db"]
        sb = oracle.compare_f32(oob_4, run_m3(x_bas, 48, lp4_48, hp8_2 + hp8_2 + lp8_2, lp8_2, ell, 1, 0, 0, nld_mode=1, alc_on=1, alc_mode=0, div_mode=2, a_att=aa, b_att=f32(1-aa), a_rel=ar_f, b_rel=br_f, H=4001))["snr_db"]
        print(f"    k_att={ka:.4f}: 60Hz={s6:6.2f} | bass={sb:6.2f} dB")


if __name__ == "__main__":
    main()
