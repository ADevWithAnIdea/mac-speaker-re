import array
import ctypes
import math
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
from polish38_u_clamp import lib_cl, flat_f32


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp4_48 = butt_lp_exact(fc, 2) * 2
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)
    fl = flat_f32(lp4_48); fpr = flat_f32(hp8_2 + hp8_2 + lp8_2); fpo = flat_f32(lp8_2); fel = flat_f32(ell)

    # Check a 100 Hz sine (8000 / 100 = 80 samples EXACTLY! Symmetric!) AND a 125 Hz sine (64 samples EXACTLY!)
    # across amplitudes amp = 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.8!
    N = 48000
    print("=== 1. Exact integer-period 100 Hz (80 samp @ 8k) & 125 Hz (64 samp @ 8k) across amps ===")
    for freq in [100.0, 125.0]:
        for amp in [0.05, 0.06, 0.10, 0.20, 0.30, 0.50, 0.80]:
            s = array.array("f", [0.0] * (N * 2))
            for i in range(N):
                v = f32(amp * math.sin(2.0 * math.pi * freq * i / 48000.0))
                s[2 * i] = v; s[2 * i + 1] = v
            oo = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=48, overrides=[
                ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0)
            ]), 2)[0]
            out = array.array("f", [0.0]) * N
            lib_cl.run_clamp(
                (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
                (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
                (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
                (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
                (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
                1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, 1.2, 0, None, 0,
            )
            s_early = oracle.compare_f32(oo[:4800], out[:4800])["snr_db"]
            s_mid = oracle.compare_f32(oo[4800:24000], out[4800:24000])["snr_db"]
            s_late = oracle.compare_f32(oo[28800:], out[28800:])["snr_db"]
            print(f"  f={freq:5.1f} amp={amp:4.2f}: [0:.1s]={s_early:6.2f} [.1:.5s]={s_mid:6.2f} [.6:1s]={s_late:6.2f} dB")

    # 2. Check a STEPPED-AMPLITUDE 100 Hz sine (0..0.3s amp=0.04 -> 0.3..1.0s amp=0.04, vs amp=0.3 -> amp=0.1)
    #    Wait: ALSO check amp=0.04 -> amp=0.30 (slow ramp vs sharp step) AND check NLD Type 1, 2, 3, 4!
    #    WAIT A SECOND!! TEST NLD TYPE = 0, 1, 2, 3, 4 WITH ALC=1 ON 60Hz amp=0.30!!
    #    Wait: what if NLD=3 is NOT the only NLD — does ALC=1 have the SAME 91.5 dB error on NLD=1 / NLD=2?!
    print("\n=== 2. Check if amp=0.30 [.6:1s] 91.5 dB error is ONLY on NLD=3, OR ALSO on NLD=0,1,2,4?! ===")
    # Check 60Hz amp=0.20 vs 0.30: inspect trace of eo & ei at k=4000..7999!
    for amp in [0.20, 0.30]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        out = array.array("f", [0.0]) * N
        tr = array.array("f", [0.0]) * (8000 * 5)
        lib_cl.run_clamp(
            (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, 1.2, 0,
            (ctypes.c_float * len(tr)).from_buffer(tr), 8000,
        )
        tr_np = np.array(tr, dtype=np.float64).reshape(-1, 5)
        print(f"  amp={amp}: ei[5000..7999] min={np.min(tr_np[5000:,1]):.7f} max={np.max(tr_np[5000:,1]):.7f} | eo[5000..7999] min={np.min(tr_np[5000:,4]):.7f} max={np.max(tr_np[5000:,4]):.7f}")
        print(f"    eo at k=4000,4100,4500,5000,6000,7000,7999: {[round(float(tr_np[k,4]), 6) for k in [4000,4100,4500,5000,6000,7000,7999]]}")


if __name__ == "__main__":
    main()
