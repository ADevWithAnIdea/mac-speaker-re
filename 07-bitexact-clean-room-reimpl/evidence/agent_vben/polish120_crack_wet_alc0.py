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
from stages.stage02_virtbass import Stage02VirtBass, design_butt_hp_f32, design_butt_lp_f32, design_butt_ap_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import f32hex, ulp_diff


def check_cfg(label, sig, overrides, bs=512):
    p_by_id = oracle.get_box_params("AID37_general", "VirtBass")
    ov_list = [("VirtBass", pid, float(val)) for pid, val in overrides.items()]
    ora = oracle.run_box("VirtBass", sig, block_size=bs, overrides=ov_list)
    st = Stage02VirtBass.from_virtbass_params(p_by_id, overrides=overrides)
    mod = st.process_interleaved(sig, block_size=bs)
    r = oracle.compare_f32(ora, mod)
    print(" ", oracle.fmt_cmp(f"{label} (bs={bs})", r))
    return r


def main():
    # Use 16384 frames of system_sounds AND 4096 frames of positive-biased white noise!
    sys_pcm = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:32768]
    rng = np.random.default_rng(77)
    xn = [f32(float(v)) for v in rng.uniform(-0.4, 0.4, 4096)]
    noise = array.array("f", [0.0] * 8192)
    for i, v in enumerate(xn): noise[2*i] = v; noise[2*i+1] = v

    print("=== 1. Verify Dry Full (AP_8k) with minimal wet (p7 = -120 dB? or NLD=0 on negative signal!) ===")
    neg_noise = array.array("f", [-abs(v) for v in noise])
    # Wait: for negative signal, LR8_LP can slightly ring positive, still check p7=-100dB and p7=-200dB and NLD=0 on DC=-0.5!
    dc_neg = array.array("f", [-0.5] * 8192)
    check_cfg("Dry Full (DC=-0.5, NLD=0, ALC=0)", dc_neg, {0: 0, 1: 1, 9: 0}, bs=512)
    check_cfg("Dry Full (DC=-0.5, NLD=0, ALC=0)", dc_neg, {0: 0, 1: 1, 9: 0}, bs=1)
    check_cfg("Dry Full (sys, p7=-100, ALC=0)", sys_pcm, {0: 0, 1: 1, 7: -100.0}, bs=512)

    print("\n=== 2. Isolate Monitor=3 ALC=0 by NLD type and Filter Orders (p5, p6)! ===")
    # Test NLD=0 (half-wave), NLD=1 (full-wave), NLD=3 (tanh) with EVEN orders (p5=4, p6=4) vs ODD orders!
    for nld in [0, 1, 3]:
        for p5, p6, tag in [
            (4.0, 4.0, "EVEN (p5=4,p6=4)"),
            (4.0, 6.0, "ODD_HP (p5=4,p6=6)"),
            (6.0, 4.0, "ODD_LP (p5=6,p6=4)"),
            (5.075303077697754, 5.070553779602051, "STOCK (oh5=3,oh6=3)"),
        ]:
            check_cfg(f"Mon=3 ALC=0 NLD={nld} {tag}", noise, {0: 0, 1: 3, 5: p5, 6: p6, 9: nld}, bs=1)

    print("\n=== 3. Same at bs=512 for EVEN (p5=4,p6=4) and STOCK ===")
    for nld in [0, 1, 3]:
        check_cfg(f"Mon=3 ALC=0 NLD={nld} EVEN (p5=4,p6=4)", noise, {0: 0, 1: 3, 5: 4.0, 6: 4.0, 9: nld}, bs=512)
        check_cfg(f"Mon=3 ALC=0 NLD={nld} STOCK", noise, {0: 0, 1: 3, 9: nld}, bs=512)

    print("\n=== 4. Check 1st-order a1 formulas @ 48 kHz and 8 kHz ===")
    for fc, sr in [(119.65323638916016, 48000.0), (119.65323638916016, 8000.0), (374.98126220703125, 48000.0), (374.98126220703125, 8000.0)]:
        kd = math.tan(math.pi * fc / sr)
        a_f64 = f32((kd - 1.0) / (kd + 1.0))
        kf = libm.tanf(ctypes.c_float(f32(f32(math.pi) * f32(fc) / f32(sr))))
        a_tanf = f32(f32(kf - 1.0) / f32(kf + 1.0))
        # Also beta/gamma 1st order: (cos - sin)/(cos + sin)? No, tan(w/2) = (1 - cos)/sin = sin/(1 + cos)!
        w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
        sn = libm.sinf(ctypes.c_float(w0)); cs = libm.cosf(ctypes.c_float(w0))
        a_bg1 = f32(f32(sn - 1.0) / cs)  # (tan(w/2)-1)/(tan(w/2)+1) = (sin - (1+cos))/(sin + (1+cos))?
        # Wait: (tan(w/2)-1)/(tan(w/2)+1) = (sin - cos - 1)/(sin + cos + 1) OR -(1 - tan)/(1 + tan) = -cos(w)/(1+sin(w))!
        a_cs = f32(f32(-cs) / f32(1.0 + sn))
        a_sc = f32(f32(sn - 1.0) / cs)
        print(f"  fc={fc:7.2f} sr={sr:5.0f}: f64={f32hex(a_f64)} | tanf={f32hex(a_tanf)} ({ulp_diff(a_tanf,a_f64):+d}u) | -cos/(1+sin)={f32hex(a_cs)} ({ulp_diff(a_cs,a_f64):+d}u) | (sin-1)/cos={f32hex(a_sc)} ({ulp_diff(a_sc,a_f64):+d}u)")


if __name__ == "__main__":
    main()
