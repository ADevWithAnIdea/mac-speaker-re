#!/usr/bin/env python3
"""
Verify exact Tone filter types (0, 1, 2, 3, 4, 9), Tone2 mvsc morphing law,
and ControlFreak DeEsser & limiter laws.
"""
import json
import os
import subprocess
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/stage_analysis"
HOST = os.path.join(BASE, "host")
STIM = os.path.join(BASE, "stimuli")
ISO = os.path.join(BASE, "isolated")
DEEP = os.path.join(BASE, "probes_deep")
RES = os.path.join(BASE, "results")
SR = 48000
IMP_IDX = 4800

import sys
sys.path.insert(0, os.path.join(BASE, "analysis"))
from importlib import import_module
f4 = import_module("04_exact_formulas")


def load_f32(path, ch=2):
    return np.fromfile(path, dtype=np.float32).reshape(-1, ch)


def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-12))


def run_host(args):
    r = subprocess.run([HOST] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)


def main():
    a40 = 10.0 ** (-40.0 / 20.0)
    freqs = np.fft.rfftfreq(16384, 1.0 / SR)
    band = (freqs >= 30.0) & (freqs <= 20000.0)
    imp = os.path.join(STIM, "impulse_LR_m40.wav")

    # 1. Isolate Tone3 type=0 (Slot 16), type=2 (Slot 7), type=9 (Slot 6 & Slot 24) by disabling ONLY that slot!
    # Slot base = 14 + slot*10; state param is base+0. Setting state=0 disables that single slot!
    print("=== 1. TONE3 SINGLE-SLOT ABLATION (types 0, 2, 9) ===")
    y3_ref = load_f32(os.path.join(ISO, "Tone3__impulse_LR_m40_v100.f32"), 4)[IMP_IDX:IMP_IDX+16384, :] / a40
    H3_ref = np.fft.rfft(y3_ref, axis=0)

    ablation_slots = [
        ("Slot16_type0_LW", 16, 0),
        ("Slot7_type2_LT", 7, 2),
        ("Slot6_type9_LT", 6, 2),
        ("Slot24_type9_LW", 24, 0),
        ("Slot24_type9_LT", 24, 2),
    ]
    abl_res = {}
    for label, slot, ch in ablation_slots:
        base = 14 + slot * 10
        of = os.path.join(DEEP, f"tone3_no_slot{slot}.f32")
        if not os.path.exists(of):
            run_host(["-O", "Tone3", "-v", "1.0", "-p", f"Tone3:{base}=0", imp, of])
        y_no = load_f32(of, 4)[IMP_IDX:IMP_IDX+16384, ch] / a40
        H_no = np.fft.rfft(y_no)
        # Isolated transfer function of this single slot = H_ref / H_no!
        H_slot = H3_ref[:, ch] / (H_no + 1e-18)
        pts = {}
        for fq in [30, 50, 100, 200, 500, 744, 1000, 1540, 1842, 2053, 3000, 5000, 10000, 16000]:
            bi = int(np.argmin(np.abs(freqs - fq)))
            if db(H3_ref[bi, ch]) > -70.0:
                pts[str(fq)] = round(float(db(H_slot[bi])), 3)
        abl_res[label] = pts
        print(f"  {label:18s}: {pts}")

    # Also check Tone1 Slot 1 (disable it via param 24=0) to explain the +0.1178 dB at 574 Hz!
    of1 = os.path.join(DEEP, "tone1_no_slot1.f32")
    run_host(["-O", "Tone1", "-v", "1.0", "-p", "Tone1:24=0", imp, of1])
    y1_no = load_f32(of1, 2)[IMP_IDX:IMP_IDX+16384, 0] / a40
    H1_no = np.fft.rfft(y1_no)
    H1_mod = f4.eval_tone_static(f4.parse_tone_slots("Tone1"), freqs, 0, flag_bit=2)
    e1 = db(H1_no[band]) - db(H1_mod[band])
    print(f"\n  Tone1 with Slot 1 disabled vs 90Hz 3rd-order Butter HP: max_err={np.max(np.abs(e1)):.5f} dB!")

    # 2. Tone2 quiet response across mvsc = 0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0
    print("\n=== 2. TONE2 STATIC FREQUENCY RESPONSE ACROSS mvsc (0.0 -> 1.0) ===")
    t2_mvsc = {}
    for vi in [0, 2, 4, 5, 6, 8, 10]:
        y2 = load_f32(os.path.join(ISO, f"Tone2__impulse_LR_m40_v{vi*10:03d}.f32"), 2)[IMP_IDX:IMP_IDX+16384, 0] / a40
        H2 = np.fft.rfft(y2)
        pts = {str(fq): round(float(db(H2[int(np.argmin(np.abs(freqs - fq)))])), 2)
               for fq in [80, 100, 120, 200, 360, 400, 600, 844, 1000, 1700, 3400, 10500, 15800]}
        t2_mvsc[f"v{vi*10:03d}"] = pts
        print(f"  v{vi*10:03d}: " + " ".join(f"{k}:{v:+5.2f}" for k, v in pts.items()))

    # 3. ControlFreakHF DeEsser check: disable DeEsser (param 19=0) vs stock (param 19=12) on 10 kHz tone at -15, -6, 0 dBFS!
    print("\n=== 3. CONTROLFREAK HF DE-ESSER CHECK (10 kHz) ===")
    t10 = np.arange(int(0.5 * SR)) / SR
    segs = []
    for lv in [-30.0, -15.0, -6.0, -2.0]:
        s = (10**(lv/20.0) * np.sin(2*np.pi*10000.0*t10)).astype(np.float32)
        segs.append(np.stack([s, s], axis=1))
    w10 = os.path.join(DEEP, "cfhf_10k.wav")
    f3 = import_module("03_deep_probes")
    f3.write_wav_f32(w10, np.vstack(segs))
    run_host(["-O", "ControlFreakHF", w10, os.path.join(DEEP, "cfhf_10k_stock.f32")])
    run_host(["-O", "ControlFreakHF", "-p", "ControlFreakHF:19=0", w10, os.path.join(DEEP, "cfhf_10k_nodeess.f32")])
    y_st = load_f32(os.path.join(DEEP, "cfhf_10k_stock.f32"), 2)
    y_nd = load_f32(os.path.join(DEEP, "cfhf_10k_nodeess.f32"), 2)
    for i, lv in enumerate([-30.0, -15.0, -6.0, -2.0]):
        s0 = i * int(0.5 * SR) + int(0.2 * SR)
        s1 = s0 + int(0.25 * SR)
        g_st = 20*np.log10(np.sqrt(np.mean(y_st[s0:s1, 0]**2)) + 1e-12) - (lv - 3.0103)
        g_nd = 20*np.log10(np.sqrt(np.mean(y_nd[s0:s1, 0]**2)) + 1e-12) - (lv - 3.0103)
        print(f"  10kHz pk={lv:5.1f} dBFS: stock={g_st:+6.3f} dB, DeEsser=0: {g_nd:+6.3f} dB (diff={g_st-g_nd:+6.3f} dB)")

    with open(os.path.join(RES, "05_tone_and_cf_details.json"), "w") as f:
        json.dump({"tone3_slot_ablation": abl_res, "tone2_mvsc_fr": t2_mvsc}, f, indent=2)


if __name__ == "__main__":
    main()
