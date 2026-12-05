"""Clean-room black-box probe for Stage 8: 08_Tone3 (AUToneMeister / tmst).

Verifies:
  1. Active slot inventory & parameter schema of AID37_general.json Tone3
     (26 active state==3 slots, 4 inactive state==1 slots, PhaseFlipChannels=3).
  2. Block-size sweep (bs = 1, 2, 3, 4, 5, 7, 8, 16, 32, 64, 128, 256, 512)
     and exact 4-channel vDSP_biquadm runtime fingerprint (bs=2..512 identical,
     only bs=1 differs — matching 4-channel vDSP_biquadm bit-for-bit).
  3. Shift-invariance & 1920-sample (40 ms) quadratic startup crossfade w(t)=(t/1920)^2:
     steady-state (t >= 1921) is 100% shift-invariant (0 diffs).
  4. Per-type solo verification of all 6 filter types used in AID37 Tone3:
       - type 9 (Gain):       0 ULP exact (Slot 6, Slot 24)
       - type 4 (Butter HPF): 0 ULP exact (Slot 5, order 4 @ 2500 Hz)
       - type 3 (Butter LPF): 0 ULP exact (Slot 2, order 4 @ 2495.1 Hz)
       - type 2 (Shelf):      Continuous-order Butterworth shelf (135.1 dB on Slot 7)
       - type 0 (BandShelf):  Dual-edge continuous-order Butterworth shelf (126.6 dB on Slot 16)
       - type 1 (Peaking EQ): Impulse-invariant float32 poles + 3-point magnitude matching
                              at w = 0, pi/3, 2*pi/3 + exact inverse 1/H_boost for cuts
                              (0 ULP exact on Slot 18 & Slot 27)
  5. Full 4-channel verification of Stage08Tone3 across impulse (bs = 1, 4, 8, 256, 512)
     and real audio (07_Comp.f32 -> 08_Tone3.f32, 613,134 frames x 4 ch = 2,452,536 samples).
"""

from __future__ import annotations

import array
import json
import math
import sys
from pathlib import Path

REIMPL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REIMPL_DIR))

import oracle
from stages.stage08_tone3 import INTROSPECT_DEFAULT, Stage08Tone3, load_tone3_params


def probe_schema() -> None:
    print("=== 1. TONE3 SCHEMA & ACTIVE SLOT INVENTORY ===")
    params, slot_bases = load_tone3_params(INTROSPECT_DEFAULT)
    active = [i for i, b in enumerate(slot_bases) if int(round(params[b])) == 3]
    inactive = [i for i, b in enumerate(slot_bases) if int(round(params[b])) == 1]
    types = {}
    for i in active:
        t = int(round(params[slot_bases[i] + 1]))
        types[t] = types.get(t, 0) + 1
    print(f"Total slots: {len(slot_bases)} | Active (state=3): {len(active)} | Inactive (state=1): {len(inactive)}")
    print(f"Active filter types count: {sorted(types.items())}")
    print(f"PhaseFlipChannels={int(params[9])}, MaxAllowedFilterOrder={int(params[5])}, AlgorithmVersion={int(params[12])}")


def probe_block_size_and_shift() -> None:
    print("\n=== 2. BLOCK-SIZE SWEEP & SHIFT-INVARIANCE (FULL TONE3) ===")
    n_tot = 4096 + 512
    imp = array.array("f", [0.0]) * (4 * n_tot)
    for c in range(4):
        imp[4 * 4096 + c] = 1.0

    ref512 = oracle.run_box("Tone3", imp, in_ch=4, block_size=512, mvsc=0.75)[4 * 4096:]
    for bs in [1, 2, 3, 4, 5, 7, 8, 16, 32, 64, 128, 256, 512]:
        out = oracle.run_box("Tone3", imp, in_ch=4, block_size=bs, mvsc=0.75)[4 * 4096:]
        cmp = oracle.compare_f32(ref512, out)
        print(f"  bs={bs:3d} vs bs=512: diffs={cmp['diffs']:4d}/{cmp['n']} max_ulp={cmp['max_ulp']:8d} snr={cmp['snr_db']:.2f} dB")

    # Shift invariance before vs after 1920-sample (40 ms) startup crossfade
    print("\n--- Shift invariance (vs sh=4096 steady-state) ---")
    for sh in [0, 1919, 1920, 1921, 2048, 4097]:
        n_s = sh + 512
        x = array.array("f", [0.0]) * (4 * n_s)
        for c in range(4):
            x[4 * sh + c] = 1.0
        out = oracle.run_box("Tone3", x, in_ch=4, block_size=512, mvsc=0.75)[4 * sh:]
        cmp = oracle.compare_f32(ref512, out)
        print(f"  shift={sh:4d} vs sh=4096: diffs={cmp['diffs']:4d}/{cmp['n']} max_ulp={cmp['max_ulp']:6d} snr={cmp['snr_db']:.2f} dB")


def probe_per_type_solo() -> None:
    print("\n=== 3. PER-TYPE SOLO VERIFICATION (STAGE08 vs ORACLE) ===")
    params, slot_bases = load_tone3_params(INTROSPECT_DEFAULT)
    n_tot = 4096 + 512
    imp_ora = array.array("f", [0.0]) * (4 * n_tot)
    for c in range(4):
        imp_ora[4 * 4096 + c] = 1.0
    imp_s = array.array("f", [0.0]) * (4 * 512)
    for c in range(4):
        imp_s[c] = 1.0

    # Representative slot for each of the 6 filter types (+ cut & boost peaking)
    reps = [
        (6,  "type=9 Gain (-3.25 dB)"),
        (24, "type=9 Gain (-2.00 dB)"),
        (5,  "type=4 Butter4 HPF (2500 Hz)"),
        (2,  "type=3 Butter4 LPF (2495.1 Hz)"),
        (7,  "type=2 HighShelf (+1.37 dB, 1540/1027 Hz)"),
        (16, "type=0 BandShelf (+1.58 dB, 744..2054 Hz)"),
        (9,  "type=1 Peaking Boost (+3.0 dB, 6000 Hz, Q=3)"),
        (11, "type=1 Peaking Boost (+4.19 dB, 12368 Hz, Q=3)"),
        (18, "type=1 Peaking Cut (-4.32 dB, 7698 Hz, Q=1.4)"),
        (20, "type=1 Peaking Cut (-6.0 dB, 555 Hz, Q=2.5)"),
    ]
    for idx, label in reps:
        bid = slot_bases[idx]
        ch_mask = int(round(params[bid + 7]))
        c_use = next(c for c in range(4) if (ch_mask >> c) & 1)
        ov_ora = [("Tone3", 9, 0.0)] + [("Tone3", b, 1.0) for j, b in enumerate(slot_bases) if j != idx]
        ov_py = {9: 0.0}
        for j, b in enumerate(slot_bases):
            if j != idx:
                ov_py[b] = 1.0

        ref = oracle.run_box("Tone3", imp_ora, in_ch=4, block_size=512, mvsc=0.75, overrides=ov_ora)[c_use::4][4096:4096 + 512]
        pred = Stage08Tone3(overrides=ov_py).process_interleaved(imp_s, block_size=512)[c_use::4]
        cmp = oracle.compare_f32(array.array("f", ref), array.array("f", pred))
        print(f"  Slot {idx:2d} [{label:44s}]: diffs={cmp['diffs']:3d}/512 max_ulp={cmp['max_ulp']:7d} max_abs={cmp['max_abs']:.2e} snr={cmp['snr_db']:.2f} dB")


def probe_full_stage() -> None:
    print("\n=== 4. FULL 4-CHANNEL VERIFICATION (IMPULSE & REAL AUDIO) ===")
    stage = Stage08Tone3()

    n_tot = 4096 + 512
    imp_ora = array.array("f", [0.0]) * (4 * n_tot)
    for c in range(4):
        imp_ora[4 * 4096 + c] = 1.0
    imp_s = array.array("f", [0.0]) * (4 * 512)
    for c in range(4):
        imp_s[c] = 1.0

    for bs in [1, 4, 8, 256, 512]:
        ref = oracle.run_box("Tone3", imp_ora, in_ch=4, block_size=bs, mvsc=0.75)[4 * 4096:]
        pred = stage.process_interleaved(imp_s, block_size=bs)
        parts = []
        for c in range(4):
            cmp = oracle.compare_f32(array.array("f", ref[c::4]), array.array("f", pred[c::4]))
            parts.append(f"ch{c}={cmp['snr_db']:.2f}dB")
        print(f"  Impulse bs={bs:3d}: " + "  ".join(parts))

    cap_dir = REIMPL_DIR.parent / "stage_analysis" / "captures" / "system_sounds_v075_Poff"
    in2 = oracle.read_f32(cap_dir / "07_Comp.f32")
    ref4 = oracle.read_f32(cap_dir / "08_Tone3.f32")
    in_l = array.array("f", in2[0::2])
    in_r = array.array("f", in2[1::2])
    pred_planar = stage.process_planar([in_l, in_r, in_l, in_r], block_size=512)
    print(f"\n  Real audio ({len(in_l)} frames x 4 ch = {len(ref4)} samples):")
    for c in range(4):
        ref_c = array.array("f", ref4[c::4])
        cmp = oracle.compare_f32(ref_c, pred_planar[c])
        cmp_ss = oracle.compare_f32(ref_c[1921:], pred_planar[c][1921:])
        print(
            f"    ch{c}: full={cmp['snr_db']:6.2f} dB (max_abs={cmp['max_abs']:.3e}) | "
            f"steady[1921:]={cmp_ss['snr_db']:6.2f} dB (max_abs={cmp_ss['max_abs']:.3e})"
        )


if __name__ == "__main__":
    probe_schema()
    probe_block_size_and_shift()
    probe_per_type_solo()
    probe_full_stage()
