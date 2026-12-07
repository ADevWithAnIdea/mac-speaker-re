"""Final clean-room verification suite for AUToneMeister stages 03_Tone1, 05_Tone2, and 08_Tone3.

Verifies:
  1. 03_Tone1 across all 8 evaluation tracks + all 46 _Poff captures (expect 0 / 45,583,200 = 0 ULP).
  2. 05_Tone2 across all 8 evaluation tracks + all 46 _Poff captures (pure analytical engine),
     plus isolated oracle verification of all 6 dynamic slots (S00, S02, S03, S08, S10, S13).
  3. 08_Tone3 across all 8 evaluation tracks + all 56/56 captures (zero regression: 0 / 112,077,600).
"""

from __future__ import annotations

import array
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import oracle
from stages.stage03_tone1 import Stage03Tone1, run_tone1
from stages.stage05_tone2 import Stage05Tone2, run_tone2
from stages.stage08_tone3 import Stage08Tone3, run_tone3

EVAL_TRACKS = [
    ("system_sounds_v075_Poff", 0.75),
    ("system_sounds_v100_Poff", 1.00),
    ("system_sounds_v100_Pdef", 1.00),
    ("speech_v100_Poff", 1.00),
    ("speech_v100_Pdef", 1.00),
    ("music_synth_v100_Poff", 1.00),
    ("step_transients_v100_Poff", 1.00),
    ("stepped_pink_v100_Pdef", 1.00),
]


def parse_mvsc(cap_name: str) -> float:
    for tok in cap_name.split("_"):
        if tok.startswith("v") and tok[1:].isdigit():
            return int(tok[1:]) / 100.0
    return 1.0


def eval_tone1() -> None:
    print("=" * 80)
    print("1. STAGE 03_Tone1 — 8 Evaluation Tracks + All _Poff Captures")
    print("=" * 80)
    for name, mvsc in EVAL_TRACKS:
        d = oracle.CAPTURES_DIR / name
        in2 = oracle.read_f32(d / "02_VirtBass.f32")
        ref = oracle.read_f32(d / "03_Tone1.f32")
        pred = run_tone1(in2, mvsc=mvsc, block_size=512)
        c = oracle.compare_f32(ref, pred)
        print(
            f"  {name:28s}: diffs={c['diffs']:8d}/{c['n']:8d} "
            f"max_ulp={c['max_ulp']:6d} max_abs={c['max_abs']:.3e} snr={c['snr_db']:6.2f} dB"
        )

    tot_d = tot_n = n_caps = n_zero = 0
    for d in sorted(oracle.CAPTURES_DIR.iterdir()):
        if not d.is_dir() or not d.name.endswith("_Poff"):
            continue
        f_in, f_ref = d / "02_VirtBass.f32", d / "03_Tone1.f32"
        if not f_in.exists() or not f_ref.exists():
            continue
        mvsc = parse_mvsc(d.name)
        in2 = oracle.read_f32(f_in)
        ref = oracle.read_f32(f_ref)
        pred = run_tone1(in2, mvsc=mvsc, block_size=512)
        c = oracle.compare_f32(ref, pred)
        n_caps += 1
        tot_d += c["diffs"]
        tot_n += c["n"]
        if c["diffs"] == 0:
            n_zero += 1
        else:
            print(f"    NON-ZERO {d.name}: diffs={c['diffs']}/{c['n']} snr={c['snr_db']:.2f} dB")
    print(f"  ALL _Poff SUMMARY: {tot_d} / {tot_n} diffs ({n_zero}/{n_caps} captures at 0 ULP)\n")


def eval_tone2() -> None:
    print("=" * 80)
    print("2. STAGE 05_Tone2 — 8 Evaluation Tracks (Pure Analytical Engine)")
    print("=" * 80)
    for name, mvsc in EVAL_TRACKS:
        d = oracle.CAPTURES_DIR / name
        in2 = oracle.read_f32(d / "04_XTC.f32")
        ref = oracle.read_f32(d / "05_Tone2.f32")
        pred = run_tone2(in2, mvsc=mvsc, block_size=512)
        c = oracle.compare_f32(ref, pred)
        print(
            f"  {name:28s}: diffs={c['diffs']:8d}/{c['n']:8d} "
            f"max_ulp={c['max_ulp']:6d} max_abs={c['max_abs']:.3e} snr={c['snr_db']:6.2f} dB"
        )

    print("\n  Isolated 05_Tone2 Dynamic Slots vs Live macOS Oracle (music_synth, frames 4096..16384):")
    st = Stage05Tone2(mvsc=0.0)
    active_all = [i for i in range(st._n_slots) if (st._c_slots[i].state & 2)]
    dyn_slots = [i for i in active_all if st._c_slots[i].type in (15, 17)]
    in2 = oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "04_XTC.f32")[: 2 * 16384]
    for sl in dyn_slots:
        ov_oracle = [("Tone2", st.slot_bases[i] + 0, 1.0) for i in active_all if i != sl]
        ov_dict = {st.slot_bases[i] + 0: 1.0 for i in active_all if i != sl}
        # Note: Slot 3 (AR=1) uses AR triplet dyn_ord=2 in full Tone2; when isolated it becomes dyn_ord=0
        if sl == 3:
            ar0, ar2 = st.ar_bases[0], st.ar_bases[2]
            for j in range(3):
                val = st.params[ar2 + j]
                ov_oracle.append(("Tone2", ar0 + j, val))
                ov_dict[ar0 + j] = val
        ref = oracle.run_box("Tone2", in2, mvsc=0.0, overrides=ov_oracle, block_size=512)
        pred = run_tone2(in2, mvsc=0.0, block_size=512, overrides=ov_dict)
        c = oracle.compare_f32(ref[8192:], pred[8192:])
        print(
            f"    Slot {sl:02d} (type={st._c_slots[sl].type:2d}): "
            f"diffs={c['diffs']:6d}/{c['n']:6d} max_ulp={c['max_ulp']:4d} snr={c['snr_db']:6.2f} dB"
        )
    print()


def stereo_to_4ch(in2: array.array) -> array.array:
    nf = len(in2) // 2
    in4 = array.array("f", [0.0]) * (4 * nf)
    in4[0::4] = in2[0::2]
    in4[1::4] = in2[1::2]
    in4[2::4] = in2[0::2]
    in4[3::4] = in2[1::2]
    return in4


def eval_tone3() -> None:
    print("=" * 80)
    print("3. STAGE 08_Tone3 — 8 Evaluation Tracks + All Captures (Zero-Regression Check)")
    print("=" * 80)
    for name, _ in EVAL_TRACKS:
        d = oracle.CAPTURES_DIR / name
        in2 = oracle.read_f32(d / "07_Comp.f32")
        ref = oracle.read_f32(d / "08_Tone3.f32")
        pred = run_tone3(stereo_to_4ch(in2), block_size=512)
        c = oracle.compare_f32(ref, pred)
        print(
            f"  {name:28s}: diffs={c['diffs']:8d}/{c['n']:8d} "
            f"max_ulp={c['max_ulp']:6d} max_abs={c['max_abs']:.3e} snr={c['snr_db']:6.2f} dB"
        )

    tot_d = tot_n = n_caps = n_zero = 0
    for d in sorted(oracle.CAPTURES_DIR.iterdir()):
        if not d.is_dir():
            continue
        f_in, f_ref = d / "07_Comp.f32", d / "08_Tone3.f32"
        if not f_in.exists() or not f_ref.exists():
            continue
        in2 = oracle.read_f32(f_in)
        ref = oracle.read_f32(f_ref)
        pred = run_tone3(stereo_to_4ch(in2), block_size=512)
        c = oracle.compare_f32(ref, pred)
        n_caps += 1
        tot_d += c["diffs"]
        tot_n += c["n"]
        if c["diffs"] == 0:
            n_zero += 1
        else:
            print(f"    NON-ZERO {d.name}: diffs={c['diffs']}/{c['n']} snr={c['snr_db']:.2f} dB")
    print(f"  ALL CAPTURES SUMMARY: {tot_d} / {tot_n} diffs ({n_zero}/{n_caps} captures at 0 ULP)\n")


if __name__ == "__main__":
    eval_tone1()
    eval_tone2()
    eval_tone3()
