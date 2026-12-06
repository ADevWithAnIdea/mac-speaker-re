#!/usr/bin/env python3
"""Clean-room 0-ULP verification suite for AUToneMeister static EQ (08_Tone3 + Tone1/Tone2 static slots).

Verifies `probes/libprobe_tone_static.dylib` (compiled from `probes/probe_tone_static_close.c`)
against macOS CoreAudio via `oracle.py` and compares Before (`stages/stage08_tone3.py`) vs After:
  1. Per-slot solo audit of all 26 active static slots of Tone3 (plus Tone1 and Tone2 static slots).
  2. Full 08_Tone3 verification across all 8 canonical `*_v100_Poff` tracks (Before vs After).
  3. Exhaustive 08_Tone3 verification across all 56 captures in `oracle.CAPTURES_DIR`.
"""
from __future__ import annotations

import array
import ctypes
import json
import sys
from pathlib import Path

REIMPL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REIMPL_DIR))

import oracle
from stages.stage08_tone3 import Stage08Tone3, _Tone3SlotC, INTROSPECT_DEFAULT

PROBES_DIR = Path(__file__).resolve().parent
LIB_PATH = PROBES_DIR / "libprobe_tone_static.dylib"

TYPE_NAMES = {
    0: "BandShelf",
    1: "Peaking",
    2: "ContShelf",
    3: "LowPass",
    4: "HighPass",
    9: "ScalarGain",
    15: "DynPeaking",
    17: "DynLowShelf",
}

CANONICAL_8 = [
    "system_sounds_v100_Poff",
    "music_synth_v100_Poff",
    "speech_v100_Poff",
    "stepped_pink_v100_Poff",
    "sweep_m6_v100_Poff",
    "bass_sines_v100_Poff",
    "dynamic_probe_v100_Poff",
    "step_transients_v100_Poff",
]


def load_probe_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.probe_build_coeffs.argtypes = [
        ctypes.POINTER(_Tone3SlotC),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    lib.probe_build_coeffs.restype = ctypes.c_int
    lib.probe_process_4ch.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.probe_process_4ch.restype = None
    lib.probe_process_2ch.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.probe_process_2ch.restype = None
    return lib


def load_box_params(box_name: str, introspect_path: Path = INTROSPECT_DEFAULT):
    with open(introspect_path) as f:
        intro = json.load(f)
    box = next(b for b in intro["boxes"] if b["name"] == box_name)
    params = {int(p["id"]): float(p["val"]) for p in box["params"]}
    # EQ slots are params 14..513 (50 slots, stride 10); params >= 514 are Aux morph records
    slot_bases = [int(p["id"]) for p in box["params"] if p["name"] == "state" and int(p["id"]) < 514]
    aux_state_ids = [int(p["id"]) for p in box["params"] if p["name"] == "state" and int(p["id"]) >= 514]
    return params, slot_bases, aux_state_ids


def build_c_slots(params: dict[int, float], slot_bases: list[int], only_slot: int | None = None):
    n_slots = len(slot_bases)
    c_slots = (_Tone3SlotC * n_slots)()
    for i, bid in enumerate(slot_bases):
        st = int(round(params[bid + 0]))
        if only_slot is not None:
            st = 3 if i == only_slot else 1
        c_slots[i].state = st
        c_slots[i].type = int(round(params[bid + 1]))
        c_slots[i].gain_db = params[bid + 2]
        c_slots[i].f0 = params[bid + 3]
        c_slots[i].f1_q = params[bid + 4]
        c_slots[i].f2_order = params[bid + 5]
        c_slots[i].f3 = params[bid + 6]
        c_slots[i].ch_mask = int(round(params[bid + 7]))
    return c_slots


def audit_box_slots(lib: ctypes.CDLL, box_name: str, n_ch: int):
    params, slot_bases, aux_state_ids = load_box_params(box_name)
    max_order = int(round(params.get(5, 10.0)))
    alg_ver = int(round(params.get(12, 1.0)))

    active_static = []
    for idx, bid in enumerate(slot_bases):
        st = int(round(params[bid + 0]))
        ft = int(round(params[bid + 1]))
        if (st & 2) and ft not in (15, 17):
            active_static.append((idx, bid, ft))

    print(f"\n=== PER-SLOT STATIC AUDIT: {box_name} ({n_ch}ch, {len(active_static)} active static slots) ===")
    print(f"{'Slot':>4} {'Type':<10} {'g_dB':>7} {'f0':>8} {'f1/Q':>8} {'f2/O':>6} {'f3':>6} {'Mask':>4} | "
          f"{'Before SNR':>10} {'Before ULP':>10} | {'After SNR':>10} {'After Diff':>10} {'After ULP':>9}")
    print("-" * 116)

    n_frames = 8192 + 512
    pos = 8192
    imp_in = array.array("f", [0.0]) * (n_frames * n_ch)
    for c in range(n_ch):
        imp_in[pos * n_ch + c] = 1.0

    imp_short_planar = array.array("f", [0.0]) * (512 * n_ch)
    for c in range(n_ch):
        imp_short_planar[c * 512] = 1.0

    n_exact_before = 0
    n_exact_after = 0

    for idx, bid, ft in active_static:
        g = params[bid + 2]
        f0 = params[bid + 3]
        f1q = params[bid + 4]
        f2o = params[bid + 5]
        f3 = params[bid + 6]
        mask = int(round(params[bid + 7]))

        # Enable ONLY this slot in CoreAudio oracle (disable all other slots, Aux, PhaseFlip, Mute)
        ov_dict = {b: 1.0 for b in slot_bases}
        for aid in aux_state_ids:
            ov_dict[aid] = 0.0
        ov_dict[bid] = 3.0
        ov_dict[9] = 0.0   # PhaseFlipChannels = 0
        ov_dict[11] = 0.0  # Mute = 0
        ov = [(box_name, pid, val) for pid, val in sorted(ov_dict.items())]
        ref_full = oracle.run_box(box_name, imp_in, in_ch=n_ch, block_size=512, mvsc=0.0, overrides=ov)

        # Pick first active channel in ch_mask
        test_ch = 0
        for c in range(n_ch):
            if (mask >> c) & 1:
                test_ch = c
                break
        ref_ir = array.array("f", [ref_full[(pos + i) * n_ch + test_ch] for i in range(512)])

        # Before (Stage08Tone3, only for Tone3)
        if box_name == "Tone3":
            st_before = Stage08Tone3(overrides=ov_dict)
            in_p = [array.array("f", [1.0] + [0.0] * 511) for _ in range(4)]
            pred_b = st_before.process_planar(in_p, block_size=512)[test_ch]
            cb = oracle.compare_f32(ref_ir, pred_b)
            b_snr = "inf" if cb["diffs"] == 0 else f"{cb['snr_db']:.2f} dB"
            b_ulp = str(cb["max_ulp"])
            if cb["diffs"] == 0:
                n_exact_before += 1
        else:
            b_snr = "n/a"
            b_ulp = "n/a"

        # After (libprobe_tone_static.dylib)
        c_slots = build_c_slots(params, slot_bases, only_slot=idx)
        coeffs = (ctypes.c_double * (128 * 20))()
        n_sec = lib.probe_build_coeffs(c_slots, len(slot_bases), max_order, alg_ver, 48000.0, 0, coeffs, 128)
        out_planar = array.array("f", [0.0]) * (512 * n_ch)
        in_ptr = (ctypes.c_float * (512 * n_ch)).from_buffer(imp_short_planar)
        out_ptr = (ctypes.c_float * (512 * n_ch)).from_buffer(out_planar)
        if n_ch == 4:
            lib.probe_process_4ch(coeffs, n_sec, in_ptr, out_ptr, 512, 512, 0, 0, 0, 48000.0)
        else:
            lib.probe_process_2ch(coeffs, n_sec, in_ptr, out_ptr, 512, 512, 0, 0)
        pred_a = out_planar[test_ch * 512 : (test_ch + 1) * 512]
        ca = oracle.compare_f32(ref_ir, pred_a)
        a_snr = "inf" if ca["diffs"] == 0 else f"{ca['snr_db']:.2f} dB"
        if ca["diffs"] == 0:
            n_exact_after += 1

        print(f"S{idx:02d}  {TYPE_NAMES.get(ft, str(ft)):<10} {g:7.3f} {f0:8.2f} {f1q:8.3f} {f2o:6.1f} {f3:6.1f}  0x{mask:x} | "
              f"{b_snr:>10} {b_ulp:>10} | {a_snr:>10} {ca['diffs']:>4}/512 {ca['max_ulp']:>9}")

    print(f"SUMMARY {box_name}: Before exact = {n_exact_before}/{len(active_static)}, After exact = {n_exact_after}/{len(active_static)}")


def run_capture_eval(lib: ctypes.CDLL, cap_names: list[str], show_before: bool = True):
    params, slot_bases, _ = load_box_params("Tone3")
    max_order = int(round(params.get(5, 10.0)))
    alg_ver = int(round(params.get(12, 1.0)))
    pf_mask = int(round(params.get(9, 0.0)))
    mute_mask = int(round(params.get(11, 0.0)))

    c_slots = build_c_slots(params, slot_bases)
    coeffs = (ctypes.c_double * (128 * 20))()
    n_sec = lib.probe_build_coeffs(c_slots, len(slot_bases), max_order, alg_ver, 48000.0, 0, coeffs, 128)
    stage_before = Stage08Tone3() if show_before else None

    tot_samples = 0
    tot_diffs_after = 0
    max_ulp_after = 0

    if show_before:
        print(f"\n=== 08_Tone3 BEFORE vs AFTER ACROSS {len(cap_names)} CANONICAL TRACKS ===")
        print(f"{'Track':<28} {'Samples':>10} | {'Before SNR':>10} {'Before MaxAbs':>13} {'Before ULP':>10} | "
              f"{'After Diffs':>11} {'After ULP':>9} {'After SNR':>9}")
        print("-" * 114)
    else:
        print(f"\n=== 08_Tone3 EXHAUSTIVE CHECK ACROSS ALL {len(cap_names)} CAPTURES ===")

    for name in cap_names:
        cdir = oracle.CAPTURES_DIR / name
        in2 = oracle.read_f32(cdir / "07_Comp.f32")
        ref4 = oracle.read_f32(cdir / "08_Tone3.f32")
        n_frames = len(in2) // 2
        in_l = array.array("f", in2[0::2])
        in_r = array.array("f", in2[1::2])

        in_planar = array.array("f")
        in_planar.extend(in_l)
        in_planar.extend(in_r)
        in_planar.extend(in_l)
        in_planar.extend(in_r)
        out_planar = array.array("f", [0.0]) * (4 * n_frames)

        in_ptr = (ctypes.c_float * (4 * n_frames)).from_buffer(in_planar)
        out_ptr = (ctypes.c_float * (4 * n_frames)).from_buffer(out_planar)
        lib.probe_process_4ch(coeffs, n_sec, in_ptr, out_ptr, n_frames, 512, pf_mask, mute_mask, 1, 48000.0)

        out_int = array.array("f", [0.0]) * (4 * n_frames)
        for c in range(4):
            out_int[c::4] = out_planar[c * n_frames : (c + 1) * n_frames]
        ca = oracle.compare_f32(ref4, out_int)
        tot_samples += len(ref4)
        tot_diffs_after += ca["diffs"]
        if ca["max_ulp"] > max_ulp_after:
            max_ulp_after = ca["max_ulp"]

        if show_before and stage_before is not None:
            pred_b_p = stage_before.process_planar([in_l, in_r, in_l, in_r], block_size=512)
            pred_b_i = array.array("f", [0.0]) * (4 * n_frames)
            for c in range(4):
                pred_b_i[c::4] = pred_b_p[c]
            cb = oracle.compare_f32(ref4, pred_b_i)
            a_snr = "inf" if ca["diffs"] == 0 else f"{ca['snr_db']:.2f} dB"
            print(f"{name:<28} {len(ref4):>10} | {cb['snr_db']:>7.2f} dB {cb['max_abs']:>13.3e} {cb['max_ulp']:>10} | "
                  f"{ca['diffs']:>11} {ca['max_ulp']:>9} {a_snr:>9}")
        elif ca["diffs"] != 0:
            print(f"  NON-ZERO: {name}: diffs={ca['diffs']}, max_ulp={ca['max_ulp']}, snr={ca['snr_db']:.2f} dB")

    print(f"TOTAL ({len(cap_names)} captures): {tot_diffs_after} / {tot_samples:,} diffs, max_ulp={max_ulp_after}")


if __name__ == "__main__":
    lib = load_probe_lib()
    audit_box_slots(lib, "Tone3", 4)
    audit_box_slots(lib, "Tone1", 2)
    audit_box_slots(lib, "Tone2", 2)
    run_capture_eval(lib, CANONICAL_8, show_before=True)
    all_caps = sorted(p.name for p in oracle.CAPTURES_DIR.iterdir()
                      if p.is_dir() and (p / "07_Comp.f32").exists() and (p / "08_Tone3.f32").exists())
    run_capture_eval(lib, all_caps, show_before=False)
