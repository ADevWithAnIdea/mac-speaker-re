#!/usr/bin/env python3
"""Clean-room black-box verification of the two final 0-ULP static biquad fixes
in AUToneMeister (tmst):
  1. Target 1: `design_butterworth` HP1/HP2/HP3/HP4 & LP1/LP2/LP4 (`Tone2 S05`)
     - 2nd-order HP: design LP b0 = ((1 + a2) + a1) * 0.25f, then Nyquist-renormalize
       via gain = ((1 - a1) + a2) / (4 * b0), b0 = b0 * gain, b1 = -2 * b0.
     - 1st-order LP/HP: cot_w = (float)(1.0 / tan((double)w0 * 0.5)),
       a1 = (1 - cot_w) / (1 + cot_w), b0 = 1 / (2 / (1 + a1)),
       and for HP: gain = (1 - a1) / (2 * b0), b0 = b0 * gain, b1 = -b0.
  2. Target 2: `design_peaking` cut/boost (`Tone2 S16`)
     - Compute signed G = expf(gain_db * ln10/20) and A = expf(gain_db * ln10/40)
       directly from gain_db (no fabsf before expf):
       for alg_ver == 1: Qp = Q * A;
         cut:   a1_a = G / Qp; b1_a = a1_a / G;
         boost: b1_a = G / Qp; a1_a = 1.0f / Qp;
       hb = 0.5f * a1_a;
     - Use double-rounded `(float)s0` in `b1f = 0.5f * ((float)s0 - sqrtf(...))`.

Strictly clean-room:
  - Reads `stages/stage08_tone3.c` READ-ONLY, applies the two patches in a
    temporary build directory, compiles with `-O2 -ffp-contract=off`, and
    verifies bit-for-bit (0 ULP, memcmp == 0) against macOS CoreAudio via
    `oracle.run_box` (`universal_host`) and all 46 `_Poff` captures.
"""

from __future__ import annotations

import array
import ctypes
import math
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REIMPL_DIR = Path(__file__).resolve().parent.parent
if str(REIMPL_DIR) not in sys.path:
    sys.path.insert(0, str(REIMPL_DIR))

import oracle
from stages import stage03_tone1, stage05_tone2, stage08_tone3

# ---------------------------------------------------------------------------
# Exact minimal C patches for stages/stage08_tone3.c (applied in-memory only)
# ---------------------------------------------------------------------------

OLD_BUTTERWORTH = """\
static void design_butterworth(float f0, int order, int is_hp, double fs,
                               BiquadSec *dst, int *count, int cap) {
    if (order < 1) order = 1;
    int n_pairs = order / 2;
    float w0 = (float)(2.0 * PId * (double)f0 / fs);
    float cw = cosf(w0);
    float sw = sinf(w0);
    for (int k = 0; k < n_pairs; k++) {
        /* Higher-Q section first: sp_k = sin((2*k + 1) * pi / (2*N)) */
        float sp = (float)sin((2 * k + 1) * PId / (2.0 * order));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
        append_sec(dst, count, cap, (double)b0, (double)b1, (double)b0, (double)a1, (double)a2);
    }
    if (order & 1) {
        /* 1st-order real section: cotangent form (0 ULP exact across tested frequencies) */
        float cot_w = (float)(1.0 / tan((double)PIf * (double)f0 / fs));
        float a1 = (1.0f - cot_w) / (1.0f + cot_w);
        float b0 = is_hp ? ((1.0f - a1) * 0.5f) : ((1.0f + a1) * 0.5f);
        float b1 = is_hp ? (-b0) : b0;
        append_sec(dst, count, cap, (double)b0, (double)b1, 0.0, (double)a1, 0.0);
    }
}"""

NEW_BUTTERWORTH = """\
static void design_butterworth(float f0, int order, int is_hp, double fs,
                               BiquadSec *dst, int *count, int cap) {
    if (order < 1) order = 1;
    int n_pairs = order / 2;
    float w0 = (float)(2.0 * PId * (double)f0 / fs);
    float cw = cosf(w0);
    float sw = sinf(w0);
    for (int k = 0; k < n_pairs; k++) {
        /* Higher-Q section first: sp_k = sin((2*k + 1) * pi / (2*N)) */
        float sp = (float)sin((2 * k + 1) * PId / (2.0 * order));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ((1.0f + a2) + a1) * 0.25f;
        float b1;
        if (is_hp) {
            float gain = ((1.0f - a1) + a2) / (4.0f * b0);
            b0 = b0 * gain;
            b1 = -2.0f * b0;
        } else {
            b1 = 2.0f * b0;
        }
        append_sec(dst, count, cap, (double)b0, (double)b1, (double)b0, (double)a1, (double)a2);
    }
    if (order & 1) {
        /* 1st-order real section: cot(w0/2) from float w0, DC-norm LP1, Nyquist-renorm HP1 */
        float cot_w = (float)(1.0 / tan((double)w0 * 0.5));
        float a1 = (1.0f - cot_w) / (1.0f + cot_w);
        float b0 = 1.0f / (2.0f / (1.0f + a1));
        float b1;
        if (is_hp) {
            float gain = (1.0f - a1) / (2.0f * b0);
            b0 = b0 * gain;
            b1 = -b0;
        } else {
            b1 = b0;
        }
        append_sec(dst, count, cap, (double)b0, (double)b1, 0.0, (double)a1, 0.0);
    }
}"""

OLD_PEAKING_HEAD = """\
    int inv = (gain_db < 0.0f);
    float g = fabsf(gain_db);
    float G = expf(g * (float)(log(10.0) / 20.0));
    float A = expf(g * (float)(log(10.0) / 40.0));
    float Qp = (alg_ver == 0) ? (Q * G) : (Q * A);
    float w0 = (float)(2.0 * PId * (double)f0 / (double)fs);

    float hb = 0.5f / Qp;"""

NEW_PEAKING_HEAD = """\
    int inv = (gain_db < 0.0f);
    float G = expf(gain_db * (float)(log(10.0) / 20.0));
    float A = expf(gain_db * (float)(log(10.0) / 40.0));
    float Qp, b1_a, a1_a;
    if (alg_ver == 0) {
        Qp = inv ? (Q / G) : (Q * G);
        a1_a = 1.0f / Qp;
        b1_a = inv ? (a1_a / G) : (G / Qp);
    } else {
        Qp = Q * A;
        if (inv) {
            a1_a = G / Qp;
            b1_a = a1_a / G;
        } else {
            b1_a = G / Qp;
            a1_a = 1.0f / Qp;
        }
    }
    float w0 = (float)(2.0 * PId * (double)f0 / (double)fs);

    float hb = 0.5f * a1_a;"""

OLD_PEAKING_MID = "    float b1_a = G / Qp, a1_a = 1.0f / Qp;\n"
NEW_PEAKING_MID = ""

OLD_PEAKING_S0 = """\
    float s0f = 1.0f + a1f + a2f;
    double s0 = 1.0 + a1 + a2;
    float b1f = 0.5f * (s0f - sqrtf((float)(s0 * s0 + 2.0 * (M2 - M1))));"""

NEW_PEAKING_S0 = """\
    double s0 = 1.0 + a1 + a2;
    float b1f = 0.5f * ((float)s0 - sqrtf((float)(s0 * s0 + 2.0 * (M2 - M1))));"""


def build_and_bind_patched_lib(tmp_dir: Path) -> ctypes.CDLL:
    """Read stages/stage08_tone3.c read-only, apply patches into tmp_dir, compile & bind."""
    src_path = REIMPL_DIR / "stages" / "stage08_tone3.c"
    src = src_path.read_text()
    for label, old, new in [
        ("design_butterworth", OLD_BUTTERWORTH, NEW_BUTTERWORTH),
        ("design_peaking head", OLD_PEAKING_HEAD, NEW_PEAKING_HEAD),
        ("design_peaking mid", OLD_PEAKING_MID, NEW_PEAKING_MID),
        ("design_peaking s0", OLD_PEAKING_S0, NEW_PEAKING_S0),
    ]:
        assert old in src, f"Expected block not found in stage08_tone3.c: {label}"
        src = src.replace(old, new, 1)

    c_path = tmp_dir / "stage08_tone3_patched.c"
    dylib_path = tmp_dir / "libstage08_patched.dylib"
    c_path.write_text(src)
    subprocess.run(
        [
            "clang", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
            "-framework", "Accelerate",
            "-o", str(dylib_path), str(c_path), "-lm",
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(dylib_path))
    lib.tone3_build_coeffs.argtypes = stage08_tone3._LIB.tone3_build_coeffs.argtypes
    lib.tone3_build_coeffs.restype = stage08_tone3._LIB.tone3_build_coeffs.restype
    lib.tone3_process_4ch.argtypes = stage08_tone3._LIB.tone3_process_4ch.argtypes
    lib.tone3_process_4ch.restype = stage08_tone3._LIB.tone3_process_4ch.restype
    lib.tone_process_2ch.argtypes = stage03_tone1._LIB2.tone_process_2ch.argtypes
    lib.tone_process_2ch.restype = stage03_tone1._LIB2.tone_process_2ch.restype

    # Monkeypatch in-memory only (stages/stage08_tone3.c & libstage08.dylib stay untouched)
    stage08_tone3._LIB = lib
    stage03_tone1._LIB = lib
    stage03_tone1._LIB2 = lib
    return lib


def f32_step(val: float, du: int) -> float:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return struct.unpack("<f", struct.pack("<I", (u + du) & 0xFFFFFFFF))[0]


def make_impulse(n_ch: int, imp_frame: int = 4096, tail: int = 512) -> array.array:
    n_frames = imp_frame + tail
    buf = array.array("f", [0.0]) * (n_ch * n_frames)
    for c in range(n_ch):
        buf[n_ch * imp_frame + c] = 1.0
    return buf


def probe_single_slot_on_tone3(
    slot_type: int,
    gain_db: float,
    f0: float,
    f1_q: float,
    f2_order: float,
    f3: float = 0.0,
    alg_ver: int = 1,
    imp_frame: int = 8192,
    tail: int = 512,
) -> dict:
    """Isolate a single synthetic static slot on Tone3 ch0 (PhaseFlip=0) and compare 512-sample IR."""
    params, slot_bases = stage08_tone3.load_tone3_params()
    ov_dict: Dict[int, float] = {9: 0.0, 12: float(alg_ver)}
    for i, bid in enumerate(slot_bases):
        ov_dict[bid] = 3.0 if i == 0 else 1.0
    b0 = slot_bases[0]
    ov_dict[b0 + 1] = float(slot_type)
    ov_dict[b0 + 2] = float(gain_db)
    ov_dict[b0 + 3] = float(f0)
    ov_dict[b0 + 4] = float(f1_q)
    ov_dict[b0 + 5] = float(f2_order)
    ov_dict[b0 + 6] = float(f3)
    ov_dict[b0 + 7] = 1.0  # ch0 only

    imp4 = make_impulse(4, imp_frame=imp_frame, tail=tail)
    ov_list = [("Tone3", pid, val) for pid, val in ov_dict.items()]
    ref4 = oracle.run_box("Tone3", imp4, in_ch=4, block_size=512, mvsc=1.0, overrides=ov_list)
    ref_ch0 = array.array("f", ref4[4 * imp_frame : 4 * (imp_frame + tail) : 4])

    pred4 = stage08_tone3.Stage08Tone3(overrides=ov_dict).process_interleaved(imp4, block_size=512)
    pred_ch0 = array.array("f", pred4[4 * imp_frame : 4 * (imp_frame + tail) : 4])
    return oracle.compare_f32(ref_ch0, pred_ch0)


def run_suite_1_butterworth() -> Tuple[int, int]:
    print("=" * 78)
    print("SUITE 1: TARGET 1 — design_butterworth (Tone2 S05 5x mvsc + 36-point sweep)")
    print("=" * 78)
    passed = 0
    total = 0

    # 1A: Tone2 S05 isolated across all 5 mvsc values (including Aux morphing!)
    params2, slot_bases2, aux_bases2, _ = stage03_tone1.load_tmst_2ch_params("Tone2")
    imp_f = 8192
    imp2 = make_impulse(2, imp_frame=imp_f, tail=512)
    s05_ov_dict = {bid: (3.0 if s == 5 else 1.0) for s, bid in enumerate(slot_bases2)}
    s05_ov_list = [("Tone2", pid, val) for pid, val in s05_ov_dict.items()]

    print("\n[1A] Tone2 S05 HP4 isolated (with live Aux/mvsc morphing, 2ch x 512 = 1024 samples):")
    for v, expected_hz in [(0.00, 95.0), (0.25, 91.0), (0.50, 87.3), (0.75, 83.7), (1.00, 80.0)]:
        ref = oracle.run_box("Tone2", imp2, in_ch=2, block_size=512, mvsc=v, overrides=s05_ov_list)
        pred = stage05_tone2.Stage05Tone2(mvsc=v, overrides=s05_ov_dict).process_interleaved(imp2, block_size=512)
        ref_t = ref[2 * imp_f : 2 * (imp_f + 512)]
        pred_t = pred[2 * imp_f : 2 * (imp_f + 512)]
        cmp = oracle.compare_f32(ref_t, pred_t)
        total += 1
        passed += int(cmp["exact"])
        print(f"  mvsc={v:4.2f} (~{expected_hz:4.1f} Hz): {oracle.fmt_cmp('S05 HP4', cmp)}")

    # 1B: Broad Butterworth sweep across orders 1..4, LP & HP, including known torture points
    print("\n[1B] Broad Butterworth sweep (HP1/LP1/HP2/LP2/HP3/HP4/LP4, 512-sample IR each):")
    cases = [
        # (label, type(3=LP,4=HP), order, f0)
        ("HP1   80.0 Hz", 4, 1, 80.0),
        ("HP1  200.0 Hz", 4, 1, 200.0),
        ("HP1 1000.0 Hz", 4, 1, 1000.0),
        ("HP1 6000.0 Hz", 4, 1, 6000.0),
        ("HP1 12000 Hz",  4, 1, 12000.0),
        ("HP1 18400 Hz",  4, 1, 18400.0),
        ("LP1   80.0 Hz", 3, 1, 80.0),
        ("LP1  200.0 Hz", 3, 1, 200.0),
        ("LP1 6000.0 Hz", 3, 1, 6000.0),
        ("LP1 12000 Hz",  3, 1, 12000.0),
        ("HP2   50.0 Hz", 4, 2, 50.0),
        ("HP2   83.7 Hz", 4, 2, 83.7),
        ("HP2   95.0 Hz", 4, 2, 95.0),
        ("HP2  100.0 Hz", 4, 2, 100.0),
        ("HP2  200.0 Hz", 4, 2, 200.0),
        ("HP2  500.0 Hz", 4, 2, 500.0),
        ("HP2 1900.0 Hz", 4, 2, 1900.0),
        ("HP2 5000.0 Hz", 4, 2, 5000.0),
        ("HP2 9400.0 Hz", 4, 2, 9400.0),
        ("HP2 12000-17u", 4, 2, f32_step(12000.0, -17)),
        ("HP2 12000-10u", 4, 2, f32_step(12000.0, -10)),
        ("HP2 12000-4u",  4, 2, f32_step(12000.0, -4)),
        ("HP2 12000 Hz",  4, 2, 12000.0),
        ("HP2 14200 Hz",  4, 2, 14200.0),
        ("HP2 14400 Hz",  4, 2, 14400.0),
        ("HP2 17500 Hz",  4, 2, 17500.0),
        ("HP2 18400 Hz",  4, 2, 18400.0),
        ("HP2 19800 Hz",  4, 2, 19800.0),
        ("LP2   50.0 Hz", 3, 2, 50.0),
        ("LP2  200.0 Hz", 3, 2, 200.0),
        ("LP2 4000.0 Hz", 3, 2, 4000.0),
        ("LP2 16000 Hz",  3, 2, 16000.0),
        ("HP3   90.0 Hz", 4, 3, 90.0),
        ("HP3 12000-4u",  4, 3, f32_step(12000.0, -4)),
        ("HP4   83.7 Hz", 4, 4, 83.7),
        ("HP4   95.0 Hz", 4, 4, 95.0),
        ("HP4  200.0 Hz", 4, 4, 200.0),
        ("HP4 12000-4u",  4, 4, f32_step(12000.0, -4)),
        ("LP4  100.0 Hz", 3, 4, 100.0),
        ("LP4 12000 Hz",  3, 4, 12000.0),
    ]
    for label, stype, order, f0 in cases:
        cmp = probe_single_slot_on_tone3(stype, 0.0, f0, 0.0, float(order))
        total += 1
        passed += int(cmp["exact"])
        status = "0 ULP (0/512)" if cmp["exact"] else f"FAIL diffs={cmp['diffs']}/512 max_ulp={cmp['max_ulp']}"
        print(f"  {label:16s}: {status}")

    print(f"Suite 1 summary: {passed}/{total} exact (0 ULP)")
    return passed, total


def run_suite_2_peaking() -> Tuple[int, int]:
    print("\n" + "=" * 78)
    print("SUITE 2: TARGET 2 — design_peaking (Tone2 S16 cut/boost + ±2 ULP torture)")
    print("=" * 78)
    passed = 0
    total = 0

    params2, slot_bases2, _, _ = stage03_tone1.load_tmst_2ch_params("Tone2")
    b16 = slot_bases2[16]
    s16_g = params2[b16 + 2]
    s16_f0 = params2[b16 + 3]
    s16_q = params2[b16 + 4]
    print(f"  Tone2 S16 params: f0={s16_f0!r} Hz, Q={s16_q!r}, g={s16_g!r} dB")

    for sign_label, g_val in [("CUT  ", s16_g), ("BOOST", -s16_g)]:
        for du in [-2, -1, 0, 1, 2]:
            f_test = f32_step(s16_f0, du)
            cmp = probe_single_slot_on_tone3(1, g_val, f_test, s16_q, 0.0, alg_ver=1)
            total += 1
            passed += int(cmp["exact"])
            tag = f"S16 {sign_label} du={du:+d} ({f_test:.7f} Hz)"
            print(f"  {oracle.fmt_cmp(tag, cmp)}")

    print(f"Suite 2 summary: {passed}/{total} exact (0 ULP)")
    return passed, total


def run_suite_3_all_slots_and_boxes() -> Tuple[int, int]:
    print("\n" + "=" * 78)
    print("SUITE 3: FULL PER-SLOT & FULL-BOX VERIFICATION (Tone1, Tone2, Tone3)")
    print("=" * 78)
    passed = 0
    total = 0
    TYPE_NAMES = {0: "BandShelf", 1: "Peaking  ", 2: "Shelf    ", 3: "LPF      ", 4: "HPF      ", 9: "Gain     "}

    # --- 3A: Tone1 static slot S00 ---
    print("\n[3A] Tone1 static slot (S00 HP3 90 Hz):")
    params1, slot_bases1, _, _ = stage03_tone1.load_tmst_2ch_params("Tone1")
    imp_f = 8192
    imp2 = make_impulse(2, imp_frame=imp_f, tail=512)
    t1_ov_dict = {bid: (3.0 if s == 0 else 1.0) for s, bid in enumerate(slot_bases1)}
    t1_ov_list = [("Tone1", pid, val) for pid, val in t1_ov_dict.items()]
    ref = oracle.run_box("Tone1", imp2, in_ch=2, block_size=512, mvsc=1.0, overrides=t1_ov_list)
    pred = stage03_tone1.Stage03Tone1(mvsc=1.0, overrides=t1_ov_dict).process_interleaved(imp2, block_size=512)
    cmp = oracle.compare_f32(ref[2 * imp_f : 2 * (imp_f + 512)], pred[2 * imp_f : 2 * (imp_f + 512)])
    total += 1
    passed += int(cmp["exact"])
    print(f"  Tone1 S00 (HP3 90.0 Hz): {oracle.fmt_cmp('2ch x 512', cmp)}")

    # --- 3B: Tone2 ALL 11 static slots solo + full 11-slot static cascade at 5 mvsc values ---
    print("\n[3B] Tone2 ALL 11 static slots solo (mvsc=0.75, 2ch x 512 = 1024 samples):")
    params2, slot_bases2, _, _ = stage03_tone1.load_tmst_2ch_params("Tone2")
    static_s2 = []
    for s, bid in enumerate(slot_bases2):
        st = int(round(params2[bid]))
        tp = int(round(params2[bid + 1]))
        if (st & 2) and tp in TYPE_NAMES:
            static_s2.append(s)

    for s in static_s2:
        bid = slot_bases2[s]
        tp = int(round(params2[bid + 1]))
        ov_d = {b: (3.0 if i == s else 1.0) for i, b in enumerate(slot_bases2)}
        ov_l = [("Tone2", pid, val) for pid, val in ov_d.items()]
        ref = oracle.run_box("Tone2", imp2, in_ch=2, block_size=512, mvsc=0.75, overrides=ov_l)
        pred = stage05_tone2.Stage05Tone2(mvsc=0.75, overrides=ov_d).process_interleaved(imp2, block_size=512)
        cmp = oracle.compare_f32(ref[2 * imp_f : 2 * (imp_f + 512)], pred[2 * imp_f : 2 * (imp_f + 512)])
        total += 1
        passed += int(cmp["exact"])
        desc = f"S{s:02d} {TYPE_NAMES[tp]} f0={params2[bid+3]:9.3f} g={params2[bid+2]:+7.3f}"
        print(f"  {oracle.fmt_cmp(desc, cmp)}")

    print("\n[3C] Tone2 full 11-slot static cascade (dynamic slots bypassed) across 5 mvsc values:")
    all_static_ov_d = {b: (3.0 if i in static_s2 else 1.0) for i, b in enumerate(slot_bases2)}
    all_static_ov_l = [("Tone2", pid, val) for pid, val in all_static_ov_d.items()]
    for v in [0.00, 0.25, 0.50, 0.75, 1.00]:
        ref = oracle.run_box("Tone2", imp2, in_ch=2, block_size=512, mvsc=v, overrides=all_static_ov_l)
        pred = stage05_tone2.Stage05Tone2(mvsc=v, overrides=all_static_ov_d).process_interleaved(imp2, block_size=512)
        cmp = oracle.compare_f32(ref[2 * imp_f : 2 * (imp_f + 512)], pred[2 * imp_f : 2 * (imp_f + 512)])
        total += 1
        passed += int(cmp["exact"])
        print(f"  {oracle.fmt_cmp(f'Tone2 static cascade mvsc={v:.2f}', cmp)}")

    # --- 3D: Tone3 ALL 26 active slots solo + full 26-slot 4-ch box ---
    print("\n[3D] Tone3 ALL 26 active slots solo (4ch x 512 = 2048 samples):")
    params3, slot_bases3 = stage08_tone3.load_tone3_params()
    imp4 = make_impulse(4, imp_frame=imp_f, tail=512)
    active_s3 = [s for s, bid in enumerate(slot_bases3) if int(round(params3[bid])) & 2]
    for s in active_s3:
        bid = slot_bases3[s]
        tp = int(round(params3[bid + 1]))
        ov_d = {b: (3.0 if i == s else 1.0) for i, b in enumerate(slot_bases3)}
        ov_l = [("Tone3", pid, val) for pid, val in ov_d.items()]
        ref = oracle.run_box("Tone3", imp4, in_ch=4, block_size=512, mvsc=0.75, overrides=ov_l)
        pred = stage08_tone3.Stage08Tone3(overrides=ov_d).process_interleaved(imp4, block_size=512)
        cmp = oracle.compare_f32(ref[4 * imp_f : 4 * (imp_f + 512)], pred[4 * imp_f : 4 * (imp_f + 512)])
        total += 1
        passed += int(cmp["exact"])
        desc = f"S{s:02d} {TYPE_NAMES[tp]} f0={params3[bid+3]:9.3f} g={params3[bid+2]:+7.3f} ch=0x{int(round(params3[bid+7])):x}"
        print(f"  {oracle.fmt_cmp(desc, cmp)}")

    print("\n[3E] Tone3 full 26-slot 4-channel box (4ch x 512 = 2048 samples):")
    ref_full = oracle.run_box("Tone3", imp4, in_ch=4, block_size=512, mvsc=0.75)
    pred_full = stage08_tone3.Stage08Tone3().process_interleaved(imp4, block_size=512)
    cmp_full = oracle.compare_f32(ref_full[4 * imp_f : 4 * (imp_f + 512)], pred_full[4 * imp_f : 4 * (imp_f + 512)])
    total += 1
    passed += int(cmp_full["exact"])
    print(f"  {oracle.fmt_cmp('Tone3 FULL 26-slot 4ch', cmp_full)}")

    print(f"Suite 3 summary: {passed}/{total} exact (0 ULP)")
    return passed, total


def run_suite_4_real_captures() -> Tuple[int, int]:
    print("\n" + "=" * 78)
    print("SUITE 4: REAL _Poff CAPTURES (46/46 Tone1, 46/46 Tone3, & Tone2 before/after)")
    print("=" * 78)
    passed = 0
    total = 0

    poff_dirs = sorted(oracle.CAPTURES_DIR.glob("*_Poff"))

    # 4A: 03_Tone1 across ALL 46/46 _Poff captures
    t1_ex = 0
    t1_tot = 0
    t1_diffs = 0
    for cap in poff_dirs:
        m = re.search(r"_v(\d{3})_Poff$", cap.name)
        v = int(m.group(1)) / 100.0
        in1 = oracle.read_f32(cap / "02_VirtBass.f32")
        ref1 = oracle.read_f32(cap / "03_Tone1.f32")
        pred1 = stage03_tone1.run_tone1(in1, mvsc=v, block_size=512)
        c1 = oracle.compare_f32(ref1, pred1)
        t1_tot += c1["n"]
        t1_diffs += c1["diffs"]
        t1_ex += int(c1["exact"])
        total += 1
        passed += int(c1["exact"])
    print(f"  03_Tone1 (ALL {len(poff_dirs)}/{len(poff_dirs)} _Poff): {t1_ex}/{len(poff_dirs)} BYTE-EXACT ({t1_diffs} / {t1_tot:,} diffs, 0 ULP)")

    # 4B: 08_Tone3 across ALL 46/46 _Poff captures
    t3_ex = 0
    t3_tot = 0
    t3_diffs = 0
    for cap in poff_dirs:
        in3_2ch = oracle.read_f32(cap / "07_Comp.f32")
        ref3 = oracle.read_f32(cap / "08_Tone3.f32")
        if len(in3_2ch) == len(ref3):
            pred3 = stage08_tone3.run_tone3(in3_2ch, block_size=512)
        else:
            n_f = len(in3_2ch) // 2
            in4 = array.array("f", [0.0]) * (4 * n_f)
            in4[0::4] = in3_2ch[0::2]
            in4[1::4] = in3_2ch[1::2]
            in4[2::4] = in3_2ch[0::2]
            in4[3::4] = in3_2ch[1::2]
            pred3 = stage08_tone3.run_tone3(in4, block_size=512)
        c3 = oracle.compare_f32(ref3, pred3)
        t3_tot += c3["n"]
        t3_diffs += c3["diffs"]
        t3_ex += int(c3["exact"])
        total += 1
        passed += int(c3["exact"])
    print(f"  08_Tone3 (ALL {len(poff_dirs)}/{len(poff_dirs)} _Poff): {t3_ex}/{len(poff_dirs)} BYTE-EXACT ({t3_diffs} / {t3_tot:,} diffs, 0 ULP)")

    # 4C: 05_Tone2 real-capture diagnostic (includes 6 dynamic slots outside static biquad scope)
    print("\n  05_Tone2 full-box diagnostic on system_sounds _Poff (all 11 static + 6 dynamic slots):")
    for vtag, v in [("v025", 0.25), ("v050", 0.50), ("v075", 0.75), ("v100", 1.00)]:
        cap = oracle.CAPTURES_DIR / f"system_sounds_{vtag}_Poff"
        in2 = oracle.read_f32(cap / "04_XTC.f32")
        ref2 = oracle.read_f32(cap / "05_Tone2.f32")
        pred2 = stage05_tone2.run_tone2(in2, mvsc=v, block_size=512)
        c2 = oracle.compare_f32(ref2, pred2)
        first_idx = c2["first_diff"][0] if c2["first_diff"] else None
        print(
            f"    {vtag} (mvsc={v:.2f}): SNR={c2['snr_db']:6.2f} dB | max_abs={c2['max_abs']:.2e} | "
            f"diffs={c2['diffs']:5d}/{c2['n']} | 0-ULP prefix={first_idx} samples"
        )

    print(f"Suite 4 summary (Tone1 + Tone3 0-ULP capture gate): {passed}/{total} exact (0 ULP)")
    return passed, total


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="probe_s05_s16_") as td:
        build_and_bind_patched_lib(Path(td))
        p1, t1 = run_suite_1_butterworth()
        p2, t2 = run_suite_2_peaking()
        p3, t3 = run_suite_3_all_slots_and_boxes()
        p4, t4 = run_suite_4_real_captures()

    p_all = p1 + p2 + p3 + p4
    t_all = t1 + t2 + t3 + t4
    print("\n" + "=" * 78)
    print(f"GRAND TOTAL: {p_all}/{t_all} BYTE-EXACT (0 ULP, memcmp == 0)")
    print("=" * 78)
    return 0 if p_all == t_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
