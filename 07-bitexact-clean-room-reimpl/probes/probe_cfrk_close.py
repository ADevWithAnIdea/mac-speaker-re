#!/usr/bin/env python3
"""Clean-room black-box verification closing Stage 09 (ControlFreakLF & ControlFreakHF) to 0 ULP.

Verifies:
  1. All 8 real evaluation tracks in oracle.CAPTURES_DIR for both ControlFreakLF and ControlFreakHF
     (strict memcmp == 0, 0 diffs / 8,609,868 samples each = 0 / 17,219,736 total).
  2. Isolated ControlFreakLF True-Peak Limiter (TruePeak=1, Q13 polyphase FIR + 0.688 dB margin)
     on loud random white noise & dense multi-tone stress signals across block sizes 2, 4, 16, 256, 512.
  3. Isolated ControlFreakHF 2x Oversampling Saturation (os_mode=1, 49-tap float32 polyphase
     vDSP_conv(25, 25) upsampler + vDSP_dotpr(49) downsampler + 24-sample zero-init 1/S delay)
     for Flavor=0/1 and DeEsser=0/12 dB across block sizes 1, 4, 16, 256, 512.
"""

from __future__ import annotations

import array
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import oracle
from stages.stage09_cfrk import Stage09ControlFreak

TRACKS = [
    "system_sounds_v075_Poff",
    "system_sounds_v100_Poff",
    "system_sounds_v100_Pdef",
    "speech_v100_Poff",
    "speech_v100_Pdef",
    "music_synth_v100_Poff",
    "step_transients_v100_Poff",
    "stepped_pink_v100_Pdef",
]


def verify_capture_tracks() -> bool:
    print("=== 1. All 8 Real Capture Tracks (ControlFreakLF & ControlFreakHF) ===")
    ok = True
    tot_lf = tot_hf = tot_n = 0
    for tr in TRACKS:
        tdir = oracle.CAPTURES_DIR / tr
        x4 = oracle.read_f32(tdir / "08_Tone3.f32")
        r4 = oracle.read_f32(tdir / "09_ControlFreak.f32")
        nf = len(x4) // 4
        lf_in = array.array("f", [0.0]) * (2 * nf)
        hf_in = array.array("f", [0.0]) * (2 * nf)
        lf_ref = array.array("f", [0.0]) * (2 * nf)
        hf_ref = array.array("f", [0.0]) * (2 * nf)
        for i in range(nf):
            lf_in[2 * i] = x4[4 * i]
            lf_in[2 * i + 1] = x4[4 * i + 1]
            hf_in[2 * i] = x4[4 * i + 2]
            hf_in[2 * i + 1] = x4[4 * i + 3]
            lf_ref[2 * i] = r4[4 * i]
            lf_ref[2 * i + 1] = r4[4 * i + 1]
            hf_ref[2 * i] = r4[4 * i + 2]
            hf_ref[2 * i + 1] = r4[4 * i + 3]

        lf_out = Stage09ControlFreak.from_introspect("ControlFreakLF").process_interleaved(
            lf_in, block_size=512
        )
        hf_out = Stage09ControlFreak.from_introspect("ControlFreakHF").process_interleaved(
            hf_in, block_size=512
        )
        c_lf = oracle.compare_f32(lf_ref, lf_out)
        c_hf = oracle.compare_f32(hf_ref, hf_out)
        m_lf = lf_ref.tobytes() == lf_out.tobytes()
        m_hf = hf_ref.tobytes() == hf_out.tobytes()
        tot_lf += c_lf["diffs"]
        tot_hf += c_hf["diffs"]
        tot_n += c_lf["n"]
        if not (m_lf and m_hf and c_lf["diffs"] == 0 and c_hf["diffs"] == 0):
            ok = False
        print(f"  {tr:28s}")
        print(f"    {oracle.fmt_cmp('LF', c_lf)}  memcmp==0: {m_lf}")
        print(f"    {oracle.fmt_cmp('HF', c_hf)}  memcmp==0: {m_hf}")

    print(f"  TOTAL LF: {tot_lf} / {tot_n} diffs | TOTAL HF: {tot_hf} / {tot_n} diffs\n")
    return ok


def verify_lf_truepeak_stress() -> bool:
    print("=== 2. Isolated ControlFreakLF TruePeak=1 Stress Tests (universal_host) ===")
    ok = True
    rng = random.Random(20260909)
    n_frames = 4096
    # Loud stereo random noise hitting True-Peak limiter heavily
    wn = array.array("f", [rng.uniform(-1.8, 1.8) for _ in range(2 * n_frames)])
    # Dense multi-tone intersample-peak signal (sr/4 + sr/8 + sr/3 + sr/5)
    mt = array.array("f", [0.0]) * (2 * 2048)
    for i in range(2048):
        vL = 0.55 * (
            math.sin(2.0 * math.pi * 0.25 * i + 0.785)
            + 0.7 * math.cos(2.0 * math.pi * 0.173 * i)
            + 0.5 * math.sin(2.0 * math.pi * 0.371 * i)
        )
        vR = 0.55 * (
            math.cos(2.0 * math.pi * 0.25 * i + 0.31)
            + 0.7 * math.sin(2.0 * math.pi * 0.191 * i)
            - 0.5 * math.cos(2.0 * math.pi * 0.413 * i)
        )
        mt[2 * i] = vL
        mt[2 * i + 1] = vR

    ov = [
        ("ControlFreakLF", 14, 1.0),  # Enable limiter = 1
        ("ControlFreakLF", 16, 0.0),  # Enable sat = 0
        ("ControlFreakLF", 11, 1.0),  # TruePeak = 1
    ]
    for name, sig, bss in [
        ("loud_wn_4k", wn, (2, 4, 16, 256, 512)),
        ("multitone_2k", mt, (4, 8, 16, 256, 512)),
    ]:
        for bs in bss:
            ref = oracle.run_box("ControlFreakLF", sig, block_size=bs, overrides=ov)
            st = Stage09ControlFreak.from_introspect(
                "ControlFreakLF", enable_limiter=1, enable_sat=0, true_peak=1
            )
            out = st.process_interleaved(sig, block_size=bs)
            c = oracle.compare_f32(ref, out)
            mem_eq = ref.tobytes() == out.tobytes()
            if not (mem_eq and c["diffs"] == 0):
                ok = False
            print(f"  {name:14s} bs={bs:3d}: {oracle.fmt_cmp('TP=1', c)}  memcmp==0: {mem_eq}")
    print()
    return ok


def verify_hf_os_stress() -> bool:
    print("=== 3. Isolated ControlFreakHF 2x OS Stress Tests (universal_host) ===")
    ok = True
    rng = random.Random(20260910)
    n_frames = 4096
    # Loud broadband stereo signal exercising adaptive detector, DeEsser, 2x OS polyphase FIR, Flavor=0/1
    sig = array.array("f", [rng.uniform(-1.6, 1.6) for _ in range(2 * n_frames)])

    cases = [
        ("sat_os1_fl0_de0", 0, 0.0, (1, 4, 16, 256, 512)),
        ("sat_os1_fl1_de0", 1, 0.0, (1, 4, 16, 256, 512)),
        ("sat_os1_fl1_de12", 1, 12.0, (16, 256, 512)),
    ]
    for cname, fl, de, bss in cases:
        ov = [
            ("ControlFreakHF", 14, 0.0),       # Enable limiter = 0
            ("ControlFreakHF", 16, 1.0),       # Enable sat = 1
            ("ControlFreakHF", 1, 1.0),        # os_mode = 1
            ("ControlFreakHF", 10, float(fl)), # Flavor
            ("ControlFreakHF", 19, float(de)), # DeEsser strength
        ]
        for bs in bss:
            ref = oracle.run_box("ControlFreakHF", sig, block_size=bs, overrides=ov)
            st = Stage09ControlFreak.from_introspect(
                "ControlFreakHF",
                enable_limiter=0,
                enable_sat=1,
                os_mode=1,
                sat_flavor=fl,
                deesser_strength=de,
            )
            out = st.process_interleaved(sig, block_size=bs)
            c = oracle.compare_f32(ref, out)
            mem_eq = ref.tobytes() == out.tobytes()
            if not (mem_eq and c["diffs"] == 0):
                ok = False
            print(f"  {cname:18s} bs={bs:3d}: {oracle.fmt_cmp('HF', c)}  memcmp==0: {mem_eq}")
    print()
    return ok


def main() -> int:
    ok1 = verify_capture_tracks()
    ok2 = verify_lf_truepeak_stress()
    ok3 = verify_hf_os_stress()
    all_ok = ok1 and ok2 and ok3
    print(f"OVERALL RESULT: {'PASS (ALL 0 ULP, memcmp==0)' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
