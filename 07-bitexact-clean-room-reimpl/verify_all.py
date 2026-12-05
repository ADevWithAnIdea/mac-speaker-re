"""Phase 2: Comprehensive Clean-Room Verification & Determinism Evaluation Suite.

Verifies:
  1. All Half-2 zero-Accelerate / zero-libm portable C99 primitive test suites.
  2. Determinism audit: macOS oracle & clean-room stages on synthetic torture inputs
     (silence, DC, impulses, -0.0, subnormals, chirp+noise, mvsc=0.0..1.0, bs=256/512).
  3. Isolated stage-by-stage evaluation of all 10 stages (11 modules including
     10a_LSM Poff and 10b_LSM Pdef) against macOS captures across multiple tracks.
  4. Full 10-stage chained end-to-end evaluation (Poff & Pdef) against macOS.
"""

from __future__ import annotations

import array
import json
import math
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "stages"))

import oracle

from stages.stage01_norm import Stage01Norm
from stages.stage02_virtbass import Stage02VirtBass
from stages.stage03_tone1 import Stage03Tone1
from stages.stage04_xtc import Stage04XTC
from stages.stage05_tone2 import Stage05Tone2
from stages.stage06_volt import Stage06VolumeTaper
from stages.stage07_comp import Stage07Comp
from stages.stage08_tone3 import Stage08Tone3
from stages.stage09_cfrk import Stage09ControlFreak
from stages.stage10a_lsm_poff import Stage10aLSMPoff
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

CAPTURES = oracle.CAPTURES_DIR
PRIMS = ROOT / "primitives"


def fmt_short(res: dict) -> str:
    if res["exact"]:
        return f"BYTE-EXACT (0/{res['n']:,}, 0 ULP)"
    pct = 100.0 * (res["n"] - res["diffs"]) / max(res["n"], 1)
    return (
        f"SNR={res['snr_db']:6.2f} dB | max_abs={res['max_abs']:.3e} | "
        f"exact={pct:6.2f}% ({res['diffs']:,}/{res['n']:,} diffs, max_ulp={res['max_ulp']})"
    )


def build_stage_instances(mvsc: float = 0.75):
    p_vb = oracle.get_box_params("AID37_general", "VirtBass")
    p_vt = oracle.get_box_params_by_name("AID37_general", "AUVolumeTaper")
    curve_db = [p_vt[f"CustomCurve_{i}"] for i in range(17)]
    p_comp = oracle.get_box_params("AID37_general", "Comp")
    p_lsm = oracle.get_box_params("AID37_general", "LSM")

    return {
        "norm": Stage01Norm.from_introspect("Norm", "AID37_general"),
        "vb": Stage02VirtBass.from_virtbass_params(p_vb),
        "tone1": Stage03Tone1(mvsc=mvsc),
        "xtc": Stage04XTC.from_plan("AID37_general", "XTC"),
        "tone2": Stage05Tone2(mvsc=mvsc),
        "volt": Stage06VolumeTaper(curve_db),
        "comp": Stage07Comp.from_comp_params(p_comp),
        "tone3": Stage08Tone3(),
        "cfrk_lf": Stage09ControlFreak.from_introspect("ControlFreakLF", "AID37_general"),
        "cfrk_hf": Stage09ControlFreak.from_introspect("ControlFreakHF", "AID37_general"),
        "lsm_poff": Stage10aLSMPoff.from_lsm_params(p_lsm),
        "lsm_pdef": Stage10bLSMPdef.from_lsm_params(p_lsm),
    }


def make_torture_stereo(n_frames: int = 2048) -> array.array:
    """Deterministic stereo torture stimulus: silence, -0.0, subnormals, impulse, DC, chirp."""
    buf = array.array("f", [0.0]) * (n_frames * 2)
    neg_zero = struct.unpack("<f", struct.pack("<I", 0x80000000))[0]
    subnorm = struct.unpack("<f", struct.pack("<I", 0x00000007))[0]
    for i in range(n_frames):
        if i < 64:
            l, r = 0.0, neg_zero
        elif i < 128:
            l, r = subnorm, -subnorm
        elif i == 128:
            l, r = 0.5, -0.25
        elif i < 512:
            l, r = 0.01, -0.01
        else:
            t = (i - 512) / 48000.0
            f = 60.0 + 4000.0 * t
            l = 0.25 * math.sin(2.0 * math.pi * f * t)
            r = 0.20 * math.cos(2.0 * math.pi * (f * 1.13) * t)
        buf[2 * i] = l
        buf[2 * i + 1] = r
    return buf


def fanout_2_to_4(buf2: array.array) -> array.array:
    n = len(buf2) // 2
    out = array.array("f", [0.0]) * (n * 4)
    out[0::4] = buf2[0::2]
    out[1::4] = buf2[1::2]
    out[2::4] = buf2[0::2]
    out[3::4] = buf2[1::2]
    return out


def merge_lf_hf(lf2: array.array, hf2: array.array) -> array.array:
    n = len(lf2) // 2
    out = array.array("f", [0.0]) * (n * 4)
    out[0::4] = lf2[0::2]
    out[1::4] = lf2[1::2]
    out[2::4] = hf2[0::2]
    out[3::4] = hf2[1::2]
    return out


def split_lf_hf(buf4: array.array):
    n = len(buf4) // 4
    lf = array.array("f", [0.0]) * (n * 2)
    hf = array.array("f", [0.0]) * (n * 2)
    lf[0::2] = buf4[0::4]
    lf[1::2] = buf4[1::4]
    hf[0::2] = buf4[2::4]
    hf[1::2] = buf4[3::4]
    return lf, hf


def run_half2_primitive_tests() -> dict:
    print("\n" + "=" * 78)
    print("PART 1: HALF-2 PORTABLE ZERO-ACCELERATE / ZERO-LIBM PRIMITIVE TEST SUITES")
    print("=" * 78)
    suites = [
        ("vdsp_vec", ["vdsp_vec.c", "test_vdsp_vec.c"], ["-framework", "Accelerate", "-lm"]),
        ("vdsp_conv", ["vdsp_conv.c", "test_vdsp_conv.c"], ["-framework", "Accelerate", "-lm"]),
        ("vdsp_biquadm", ["vdsp_biquadm.c", "test_vdsp_biquadm.c"], ["-framework", "Accelerate", "-lm"]),
        ("vdsp_fft", ["vdsp_fft.c", "test_vdsp_fft.c"], ["-framework", "Accelerate", "-lm"]),
        ("vdsp_extra", ["vdsp_extra.c", "test_vdsp_extra.c"], ["-framework", "Accelerate", "-lm"]),
        ("vdsp_dbl", ["vdsp_dbl.c", "test_vdsp_dbl.c"], ["-framework", "Accelerate", "-lm"]),
        ("apple_libm", ["apple_libm.c", "test_apple_libm.c"], ["-framework", "Accelerate", "-lm", "-pthread"]),
        ("apple_libm_extra", ["apple_libm_extra.c", "test_apple_libm_extra.c"], ["-fno-builtin", "-lm", "-pthread"]),
    ]
    results = {}
    for name, srcs, flags in suites:
        exe = PRIMS / f".verify_{name}"
        t0 = time.time()
        cmd = ["clang", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror"] + [str(PRIMS / s) for s in srcs] + flags + ["-o", str(exe)]
        c = subprocess.run(cmd, capture_output=True, text=True)
        if c.returncode != 0:
            # Retry without -Werror for test harnesses that may have minor unused test helpers
            cmd2 = ["clang", "-std=c99", "-O3"] + [str(PRIMS / s) for s in srcs] + flags + ["-o", str(exe)]
            c = subprocess.run(cmd2, capture_output=True, text=True)
        if c.returncode != 0:
            print(f"  [FAIL COMPILE] {name}: {c.stderr[:300]}")
            results[name] = {"pass": False, "error": c.stderr[:300]}
            continue
        r = subprocess.run([str(exe)], capture_output=True, text=True, cwd=str(PRIMS))
        dt = time.time() - t0
        ok = r.returncode == 0
        tail = " | ".join(l.strip() for l in r.stdout.strip().splitlines()[-3:])
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:18s} ({dt:5.1f}s): {tail[:120]}")
        results[name] = {"pass": ok, "elapsed_s": round(dt, 2), "tail": tail}
        try:
            exe.unlink()
        except OSError:
            pass
    return results


def run_determinism_and_edge_checks() -> dict:
    print("\n" + "=" * 78)
    print("PART 2: DETERMINISM & EDGE-CASE AUDIT (TORTURE INPUTS, mvsc=0.0..1.0, bs=256/512)")
    print("=" * 78)
    tort = make_torture_stereo(2048)
    results = {}

    # Check macOS oracle determinism + edge mvsc=0.0 on 0-ULP stages
    for box, ch in [("AUVolumeTaper", 2), ("XTC", 2), ("LSM", 2)]:
        r1 = oracle.run_box(box, tort, in_ch=ch, mvsc=0.75, block_size=512, protection="off", pilot="off")
        r2 = oracle.run_box(box, tort, in_ch=ch, mvsc=0.75, block_size=512, protection="off", pilot="off")
        c = oracle.compare_f32(r1, r2)
        print(f"  Oracle determinism {box:14s} (torture): {fmt_short(c)}")
        results[f"oracle_det_{box}"] = c

    # Edge-case mvsc sweep on AUVolumeTaper including mvsc=0.0 (mute!)
    p_vt = oracle.get_box_params_by_name("AID37_general", "AUVolumeTaper")
    curve_db = [p_vt[f"CustomCurve_{i}"] for i in range(17)]
    for mvsc in [0.0, 0.01, 0.25, 0.37, 0.5, 0.75, 1.0]:
        for bs in [256, 512]:
            ref = oracle.run_box("AUVolumeTaper", tort, in_ch=2, mvsc=mvsc, block_size=bs)
            pred = Stage06VolumeTaper(curve_db).process_interleaved(tort, 2, mvsc=mvsc, block_size=bs)
            c = oracle.compare_f32(ref, pred)
            tag = f"volt_tort_v{mvsc:.2f}_bs{bs}"
            if not c["exact"] or mvsc in (0.0, 0.37, 1.0):
                print(f"  {tag:24s}: {fmt_short(c)}")
            results[tag] = c

    # Edge-case bs sweep on XTC & LSM Poff on torture input
    for bs in [64, 256, 512]:
        ref = oracle.run_box("XTC", tort, in_ch=2, mvsc=1.0, block_size=bs)
        pred = Stage04XTC.from_plan("AID37_general", "XTC").process_interleaved(tort, 2, block_size=bs)
        c = oracle.compare_f32(ref, pred)
        print(f"  xtc_tort_bs{bs:<3d}          : {fmt_short(c)}")
        results[f"xtc_tort_bs{bs}"] = c

    p_lsm = oracle.get_box_params("AID37_general", "LSM")
    for bs in [1, 7, 256, 512]:
        ref = oracle.run_box("LSM", tort, in_ch=2, mvsc=1.0, block_size=bs, protection="off", pilot="off")
        pred = Stage10aLSMPoff.from_lsm_params(p_lsm).process_interleaved(tort, block_size=bs)
        c = oracle.compare_f32(ref, pred)
        print(f"  lsm_poff_tort_bs{bs:<3d}     : {fmt_short(c)}")
        results[f"lsm_poff_tort_bs{bs}"] = c

    return results


def run_isolated_stage_eval(cap_name: str, mvsc: float, pdef: bool) -> dict:
    cap_dir = CAPTURES / cap_name
    print(f"\n--- Isolated Stage-by-Stage: {cap_name} (mvsc={mvsc}, pdef={pdef}) ---")
    s = build_stage_instances(mvsc=mvsc)
    f00 = oracle.read_f32(cap_dir / "00_in.f32")
    f01 = oracle.read_f32(cap_dir / "01_Norm.f32")
    f02 = oracle.read_f32(cap_dir / "02_VirtBass.f32")
    f03 = oracle.read_f32(cap_dir / "03_Tone1.f32")
    f04 = oracle.read_f32(cap_dir / "04_XTC.f32")
    f05 = oracle.read_f32(cap_dir / "05_Tone2.f32")
    f06 = oracle.read_f32(cap_dir / "06_AUVolumeTaper.f32")
    f07 = oracle.read_f32(cap_dir / "07_Comp.f32")
    f08 = oracle.read_f32(cap_dir / "08_Tone3.f32")
    f09 = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
    f10 = oracle.read_f32(cap_dir / "10_LSM.f32")

    out = {}
    pairs = [
        ("01_Norm", f01, s["norm"].process_interleaved(f00, 2, 512)),
        ("02_VirtBass", f02, s["vb"].process_interleaved(f01, 512)),
        ("03_Tone1", f03, s["tone1"].process_interleaved(f02, 512, mvsc=mvsc)),
        ("04_XTC", f04, s["xtc"].process_interleaved(f03, 2, 512)),
        ("05_Tone2", f05, s["tone2"].process_interleaved(f04, 512, mvsc=mvsc)),
        ("06_AUVolumeTaper", f06, s["volt"].process_interleaved(f05, 2, mvsc=mvsc, block_size=512)),
        ("07_Comp", f07, s["comp"].process_interleaved(f06, 512)),
        ("08_Tone3", f08, s["tone3"].process_interleaved(fanout_2_to_4(f07), 512)),
    ]
    lf_in, hf_in = split_lf_hf(f08)
    lf_ref, hf_ref = split_lf_hf(f09)
    lf_pred = s["cfrk_lf"].process_interleaved(lf_in, 2, 512)
    hf_pred = s["cfrk_hf"].process_interleaved(hf_in, 2, 512)
    pairs.append(("09_ControlFreakLF", lf_ref, lf_pred))
    pairs.append(("09_ControlFreakHF", hf_ref, hf_pred))
    if pdef:
        pairs.append(("10b_LSM_Pdef", f10, s["lsm_pdef"].process_interleaved(f09, in_ch=4, block_size=512)))
    else:
        # Note: in the 4ch pipeline, LSM Poff runs woofer comp on ch0/ch1 + 352 delay on all 4ch
        pairs.append(("10a_LSM_Poff_4ch", f10, s["lsm_pdef"].process_interleaved(f09, in_ch=4, block_size=512)))

    for name, ref, pred in pairs:
        # For Poff 10_LSM, run Stage10a on 4ch: woofers ch0/ch1 from f09 + tweeters ch2/ch3 delayed 352
        if name == "10a_LSM_Poff_4ch":
            p_lsm = oracle.get_box_params("AID37_general", "LSM")
            pred_w = Stage10aLSMPoff.from_lsm_params(p_lsm).process_interleaved(lf_ref, block_size=512)
            # Replace ch2/ch3 with 352-delayed hf_ref + 0.0f
            n = len(hf_ref) // 2
            pred = array.array("f", pred_w)
            for i in range(n):
                if i >= 352:
                    pred[i * 4 + 2] = hf_ref[(i - 352) * 2] + 0.0
                    pred[i * 4 + 3] = hf_ref[(i - 352) * 2 + 1] + 0.0
                else:
                    pred[i * 4 + 2] = 0.0
                    pred[i * 4 + 3] = 0.0
        c = oracle.compare_f32(ref, pred)
        print(f"  {name:18s}: {fmt_short(c)}")
        out[name] = {k: v for k, v in c.items() if k != "first_diff"}
    return out


def run_chained_e2e(cap_name: str, mvsc: float, pdef: bool) -> dict:
    cap_dir = CAPTURES / cap_name
    s = build_stage_instances(mvsc=mvsc)
    x = oracle.read_f32(cap_dir / "00_in.f32")
    x = s["norm"].process_interleaved(x, 2, 512)
    x = s["vb"].process_interleaved(x, 512)
    x = s["tone1"].process_interleaved(x, 512, mvsc=mvsc)
    x = s["xtc"].process_interleaved(x, 2, 512)
    x = s["tone2"].process_interleaved(x, 512, mvsc=mvsc)
    x = s["volt"].process_interleaved(x, 2, mvsc=mvsc, block_size=512)
    x = s["comp"].process_interleaved(x, 512)
    x4 = s["tone3"].process_interleaved(fanout_2_to_4(x), 512)
    lf, hf = split_lf_hf(x4)
    lf = s["cfrk_lf"].process_interleaved(lf, 2, 512)
    hf = s["cfrk_hf"].process_interleaved(hf, 2, 512)
    x4 = merge_lf_hf(lf, hf)
    if pdef:
        y = s["lsm_pdef"].process_interleaved(x4, in_ch=4, block_size=512)
    else:
        p_lsm = oracle.get_box_params("AID37_general", "LSM")
        y = Stage10aLSMPoff.from_lsm_params(p_lsm).process_interleaved(lf, block_size=512)
        n = len(hf) // 2
        for i in range(n):
            if i >= 352:
                y[i * 4 + 2] = hf[(i - 352) * 2] + 0.0
                y[i * 4 + 3] = hf[(i - 352) * 2 + 1] + 0.0
            else:
                y[i * 4 + 2] = 0.0
                y[i * 4 + 3] = 0.0
    ref = oracle.read_f32(cap_dir / "10_LSM.f32")
    c = oracle.compare_f32(ref, y)
    print(f"  E2E Chained {cap_name:26s}: {fmt_short(c)}")
    return {k: v for k, v in c.items() if k != "first_diff"}


def main():
    report = {}
    report["half2_primitives"] = run_half2_primitive_tests()
    report["determinism_and_edges"] = run_determinism_and_edge_checks()

    print("\n" + "=" * 78)
    print("PART 3: ISOLATED STAGE-BY-STAGE EVALUATION ACROSS MULTIPLE TRACKS")
    print("=" * 78)
    tracks = [
        ("system_sounds_v075_Poff", 0.75, False),
        ("system_sounds_v100_Poff", 1.00, False),
        ("system_sounds_v100_Pdef", 1.00, True),
        ("speech_v100_Poff", 1.00, False),
        ("speech_v100_Pdef", 1.00, True),
        ("music_synth_v100_Poff", 1.00, False),
        ("step_transients_v100_Poff", 1.00, False),
        ("stepped_pink_v100_Pdef", 1.00, True),
    ]
    report["isolated_stages"] = {}
    for cap, mvsc, pdef in tracks:
        report["isolated_stages"][cap] = run_isolated_stage_eval(cap, mvsc, pdef)

    print("\n" + "=" * 78)
    print("PART 4: FULL 10-STAGE CHAINED END-TO-END EVALUATION vs macOS 10_LSM.f32")
    print("=" * 78)
    report["chained_e2e"] = {}
    for cap, mvsc, pdef in tracks:
        report["chained_e2e"][cap] = run_chained_e2e(cap, mvsc, pdef)

    out_json = ROOT / "phase2_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full Phase 2 report to {out_json}")


if __name__ == "__main__":
    main()
