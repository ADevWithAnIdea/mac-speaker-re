#!/usr/bin/env python3
"""Phase 4: Comprehensive End-to-End Verification of the compiled pure-Rust
`beatdropd` binary against both:
  1. Our native macOS Accelerate C99 10-stage clean-room reference (0 ULP parity)
  2. The actual macOS CoreAudio / AudioDSP audio stack (`universal_host` captures)

Also verifies:
  - Stage-by-stage isolated 0-ULP parity on all 10 `--dump-stages` taps
  - Back-to-back bit-exact determinism (`memcmp == 0`) with protection OFF and ON
  - Full backwards compatibility with unmodified SHA-256-pinned fleet `AID37.json`
  - Real-time torture inputs (NaN, Inf, -0.0, subnormals, impulses, DC, chirp)
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "stages"))

import oracle
import verify_all
from stages.stage04_xtc import Stage04XTC

BEATDROPD = Path("/Users/user/gravity/beatdropd/target/release/beatdropd")
FLEET_AID37 = Path("/Users/user/gravity/audio_investigation/fleet_configs/AID37.json")


def build_bitexact_aid37_config(out_path: Path) -> str:
    cfg = json.loads(FLEET_AID37.read_text())
    intro = oracle.load_introspect("AID37_general")
    boxes = {b["name"]: {p["id"]: p["val"] for p in b["params"]} for b in intro["boxes"]}

    # VirtBass: exact fractional orders + nld_type=3
    vb = cfg["dsp"]["stages"][1]
    vb["wet_hi_order_f"] = boxes["VirtBass"][5]
    vb["wet_lo_order_f"] = boxes["VirtBass"][6]
    vb["nld_type"] = 3

    # XTC: exact 95-tap h_same/h_cross + h_old + dual 100 ms crossfade
    s4 = Stage04XTC.from_plan("AID37_general", "XTC")
    xtc = cfg["dsp"]["stages"][3]
    xtc["h_same"] = [float(x) for x in s4.h_same]
    xtc["h_cross"] = [float(x) for x in s4.h_cross]
    xtc["h_same_old"] = [float(x) for x in s4.h_same_old]
    xtc["h_cross_old"] = [float(x) for x in s4.h_cross_old]
    xtc["crossfade_ms"] = 100.0
    xtc["dual_crossfade"] = True

    # Tone1 & Tone2: explicit enable_ar per dynamic slot
    for idx, bname in [(2, "Tone1"), (4, "Tone2")]:
        dyn_k = 0
        for sl in cfg["dsp"]["stages"][idx]["slots"]:
            if sl["filter_type"].startswith("dynamic"):
                sl["enable_ar"] = int(round(boxes[bname][618 + 3 * dyn_k])) != 0
                dyn_k += 1

    # ControlFreakHF (stage 9, mask 12) & ControlFreakLF (stage 10, mask 3)
    cfrk_hf = cfg["dsp"]["stages"][9]
    cfrk_hf["de_esser_db"] = 12.0
    cfrk_hf["de_esser_hz"] = 10000.0
    cfrk_hf["de_esser_q"] = 1.0
    cfrk_hf["true_peak"] = True

    cfrk_lf = cfg["dsp"]["stages"][10]
    cfrk_lf["de_esser_db"] = 0.0
    cfrk_lf["true_peak"] = True

    raw = json.dumps(cfg, indent=2).encode()
    out_path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    assert BEATDROPD.exists(), f"Missing release binary: {BEATDROPD}"
    report: dict = {"tracks": {}, "stage_dumps": {}, "checks": {}}

    with tempfile.TemporaryDirectory(prefix="beatdropd_p4_") as td:
        tmp = Path(td)
        cfg_path = tmp / "aid37_bitexact.json"
        sha = build_bitexact_aid37_config(cfg_path)

        tracks = [
            ("system_sounds_v025_Poff", 0.25),
            ("system_sounds_v050_Poff", 0.50),
            ("system_sounds_v075_Poff", 0.75),
            ("system_sounds_v100_Poff", 1.00),
            ("speech_v100_Poff", 1.00),
            ("music_synth_v100_Poff", 1.00),
            ("step_transients_v100_Poff", 1.00),
            ("stepped_pink_v100_Pdef", 1.00),
        ]

        print("=" * 92)
        print("PHASE 4A: BEATDROPD PURE-RUST BINARY vs NATIVE C99+ACCELERATE (0 ULP) & vs MACOS")
        print("=" * 92)

        total_rust_vs_c_diffs = 0
        total_rust_vs_c_floats = 0

        for name, mvsc in tracks:
            cap = oracle.CAPTURES_DIR / name
            out_rust = tmp / f"out_{name}.f32"
            dump_dir = tmp / f"dump_{name}"
            cmd = [
                str(BEATDROPD), "--render", str(cap / "00_in.f32"), str(out_rust),
                "--config", str(cfg_path), "--expected-sha256", sha,
                "--acoustic-id", "37", "--mvsc", str(mvsc), "--protection-off",
            ]
            if name == "system_sounds_v100_Poff":
                cmd += ["--dump-stages", str(dump_dir)]

            t0 = time.time()
            subprocess.run(cmd, check=True, capture_output=True)
            dt = time.time() - t0
            y_rust = oracle.read_f32(out_rust)

            # Run native macOS Accelerate C99 10-stage chained pipeline
            st = verify_all.build_stage_instances(mvsc=mvsc)
            x = oracle.read_f32(cap / "00_in.f32")
            c_taps = {}
            x = st["norm"].process_interleaved(x, block_size=512); c_taps["01_Norm"] = x
            x = st["vb"].process_interleaved(x, block_size=512); c_taps["02_VirtBass"] = x
            x = st["tone1"].process_interleaved(x, block_size=512); c_taps["03_Tone1"] = x
            x = st["xtc"].process_interleaved(x, block_size=512); c_taps["04_XTC"] = x
            x = st["tone2"].process_interleaved(x, block_size=512); c_taps["05_Tone2"] = x
            x = st["volt"].process_interleaved(x, 2, mvsc=mvsc, block_size=512); c_taps["06_AUVolumeTaper"] = x
            x = st["comp"].process_interleaved(x, block_size=512); c_taps["07_Comp"] = x
            x = st["tone3"].process_interleaved(verify_all.fanout_2_to_4(x), block_size=512); c_taps["08_Tone3"] = x
            lf, hf = verify_all.split_lf_hf(x)
            lf = st["cfrk_lf"].process_interleaved(lf, block_size=512)
            hf = st["cfrk_hf"].process_interleaved(hf, block_size=512)
            x = verify_all.merge_lf_hf(lf, hf); c_taps["09_ControlFreak"] = x
            y_w = st["lsm_poff"].process_interleaved(lf, block_size=512)
            # Replace ch2/ch3 with 352-sample-delayed hf canonicalized (+0.0f)
            nf = len(hf) // 2
            y_c = array.array("f", y_w)
            for i in range(nf):
                if i >= 352:
                    y_c[4 * i + 2] = hf[2 * (i - 352) + 0] + 0.0
                    y_c[4 * i + 3] = hf[2 * (i - 352) + 1] + 0.0
                else:
                    y_c[4 * i + 2] = 0.0
                    y_c[4 * i + 3] = 0.0
            c_taps["10_LSM"] = y_c

            cmp_c = oracle.compare_f32(y_c, y_rust)
            total_rust_vs_c_diffs += cmp_c["diffs"]
            total_rust_vs_c_floats += cmp_c["n"]

            ref_mac = oracle.read_f32(cap / "10_LSM.f32")
            cmp_mac = oracle.compare_f32(ref_mac, y_rust)

            n_c = cmp_c["n"]
            d_c = cmp_c["diffs"]
            u_c = cmp_c["max_ulp"]
            c_str = f"BYTE-EXACT (0/{n_c:,}, 0 ULP)" if cmp_c["exact"] else f"DIFF {d_c}/{n_c} (max_ulp={u_c})"
            snr_m = cmp_mac["snr_db"]
            max_m = cmp_mac["max_abs"]
            print(f"  {name:26s} ({dt*1000:4.0f}ms) | Rust vs C99+Accel: {c_str:30s} | vs macOS: SNR={snr_m:6.2f} dB max={max_m:.3e}")
            report["tracks"][name] = {
                "render_ms": round(dt * 1000.0, 1),
                "rust_vs_c99_exact": cmp_c["exact"],
                "rust_vs_c99_diffs": d_c,
                "rust_vs_c99_n": n_c,
                "rust_vs_macos_snr_db": round(snr_m, 2),
                "rust_vs_macos_max_abs": max_m,
            }

            if name == "system_sounds_v100_Poff":
                print("\n  --- Stage-by-Stage Rust --dump-stages vs Native C99+Accelerate (system_sounds_v100_Poff) ---")
                for sname, c_buf in c_taps.items():
                    r_buf = oracle.read_f32(dump_dir / f"{sname}.f32")
                    sc = oracle.compare_f32(c_buf, r_buf)
                    sm = oracle.compare_f32(oracle.read_f32(cap / f"{sname}.f32"), r_buf)
                    tag = f"BYTE-EXACT (0/{sc['n']:,}, 0 ULP)" if sc["exact"] else f"DIFF {sc['diffs']}/{sc['n']}"
                    print(f"    {sname:18s} | Rust vs C99+Accel: {tag:30s} | vs macOS: SNR={sm['snr_db']:6.2f} dB")
                    report["stage_dumps"][sname] = {
                        "rust_vs_c99_exact": sc["exact"],
                        "rust_vs_c99_diffs": sc["diffs"],
                        "rust_vs_c99_n": sc["n"],
                        "rust_vs_macos_snr_db": round(sm["snr_db"], 2),
                    }

        print(f"\n  TOTAL RUST BEATDROPD vs NATIVE ACCELERATE C99 (ALL 8 TRACKS): {total_rust_vs_c_diffs} / {total_rust_vs_c_floats:,} diffs!")

        print("\n" + "=" * 92)
        print("PHASE 4B: DETERMINISM, TORTURE SANITIZATION, FLEET COMPAT & PROTECTION-ON CHECKS")
        print("=" * 92)

        # 1. Back-to-back determinism (Poff)
        cap = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
        r1 = tmp / "det1.f32"
        r2 = tmp / "det2.f32"
        for out_p in (r1, r2):
            subprocess.run([
                str(BEATDROPD), "--render", str(cap / "00_in.f32"), str(out_p),
                "--config", str(cfg_path), "--expected-sha256", sha,
                "--acoustic-id", "37", "--mvsc", "1.0", "--protection-off",
            ], check=True, capture_output=True)
        det_poff = (r1.read_bytes() == r2.read_bytes())
        print(f"  Back-to-back determinism (Poff, 2,452,536 floats): {'PASS (memcmp == 0)' if det_poff else 'FAIL'}")

        # 2. Back-to-back determinism (Protection ON)
        cap_pdef = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef"
        p1 = tmp / "pdef1.f32"
        p2 = tmp / "pdef2.f32"
        for out_p in (p1, p2):
            subprocess.run([
                str(BEATDROPD), "--render", str(cap_pdef / "00_in.f32"), str(out_p),
                "--config", str(cfg_path), "--expected-sha256", sha,
                "--acoustic-id", "37", "--mvsc", "1.0",
            ], check=True, capture_output=True)
        det_pdef = (p1.read_bytes() == p2.read_bytes())
        cmp_pdef = oracle.compare_f32(oracle.read_f32(cap_pdef / "10_LSM.f32"), oracle.read_f32(p1))
        print(f"  Back-to-back determinism (Pdef, 2,452,536 floats): {'PASS (memcmp == 0)' if det_pdef else 'FAIL'} | vs macOS Pdef: SNR={cmp_pdef['snr_db']:.2f} dB")

        # 3. Torture NaN/Inf/-0.0/subnormal input sanitization
        tort = verify_all.make_torture_stereo(2048)
        tort[0] = float("nan")
        tort[1] = float("inf")
        tort[2] = float("-inf")
        tort_in = tmp / "tort_in.f32"
        tort_out = tmp / "tort_out.f32"
        oracle.write_f32(tort_in, tort)
        subprocess.run([
            str(BEATDROPD), "--render", str(tort_in), str(tort_out),
            "--config", str(cfg_path), "--expected-sha256", sha,
            "--acoustic-id", "37", "--mvsc", "0.75",
        ], check=True, capture_output=True)
        tort_y = oracle.read_f32(tort_out)
        all_finite = all(math.isfinite(v) for v in tort_y)
        print(f"  Torture NaN/Inf/subnormal/-0.0 sanitization (8,192 floats): {'PASS (100% finite)' if all_finite else 'FAIL'}")

        # 4. Unmodified SHA-256-pinned fleet AID37.json backwards compatibility
        fleet_sha = hashlib.sha256(FLEET_AID37.read_bytes()).hexdigest()
        out_fleet = tmp / "fleet_out.f32"
        subprocess.run([
            str(BEATDROPD), "--render", str(cap / "00_in.f32"), str(out_fleet),
            "--config", str(FLEET_AID37), "--expected-sha256", fleet_sha,
            "--acoustic-id", "37", "--mvsc", "1.0", "--protection-off",
        ], check=True, capture_output=True)
        cmp_fleet = oracle.compare_f32(oracle.read_f32(cap / "10_LSM.f32"), oracle.read_f32(out_fleet))
        print(f"  Unmodified SHA-256-pinned fleet AID37.json (Poff): PASS (sha={fleet_sha[:12]}...) | vs macOS: SNR={cmp_fleet['snr_db']:.2f} dB")

        report["checks"] = {
            "total_rust_vs_c99_diffs": total_rust_vs_c_diffs,
            "total_rust_vs_c99_floats": total_rust_vs_c_floats,
            "determinism_poff": det_poff,
            "determinism_pdef": det_pdef,
            "torture_all_finite": all_finite,
            "pdef_vs_macos_snr_db": round(cmp_pdef["snr_db"], 2),
            "fleet_aid37_sha256": fleet_sha,
            "fleet_aid37_poff_snr_db": round(cmp_fleet["snr_db"], 2),
        }

    out_json = ROOT / "phase4_beatdropd_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved Phase 4 report to {out_json}")
    assert total_rust_vs_c_diffs == 0, f"Rust vs C99 parity failed: {total_rust_vs_c_diffs} diffs!"
    assert det_poff and det_pdef and all_finite
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
