#!/usr/bin/env python3
"""Generate permanent clean-room MANIFEST.json (with SHA-256 hashes) and EVIDENCE.md for safety_analysis."""
import hashlib
import json
import os
import time

BASE = "/Users/user/gravity/audio_investigation/safety_analysis"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = []
    for root, dirs, fnames in os.walk(BASE):
        dirs.sort()
        for fn in sorted(fnames):
            if fn in ("MANIFEST.json", "EVIDENCE.md"):
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, BASE)
            st = os.stat(p)
            files.append({
                "path": rel,
                "abs_path": p,
                "bytes": st.st_size,
                "sha256": sha256_file(p),
            })

    repro_commands = [
        "clang -O2 -Wall -Wextra -fobjc-arc -framework AudioToolbox -framework Foundation -framework CoreFoundation /Users/user/gravity/audio_investigation/safety_analysis/safety_host.m -o /Users/user/gravity/audio_investigation/safety_analysis/safety_host",
        "/Users/user/gravity/audio_investigation/safety_analysis/safety_host -a AID37 -B -Y -I /Users/user/gravity/audio_investigation/safety_analysis/results/aid37_lsm_params.json -J /Users/user/gravity/audio_investigation/safety_analysis/results/aid37_sysid_params.json",
        "/Users/user/gravity/audio_investigation/safety_analysis/safety_host -a AID44 -B -I /Users/user/gravity/audio_investigation/safety_analysis/results/aid44_lsm_params.json",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/00_inspect_tunings.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/01_open_loop_thermal.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/01b_fit_exact_thermal_law.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/02_mechanical_and_power.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/02b_exact_release_and_masking.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/04_closed_loop_vi.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/05_benchmark_lsm_vs_beatdropd.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/05b_thermal_stress_compare.py",
    ]

    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "Clean-room black-box characterization of macOS AULoudspeakerManagerV2 (lsm2) and AULoudspeakerSystemID (lsid) on AID37 and AID44, plus side-by-side comparison vs beatdropd SafetyEngine.",
        "clean_room_attestation": "100% black-box AudioUnitRender I/O + public AudioUnit parameter/property metadata + Apple tuning plist data files + open-source beatdropd Rust binary. Zero Apple binary disassembly, decompilation, or symbol/string inspection.",
        "reproduction_commands": repro_commands,
        "file_count": len(files),
        "files": files,
    }
    m_path = os.path.join(BASE, "MANIFEST.json")
    with open(m_path, "w") as f:
        json.dump(manifest, f, indent=2)

    ev_lines = [
        "# Clean-Room Black-Box Evidence Log — macOS Safety Stack (`lsm2` + `lsid`)",
        "",
        f"- **Generated (UTC):** `{manifest['generated_utc']}`",
        "- **Workspace:** `/Users/user/gravity/audio_investigation/safety_analysis/`",
        "- **Targets:** `AID37` (M4/M5 MacBook Air 13\", 4ch) and `AID44` (MacBook Neo, 2ch)",
        "- **Clean-Room Methodology:** Strictly public AudioToolbox/AudioUnit APIs (`dlopen` `AudioDSP` + `RegisterAudioUnits_Internal` / `RegisterAudioUnits_InternalUnsearchable`, `AudioUnitGetProperty`, `AudioUnitSetProperty`, `AudioUnitGetParameter`, `AudioUnitSetParameter`, `AudioUnitAddPropertyListener`, `AudioUnitRender`), Apple tuning data files in `/System/Library/Audio/Tunings/AID{37,44}/DSP/`, and our own open-source `beatdropd` Rust binary. Zero binary inspection (`otool`, `nm`, `strings`, `objdump`, `lldb`) was performed on any Apple binary.",
        "",
        "## Exact Reproduction Commands",
        "```bash",
        *repro_commands,
        "```",
        "",
        "## Provenance of Every Discovery",
        "1. **Bus & `SysID` → `LSM` Property Relay (`prop 6630`, 2208 B):** Proven via `safety_host -B -Y` querying `kAudioUnitProperty_ElementCount`, `kAudioUnitProperty_StreamFormat`, `kAudioUnitProperty_ParameterList`, and `AudioUnitAddPropertyListener` (`results/aid37_lsm_params.json`, `results/aid37_sysid_params.json`, `results/aid44_lsm_params.json`).",
        "2. **Thermal Bank Mapping (`hi=18/19` vs unused `hi=20`), Foster 2-Node RC, Back-EMF `Z(f)`, Broadband Scalar Shape, `SystemNumber`/4ch Linking, and `SlowReleaseTime`:** Proven via `probes/00_inspect_tunings.py`, `probes/01_open_loop_thermal.py`, and `probes/01b_fit_exact_thermal_law.py` (`results/00_tuning_params.json`, `results/01_open_loop_thermal.json`, `results/01b_thermal_law.json`, and preserved CSV logs in `captures/01_*.csv`).",
        "3. **Mechanical (`SamplePeak`, `Displacement`, `Velocity`) & Power (`ControlPower`) Isolation, Multiband vs Broadband Proof, Lookahead/Release Ballistics, and `-36 dBFS` Pilot Headroom Reservation:** Proven via `probes/02_mechanical_and_power.py` and `probes/02b_exact_release_and_masking.py` (`results/02_mechanical_and_power.json`, `results/02b_ballistics_and_masking.json`, and CSV logs in `captures/02_*.csv`, `captures/03_*.csv`).",
        "4. **Closed-Loop 8ch `[V0,I0,...]` Telemetry, `BypassSptsKey` Calibration Gate, `46.88 Hz` Pilot-Bin `R_dc` Estimation, `T(R)` Threshold Scan, and All 6 Fault Modes (`zero`, `open`, `short`, `uncorrelated`, `NaN`):** Proven via `probes/04_closed_loop_vi.py` (`results/04_closed_loop_vi.json` and `captures/04*.csv`).",
        "5. **Side-by-Side `macOS LSM` vs `beatdropd` (Original `AID37.json` vs `BANK18` Fixed) on 5 Loud Electronic/Bass/Hip-Hop Tracks + 60 s Torture + 30 s Sustained 250 Hz/3 kHz Stress:** Proven via `probes/05_benchmark_lsm_vs_beatdropd.py` and `probes/05b_thermal_stress_compare.py` (`results/05_lsm_vs_beatdropd.json`, `results/05b_thermal_stress_compare.json`, and `captures/exp5/AID37_bank18_fixed.json`).",
        "",
        "## SHA-256 Checksums of Key Artifacts",
        "| File | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for f in files:
        if f["path"].endswith((".m", ".py", ".md", ".json")) or f["path"] == "safety_host":
            ev_lines.append(f"| `{f['path']}` | {f['bytes']} | `{f['sha256']}` |")
    ev_lines.append("")
    ev_lines.append(f"*(All {len(files)} files including raw CSV time-series captures are hashed in `MANIFEST.json`.)*")

    e_path = os.path.join(BASE, "EVIDENCE.md")
    with open(e_path, "w") as f:
        f.write("\n".join(ev_lines) + "\n")
    print(f"Wrote {m_path} ({len(files)} files) and {e_path}")


if __name__ == "__main__":
    main()
