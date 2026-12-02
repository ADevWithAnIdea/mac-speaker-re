#!/usr/bin/env python3
"""
Generate permanent clean-room provenance MANIFEST.json and EVIDENCE.md for
universal_analysis/ with SHA-256 hashes of all code, binaries, plans, raw
measurement JSONs, and key reference captures.
"""
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

BASE = "/Users/user/gravity/audio_investigation/universal_analysis"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry(path):
    st = os.stat(path)
    rel = os.path.relpath(path, BASE) if path.startswith(BASE) else path
    return {"path": path, "relpath": rel, "bytes": st.st_size, "sha256": sha256_file(path)}


def main():
    os_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    os_bld = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "clean_room_attestation": (
            "100% clean-room discovery across all 41 AID* speaker tuning directories in "
            "/System/Library/Audio/Tunings/. Derived strictly from tuning data files "
            "(.dspg, .austrip, .propstrip, .plist), public AudioUnit C API parameter metadata "
            "(kAudioUnitProperty_ParameterList / ParameterInfo), and black-box AudioUnitRender "
            "input/output audio measurements. Zero Apple binary inspection, disassembly, "
            "decompilation, or symbol/string dumping."
        ),
        "environment": {
            "os": f"macOS {os_ver} ({os_bld})",
            "arch": platform.machine(),
            "sample_rate_hz": 48000,
            "block_size_frames": 512,
        },
        "code_and_host": [],
        "raw_results_and_logs": [],
        "key_captures_sample": [],
    }

    for rel in [
        "survey_fleet.py", "dspg_compiler.py", "universal_host.m", "universal_host",
        "introspect_fleet.py", "universal_engine.py", "benchmark_fleet.py",
        "analysis_fleet_breakdown.py", "make_universal_manifest.py",
        "probes/01_decode_all_fleet_primitives.py",
        "probes/02_derive_exact_closed_forms.py",
        "probes/03_verify_xtc_vareq_tone_vb_lsm.py",
        "probes/04_nail_xtc_vareq_vbdry_spp3.py",
        "UNIVERSAL_ANALYSIS.md",
    ]:
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            manifest["code_and_host"].append(entry(p))

    for rel in [
        "results/fleet_survey.json",
        "results/fleet_enums.json",
        "results/01_fleet_primitives.json",
        "results/02_closed_forms.json",
        "results/fleet_benchmark.json",
        "results/stage_isolated_5archs.json",
        "fleet_benchmark_commands.log",
    ]:
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            manifest["raw_results_and_logs"].append(entry(p))

    for rel in [
        "captures/AID37_general/mu_v100_ref.f32",
        "captures/AID44_general/mu_v100_ref.f32",
        "captures/AID44_general/sp_v050_ref.f32",
        "captures/AID28_general/mu_v100_ref.f32",
        "captures/AID21_general/mu_v100_ref.f32",
        "captures/AID36_general/mu_v100_ref.f32",
        "captures/AID13_general/sp_v050_ref.f32",
        "captures/AID22_general/sp_v050_ref.f32",
        "probes/tmst_type_07.f32",
        "probes/tmst_type_11.f32",
        "probes/tmst_type_12.f32",
        "probes/tmst_type_14.f32",
        "probes/tmst_type_17.f32",
        "probes/tmst_type_18.f32",
        "probes/xtc_ref_AID8.f32",
        "probes/xtc_ref_AID37.f32",
        "probes/cfrk_os1_imp.f32",
        "probes/cfrk_os3_imp.f32",
        "probes/cfrk_flav2_ramp.f32",
    ]:
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            manifest["key_captures_sample"].append(entry(p))

    n_plans = len(os.listdir(os.path.join(BASE, "plans")))
    n_intro = len(os.listdir(os.path.join(BASE, "introspect")))
    n_caps = sum(len(fs) for _, _, fs in os.walk(os.path.join(BASE, "captures")))
    n_probes = sum(len(fs) for _, _, fs in os.walk(os.path.join(BASE, "probes")))
    manifest["inventory_counts"] = {
        "compiled_graph_plans": n_plans,
        "introspected_au_jsons": n_intro,
        "fleet_capture_files": n_caps,
        "targeted_probe_files": n_probes,
    }

    with open(os.path.join(BASE, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    lines = [
        "# Universal Fleet Clean-Room Evidence & Provenance Record",
        "",
        f"- **Generated (UTC):** `{manifest['generated_utc']}`",
        f"- **Host Environment:** `{manifest['environment']['os']}` (`{manifest['environment']['arch']}`)",
        f"- **Fleet Coverage:** All 41 `AID*` directories in `/System/Library/Audio/Tunings/` (27 unique speaker strips, 15 unique `.dspg` topologies, 14 unique AU subtypes).",
        f"- **Preserved Artifacts:** {n_plans} compiled graph JSON plans (`plans/`), {n_intro} full public AU parameter introspection JSONs (`introspect/`), {n_caps} reference capture files (`captures/`), {n_probes} targeted black-box probe files (`probes/`), and 6 raw measurement JSON tables (`results/`).",
        "",
        "## Clean-Room Attestation",
        "",
        manifest["clean_room_attestation"],
        "",
        "## Exact Reproduction Commands",
        "",
        "```sh",
        f"cd {BASE}",
        "PY=/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3",
        "",
        "# 1. Survey all 41 AID* tuning directories (pure tuning data read)",
        "$PY survey_fleet.py",
        "",
        "# 2. Verify .dspg compiler across all 41 AID* graphs",
        "$PY dspg_compiler.py",
        "",
        "# 3. Compile generalized offline AU host and introspect all 27 unique Mac strips",
        "clang -O2 -Wall -Wextra -fobjc-arc -framework AudioToolbox -framework Foundation -framework CoreFoundation universal_host.m -o universal_host",
        "$PY introspect_fleet.py",
        "",
        "# 4. Run targeted black-box primitive identification probes (all 13 tmst types, XTC W->FIR, VarEQ, LSM TS biquad, cfrk OS/flavors, vben LR crossover)",
        "$PY probes/01_decode_all_fleet_primitives.py",
        "$PY probes/02_derive_exact_closed_forms.py",
        "$PY probes/03_verify_xtc_vareq_tone_vb_lsm.py",
        "$PY probes/04_nail_xtc_vareq_vbdry_spp3.py",
        "",
        "# 5. Run full-fleet end-to-end benchmark across all 27 unique strips (41/41 AIDs) + 5-architecture stage-isolated breakdown",
        "$PY benchmark_fleet.py",
        "$PY analysis_fleet_breakdown.py",
        "```",
        "",
        "## SHA-256 Checksums (Code, Host, Raw Results, and Key Captures)",
        "",
        "| File | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for grp in ("code_and_host", "raw_results_and_logs", "key_captures_sample"):
        for e in manifest[grp]:
            lines.append(f"| `{e['relpath']}` | {e['bytes']} | `{e['sha256']}` |")

    with open(os.path.join(BASE, "EVIDENCE.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote universal_analysis/MANIFEST.json and EVIDENCE.md ({len(lines)} lines).")


if __name__ == "__main__":
    main()
