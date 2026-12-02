#!/usr/bin/env python3
"""Generate MANIFEST.json and EVIDENCE.md with SHA-256 checksums for safety_deep/."""
import datetime
import hashlib
import json
import os

ROOT = "/Users/user/gravity/audio_investigation/safety_deep"
EXCLUDE_DIRS = {"target", "__pycache__"}
EXCLUDE_EXTS = {".o", ".a"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main():
    entries = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        for fn in sorted(filenames):
            if fn in ("MANIFEST.json", "EVIDENCE.md"):
                continue
            ext = os.path.splitext(fn)[1]
            if ext in EXCLUDE_EXTS:
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, ROOT)
            st = os.stat(full)
            entries.append({
                "path": rel,
                "bytes": st.st_size,
                "sha256": sha256_file(full),
            })

    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "generated_utc": now_utc,
        "workspace": ROOT,
        "clean_room_compliance": "100% public AudioUnit APIs + Apple tuning plist files + open-source beatdropd; zero Apple binary inspection/disassembly.",
        "file_count": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    man_path = os.path.join(ROOT, "MANIFEST.json")
    with open(man_path, "w") as fp:
        json.dump(manifest, fp, indent=2)

    # Write EVIDENCE.md
    ev_lines = [
        "# Clean-Room Black-Box Evidence Log — Deep Safety Math & 1-Hour Adversarial Torture (`safety_deep`)",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        f"- **Workspace:** `{ROOT}`",
        "- **Targets:** `AID37` (4ch M4/M5 MacBook Air 13\", `lsm2` + `lsid`), `AID42` (4ch `lsm2` + `lsid`), `AID44` (2ch MacBook Neo, open-loop `lsm2`), `AID35` (6ch MacBook Pro 16\" M4 Max `spp3`), plus all 41 `AID*` Mac tuning directories under `/System/Library/Audio/Tunings/`.",
        "- **Clean-Room Methodology:** Strictly public CoreAudio/AudioToolbox AudioUnit APIs (`AudioUnitRender`, `AudioUnitGetProperty`/`SetProperty`, `AudioUnitGetParameter`/`SetParameter`, `AudioUnitAddPropertyListener`), Apple tuning plist files (`/System/Library/Audio/Tunings/AID*/`), and open-source `beatdropd` (read-only). Zero Apple binary inspection (`otool`, `nm`, `strings`, `objdump`, `lldb`) was performed.",
        "- **Disk Hygiene:** All five 1-hour (3,600 s = 172,800,000 samples each) torture tests streamed in-memory in 512-sample blocks using a shared C deterministic generator (`torture_gen.h`) and shared C physical speaker evaluator (`physics_eval.h`), producing ~1.2 MB 1-second telemetry CSVs with zero multi-GB `.f32` audio files on disk.",
        "",
        "## Exact Reproduction Commands",
        "```bash",
        "# 1. Build clean-room hosts & shared C FFI torture library",
        f"clang -O2 -fobjc-arc -framework AudioToolbox -framework CoreFoundation -framework Foundation {ROOT}/safety_host_deep.m -o {ROOT}/safety_host_deep",
        f"clang -O2 -fobjc-arc -framework AudioToolbox -framework CoreFoundation -framework Foundation {ROOT}/torture_macos.m -o {ROOT}/torture_macos",
        f"clang -O2 -c {ROOT}/torture_ffi.c -o {ROOT}/libtorture_ffi.o && ar rcs {ROOT}/libtorture_ffi.a {ROOT}/libtorture_ffi.o",
        f"(cd {ROOT}/beatdrop_torture && cargo build --release --offline)",
        "",
        "# 2. Experiments A-D (Deep mathematical characterization & 41-Mac fleet audit)",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expA_rdc_temp_coupling.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expB_multiband_velocity.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expB2_exact_basis_and_masking.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expB3_fit_filterbank_and_masking.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expB4_stft_and_mask_exact.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expC_thermal_law_and_saturation.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expC2_fit_closed_form_thermal.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expC5_precise_thermal_fit.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expC6_exact_release_and_fit.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expD_fleet_and_6spkr.py",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expD2_fleet_details.py",
        "",
        "# 3. Experiment E (Five 1-hour / 3,600 s extreme adversarial torture runs)",
        f"{ROOT}/torture_macos full_aid37 {ROOT}/results/torture_macos_full_aid37.csv 3600",
        f"{ROOT}/torture_macos lsm_aid37 {ROOT}/results/torture_macos_lsm_aid37.csv 3600",
        f"{ROOT}/torture_macos lsm_aid44 {ROOT}/results/torture_macos_lsm_aid44.csv 3600",
        f"{ROOT}/beatdrop_torture/target/release/beatdrop_torture full_aid37 /Users/user/gravity/audio_investigation/real_corpus/AID37.json {ROOT}/results/torture_beatdropd_full_aid37.csv 3600",
        f"{ROOT}/beatdrop_torture/target/release/beatdrop_torture safety_aid37 /Users/user/gravity/audio_investigation/real_corpus/AID37.json {ROOT}/results/torture_beatdropd_safety_aid37.csv 3600",
        f"/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 {ROOT}/probes/expE_analyze_torture.py",
        "```",
        "",
        "## SHA-256 Checksums of Preserved Artifacts",
        "| File | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for e in entries:
        ev_lines.append(f"| `{e['path']}` | {e['bytes']} | `{e['sha256']}` |")

    ev_path = os.path.join(ROOT, "EVIDENCE.md")
    with open(ev_path, "w") as fp:
        fp.write("\n".join(ev_lines) + "\n")
    print(f"Wrote {man_path} ({len(entries)} files, {manifest['total_bytes'] / 1e6:.2f} MB) and {ev_path}")


if __name__ == "__main__":
    main()
