#!/usr/bin/env python3
"""
Generate permanent clean-room provenance MANIFEST.json and EVIDENCE.md with
SHA-256 hashes of source code, binaries, scripts, tuning data inputs, stimuli,
raw measurement JSONs, and key stage-tap captures.
"""
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone

BASE = "/Users/user/gravity/audio_investigation/stage_analysis"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(path, rel_base=BASE):
    st = os.stat(path)
    rel = os.path.relpath(path, rel_base) if path.startswith(rel_base) else path
    return {
        "path": path,
        "relpath": rel,
        "bytes": st.st_size,
        "sha256": sha256_file(path),
    }


def main():
    os_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    os_bld = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "clean_room_attestation": (
            "All findings, parameters, impulse responses, and reconstructed DSP models "
            "were derived strictly from: (1) Apple tuning data files in "
            "/System/Library/Audio/Tunings/AID37/DSP/, (2) public AudioUnit C API "
            "parameter metadata (kAudioUnitProperty_ParameterList / ParameterInfo), and "
            "(3) black-box input/output audio measurements via AudioUnitRender. "
            "No Apple binary was inspected, disassembled, decompiled, or symbol/string-dumped."
        ),
        "environment": {
            "os": f"macOS {os_ver} ({os_bld})",
            "arch": platform.machine(),
            "sample_rate_hz": 48000,
            "block_size_frames": 512,
        },
        "tuning_inputs": [],
        "host_and_scripts": [],
        "stimuli": [],
        "raw_results_and_logs": [],
        "key_captures_sample": [],
    }

    tuning_files = [
        "/System/Library/Audio/Tunings/AID37/DSP/Graphs/builtin_speaker_out.dspg",
        "/System/Library/Audio/Tunings/AID37/DSP/Strips/builtin_speaker_out_general.austrip",
        "/System/Library/Audio/Tunings/AID37/DSP/Strips/builtin_speaker_out_general.propstrip",
        "/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist",
    ]
    for p in tuning_files:
        if os.path.exists(p):
            manifest["tuning_inputs"].append(file_entry(p))

    code_files = [
        "host.m", "host", "dsp_fast.c", "libdsp_fast.dylib",
        "make_stimuli.py", "run_captures.py", "reconstruct.py",
        "analysis/01_linear_stages.py",
        "analysis/02_nonlinear_stages.py",
        "analysis/03_deep_probes.py",
        "analysis/04_exact_formulas.py",
        "analysis/05_verify_tone_types_and_morph.py",
        "make_manifest.py",
    ]
    for rel in code_files:
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            manifest["host_and_scripts"].append(file_entry(p))

    for fn in sorted(os.listdir(os.path.join(BASE, "stimuli"))):
        p = os.path.join(BASE, "stimuli", fn)
        if os.path.isfile(p):
            manifest["stimuli"].append(file_entry(p))

    for rel in [
        "introspect.txt", "introspect_summary.txt",
        "capture_commands.log", "probes_deep/deep_commands.log",
        "results/01_linear_stages.json",
        "results/02_nonlinear_stages.json",
        "results/03_deep_id.json",
        "results/05_tone_and_cf_details.json",
        "results/reconstruct_benchmark.json",
        "results/xtc_ir.npz",
        "results/tone3_ir.npz",
        "results/lsm_ir.npz",
        "results/comp_band_irs.npz",
        "results/cfhf_ir.npz",
    ]:
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            manifest["raw_results_and_logs"].append(file_entry(p))

    # Hash key reference captures (held-out final outputs + key analytical probes)
    key_caps = [
        "captures/music_synth_v050_Poff/10_LSM.f32",
        "captures/music_synth_v100_Poff/10_LSM.f32",
        "captures/music_synth_v100_Pdef/10_LSM.f32",
        "captures/speech_v050_Poff/10_LSM.f32",
        "captures/speech_v100_Poff/10_LSM.f32",
        "captures/system_sounds_v050_Poff/10_LSM.f32",
        "captures/system_sounds_v100_Poff/10_LSM.f32",
        "captures/system_sounds_v100_Pdef/10_LSM.f32",
        "isolated/XTC__impulse_L_m40_v100.f32",
        "isolated/Tone3__impulse_LR_m40_v100.f32",
        "isolated/LSM__impulse_LR_m40_v100.f32",
        "isolated/VirtBass__bass_sines_v100.f32",
        "isolated/Comp__dynamic_probe_v100.f32",
        "isolated/ControlFreakLF__stepped_pink_v100.f32",
        "isolated/ControlFreakHF__stepped_pink_v100.f32",
        "probes_deep/vb_dry_imp_L.f32",
        "probes_deep/ControlFreakLF_satonly_ramp.f32",
        "probes_deep/ControlFreakHF_satonly_ramp.f32",
    ]
    for rel in key_caps:
        p = os.path.join(BASE, rel)
        if os.path.exists(p):
            manifest["key_captures_sample"].append(file_entry(p))

    # Count total preserved artifacts
    n_caps = sum(len(fs) for _, _, fs in os.walk(os.path.join(BASE, "captures")))
    n_iso = len(os.listdir(os.path.join(BASE, "isolated")))
    n_deep = len(os.listdir(os.path.join(BASE, "probes_deep")))
    manifest["inventory_counts"] = {
        "full_pipeline_tap_files": n_caps,
        "isolated_box_files": n_iso,
        "deep_probe_files": n_deep,
        "stimulus_wav_files": len(manifest["stimuli"]),
    }

    with open(os.path.join(BASE, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # Also write human-readable EVIDENCE.md
    lines = [
        "# Clean-Room Black-Box Evidence & Provenance Record",
        "",
        f"- **Generated (UTC):** `{manifest['generated_utc']}`",
        f"- **Host Environment:** `{manifest['environment']['os']}` (`{manifest['environment']['arch']}`)",
        f"- **Target Tuning:** `AID37` (M4 MacBook Air 13\" / identical to M5 Air 13\" `AID42`)",
        f"- **Preserved Files:** {n_caps} full-pipeline tap files (`captures/`), {n_iso} isolated single-box captures (`isolated/`), {n_deep} targeted lab probe files (`probes_deep/`), {len(manifest['stimuli'])} stimulus WAVs (`stimuli/`), and 5 raw measurement JSON tables + 5 extracted LTI impulse-response NPZs (`results/`).",
        "",
        "## Clean-Room Attestation",
        "",
        manifest["clean_room_attestation"],
        "",
        "## Exact Reproduction Commands",
        "",
        "```sh",
        f"cd {BASE}",
        "",
        "# 1. Compile black-box offline AU host and dump public AU parameter metadata",
        "clang -O2 -Wall -Wextra -fobjc-arc -framework AudioToolbox -framework Foundation -framework CoreFoundation host.m -o host",
        "./host -I introspect.txt",
        "",
        "# 2. Generate deterministic 48 kHz float32 stimulus suite",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 make_stimuli.py",
        "",
        "# 3. Run full 227-job capture matrix (all commands logged in capture_commands.log)",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 run_captures.py",
        "",
        "# 4. Run stage-by-stage black-box analysis scripts (outputs in results/*.json and results/*.npz)",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/01_linear_stages.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/02_nonlinear_stages.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/03_deep_probes.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/04_exact_formulas.py",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/05_verify_tone_types_and_morph.py",
        "",
        "# 5. Compile C DSP helper and benchmark clean-room 10-stage regenerator on held-out realistic audio",
        "clang -O3 -shared -fPIC dsp_fast.c -lm -o libdsp_fast.dylib",
        "/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 reconstruct.py",
        "```",
        "",
        "## Provenance Map: How Every Stage Law Was Derived Strictly From Black-Box Evidence",
        "",
        "| Stage | Primary Evidence Sources | Derivation Method (Zero Binary Inspection) |",
        "|---|---|---|",
        "| `01_Norm` | `introspect.txt` (Norm params 0–69), `isolated/Norm__impulse_LR_m40/m6`, `probes_deep/norm_pink_*`, `isolated/Norm__step_transients`, `captures/speech_v100_Poff/01_Norm` | Impulse peak gives exact 144-sample latency; stereo speech sample-by-sample ratio proves 0.00000 dB L/R gain link; 11 fresh 8 s pink-noise runs (`-55..-3 dBFS`) measure steady-state gain curve and `+3.54 dB` reset start; `step_transients` measures attack (~40 ms) and quiet-drop hold. |",
        "| `02_VirtBass` | `introspect.txt` (VirtBass params 0–15), `isolated/VirtBass__bass_sines`, `probes_deep/vb_dry_imp_L.f32`, `probes_deep/vb_wet_60.f32`, `probes_deep/vb_wet_noALC_60.f32` | Public AU param 7 (`Harmonic Gain=-100`) & param 8 (`Low End Blend=-100`) separate dry 2×2 stereo-above-120Hz / mono-below-120Hz crossover from wet odd-harmonic generator; public param 0 (`ALC=0` vs `1`) proves cubic/odd soft-clipper (`3f ∝ A^3` without ALC, scale-invariant `1f/3f/5f` above `-18 dBFS` with ALC); `bass_sines` proves 0° phase alignment of wet 1f with dry crossover. |",
        "| `03_Tone1` | `introspect.txt` (Tone1 slots 0–1, params 616–618), `isolated/Tone1__impulse_LR_m40_v*`, `probes_deep/tone1_no_slot1.f32`, `probes_deep/tone1_dyn_fine.f32` | Disabling slot 1 via public param 24=0 matches analytical 90 Hz 3rd-order Butterworth HPF to `0.00073 dB`; 2 dB stepped 575 Hz sine probe reveals exact downward peaking law `slope = 1 - 1/order = 0.500`, clamp at `gain = -6.00 dB`, and volume independence across `mvsc=0..1`. |",
        "| `04_XTC` | `isolated/XTC__impulse_{L,R,LR}_{m40,m6}`, `captures/system_sounds_v100_Poff/04_XTC` | Quiet vs loud impulse proves LTI to `-130.65 dB`; L vs R impulse proves exact symmetry (`H_LL=H_RR` to `-300 dB`, `H_LR=H_RL` to `-288 dB`), 96-tap FIR (`-139 dB` tail), unity mono sum `H_LL+H_RL = 0.00 dB`, and 100 ms post-init crossfade (`CrossfadeDuration=100 ms`). |",
        "| `05_Tone2` | `introspect.txt` (Tone2 slots 0–18 + Aux 516–624), `isolated/Tone2__impulse_LR_m40_v000..v100`, `isolated/Tone2__dynamic_probe_v*`, `probes_deep/tone2_v*_no_slot8.f32`, `probes_deep/tone2_dyn_fine_*` | Volume grid `mvsc=0..1` maps exact static bass-contour morphing (`+20 dB` span); disabling Slot 8 (`type=17`) via public param 94=0 isolates its frequency response as a dynamic low-shelf (`+7.61 dB` at `v050`, `+3.53 dB` at `v100`, pulled down above `-14.7 dB`); fine level probes map all 6 dynamic bands. |",
        "| `06_AUVolumeTaper` | `introspect.txt` (`CustomCurve_0..16`), `isolated/AUVolumeTaper__grid_00..16`, `isolated/AUVolumeTaper__impulse_LR_m40_v000..v100` | Impulse gain at all 17 grid points `i/16` and 11 decimal points `0.0..1.0` matches piecewise-linear dB interpolation over `CustomCurve_0..16` to `0.0000 dB` (`+223 dB` SNR). |",
        "| `07_Comp` | `introspect.txt` (Comp params 0–81), `probes_deep/comp_band{0..3}_imp.f32`, `probes_deep/comp_fine_out.f32`, `probes_deep/comp_lr_link.f32`, `isolated/Comp__stepped_pink*` | Public band-solo params (`12,25,38,51`) isolate 4 exact LR4 bands (`-6.0 dB`, `0.0°` phase diff at `200 / 1102.8 / 7982.1 Hz`, sum residual `-107.05 dB`); L=-6/R=-40 test proves stereo linking (`0.007 dB` diff); 16-level sine & stepped-pink probes map per-band soft-knee compression curves & bandwidth-comp offset. |",
        "| `08_Tone3` | `introspect.txt` (Tone3 slots 0–29, `PhaseFlipChannels=3`), `isolated/Tone3__impulse_LR_m40_v*`, `probes_deep/tone3_no_slot*.f32` | Impulse probes prove LTI, volume-independent (`-259 dB`), LW/RW phase inversion (`180°`), `LT=RT` (`0.000000 dB`), and RW-only `-4.637 dB` notch at 917 Hz; single-slot ablations via public state params prove `type=9` is broadband scalar gain, `type=2` is high-shelf, `type=0` is band-shelf/plateau, and `state & 2` is the enable bit. |",
        "| `09_ControlFreak` | `introspect.txt` (ControlFreakLF/HF params 0–23), `probes_deep/ControlFreak{LF,HF}_{satonly,limonly}_*`, `probes_deep/cfhf_10k_*.f32`, `isolated/ControlFreak*__stepped_pink` | Public enable params (`14=limiter`, `16=saturation`, `19=DeEsser`) separate stereo-linked 24-sample lookahead limiter (`-3 / -6 dB` thresholds), 24-sample HF linear-phase oversampling LPF (`-31.7 dB` at 20 kHz), and exact odd cubic waveshaper `y(x) = 1.011727x - 0.048515x^3` (exact to 6 digits for `|x|<=1`). |",
        "| `10_LSM` | `introspect.txt` (LSM params), `isolated/LSM__impulse_LR_m40/m6`, `captures/*_{Poff,Pdef}/10_LSM.f32` | Quiet vs loud impulse (Poff) proves LTI (`-124/-138 dB`), exact 352-sample pure delay on LT/RT (`h[352]=1.0, tail=0`), and Prony/LS biquad fit on LW/RW achieves `-135.16 dB` waveform residual (`fz=521.26 Hz, Qz=2.6122, fp=486.46 Hz, Qp=1.4000, DC=+1.2000 dB`). Paired Poff vs Pdef captures quantify open-loop protection mitigation (`-0.04` to `-3.7 dB` RMS, up to `-12.0 dB` 100 ms peaks on bass bursts). |",
        "",
        "## SHA-256 Checksums (Key Inputs, Host, Scripts, and Raw Results)",
        "",
        "| File | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for group in ["tuning_inputs", "host_and_scripts", "raw_results_and_logs", "key_captures_sample"]:
        for e in manifest[group]:
            lines.append(f"| `{e['relpath']}` | {e['bytes']} | `{e['sha256']}` |")

    with open(os.path.join(BASE, "EVIDENCE.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote MANIFEST.json and EVIDENCE.md ({len(lines)} lines).")


if __name__ == "__main__":
    main()
