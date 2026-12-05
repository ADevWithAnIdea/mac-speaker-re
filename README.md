# Apple Silicon Audio Clean-Room Reverse Engineering Archive

**PURELY LLM GENERATED AND FULLY UNREVIEWED**; though it does work very well :D

This repository consolidates the complete clean-room reverse-engineering methodology, black-box probe harnesses, mathematical derivations, SHA-256 evidence manifests, hypervisor bus observations, and verification benchmarks behind the Gravity Linux unified Apple Silicon speaker DSP and protection stack (`beatdropd` + Linux `macaudio` / `aop_dai` / `speaker_safety`).

It is published independently as an auditable provenance record demonstrating that all algorithms, speaker-protection physics models, and driver interfaces were derived **strictly through clean-room black-box observation and mathematical system identification**.

---

## Clean-Room Methodology & Legal Hygiene

Every finding, equation, and verification benchmark in this repository comes exclusively from:

1. **Black-box I/O probing via public macOS APIs** — feeding deterministic synthetic stimuli (impulses, sine sweeps, multitone bursts, stepped pink noise, real-world audio clips, and 1-hour stress signals) into CoreAudio / AudioToolbox `AudioUnit` graphs via `AudioUnitRender` and measuring the resulting output waveforms.
2. **Public `AudioUnit` metadata introspection** — querying `kAudioUnitProperty_ParameterList`, `kAudioUnitProperty_ParameterInfo`, `kAudioUnitProperty_ElementCount`, `kAudioUnitProperty_StreamFormat`, and property listeners (`AudioUnitAddPropertyListener`).
3. **Structural schema inspection** — documenting graph box topologies, wire layouts, and parameter schemas across Apple Silicon Mac configurations *without* redistributing proprietary tuning parameter blobs.
4. **Hardware bus observation (`m1n1` hypervisor)** — tracing physical I²C amplifier register writes, GPIO reset/enable lines, and DMA/AOP control transactions during boot and playback.

**Strict exclusions enforced across this entire repository:**
- **Zero Apple binary inspection** — no disassembly, decompilation, binary diffing, `otool`/`nm`/`strings`/`objdump` inspection, or reverse-engineered Apple code of any kind.
- **Zero proprietary Apple tuning data** — no Apple `.dspg`, `.austrip`, `.propstrip`, `.plist`, compiled `AID*.json` preset files, raw `introspect` parameter dumps, or `.npz` preset impulse responses are redistributed here.
- **Zero raw multi-gigabyte audio captures or compiled binaries** — raw `.f32`/`.wav` waveforms (~5.6 GB) and compiled Mach-O/ELF binaries are omitted; every harness source file (`.m`, `.c`, `.h`, `.rs`, `.py`) and exact reproduction command log is included so any researcher on macOS can independently regenerate and verify every result.

---

## Repository Structure

| Directory | Scope | Key Reports & Provenance |
|---|---|---|
| [`docs/`](docs/) | Foundational study of the Apple Silicon macOS speaker stack (M4 MacBook Air J713 + Mac mini J773g): I²C/DMA HV traces, graph architecture, and V/I telemetry | [`MACOS-AUDIO-STACK.md`](docs/MACOS-AUDIO-STACK.md) |
| [`01-stage-analysis/`](01-stage-analysis/) | Stage-by-stage black-box identification of the 10-stage speaker DSP chain (linear & nonlinear stages, filter types, VarEQ morphing, crossover, loudness, dynamics) | [`ANALYSIS.md`](01-stage-analysis/ANALYSIS.md), [`EVIDENCE.md`](01-stage-analysis/EVIDENCE.md), [`MANIFEST.json`](01-stage-analysis/MANIFEST.json), `host.m`, `analysis/*.py` |
| [`02-universal-fleet-analysis/`](02-universal-fleet-analysis/) | Cross-fleet topology and primitive survey across all 41 Mac AcousticIDs (1ch, 2ch, 4ch, 6ch) and 5 distinct speaker DSP architectures | [`UNIVERSAL_ANALYSIS.md`](02-universal-fleet-analysis/UNIVERSAL_ANALYSIS.md), [`EVIDENCE.md`](02-universal-fleet-analysis/EVIDENCE.md), [`MANIFEST.json`](02-universal-fleet-analysis/MANIFEST.json), `universal_host.m` |
| [`03-safety-analysis/`](03-safety-analysis/) | Black-box identification of open-loop and closed-loop V/I speaker protection (thermal limits, excursion/velocity limiting, power-rail capping, attack/release ballistics) | [`SAFETY_ANALYSIS.md`](03-safety-analysis/SAFETY_ANALYSIS.md), [`EVIDENCE.md`](03-safety-analysis/EVIDENCE.md), [`MANIFEST.json`](03-safety-analysis/MANIFEST.json), `safety_host.m`, `probes/*.py` |
| [`04-safety-deep-math-and-torture/`](04-safety-deep-math-and-torture/) | Closed-form mathematical fitting of Rdc/temperature coupling, multiband velocity limiting, thermal control law, 6-speaker fleet behavior, and 1-hour continuous stress torture comparison | [`SAFETY_DEEP_MATH.md`](04-safety-deep-math-and-torture/SAFETY_DEEP_MATH.md), [`ONE_HOUR_TORTURE.md`](04-safety-deep-math-and-torture/ONE_HOUR_TORTURE.md), [`EVIDENCE.md`](04-safety-deep-math-and-torture/EVIDENCE.md), [`MANIFEST.json`](04-safety-deep-math-and-torture/MANIFEST.json), `safety_host_deep.m`, `torture_macos.m`, `beatdrop_torture/` |
| [`05-corpus-parity-verification/`](05-corpus-parity-verification/) | Real-world audio corpus and 5,000+ clip massive corpus parity benchmarks (pre-LSM and post-LSM error distributions) | [`MASSIVE_RESULTS.md`](05-corpus-parity-verification/massive_corpus/MASSIVE_RESULTS.md), [`after_lsm_MASSIVE_RESULTS.md`](05-corpus-parity-verification/massive_corpus/after_lsm_MASSIVE_RESULTS.md), `real_corpus/`, `massive_corpus/` |
| [`06-hypervisor-traces/`](06-hypervisor-traces/) | Clean-room `m1n1` hypervisor hardware traces capturing amplifier I²C register writes (`TDM_CFG0`, `DC_BLK0`, etc.) and `AMP_RESET` GPIO transitions | [`audio-macos-67/speaker-control.jsonl`](06-hypervisor-traces/audio-macos-67/speaker-control.jsonl), `boot.log`, `guest.log` |
| [`07-bitexact-clean-room-reimpl/`](07-bitexact-clean-room-reimpl/) | Bit-exact (`0 ULP`) clean-room reimplementation of all 8 portable zero-Accelerate/zero-libm math & vDSP primitive suites (`primitives/`), all 10 AudioUnit DSP/safety stages (`stages/`, `probes/`), Phase 2 + Phase 4 `beatdropd` Rust parity verification suites, and 2,400 archived black-box derivation scripts (`evidence/`) | [`PROVENANCE.md`](07-bitexact-clean-room-reimpl/PROVENANCE.md), [`phase2_report.json`](07-bitexact-clean-room-reimpl/phase2_report.json), [`phase4_beatdropd_report.json`](07-bitexact-clean-room-reimpl/phase4_beatdropd_report.json), [`verify_all.py`](07-bitexact-clean-room-reimpl/verify_all.py), [`verify_beatdropd_e2e.py`](07-bitexact-clean-room-reimpl/verify_beatdropd_e2e.py) |

---

## Reproducing the Measurements

All black-box AudioUnit harnesses (`host.m`, `universal_host.m`, `safety_host.m`, `safety_host_deep.m`, `torture_macos.m`) are standalone Objective-C tools compiled with `clang` against standard macOS `AudioToolbox` / `Foundation` frameworks. Exact build commands, invocation logs, and SHA-256 manifests are recorded in each phase's `EVIDENCE.md`, `MANIFEST.json`, and `*.log` files.

```sh
# Example: compile a black-box AudioUnit probe harness on macOS
clang -O2 -fobjc-arc -framework Foundation -framework AudioToolbox -framework CoreAudio \
  01-stage-analysis/host.m -o /tmp/stage_host
```

> Note: Running the AudioUnit harnesses requires a macOS host with local `/System/Library/Audio/Tunings/` data present; no tuning files are shipped in this repository.

---

## Legal

Copyright (c) 2026 Cody Ho

Licensed under the GNU GPL v2 as found in [LICENSE](LICENSE)
