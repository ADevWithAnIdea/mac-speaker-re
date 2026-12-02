# Clean-Room Black-Box Evidence Log — macOS Safety Stack (`lsm2` + `lsid`)

- **Generated (UTC):** `2026-12-01T12:01:56Z`
- **Workspace:** `/Users/user/gravity/audio_investigation/safety_analysis/`
- **Targets:** `AID37` (M4/M5 MacBook Air 13", 4ch) and `AID44` (MacBook Neo, 2ch)
- **Clean-Room Methodology:** Strictly public AudioToolbox/AudioUnit APIs (`dlopen` `AudioDSP` + `RegisterAudioUnits_Internal` / `RegisterAudioUnits_InternalUnsearchable`, `AudioUnitGetProperty`, `AudioUnitSetProperty`, `AudioUnitGetParameter`, `AudioUnitSetParameter`, `AudioUnitAddPropertyListener`, `AudioUnitRender`), Apple tuning data files in `/System/Library/Audio/Tunings/AID{37,44}/DSP/`, and our own open-source `beatdropd` Rust binary. Zero binary inspection (`otool`, `nm`, `strings`, `objdump`, `lldb`) was performed on any Apple binary.

## Exact Reproduction Commands
```bash
clang -O2 -Wall -Wextra -fobjc-arc -framework AudioToolbox -framework Foundation -framework CoreFoundation /Users/user/gravity/audio_investigation/safety_analysis/safety_host.m -o /Users/user/gravity/audio_investigation/safety_analysis/safety_host
/Users/user/gravity/audio_investigation/safety_analysis/safety_host -a AID37 -B -Y -I /Users/user/gravity/audio_investigation/safety_analysis/results/aid37_lsm_params.json -J /Users/user/gravity/audio_investigation/safety_analysis/results/aid37_sysid_params.json
/Users/user/gravity/audio_investigation/safety_analysis/safety_host -a AID44 -B -I /Users/user/gravity/audio_investigation/safety_analysis/results/aid44_lsm_params.json
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/00_inspect_tunings.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/01_open_loop_thermal.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/01b_fit_exact_thermal_law.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/02_mechanical_and_power.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/02b_exact_release_and_masking.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/04_closed_loop_vi.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/05_benchmark_lsm_vs_beatdropd.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_analysis/probes/05b_thermal_stress_compare.py
```

## Provenance of Every Discovery
1. **Bus & `SysID` → `LSM` Property Relay (`prop 6630`, 2208 B):** Proven via `safety_host -B -Y` querying `kAudioUnitProperty_ElementCount`, `kAudioUnitProperty_StreamFormat`, `kAudioUnitProperty_ParameterList`, and `AudioUnitAddPropertyListener` (`results/aid37_lsm_params.json`, `results/aid37_sysid_params.json`, `results/aid44_lsm_params.json`).
2. **Thermal Bank Mapping (`hi=18/19` vs unused `hi=20`), Foster 2-Node RC, Back-EMF `Z(f)`, Broadband Scalar Shape, `SystemNumber`/4ch Linking, and `SlowReleaseTime`:** Proven via `probes/00_inspect_tunings.py`, `probes/01_open_loop_thermal.py`, and `probes/01b_fit_exact_thermal_law.py` (`results/00_tuning_params.json`, `results/01_open_loop_thermal.json`, `results/01b_thermal_law.json`, and preserved CSV logs in `captures/01_*.csv`).
3. **Mechanical (`SamplePeak`, `Displacement`, `Velocity`) & Power (`ControlPower`) Isolation, Multiband vs Broadband Proof, Lookahead/Release Ballistics, and `-36 dBFS` Pilot Headroom Reservation:** Proven via `probes/02_mechanical_and_power.py` and `probes/02b_exact_release_and_masking.py` (`results/02_mechanical_and_power.json`, `results/02b_ballistics_and_masking.json`, and CSV logs in `captures/02_*.csv`, `captures/03_*.csv`).
4. **Closed-Loop 8ch `[V0,I0,...]` Telemetry, `BypassSptsKey` Calibration Gate, `46.88 Hz` Pilot-Bin `R_dc` Estimation, `T(R)` Threshold Scan, and All 6 Fault Modes (`zero`, `open`, `short`, `uncorrelated`, `NaN`):** Proven via `probes/04_closed_loop_vi.py` (`results/04_closed_loop_vi.json` and `captures/04*.csv`).
5. **Side-by-Side `macOS LSM` vs `beatdropd` (Original `AID37.json` vs `BANK18` Fixed) on 5 Loud Electronic/Bass/Hip-Hop Tracks + 60 s Torture + 30 s Sustained 250 Hz/3 kHz Stress:** Proven via `probes/05_benchmark_lsm_vs_beatdropd.py` and `probes/05b_thermal_stress_compare.py` (`results/05_lsm_vs_beatdropd.json`, `results/05b_thermal_stress_compare.json`, and `captures/exp5/AID37_bank18_fixed.json`).

## SHA-256 Checksums of Key Artifacts
| File | Bytes | SHA-256 |
|---|---:|---|
| `SAFETY_ANALYSIS.md` | 23897 | `6c59a31f842f01c08396c1608331daf6df923ae2f28abef2301d936a49cf3b4e` |
| `make_safety_manifest.py` | 7589 | `5925c78e091a780fdf0e86de87bf6ec00058c29268b364c113218221d8091953` |
| `safety_host` | 71432 | `60dd7646c223c06af466e95c97db1b668cce6985660d9fa2dd4ab27175fef650` |
| `safety_host.m` | 29247 | `d1e764451721ce2eabc92a08b62d50cdc4d18718a73edadb2803bee51d8c578b` |
| `captures/exp5/AID37_bank18_fixed.json` | 32656 | `7990b3a59d1a414bbdcdc3c10f104178638e74e434b20bab69bb7e6196339dd2` |
| `probes/00_inspect_tunings.py` | 6883 | `63b6f0813eb3e1d045f32e50d21ec9889f2bf8577664ca346adfc364e133bb2f` |
| `probes/01_open_loop_thermal.py` | 16098 | `cc19fa62aca7c965c98c9d77e21dbb4b9cd803cec54e385236bae65afea97e53` |
| `probes/01b_fit_exact_thermal_law.py` | 6301 | `05b67989e4d222949a6a19fda839eed268c25a8fde7a3deb8cca52d0347d5d4b` |
| `probes/02_mechanical_and_power.py` | 17230 | `0c45bb0dd49cb883d76d3003b9453bc5aa2aa799a614544104956e710f805a9c` |
| `probes/02b_exact_release_and_masking.py` | 8698 | `d9f4580ebb9e7e131512030471115734c03169975c753b3db052b486a5aa20ee` |
| `probes/04_closed_loop_vi.py` | 12641 | `5f2cf8a89d53b80c448f94f0044eeb536a938309783a3aee03bf8d3144b47380` |
| `probes/05_benchmark_lsm_vs_beatdropd.py` | 11206 | `3817a13e8fa4d718fb95e74e314a0c54a35b9b02ad043f884285ce79946395b2` |
| `probes/05b_thermal_stress_compare.py` | 4438 | `9a43e73b611fd94572d200aa0c9a125b7b28111e091c9b2f445e0f4617aecbc0` |
| `results/00_tuning_params.json` | 30877 | `4209fbdbe4bcd44b968c0779a18d50ba2b39b4ef9e32cdca7bbff61afc3a604d` |
| `results/01_open_loop_thermal.json` | 10000 | `cb1d139abf21fec25d49074b182c6d71bd92518ef99ec763c864b27554c82565` |
| `results/01b_thermal_law.json` | 893 | `477aa30f3b96556114f59cd39ba3df39c42dfe7828e6e1aaac41de87065e55c0` |
| `results/02_mechanical_and_power.json` | 15409 | `67697b0fb7e3a733da461f774e17a8b020c5b7a5c667f6fce56a339831bf397f` |
| `results/02b_ballistics_and_masking.json` | 1866 | `d874e1ea3c49b25a8a19c277f81a3a9e3dccb89fbc7c9beb8dad24bff9df4fcc` |
| `results/04_closed_loop_vi.json` | 4141 | `fb45caaa5fc678e8737dbb0568d5c31c805e3fdc3a4cffd59029ae9f6c9637e1` |
| `results/05_lsm_vs_beatdropd.json` | 26039 | `34313e14b35aef5e623990bc0fce22ef0cf70b7e66a5eb0dbe8461b60141fa0b` |
| `results/05b_thermal_stress_compare.json` | 1968 | `1f46b151467c09ee5cd91e7106c7615159470d64f3201178fc60fab8edaa0640` |
| `results/aid37_lsm_params.json` | 242775 | `3d4df17b6ecac459c4a5ee6916030bc8e8e9fbac10339ae1de6d011c646641c8` |
| `results/aid37_sysid_params.json` | 111821 | `b0c799d6f5eae4d5ce75f0ad45097c9da22c7d3e8c7e2bcef2526c790784db14` |
| `results/aid44_lsm_params.json` | 241260 | `f55fdcf900927515923b5c5e57caa1b6978319bf562d07eb45d1323ad434a1c3` |

*(All 135 files including raw CSV time-series captures are hashed in `MANIFEST.json`.)*
