# Clean-Room Black-Box Evidence & Provenance Record

- **Generated (UTC):** `2026-12-01T10:35:31.342143+00:00`
- **Host Environment:** `macOS 27.2.1 (26B131)` (`arm64`)
- **Target Tuning:** `AID37` (M4 MacBook Air 13" / identical to M5 Air 13" `AID42`)
- **Preserved Files:** 616 full-pipeline tap files (`captures/`), 165 isolated single-box captures (`isolated/`), 67 targeted lab probe files (`probes_deep/`), 16 stimulus WAVs (`stimuli/`), and 5 raw measurement JSON tables + 5 extracted LTI impulse-response NPZs (`results/`).

## Clean-Room Attestation

All findings, parameters, impulse responses, and reconstructed DSP models were derived strictly from: (1) Apple tuning data files in /System/Library/Audio/Tunings/AID37/DSP/, (2) public AudioUnit C API parameter metadata (kAudioUnitProperty_ParameterList / ParameterInfo), and (3) black-box input/output audio measurements via AudioUnitRender. No Apple binary was inspected, disassembled, decompiled, or symbol/string-dumped.

## Exact Reproduction Commands

```sh
cd /Users/user/gravity/audio_investigation/stage_analysis

# 1. Compile black-box offline AU host and dump public AU parameter metadata
clang -O2 -Wall -Wextra -fobjc-arc -framework AudioToolbox -framework Foundation -framework CoreFoundation host.m -o host
./host -I introspect.txt

# 2. Generate deterministic 48 kHz float32 stimulus suite
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 make_stimuli.py

# 3. Run full 227-job capture matrix (all commands logged in capture_commands.log)
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 run_captures.py

# 4. Run stage-by-stage black-box analysis scripts (outputs in results/*.json and results/*.npz)
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/01_linear_stages.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/02_nonlinear_stages.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/03_deep_probes.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/04_exact_formulas.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 analysis/05_verify_tone_types_and_morph.py

# 5. Compile C DSP helper and benchmark clean-room 10-stage regenerator on held-out realistic audio
clang -O3 -shared -fPIC dsp_fast.c -lm -o libdsp_fast.dylib
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 reconstruct.py
```

## Provenance Map: How Every Stage Law Was Derived Strictly From Black-Box Evidence

| Stage | Primary Evidence Sources | Derivation Method (Zero Binary Inspection) |
|---|---|---|
| `01_Norm` | `introspect.txt` (Norm params 0–69), `isolated/Norm__impulse_LR_m40/m6`, `probes_deep/norm_pink_*`, `isolated/Norm__step_transients`, `captures/speech_v100_Poff/01_Norm` | Impulse peak gives exact 144-sample latency; stereo speech sample-by-sample ratio proves 0.00000 dB L/R gain link; 11 fresh 8 s pink-noise runs (`-55..-3 dBFS`) measure steady-state gain curve and `+3.54 dB` reset start; `step_transients` measures attack (~40 ms) and quiet-drop hold. |
| `02_VirtBass` | `introspect.txt` (VirtBass params 0–15), `isolated/VirtBass__bass_sines`, `probes_deep/vb_dry_imp_L.f32`, `probes_deep/vb_wet_60.f32`, `probes_deep/vb_wet_noALC_60.f32` | Public AU param 7 (`Harmonic Gain=-100`) & param 8 (`Low End Blend=-100`) separate dry 2×2 stereo-above-120Hz / mono-below-120Hz crossover from wet odd-harmonic generator; public param 0 (`ALC=0` vs `1`) proves cubic/odd soft-clipper (`3f ∝ A^3` without ALC, scale-invariant `1f/3f/5f` above `-18 dBFS` with ALC); `bass_sines` proves 0° phase alignment of wet 1f with dry crossover. |
| `03_Tone1` | `introspect.txt` (Tone1 slots 0–1, params 616–618), `isolated/Tone1__impulse_LR_m40_v*`, `probes_deep/tone1_no_slot1.f32`, `probes_deep/tone1_dyn_fine.f32` | Disabling slot 1 via public param 24=0 matches analytical 90 Hz 3rd-order Butterworth HPF to `0.00073 dB`; 2 dB stepped 575 Hz sine probe reveals exact downward peaking law `slope = 1 - 1/order = 0.500`, clamp at `gain = -6.00 dB`, and volume independence across `mvsc=0..1`. |
| `04_XTC` | `isolated/XTC__impulse_{L,R,LR}_{m40,m6}`, `captures/system_sounds_v100_Poff/04_XTC` | Quiet vs loud impulse proves LTI to `-130.65 dB`; L vs R impulse proves exact symmetry (`H_LL=H_RR` to `-300 dB`, `H_LR=H_RL` to `-288 dB`), 96-tap FIR (`-139 dB` tail), unity mono sum `H_LL+H_RL = 0.00 dB`, and 100 ms post-init crossfade (`CrossfadeDuration=100 ms`). |
| `05_Tone2` | `introspect.txt` (Tone2 slots 0–18 + Aux 516–624), `isolated/Tone2__impulse_LR_m40_v000..v100`, `isolated/Tone2__dynamic_probe_v*`, `probes_deep/tone2_v*_no_slot8.f32`, `probes_deep/tone2_dyn_fine_*` | Volume grid `mvsc=0..1` maps exact static bass-contour morphing (`+20 dB` span); disabling Slot 8 (`type=17`) via public param 94=0 isolates its frequency response as a dynamic low-shelf (`+7.61 dB` at `v050`, `+3.53 dB` at `v100`, pulled down above `-14.7 dB`); fine level probes map all 6 dynamic bands. |
| `06_AUVolumeTaper` | `introspect.txt` (`CustomCurve_0..16`), `isolated/AUVolumeTaper__grid_00..16`, `isolated/AUVolumeTaper__impulse_LR_m40_v000..v100` | Impulse gain at all 17 grid points `i/16` and 11 decimal points `0.0..1.0` matches piecewise-linear dB interpolation over `CustomCurve_0..16` to `0.0000 dB` (`+223 dB` SNR). |
| `07_Comp` | `introspect.txt` (Comp params 0–81), `probes_deep/comp_band{0..3}_imp.f32`, `probes_deep/comp_fine_out.f32`, `probes_deep/comp_lr_link.f32`, `isolated/Comp__stepped_pink*` | Public band-solo params (`12,25,38,51`) isolate 4 exact LR4 bands (`-6.0 dB`, `0.0°` phase diff at `200 / 1102.8 / 7982.1 Hz`, sum residual `-107.05 dB`); L=-6/R=-40 test proves stereo linking (`0.007 dB` diff); 16-level sine & stepped-pink probes map per-band soft-knee compression curves & bandwidth-comp offset. |
| `08_Tone3` | `introspect.txt` (Tone3 slots 0–29, `PhaseFlipChannels=3`), `isolated/Tone3__impulse_LR_m40_v*`, `probes_deep/tone3_no_slot*.f32` | Impulse probes prove LTI, volume-independent (`-259 dB`), LW/RW phase inversion (`180°`), `LT=RT` (`0.000000 dB`), and RW-only `-4.637 dB` notch at 917 Hz; single-slot ablations via public state params prove `type=9` is broadband scalar gain, `type=2` is high-shelf, `type=0` is band-shelf/plateau, and `state & 2` is the enable bit. |
| `09_ControlFreak` | `introspect.txt` (ControlFreakLF/HF params 0–23), `probes_deep/ControlFreak{LF,HF}_{satonly,limonly}_*`, `probes_deep/cfhf_10k_*.f32`, `isolated/ControlFreak*__stepped_pink` | Public enable params (`14=limiter`, `16=saturation`, `19=DeEsser`) separate stereo-linked 24-sample lookahead limiter (`-3 / -6 dB` thresholds), 24-sample HF linear-phase oversampling LPF (`-31.7 dB` at 20 kHz), and exact odd cubic waveshaper `y(x) = 1.011727x - 0.048515x^3` (exact to 6 digits for `|x|<=1`). |
| `10_LSM` | `introspect.txt` (LSM params), `isolated/LSM__impulse_LR_m40/m6`, `captures/*_{Poff,Pdef}/10_LSM.f32` | Quiet vs loud impulse (Poff) proves LTI (`-124/-138 dB`), exact 352-sample pure delay on LT/RT (`h[352]=1.0, tail=0`), and Prony/LS biquad fit on LW/RW achieves `-135.16 dB` waveform residual (`fz=521.26 Hz, Qz=2.6122, fp=486.46 Hz, Qp=1.4000, DC=+1.2000 dB`). Paired Poff vs Pdef captures quantify open-loop protection mitigation (`-0.04` to `-3.7 dB` RMS, up to `-12.0 dB` 100 ms peaks on bass bursts). |

## SHA-256 Checksums (Key Inputs, Host, Scripts, and Raw Results)

| File | Bytes | SHA-256 |
|---|---:|---|
| `/System/Library/Audio/Tunings/AID37/DSP/Graphs/builtin_speaker_out.dspg` | 5486 | `beef30a81c1867547bd20a7aea269efc0f21e97b4c0ea7b99313b29c0aa5e030` |
| `/System/Library/Audio/Tunings/AID37/DSP/Strips/builtin_speaker_out_general.austrip` | 69286 | `e00d739a98d7b99dff22481204e45e2da9389c0a929cf712e5695f679c542723` |
| `/System/Library/Audio/Tunings/AID37/DSP/Strips/builtin_speaker_out_general.propstrip` | 209 | `0400c4af65410bd224b9cb1502e227b2e976efea6d55012ae37a54d4933298d8` |
| `/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist` | 16922 | `4e0d614ffecc9b068e961daaf10c9a294d200679df4442ef611c494391adf729` |
| `host.m` | 31719 | `3435c41e47042afbbfb328835e880cd38c3537f872fe2e118333ba487b7e1cf3` |
| `host` | 70808 | `3f3ce333affc35f426a78e7b884ab90b8b02d5cf6e966f9e2fa556c36c5a1c62` |
| `dsp_fast.c` | 8009 | `28f48e0b9e5b9930e07a97ce954517180901b3af1d76f1cd72d9521045b415cc` |
| `libdsp_fast.dylib` | 34016 | `8b72530bf2ba41f32810dcdc1ddd443552430b00496b248adc5e6fda481cfe38` |
| `make_stimuli.py` | 13370 | `b208fee74cba6e3ae6ace185bd2246200c6af01b51f44eefa292d174bf8a1394` |
| `run_captures.py` | 5965 | `f3d56d239ebfdef6b7156d2f59e3d0f41c7dc767781cfe190966f9cbd1cb02bc` |
| `reconstruct.py` | 25604 | `bd8df967fc2cc89fca8de1257782aaa9030823a3a7aef3ba1bc1a880ce440894` |
| `analysis/01_linear_stages.py` | 11901 | `a7483f52668a98019b7fa87bee4172f309d618d9b46ba7fa5c49ba3d587dcf2b` |
| `analysis/02_nonlinear_stages.py` | 15318 | `38bd64b0fdc0deb9c4b973389b8e9d5d85d9a1332a9c8d87d54283b490948a0f` |
| `analysis/03_deep_probes.py` | 21186 | `52eae7844f85c49c6b75fa327742e19f15aa1a1f69e7d290a2a0f7039949973c` |
| `analysis/04_exact_formulas.py` | 10966 | `ee22158bb74b1d9f662247d7cc1f5de8ad082d13e96556dd5ccfd58925aa2e5d` |
| `analysis/05_verify_tone_types_and_morph.py` | 5338 | `4db9a52dc408c0518e095c84385ebc16896252916268529dfdeaaeb5e189034c` |
| `make_manifest.py` | 13977 | `80dfe059343b0968e082542c1b014057dd2a183cea3f34780ecf89c652eb891c` |
| `introspect.txt` | 544277 | `89277b6c7daa245630956e18795accc509c83df3e72b2a46bce59cf5f2b812ae` |
| `introspect_summary.txt` | 65766 | `6d23dc55a608d05bef4e185d1caf3dacbdcd08a0e77271feea4339d18ff1368c` |
| `capture_commands.log` | 60166 | `e223daf6eaa53514c7b98ebbc07c52a7970707464affbde141bd38ae3d05bdbc` |
| `probes_deep/deep_commands.log` | 9677 | `2413614ff3dcb64d54ccc5dafabd14a906aa53eeebc46eb385507e0f9c22d711` |
| `results/01_linear_stages.json` | 15777 | `271f3deac67be3b02f9d8093a6246f9e58dc5aa541141a795283b4afe04eab0c` |
| `results/02_nonlinear_stages.json` | 31663 | `6c7965fa4e2aae6cba9d9c7c80d6cc00ec94273f85c6e44d5a7b3c76ba2d2312` |
| `results/03_deep_id.json` | 32517 | `095b5ec475b62314ea66711223202ac9d91bc0afbaa03d83a6375d9855242bb5` |
| `results/05_tone_and_cf_details.json` | 3299 | `864a428f409224b526c700bdd538b7a221e31f571a836066d80e2130ccbe9a53` |
| `results/reconstruct_benchmark.json` | 19724 | `bfcef195f75864a8dbcecedd4d559222462033c2bdbe890215b35fff8a88808c` |
| `results/xtc_ir.npz` | 66510 | `cb2359c14851eb3361cdd41cc681aa9a32783cd74845f39011a28cc35628217e` |
| `results/tone3_ir.npz` | 262400 | `a8a11163ed429eeac4f74c12be1857768e4a400194b1fe4b6a8c70ebb2456cfb` |
| `results/lsm_ir.npz` | 262400 | `aea9bcd45ebcd8c4657fe170fb28e51ceecf29bc2bdc92b427ecbcb95c6b6793` |
| `results/comp_band_irs.npz` | 263110 | `9721f8e95775f183d55e98cbd7b9d81aeb0d8b7cc611b1eabbcb983bdf16b2f6` |
| `results/cfhf_ir.npz` | 1280 | `7738893096bfcedbe1793690c8a62de6e390e71c07a45b21e767112ace26dfe6` |
| `captures/music_synth_v050_Poff/10_LSM.f32` | 7680000 | `53dfc7f21663b18d4a145ea236d4fdcac0b782d0c3f6ba59f1a703b9a45f5ec1` |
| `captures/music_synth_v100_Poff/10_LSM.f32` | 7680000 | `824dd8c9f21624dce911513816c2e68fdf85dd152db1a86ba8f922303ea0cdf6` |
| `captures/music_synth_v100_Pdef/10_LSM.f32` | 7680000 | `4061b1e3e28dead4236017f12e146816c95e6cdb7897aa6be63cbc413d07354f` |
| `captures/speech_v050_Poff/10_LSM.f32` | 7436256 | `2f6635d750e0f97f88e6d330c0d6aac43440f2ff2e8557b1ed67ba6af7c7a3ba` |
| `captures/speech_v100_Poff/10_LSM.f32` | 7436256 | `2ff72ab4da373c0b5e19fa8fb4999f339841fb58e2b386aa7806c77bb8b33fc2` |
| `captures/system_sounds_v050_Poff/10_LSM.f32` | 9810144 | `b0594709f86544d7061e9457e71a2e9dfb4cac6d9af36bbb677d317d1c4d8063` |
| `captures/system_sounds_v100_Poff/10_LSM.f32` | 9810144 | `62f9e8046d4c525562af7727a69a44449e3ab82c5649ca7801b0dc188cf8dd57` |
| `captures/system_sounds_v100_Pdef/10_LSM.f32` | 9810144 | `b75cf61abeefb2975edc243be7630004865f33cbb5fe5d3a14360db9704e216a` |
| `isolated/XTC__impulse_L_m40_v100.f32` | 768000 | `3b4da54ba78bb5561a64e7bc4551664b81a49b915d01f549fba86be4c8b642a1` |
| `isolated/Tone3__impulse_LR_m40_v100.f32` | 1536000 | `2f665848fb37fcba5bb87c46fb35624ed3c614ea3a844770f35f68d750af26b9` |
| `isolated/LSM__impulse_LR_m40_v100.f32` | 1536000 | `63507e74831e586ca9f2f56e0e7f612c1b15c20c1608615d7414095069a0755b` |
| `isolated/VirtBass__bass_sines_v100.f32` | 9408000 | `ac7d14c71973d2ba29ead625024f6cf2e8a3a35e15c57a4cf55f4b5f6cbdf402` |
| `isolated/Comp__dynamic_probe_v100.f32` | 13824000 | `1564d42a7d50aebf0e3d635867b3bc4ad7473ac44581d7c8cfa6e2364e7f9ec0` |
| `isolated/ControlFreakLF__stepped_pink_v100.f32` | 6144000 | `bae48d06956b4e9ba164cf82857b59900b107890a76819b1c15e058c39a73cf9` |
| `isolated/ControlFreakHF__stepped_pink_v100.f32` | 6144000 | `728f7b2069e863f02e96bdb4413507747c44fcaa98ac5dcee65a9d83bfb67eb6` |
| `probes_deep/vb_dry_imp_L.f32` | 768000 | `37fff93964fad5d5fb2bf48ed3617f3d27f92edb165a2f5d2cb1ae11b727d69a` |
| `probes_deep/ControlFreakLF_satonly_ramp.f32` | 384000 | `be26458b5c780ce3f0c8e75dd90a79e6855f03eee503761070a4d985cf42dd59` |
| `probes_deep/ControlFreakHF_satonly_ramp.f32` | 384000 | `2c4bdf6c294e920b459de8d1c928f379acdda3863aad5f1bdaee57fbd0d4ed5a` |
