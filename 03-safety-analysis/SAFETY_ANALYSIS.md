# Clean-Room Black-Box Characterization of the macOS Speaker Safety Stack (`AULoudspeakerManagerV2` + `AULoudspeakerSystemID`)

**Targets:** `AID37` (M4/M5 MacBook Air 13", 4ch LW/RW/LT/RT, closed-loop + open-loop capable `lsm2` + `lsid`) and `AID44` (MacBook Neo, 2ch L/R, open-loop `lsm2`).

**Clean-Room Compliance:** Derived 100% strictly from Apple tuning data files (`/System/Library/Audio/Tunings/AID{37,44}/DSP/`), public AudioUnit API properties & parameter metadata (`kAudioUnitProperty_ElementCount`, `StreamFormat`, `ParameterList`, `ParameterInfo`, `AudioUnitAddPropertyListener`), black-box `AudioUnitRender` I/O measurements via `safety_host.m`, and our open-source `beatdropd` Rust daemon. Zero Apple binary inspection, disassembly, decompilation, or symbol/string dumping. Full SHA-256 checksums and exact reproduction commands are preserved in `MANIFEST.json` and `EVIDENCE.md`.

---

## Executive Summary

| Protection Mechanism | `AID37` Default | `AID44` Default | Spectral Shape | Channel Linking | Key Black-Box Findings |
|---|:---:|:---:|---|---|---|
| **Thermal (`ControlTemperature`, `1048584`)** | **ON (`1`)** | **ON (`1`)** | **Pure broadband scalar** (`0.0000 dB` spread 500–8000 Hz) | **All channels linked** (`LinkSlowGains=1`; within `SystemNumber` even when unlinked) | 2-node Foster RC using **`Ch*SpeakerType` bank (`hi=18` Woofers, `hi=19` Tweeters)** + full **Thiele-Small back-EMF `Z(f)`** power (`0.52×` power at `f0 = 522 Hz` on `AID44`!); `SlowReleaseTime = 100 s` (`AID37`) / `20 s` (`AID44`); clamped at `MaxTemperatureAttenuation = 12 dB`. |
| **Velocity (`ControlVelocity`, `1048582`)** | **ON (`1`)** | **ON (`1`)** | **Multiband (`BandCenter0..4` filterbank)** | **Unlinked per channel** | **The ONLY safety mechanism that fires on real full-volume loud bass/electronic music on `AID37`** (`-1.3` to `-2.9 dB` strictly inside `400–1000 Hz` resonance band, `0.00 dB` in sub-bass & tweeters); `-6.2 ms` lookahead pre-attack, `~35 dB/s` release (`VelocityReleaseTime = 500 ms`). |
| **Displacement (`ControlDisplacement`, `1048581`)** | OFF (`0`) | **ON (`1`)** | **Multiband (`BandCenter0..4` dynamic EQ/HPF)** | **Unlinked per channel** | Linear TS biquad `X(f)/Xmax` exact to **`0.02–0.06 dB`** (`50–200 Hz` on `AID44`, `500 Hz` on `AID37`); on `AID44`, `80 Hz` cut `-2.48 dB` leaves `500/1000/4000 Hz` at **`0.00 dB`**! `-2.9..-7.3 ms` pre-attack, `tau = 38–47 ms` (`DisplacementReleaseTime = 50 ms`). |
| **Sample Peak (`ControlSamplePeak`, `1048580`)** | **ON (`1`)** | **ON (`1`)** | **Multiband** (`UseFast=0`, default) / **Broadband** (`UseFast=1`) | **Unlinked per channel** | Reserves **`10^(-36/20) = 0.01585`** pilot-tone headroom below `AmplitudeLimit` (`pk_out = 0.98414` for `1.0`, `0.48415` for `0.5`)! Default `UseFast=0` attenuates only the offending band (`1 kHz: -6.26 dB`, `2 kHz: +0.01 dB`), `-6.6 ms` pre-attack, `37 dB/s` release (`FastReleaseTime = 200 ms`). |
| **Power / Rail Droop (`ControlPower`, `1048583`)** | OFF (`0`) | **ON (`1`)** | **Pure broadband scalar** (`0.000 dB` spread 500–8000 Hz) | **All channels linked** | 4-timescale (`1 ms, 100 ms, 1 s, 60 s`) Class-D boost-rail power limiter regulating `ModeledAmplifierPower` to `PowerHardLimit1..4 = (100, 10, 2.8154, 2.5 W)` (`AID44 -6 dBFS` settles at exact **`2.815 W`**!), capped at `MaxPowerAttenuation = 3.0 dB`. |
| **Closed-Loop V/I (`SysID` `lsid` → `LSM`)** | **ON (`1`)** | OFF (`0`) | Broadband scalar (thermal path) | Same as open-loop thermal | `LSM` has **only 1 input bus**; 8ch deinterleaved `[V0,I0,V1,I1,V2,I2,V3,I3]` goes to **`SysID (aufx lsid)`**, which updates **`prop 6630` (2208 bytes)** synchronously every `0.1 s` into `LSM`. Requires `spts` calibration (`prop 64009`) or `BypassSptsKey=1`, computes `R_dc` strictly around `PilotToneDesiredFrequencyHz = 46.88 Hz`, and fails safe on ALL faults (dropout, open, short, noise, `NaN`) with zero `NaN` output and clean open-loop fallback after `NvmTimeBetweenUpdatesBeforeDecay = 5 s`! |

### Critical Bugs Caught in `beatdropd`'s Current `AID37` Safety Configuration
1. **Wrong Woofer Thermal Bank (`2.07×` thermal-resistance bug!):** `real_corpus/AID37.json` compiled **unused thermal bank `20`** (`r_coil=54.22, r_magnet=53.61, total=107.83 K/W`) for `lw`/`rw` instead of **`Ch0/1SpeakerType = 0 → bank 18`** (`r_coil=32.1, r_magnet=20.0, total=52.1 K/W, tau=4.7/66.5 s`). Compounded with `r_min_ohms = 0.9 * Rdc` and no back-EMF `Z(f)`, this caused **`beatdropd` to falsely crush woofers by `-2.4` to `-5.0 dB` on loud electronic/dub/hip-hop tracks where macOS `LSM` applies `0.000 dB` thermal attenuation!**
2. **Wrong Thermal Link Groups:** `AID37.json` put woofers in `link_group: 0` and tweeters in `link_group: 1`, so woofer thermal throttling left tweeters at `0.0 dB` (destroying tonal balance!). Apple `LSM` links thermal gain across **all 4 channels**.
3. **Missing Multiband Velocity Limiter:** Fixing `bank20 → bank18` + 4ch linking eliminated 100% of false thermal throttling (`0.000 dB` vs macOS `0.000 dB` thermal across all 6 tracks, and within **`0.15–0.28 dB`** of macOS on a 30 s sustained `250 Hz` thermal stress test!). However, `beatdropd` currently has no cone-velocity limiter, missing the `-1.3` to `-2.9 dB` resonance-band (`400–1000 Hz`) protection that macOS `LSM` actively applies on loud bass/electronic tracks.

---

## 1. Bus & Parameter Architecture (`AID37` & `AID44`)

Public AudioUnit bus probing (`safety_host -B -Y`) confirmed:
- **`LSM` (`aufx/lsm2/appl`):** `in_buses = 1`, `out_buses = 1`, latency = `0.007333 s` (**352 samples** @ 48 kHz), `prop 6630` = `2208 bytes` (writable).
- **`SysID` (`aufx/lsid/appl`):** `in_buses = 1` (8ch deinterleaved on `AID37`), `out_buses = 1` (8ch), latency = `0.000 s`, `prop 6630` = `2208 bytes` (readable; `AudioUnitAddPropertyListener` returns `noErr`).
- **Speaker-Type Bank Mapping (`hi = 21`, base `21504`):**
  - `AID37`: `Ch0SpeakerType = 0, Ch1SpeakerType = 0` (Woofers → Mech bank `15` + Thermal bank `18`), `Ch2SpeakerType = 1, Ch3SpeakerType = 1` (Tweeters → Mech bank `16` + Thermal bank `19`). Bank `20` (`54.22 / 53.61 K/W, Tamb = 20°C`) is an **unused template bank**!
  - `AID44`: `Ch0SpeakerType = 0, Ch1SpeakerType = 0` (Full-range L/R → Mech bank `15` + Thermal bank `18`).

| Parameter | `AID37` Woofers (ch0/1) | `AID37` Tweeters (ch2/3) | `AID44` Speakers (ch0/1) |
|---|---:|---:|---:|
| `VoltsFullScale` / `RdcOhms` / `Rpar` | `11.90 V` / `4.211 Ω` / `0.246, 0.178 Ω` | `11.89–11.90 V` / `3.546 Ω` / `0.268, 0.190 Ω` | `7.30–7.33 V` / `4.200 Ω` / `0.100 Ω` |
| `Bl` / `Mms` / `Rms` / `Kms` (`f0`) | `0.778` / `0.756 g` / `0.804` / `8109` (`521 Hz`) | `0.213` / `0.042 g` / `0.097` / `8875` (`2314 Hz`) | `0.740` / `0.160 g` / `0.140` / `1720` (`522 Hz`) |
| `Rth_vc` / `tau_vc` / `Rth_mag` / `tau_mag` | **`32.1 K/W` / `4.70 s` / `20.0 K/W` / `66.5 s`** | **`140.0 K/W` / `1.47 s` / `200.0 K/W` / `52.0 s`** | **`38.0 K/W` / `3.30 s` / `26.0 K/W` / `100.0 s`** |
| `Tamb` / `Tsoft` / `Thard` / `Headroom` | `50` / `120` / `135` / `5 °C` | `50` / `120` / `135` / `5 °C` | `50` / `120` / `135` / `5 °C` |
| `MaxTempAtten` / `SlowReleaseTime` | `12.0 dB` / `100,000 ms` (`100 s`) | `12.0 dB` / `100,000 ms` (`100 s`) | `12.0 dB` / `20,000 ms` (`20 s`) |
| `Xmax` / `Vlim0..2` / `MaxVelAtten` | `0.400, 0.378 mm` / `0.046, 0.097, 0.203 m/s` / `11 dB` | `0.400, 0.376 mm` / `0.20..0.72 m/s` / `36, 10 dB` | `0.565 mm` / `0.600, 0.702, 1.097 m/s` / `20 dB` |
| `BandCenter0..4` (Hz) | `160, 400, 600, 900, 2000` | `150..1950` / `71..1950` | `62, 293, 650, 1634, 4953` |

---

## 2. Experiment 1: Open-Loop Thermal Protection (`probes/01_open_loop_thermal.py` & `01b`)

Isolating `ControlTemperature = 1` (`EnableClosedLoopTemperature = 0`, all other controls `0`, `CompensateResonators = 0`) across 30 s bursts + `1 s / 5 s / 20 s` cooldown gaps (`results/01_open_loop_thermal.json` & `01b_thermal_law.json`):

1. **Exact 2-Node Foster RC Validation (Confirming Bank 18 vs Bank 20 Bug):**
   - `AID37` Woofer (`1 kHz`, `-6 dBFS`): onset at **`2.99 s`** (`bank18` predicts **`118.2 °C`** vs `Tsoft = 120 °C`; `bank20` predicts an absurd **`221.1 °C`**!). Steady state regulates at `-4.04 dB` (`T_C = 135 °C` at 6–10 s). At `0 dBFS`, onset = `0.60 s` (`bank18 = 121.8 °C`), peak cut hits **`-12.13 dB`** (`MaxTemperatureAttenuation = 12 dB`).
   - `AID37` Tweeter (`4 kHz`): `-18 dBFS` triggers onset at `24.66 s` (`bank19 = 118.1 °C`), `-12 dBFS` at `0.68 s` (`121.9 °C`, steady `-5.73 dB` holding `134.1 °C ≈ Thard = 135 °C`), `-6 dBFS` clamps near `-12.0 dB`.
   - `AID44` Speaker (`1 kHz`): `-6 dBFS` reaches `120.9 °C` (`0.0 dB`, right below onset); `0 dBFS` triggers at `1.19 s` (`bank18 = 127.4 °C`), steady `-5.12 dB`.
2. **Back-EMF Electrical Impedance `Z(f)` Modeling (Proven via Resonance Probe!):**
   - On `AID44` (`f0 = 521.8 Hz`, where $Z(f_0) = R_{dc} + (Bl)^2/R_{ms} = 4.2 + 3.91 = 8.11\ \Omega \approx 1.93\,R_{dc}$):
     - `100 Hz @ 0 dBFS`: `P_early = 3.297 W`, `g_20s = -5.25 dB`
     - **`522 Hz @ 0 dBFS`**: **`P_early = 1.712 W`** (`1.712 / 3.297 = 0.519` vs analytical $R_{dc}/Z(f_0) = 0.518$!!), onset delayed **`1.11 s → 2.65 s`**, `g_20s = -2.24 dB` (`3.0 dB` less throttling!)
     - `2000 Hz @ 0 dBFS`: `P_early = 3.283 W`, `g_20s = -5.07 dB`
   - `LSM` explicitly computes coil electrical power using the **coupled Thiele-Small current $I(s) = V(s) / Z(s)$**, NOT naive flat $V^2 / R_{dc}$!
3. **Spectral Shape = Pure Broadband Scalar Gain:**
   - Dual-tone (`500 Hz` loud + `2000 Hz`, `8000 Hz` probes on `AID37` ch0): `{'500Hz': -6.2812, '2000Hz': -6.2812, '8000Hz': -6.2812}` dB — **identical to `0.0000 dB` across 4 octaves**.
4. **Channel Linking (`SystemNumber` + `LinkSlowGainsAcrossChannels`):**
   - Default (`LinkSlowGains=1, UnlinkTemp=0`): driving ONLY ch0 (LW) attenuates **all 4 channels equally (`-5.871 dB`)**; driving ONLY ch2 (LT) attenuates **all 4 channels equally (`-11.130 dB`)**.
   - Setting `LinkSlowGains=0` OR `UnlinkTemp=1` separates Left from Right (`ch1, ch3 = 0.0 dB`), **while keeping LW + LT (`ch0, ch2`, both `SystemNumber = 0`) strictly linked (`-5.871 dB`)** so tweeter/woofer balance never skews!
5. **Control Law Parameter Roles (`01b_thermal_law.json`):**
   - `TemperatureSoftLimit` (`120 °C`) sets onset (`100 °C` moved onset `3.03 s → 1.96 s`).
   - `TemperatureHardLimit` (`135 °C`) sets steady-state ceiling (`150 °C` reduced steady cut `-2.95 → -2.34 dB`).
   - `TemperatureHeadroom` (`5 °C`) sets transient knee softness (`HR=0 → -4.00 dB`, `HR=5 → -2.83 dB`, `HR=20 → -2.03 dB` at `t=10 s`, converging to identical `-2.96 dB` steady state).
   - `SlowReleaseTime` (`100 s` on `AID37`, `20 s` on `AID44`) dominates cooldown recovery: after a 5 s silence gap, `AID37` (`100 s`) recovers only `-2.95 → -2.52 dB` (vs `-0.37 dB` at `5 s` and `-0.18 dB` at `1 s`), while `AID44` (`20 s`) recovers completely from `-5.13 dB → 0.00 dB` over a 20 s gap.

---

## 3. Experiments 2 & 3: Mechanical & Power Protection Isolated (`probes/02_mechanical_and_power.py` & `02b`)

### 3.1 `ControlSamplePeak` (`1048580 = 1`)
- **Pilot-Tone Headroom Reservation:** Output peak clamps at **`0.98414`** (`AmplitudeLimit = 1.0`) and **`0.48415`** (`AmplitudeLimit = 0.5`) — an exact additive reservation of **`0.01585 = 10^(-36/20)`** (`PilotToneAmplitude_dB = -36 dB`) even when pilot tone is disabled!
- **Two Modes:**
  - `UseFastPeakSampleControl = 0` (**DEFAULT on both `AID37` & `AID44`**): **Multiband**, unlinked per channel (`1 kHz: -6.26 dB`, `2 kHz: +0.01 dB`, `ch1: 0.0 dB`), `-6.63 ms` lookahead pre-attack, `1.19 ms` 10–90% attack, `37.1 dB/s` release (`FastReleaseTime = 200 ms`).
  - `UseFastPeakSampleControl = 1`: **Broadband** fast limiter (`1 kHz: -5.36 dB`, `2 kHz: -8.35 dB`, `ch1: 0.0 dB`), `-0.13 ms` pre-attack, `0.25 ms` attack, `0.62 ms` `tau` release (`FastPeakSampleReleaseTime = 1 ms`).

### 3.2 `ControlDisplacement` (`1048581 = 1`) — OFF on `AID37`, ON on `AID44`
- **Exact Linear Thiele-Small Match (`R_dc` without `R_par`):** On `AID44` (`Xmax = 0.565 mm`, `0.95 FS`), predicted vs LSM cuts are:
  - `50 Hz`: `-2.05 dB` vs **`-2.03 dB`** | `80 Hz`: `-2.16 dB` vs **`-2.13 dB`** | `120 Hz`: `-2.39 dB` vs **`-2.39 dB`** | `200 Hz`: `-3.14 dB` vs **`-3.10 dB`** (**`0.00–0.04 dB` agreement!**).
  - On `AID37` (`500 Hz`, forced ON): `-4.74 dB` vs **`-4.68 dB`** (`0.06 dB` agreement!).
- **PROVEN MULTIBAND (Dynamic Band-Limited HPF/EQ) & UNLINKED PER CHANNEL:**
  - `AID44` dual-tone (`80 Hz @ 0.95 FS` + quiet probes): **`ch0 = {'80Hz': -2.479, '250Hz': -0.277, '500Hz': -0.021, '1000Hz': +0.002, '4000Hz': 0.000}`**, `ch1 = 0.000 dB`! Only Band 0 (`BandCenter0 = 62 Hz`) is attenuated — vocals and highs are 100% transparent!
- **Ballistics:** `-2.85` to `-7.33 ms` lookahead pre-attack (`Latency = 7.33 ms`), `0.35–2.46 ms` attack, **`tau = 37.9 ms` (`80 Hz`) / `47.5 ms` (`200 Hz`)** (`rel_90_10 = 87–90 ms`, matching `DisplacementReleaseTime = 50 ms`).

### 3.3 `ControlVelocity` (`1048582 = 1`) — ON by Default on BOTH `AID37` & `AID44`
- **PROVEN MULTIBAND & UNLINKED PER CHANNEL:**
  - `AID37` dual-tone (`500 Hz @ -6 dBFS`, `BandCenter0..4 = 160, 400, 600, 900, 2000 Hz`, `VelocityIgnoreLowBand = 1`, `VelocityIgnoreHighBand = 1`): **`ch0 = {'100Hz': +0.15, '250Hz': -1.93, '500Hz': -12.21, '900Hz': 0.00, '1500Hz': 0.00, '4000Hz': 0.00}`**, `ch1 = 0.00 dB`!
  - `AID44` dual-tone (`500 Hz @ -6 dBFS`, `BandCenter2 = 650 Hz`): **`ch0 = {'100Hz': -1.38, '250Hz': -6.11, '500Hz': -12.35, '900Hz': -9.88, '1500Hz': -0.37, '4000Hz': 0.00}`**, `ch1 = 0.00 dB`!
- **Velocity Thresholds:** On `AID44`, `250..1200 Hz` holds output cone velocity tightly to **`0.56–0.58 m/s`** (`VelocityLimit0 = 0.600 m/s`), relaxing slightly (`-12.35 → -12.16 dB`) with `-6 dBFS` `10 kHz` masking energy (`MaskBandMin/Max = 8–12 kHz`). On `AID37`, `250 Hz` holds to `0.203 m/s` (`VelocityLimit2 = 0.2031 m/s`), `1200 Hz` to `0.092 m/s` (`VelocityLimit1 = 0.0971 m/s`), and `520 Hz` caps near `MaxVelocityAttenuation = 11.0 dB` (`-12.37 dB`).
- **Ballistics:** `-6.25 ms` lookahead pre-attack, `2.1–3.2 ms` attack (`AttackTime = 3.33 ms`), `35.2–36.7 dB/s` release (`VelocityReleaseTime = 500 ms`).

### 3.4 `ControlPower` (`1048583 = 1`) — OFF on `AID37`, ON on `AID44`
- **4-Timescale Class-D Boost-Rail Limiter (`PowerTimeScale1..4 = 1 ms, 100 ms, 1 s, 60 s`, `PowerHardLimit1..4 = 100, 10, 2.8154, 2.5 W`):**
  - `AID44` `-12 dBFS` (`0.91 W`): `0.0 dB`.
  - `AID44` `-6 dBFS`: triggers at `1.71 s` (`TimeScale3 = 1 s`), regulates `ModeledAmplifierPower` to **`2.815 W`** (`-0.87 dB` — exact match to `PowerHardLimit3 = 2.8154 W`!).
  - `AID44` `-3 dBFS` & `0 dBFS`: triggers at `0.68 s` / `0.17 s` (`TimeScale2 = 0.1 s`), clamps at **`-3.0 dB`** (`MaxPowerAttenuation = 3.0 dB`).
- **Spectral Shape & Linking:** Pure broadband scalar gain linked across all channels (`ch0: {500Hz: -0.458, 2000Hz: -0.458, 8000Hz: -0.458}`, `ch1: {2000Hz: -0.458}`).

---

## 4. Experiment 4: Closed-Loop V/I Telemetry & Fault Modes (`probes/04_closed_loop_vi.py`)

Coupling `SysID (aufx lsid)` → `prop 6630 (2208 B)` → `LSM (aufx lsm2)` on `AID37` (`results/04_closed_loop_vi.json`):

1. **8-Channel Telemetry Format & Calibration Gate:**
   - Exact layout: **`[V0, I0, V1, I1, V2, I2, V3, I3]`**, scaled by `VoltageSenseCalibrationVoltsPerFullScale = 14.0 V/FS` and `CurrentSenseCalibrationAmperesPerFullScale = 3.75 A/FS` (`VI_pairs` → `-12.07 dB` on hot `R=5.2 Ω`; `IV_pairs` → `0.00 dB`; `VVVV_IIII` → `0.000 W` measured power).
   - **Calibration Gate (`BypassSptsKey`):** Without per-unit factory `spts` calibration (`prop 64009`), `LSM` (`BypassSptsKey = 0`) ignores closed-loop `R_meas` (`0.00 dB` on quiet audio even with `R=5.2 Ω`) and safely stays in open-loop mode. Setting `BypassSptsKey = 1` (`18446=1, 19470=1`) enables closed-loop tracking from the preset's `R_cal = 3.93 Ω @ 65 °C`.
2. **Pilot-Bin `R_dc` Measurement & `T(R)` Thresholds:**
   - `46.88 Hz` tone OR wideband noise in V/I → full `R_dc` tracking (`3.74 Ω → 0.00 dB`, `4.37 Ω → 0.00 dB`, `4.68 Ω (125°C) → -0.98 dB`, `4.85 Ω (139°C) → -12.00 dB`, recovery on `3.74 Ω → -0.06 dB` with `SlowRel=2 s` or `-9.85 dB` with default `SlowRel=100 s`).
   - **Pure `1 kHz` audio ONLY (no `46.88 Hz` energy)** → **`0.00 dB` across all resistances!** Proves `SysID` estimates `R_dc` strictly around `PilotToneDesiredFrequencyHz = 46.88 Hz` (well below `f0 = 521 Hz` to avoid back-EMF error).
   - Enabling `PilotToneEnable = 1` injects a **`-36.61 dBFS` `46.88 Hz` sine** into `LSM`'s audio output (`PilotToneAmplitude_dB = -36 dB`).
   - Fine scan (`4.55 Ω = 114.7 °C → 0.00 dB`, `4.68 Ω = 125.2 °C → -0.98 dB`, `4.70 Ω = 126.8 °C → integrates to -12.07 dB`) proves `LSM` maps `R_meas` directly to `T(R) = 65 + (R/3.93 - 1) / alpha_65` (`alpha_65 = 0.0031722 /°C`) **without subtracting `R_par = 0.246 Ω`** (because `R_cal` includes lead/sense resistance).
3. **Fault-Tolerance Matrix (under `-6 dBFS` `1 kHz` audio for 15 s; fault injected at `t = 3.0 s`):**

| Condition | `g(2.5 s)` | `g(6.0 s)` | `g(14.0 s)` | `HealthBits` | `NaN Out` | Behavior |
|---|---:|---:|---:|---:|:---:|---|
| Open-loop reference (`CL = 0`) | `0.00 dB` | `-2.45 dB` | `-2.79 dB` | `0` | No | Baseline open-loop Foster heating |
| `zero_from_start` (`CL = 1`, no V/I) | `0.00 dB` | **`-2.45 dB`** | **`-2.79 dB`** | `0` | No | Identical to open-loop from `t = 0` |
| `healthy_cold_3.74ohm` | `0.00 dB` | `0.00 dB` | `0.00 dB` | `0` | No | Closed-loop overrides open-loop heating |
| `healthy_hot_5.20ohm` | `-12.08 dB` | `-12.07 dB` | `-12.04 dB` | `0` | No | Immediate thermal clamp (`-12 dB`) |
| `zero_dropout_at_3s` | `0.00 dB` | `0.00 dB` | `-0.26 dB` | `0` | No | Holds 5 s (`NvmTimeBetweenUpdatesBeforeDecay`), then clean open-loop fallback |
| `open_circuit_I0_at_3s` (`Health=1`) | `0.00 dB` | `0.00 dB` | `-0.30 dB` | **`10`** | No | Flags ch0/ch1 health fault + open-loop fallback |
| `short_circuit_V0_at_3s` (`Health=1`) | `0.00 dB` | `0.00 dB` | `-0.30 dB` | **`10`** | No | Flags ch0/ch1 health fault + open-loop fallback |
| `uncorrelated_noise_at_3s` | `0.00 dB` | `0.00 dB` | `-0.30 dB` | `0` | No | Coherence `< 0.99` rejected → clean open-loop fallback |
| `nan_injection_at_3s` | `0.00 dB` | `0.00 dB` | `-0.30 dB` | `0` | **No** | Zero `NaN` propagation → clean open-loop fallback |

---

## 5. Experiment 5: Side-by-Side `macOS LSM` vs `beatdropd` Benchmark (`probes/05` & `05b`)

Full-volume (`mvsc = 1.0`) comparison on 5 loud electronic/bass/hip-hop tracks from `real_corpus/f32_48k/`, a 60-second concatenated bass torture test, and 30-second sustained `250 Hz` / `3 kHz` `-3 dBFS` thermal stress tests (`results/05_lsm_vs_beatdropd.json` & `05b_thermal_stress_compare.json`):

| Track (`mvsc = 1.0`) | macOS `LSM` Overall W/T (dB) | macOS `LSM` Cause (Woofer Bands) | `beatdropd` ORIG (`AID37.json`) W/T | `beatdropd` BANK18 Fixed W/T | Diagnosis |
|---|---|---|---|---|---|
| `17_electronic_techno_1` | **`-0.39 / 0.00`** (`max1s -1.51`) | **100% Velocity** (`400–1k: -1.32 dB`, `40–160: 0.0`) | `0.00 / 0.00` | `0.00 / 0.00` | `beatdropd` misses resonance velocity cut |
| `18_electronic_techno_2` | **`-0.004 / 0.00`** | Velocity `-0.004`, Thermal `0.00` | **`-1.04 / 0.00`** (**`max1s -4.97 dB`!**) | **`0.00 / 0.00`** | **ORIG over-throttled woofers by `5 dB`!** |
| `19_electronic_dub_bass_1` | **`-0.47 / 0.00`** (`max1s -0.99`) | **100% Velocity** (`400–1k: -2.89 dB`, `40–160: 0.0`) | `-0.49 / 0.00` (`max1s -1.61`, broadband!) | `0.00 / 0.00` | ORIG cut sub-bass via false thermal; BANK18 misses `400–1k` velocity cut |
| `20_electronic_dub_bass_2` | **`-0.003 / 0.00`** | Velocity `-0.003`, Thermal `0.00` | **`-0.89 / 0.00`** (**`max1s -2.38 dB`!**) | **`0.00 / 0.00`** | **ORIG over-throttled woofers by `2.4 dB`!** |
| `25_hiphop_beats_1` | **`-0.009 / 0.00`** | Velocity `-0.009`, Thermal `0.00` | **`-0.21 / 0.00`** (**`max1s -2.38 dB`!**) | **`0.00 / 0.00`** | **ORIG over-throttled woofers by `2.4 dB`!** |
| `60s_loud_bass_torture` | **`-0.23 / 0.00`** (`max1s -1.51`) | **100% Velocity** (`400–1k: -1.86 dB`, Thermal `0.00`) | **`-1.28 / 0.00`** (**`max1s -3.89 dB`!**) | **`0.00 / 0.00`** | **ORIG over-throttled woofers broadband by `3.9 dB`!** |
| `sustained_250Hz_m3dB_30s` | **`-3.63 / -0.91`** (`29s: -4.55`) | Velocity (`-1.88`) + Thermal (`6..29s`) | **`-6.48 / 0.00`** (`29s: -7.61`) | **`-3.40 / -1.29`** (`29s: -4.27`) | **BANK18 matches macOS within `0.23 dB`!** |
| `sustained_3000Hz_m3dB_30s` | **`-4.07 / -4.07`** (`29s: -5.26`) | Thermal (all 4ch linked!) | `0.00 / -3.30` (woofers unlinked!) | **`-3.30 / -3.30`** (`29s: -4.42`) | **BANK18 fixes 4ch linking; `0.8 dB` softer due to target temp (`133°C` vs `120°C`)** |

---

## 6. Actionable Recommendations for `beatdropd`

1. **Fix `AID37.json` (and universal compiler) IMMEDIATELY (`config.rs` / config generator):**
   - Always resolve each channel's thermal bank via **`hi = 18 + int(Ch{c}SpeakerType)`** (`param 21504 + c`), NEVER hardcoding bank `20`! On `AID37`, `lw`/`rw` MUST use bank `18` (`r_coil=32.1, tau_coil=4.7, r_magnet=20.0, tau_magnet=66.5, alpha_20c=0.0037004`).
   - Separate **slow/thermal link groups** (`all channels linked` when `LinkSlowGainsAcrossChannels=1`, or per-`SystemNumber` LW+LT / RW+RT when unlinked) from **fast mechanical limiters** (which are **unlinked per channel** in `LSM`!).
   - Also expose per-mechanism enable flags (`control_displacement`, `control_velocity`, `control_power`) and `max_temperature_attenuation_db` (`12 dB`), `slow_release_ms`, and `pilot_headroom` (`0.01585`) from the `.austrip`!
2. **Upgrade `beatdropd/src/thermal.rs`:**
   - Replace naive open-loop `V^2 / r_min_ohms` with **coupled Thiele-Small electrical power** using the same 2nd-order electromechanical biquad already running in `excursion.rs`: compute coil velocity $v(t)$ and current $i(t) = (V(t) - Bl\,v(t)) / (R_{dc} + R_{par})$, then $P_{vc}(t) = i(t)^2 R_{dc}$. This removes the `+18%` `r_min_ohms` bias AND reproduces Apple's `0.52×` back-EMF power drop around `f0`!
   - Support a **configurable thermal release time** (`SlowReleaseTime`, e.g. `10–100 s` or smooth integral recovery) and **closed-loop low-frequency-band impedance estimation** (bandpass/Goertzel around `46.88 Hz` with coherence `> 0.99`, rather than broadband `sum(VI)/sum(I^2)` which is biased upward by back-EMF around `f0 = 521 Hz`!).
   - On closed-loop V/I fault/dropout, mirror Apple's proven safe pattern: reject `NaN`/low-coherence blocks immediately, decay any closed-loop offset cleanly over `~5 s`, and seamlessly continue open-loop Foster integration without muting or glitching.
3. **Upgrade `beatdropd/src/excursion.rs` & `safety.rs` (Multiband Mechanical Protection!):**
   - Add a **cone-velocity predictor** $H_v(s) = s\,H_x(s)$ (1 extra biquad using the exact same TS params!) with per-driver `velocity_limit_m_s` and `max_velocity_attenuation_db` (`11 dB` on `AID37`, `20 dB` on `AID44`) — this is the **#1 mechanical protection actually firing on real music on `AID37`**.
   - **CRITICAL FOR SOUND QUALITY ON `AID44` (MacBook Neo) & `AID37`:** Replace `safety.rs`'s **broadband** excursion/velocity gain multiplier with a **lightweight 2- or 3-band dynamic EQ / Linkwitz-Riley split** (e.g. dynamic HPF below `200 Hz` for displacement on `AID44`, dynamic peaking notch around `f0 = 400–800 Hz` for velocity on `AID37`/`AID44`). Apple's `LSM` never ducks vocals or highs when bass hits `Xmax` or `Vmax`!
   - Add the optional **4-timescale `ControlPower` boost-rail limiter** (`PowerTimeScale1..4`, `PowerHardLimit1..4`, `MaxPowerAttenuation = 3 dB`, broadband + all-channel linked) needed for `AID44` (MacBook Neo), where `ControlPower = 1` is active by default.
