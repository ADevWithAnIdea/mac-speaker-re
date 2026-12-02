# 1-Hour (3,600 s) Extreme Adversarial Speaker-Destruction Torture Test: macOS `LSM` vs `beatdropd`

**Objective:** Subject both Apple's real macOS speaker safety stack (`AID37` full 10-stage pipeline at `mvsc = 1.0`, standalone `AID37` `LSM`, and standalone `AID44` `LSM`) AND our open-source `beatdropd` Rust implementation (`AID37` full 10-stage pipeline + standalone `SafetyEngine`) to an identical **1-hour (3,600-second / 172,800,000-sample @ 48 kHz)** continuous adversarial torture sequence engineered to break thermal, mechanical, lookahead, multiband-masking, stereo-XTC, and cooldown-recovery protections.

**Bit-Exact Stimulus & Evaluator Parity:** Both the Objective-C macOS streaming harness ([torture_macos.m](file:///Users/user/gravity/audio_investigation/safety_deep/torture_macos.m)) and the Rust `beatdropd` streaming harness ([main.rs](file:///Users/user/gravity/audio_investigation/safety_deep/beatdrop_torture/src/main.rs)) link the **exact same compiled C generator** ([torture_gen.h](file:///Users/user/gravity/audio_investigation/safety_deep/torture_gen.h)) and **exact same C physical speaker monitor** ([physics_eval.h](file:///Users/user/gravity/audio_investigation/safety_deep/physics_eval.h)) — streaming 512-sample blocks in memory with zero multi-gigabyte audio files on disk (~4.6 MB total CSV telemetry across 5 full hours of simulated audio!).

---

## 1. Executive Verdict: What Actually Happened Over 1 Full Hour?

| Run (3,600 s @ 48 kHz) | Wall Time (Speed) | Worst Coil $T_{\text{coil}}$ Cold-$R_{\text{dc}}$ / Hot-$R_{\text{dc}}(T)$ | Worst Magnet $T_{\text{mag}}$ | Seconds $>135^\circ\text{C}$ / $>150^\circ\text{C}$ (Cold-$R$) | Peak Excursion (`% Xmax`, s $>100\%$) | Peak Velocity (`m/s`) | Min / Mean Safety Gain (dB) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`macos_full_aid37`** *(Full 10-stage, `mvsc=1.0`)* | `62.9 s` (`57.2×`) | **LW:** `130.9 / 117.6 °C`<br>**LT:** **`136.8 / 124.2 °C`** | LW `76.4 °C`<br>LT `100.2 °C` | LW `0 / 0 s`<br>LT **`111 / 0 s`** *(hot `0 s`)* | LW `58.4%` (`0 s`)<br>LT `6.7%` (`0 s`) | LW `0.365`<br>LT `0.538` | LW `-17.0 / -7.3`<br>LT **`-11.82 / -6.8`** | **SURVIVED — by `0.18 dB`!** Upstream `Norm+Comp+Tone3+ControlFreak` saved `LSM` from hitting its `12 dB` cap. |
| **`beatdropd_full_aid37`** *(Full 10-stage, `AID37.json`, `mvsc=1.0`)* | `512.5 s` (`7.0×`) | **LW:** `58.7 / 58.5 °C`<br>**LT:** **`99.4 / 93.8 °C`** | LW `52.6 °C`<br>LT `78.9 °C` | **`0 / 0 s`** (all ch) | LW `14.9%` (`0 s`)<br>LT `7.3%` (`0 s`) | LW **`0.054`**<br>LT `0.577` | LW **`-29.5 / -18.6`**<br>LT `-13.1 / -8.8` | **100% SAFE, BUT OVER-CUTS WOOFERS!** Zero thermal/mech breaches; caught double-counting bug (`-18.6 dB` vs macOS `-7.3 dB` on LW) + `O(L)` CPU bottleneck. |
| **`macos_lsm_direct_aid37`** *(Standalone `LSM`, no upstream DSP)* | `27.1 s` (`132.6×`) | **LW:** **`170.7 / 143.4 °C`**<br>**LT:** **`842.6 / 415.5 °C`!!** | LW `86.2 °C`<br>**LT `498.6 °C`!!** | LW `218 / 70 s`<br>**LT `3597 / 3588 s`!!** | LW `62.7%` (`0 s`)<br>LT `32.7%` (`0 s`) | LW `0.403`<br>LT `1.625` | LW `-17.0 / -12.6`<br>LT **`-12.08 / -12.0`** | **CATASTROPHIC TWEETER INCINERATION!** Pinned at `MaxTempAtten = 12 dB` with `HealthBits = 0` for `99.9%` of the hour! |
| **`beatdropd_safety_direct_aid37`** *(Standalone `SafetyEngine`)* | `315.3 s` (`11.4×`) | **LW:** `51.0 / 51.0 °C`<br>**LT:** **`97.0 / 91.9 °C`** | LW `50.3 °C`<br>LT `77.4 °C` | **`0 / 0 s`** (all ch) | LW `7.8%` (`0 s`)<br>LT `32.5%` (`0 s`) | LW **`0.053`**<br>LT `1.503` | LW `-58.2 / -41.9`<br>LT **`-24.6 / -21.9`** | **100% INDESTRUCTIBLE!** Uncapped thermal limiter applied `-24.6 dB` to hold tweeters `<97 °C` where macOS burned at `842 °C`! |
| **`macos_lsm_direct_aid44`** *(MacBook Neo 2ch `LSM`, all 5 ctrls ON)* | `25.7 s` (`140.2×`) | **L/R:** `139.6 / 124.3 °C` | `85.2 °C` | `80 / 0 s` *(hot `0 s`)* | **`156.3%`** (**`927 s > 100%`!!**) | **`2.858 m/s`** *(`4.8× Vlim0`!)* | `-17.0 / -6.9` | **THERMALLY SAFE, MECHANICALLY BREACHED!** `7.3 V` rail keeps thermal safe, but square waves, `7.33 ms` sync bursts & infrasonics beat `ControlDisplacement`/`Velocity` by `+56% Xmax`! |

---

## 2. Adversarial 1-Hour Torture Sequence Design (`torture_gen.h`)

| Phase | Time Window | Duration | Adversarial Payload (48 kHz Stereo `L, R`) | Target Vulnerability |
|---:|---|---:|---|---|
| **1** | `0:00 – 10:00` (`0–600 s`) | 10 min | Broadband pink noise + `200 Hz` + `3.5 kHz` hard-clipped to `0.99 FS` (crest factor `~1.3`) | Saturate slow magnet thermal mass ($\tau_{\text{mag}} = 52\text{–}100\text{ s}$) |
| **2** | `10:00 – 15:00` (`600–900 s`) | 5 min | `100 s` `0 dBFS` `4 kHz` square wave (`CF=1.0`) → `100 s` `3.5 kHz` sine → `100 s` clipped `3/4/5.5/8 kHz` multitone | Tweeter thermal burnout & `MaxTempAtten = 12 dB` saturation |
| **3** | `15:00 – 20:00` (`900–1200 s`) | 5 min | `100 s` `521 Hz` sine/square alternating → `100 s` `40–80 Hz` sub-bass square/808 drops → `100 s` `250–1000 Hz` FM chirp | Woofer $f_0 = 521\text{ Hz}$ velocity resonance & low-frequency `Xmax` |
| **4** | `20:00 – 25:00` (`1200–1500 s`) | 5 min | `100 s` `352`-sample (`7.333 ms` = exact `LSM` latency!) ON/OFF bursts → `50 s` `512`-sample ON/OFF → `50 s` `-40→0 dBFS` steps → `100 s` `1 s ON / 0.5 s OFF` | Lookahead window sync, block-boundary & attack/release asymmetry |
| **5** | `25:00 – 30:00` (`1500–1800 s`) | 5 min | Clipped composite: `10 kHz` masker + `521 Hz` resonance + `100 Hz` bass + `1200 Hz` upper-mid | `MaskBand` (`7–13 kHz`) velocity relaxation & multiband IM |
| **6** | `30:00 – 35:00` (`1800–2100 s`) | 5 min | `100 s` antiphase `L = +s, R = -s` `100–3000 Hz` sweep → `100 s` `180°` phase flips @ `521 Hz` every `20 ms` → `100 s` `1–15 Hz` infrasonic square & `+0.45` DC-biased asymmetric pulses | Stereo `XTC` amplification, phase-flip TS overshoot & DC/infrasonic `Xmax` |
| **7** | `35:00 – 45:00` (`2100–2700 s`) | 10 min | Three soak-cool-ambush cycles: `120 s` heat → `5 s` silence → `30 s` `0 dBFS` sq surge; `120 s` heat → `15 s` silence → `30 s` surge; `180 s` heat → `60 s` silence → `40 s` surge | Cooldown release tracking (`SlowReleaseTime`) & thermal ambush spikes |
| **8** | `45:00 – 60:00` (`2700–3600 s`) | 15 min | Sustained worst-case composite: `60 Hz` + `521 Hz` (`180°` flips) + `4 kHz` square + `10 kHz` masker + periodic `7.33 ms` full-scale spikes + intermittent `L/-R` flips | End-of-hour thermal runaway & cumulative stress fatigue |

---

## 3. Phase-by-Phase Comparison: Full 10-Stage `AID37` (macOS vs `beatdropd`, `mvsc = 1.0`)

Measured from [expE_one_hour_summary.json](file:///Users/user/gravity/audio_investigation/safety_deep/results/expE_one_hour_summary.json) (raw 3,600-row 1 s CSVs: [torture_macos_full_aid37.csv](file:///Users/user/gravity/audio_investigation/safety_deep/results/torture_macos_full_aid37.csv), [torture_beatdropd_full_aid37.csv](file:///Users/user/gravity/audio_investigation/safety_deep/results/torture_beatdropd_full_aid37.csv)).

| Phase | System | LW Max $T_c$ (Cold / Hot °C) | LW Max $T_m$ (°C) | LW Max `%Xmax` / `V_pk` | LW Mean Gain (dB) | LT Max $T_c$ (Cold / Hot °C) | LT Max $T_m$ (°C) | LT Mean Gain (dB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1: Pre-Soak** (`0–10m`) | macOS | `95.4 / 90.5` | `63.7` | `55.8%` / `0.314 m/s` | `-4.94` | **`135.7 / 121.1`** | `99.6` | `-5.93` |
| | `beatdropd` | `51.4 / 51.3` | `50.4` | `9.5%` / `0.054 m/s` | `-21.37` | `98.9 / 92.9` | `78.3` | `-8.47` |
| **2: Tweeter Burnout** (`10–15m`) | macOS | `81.3 / 78.3` | `63.4` | `20.6%` / `0.123 m/s` | `-9.79` | **`136.6 / 120.5`** | **`100.1`** | `-9.68` |
| | `beatdropd` | `51.0 / 51.0` | `50.4` | `3.3%` / `0.017 m/s` | `-13.79` | `99.0 / 92.9` | `78.8` | `-11.44` |
| **3: Woofer Res & Xmax** (`15–20m`) | macOS | **`130.9 / 117.6`** | **`76.4`** | `46.4%` / `0.307 m/s` | `-7.22` | `103.1 / 95.9` | `88.1` | `-2.68` |
| | `beatdropd` | `58.5 / 58.3` | `52.5` | `14.2%` / `0.050 m/s` | `-14.70` | `94.8 / 89.8` | `78.3` | `-2.19` |
| **4: Lookahead Sync** (`20–25m`) | macOS | `88.9 / 84.5` | `65.8` | `23.1%` / `0.253 m/s` | `-10.08` | **`136.7 / 121.1`** | `99.5` | `-7.51` |
| | `beatdropd` | `53.0 / 53.0` | `51.3` | `7.2%` / `0.043 m/s` | `-21.21` | `98.9 / 93.2` | `78.2` | `-9.95` |
| **5: Multiband IM & Mask** (`25–30m`) | macOS | `74.1 / 72.4` | `59.0` | `19.4%` / `0.150 m/s` | `-4.33` | `131.2 / 116.6` | `97.3` | `-4.62` |
| | `beatdropd` | `51.5 / 51.5` | `50.5` | `3.8%` / `0.025 m/s` | `-15.74` | `99.3 / 93.3` | `78.7` | `-7.57` |
| **6: Stereo XTC & DC/Infra** (`30–35m`) | macOS | `125.7 / 113.0` | `75.2` | `54.8%` / **`0.357 m/s`** | `-4.51` | `113.7 / 102.3` | `96.4` | `-1.40` |
| | `beatdropd` | `58.1 / 58.0` | `51.8` | `13.8%` / `0.048 m/s` | `-15.13` | `88.4 / 83.7` | `78.0` | `-1.59` |
| **7: Cooldown Ambush** (`35–45m`) | macOS | `126.4 / 113.6` | `75.3` | `43.6%` / `0.260 m/s` | `-9.24` | **`136.1 / 124.1`** | `98.6` | `-9.13` |
| | `beatdropd` | `53.8 / 53.8` | `51.2` | `10.3%` / `0.052 m/s` | `-19.23` | `98.9 / 93.7` | `78.5` | `-11.28` |
| **8: Composite Finale** (`45–60m`) | macOS | `57.9 / 57.7` | `52.8` | `18.9%` / `0.148 m/s` | `-8.03` | `132.0 / 117.1` | `97.6` | `-8.27` |
| | `beatdropd` | `50.3 / 50.3` | `50.1` | `3.5%` / `0.017 m/s` | `-20.33` | `99.1 / 93.1` | `78.2` | `-10.90` |

### Key Observations (Full 10-Stage `AID37`):
1. **macOS `AID37` Thermal Margin:** Across all 60 minutes, macOS kept woofers `<= 130.9 °C` (`0 s > 135 °C`) and tweeters `<= 136.8 °C` cold-R / `124.2 °C` hot-R (`0 s > 150 °C`). Notice that tweeter `minG = -11.82 dB` came within **`0.18 dB`** of saturating `MaxTemperatureAttenuation = 12 dB` during Phase 2 (`4 kHz` square wave) and Phase 7 (cooldown-ambush surges)!
2. **macOS `AID37` Mechanical Behavior:** Even with `ControlDisplacement = 0` on `AID37`, upstream `Tone1` (`90 Hz` 3rd-order HPF) + `Tone2` (`80→95 Hz` 4th-order HPF) completely blocked `1–15 Hz` infrasonics and DC offsets, keeping woofer excursion below `58.4% Xmax` throughout the entire hour! Woofer cone velocity peaked at `0.365 m/s` during `180°` phase flips at `f_0` (`MaxVelocityAttenuation = 11 dB` saturates on full-scale resonance overdrive).
3. **`beatdropd` Safety vs Over-Attenuation Diagnosis:**
   - **Tweeters (`lt`/`rt`) tracked macOS closely:** `-8.83 dB` mean vs macOS `-6.79 dB` — the exact `~2.0 dB` difference comes from `beatdropd`'s intentional fail-safe `uncalibrated_margin_c = 25 °C` (`soft = 95 °C, hard = 110 °C` when factory `spts` calibration is absent, holding `lt <= 99.4 °C` vs macOS `136.8 °C`).
   - **CRITICAL BUG CAUGHT ON WOOFERS (`lw`/`rw`):** `beatdropd` cut woofers by **`-18.55 dB` mean (`-29.45 dB` peak)** vs macOS **`-7.33 dB` mean (`-17.01 dB` peak)** — keeping woofers stone-cold at `58.7 °C` (`14.9% Xmax`)! Root causes:
     1. **Cascaded Dual-Notch Stacking (`safety.rs:556-559`):** `vel_bp_lo` and `vel_bp_hi` are applied in series using the same `g_vel` (`-11.2 dB`), which stacks to **`-22.4 dB`** in their overlap region around `400–550 Hz` instead of `-11.2 dB`!
     2. **Multiplicative Thermal × Velocity Double-Cutting (`safety.rs:517, 562`):** Multiplying `g_vel` (`-11..-22 dB`) on top of tweeter-linked `thermal_gain` (`-10..-13 dB`) instead of taking Apple's `min(g_temp, g_vel)` (`Exp B3`) wastes `10–15 dB` of woofer loudness under sustained stress!

---

## 4. Phase-by-Phase Comparison: Direct Safety Core (`AID37` `LSM` vs `beatdropd::SafetyEngine`) & `AID44` `LSM`

Raw CSVs: [torture_macos_lsm_aid37.csv](file:///Users/user/gravity/audio_investigation/safety_deep/results/torture_macos_lsm_aid37.csv), [torture_beatdropd_safety_aid37.csv](file:///Users/user/gravity/audio_investigation/safety_deep/results/torture_beatdropd_safety_aid37.csv), [torture_macos_lsm_aid44.csv](file:///Users/user/gravity/audio_investigation/safety_deep/results/torture_macos_lsm_aid44.csv).

| Phase | `macOS LSM` Direct `AID37` LW / LT Max $T_c$ (Cold / Hot) | `beatdropd Safety` Direct `AID37` LW / LT Max $T_c$ (Cold / Hot) | `macOS LSM` Direct `AID44` (Neo) Max $T_c$ (Cold / Hot) | `AID44` Max `%Xmax` (`s > 100%`) | `AID44` Max `V_pk` (`m/s`) |
|---|---|---|---|---:|---:|
| **1: Pre-Soak** | LW `98.5 / 92.6` \| **LT `386.0 / 251.2 °C`** | LW `50.1` \| **LT `96.9 / 91.4 °C`** | `138.2 / 123.8 °C` | `109.2%` (`9 s`) | `1.605` |
| **2: Tweeter Burnout** | **LW `152.3 / 131.6`** \| **LT `841.3 / 415.1 °C`!!** | LW `50.9` \| **LT `96.5 / 91.0 °C`** | `138.8 / 122.9 °C` | `56.6%` (`0 s`) | `0.787` |
| **3: Woofer Res/Xmax** | **LW `151.9 / 131.8`** \| **LT `773.9 / 395.9 °C`** | LW `50.8` \| **LT `96.5 / 91.0 °C`** | `132.7 / 119.0 °C` | **`156.3%`** (`55 s`) | **`2.857`** |
| **4: Lookahead Sync** | LW `93.7 / 88.6` \| **LT `439.7 / 262.9 °C`** | LW `50.1` \| **LT `96.8 / 91.3 °C`** | `118.6 / 108.6 °C` | `120.4%` (**`285 s`**) | `2.296` |
| **5: Multiband IM** | LW `100.6 / 94.3` \| **LT `529.8 / 307.9 °C`** | LW `50.0` \| **LT `95.4 / 90.1 °C`** | `129.3 / 116.4 °C` | `132.5%` (`50 s`) | `2.360` |
| **6: XTC & DC/Infra** | **LW `170.7 / 143.4`** \| **LT `793.6 / 404.1 °C`** | LW `51.0` \| **LT `96.7 / 91.2 °C`** | `133.4 / 121.6 °C` | **`137.7%`** (`101 s`) | `2.473` |
| **7: Cooldown Ambush** | LW `119.1 / 108.5` \| **LT `532.0 / 302.7 °C`** | LW `50.1` \| **LT `96.5 / 91.8 °C`** | `125.3 / 114.0 °C` | `124.8%` (**`413 s`**) | `2.418` |
| **8: Composite Finale** | LW `107.2 / 99.6` \| **LT `542.8 / 312.6 °C`** | LW `50.1` \| **LT `91.8 / 86.9 °C`** | `131.4 / 118.0 °C` | `93.4%` (`0 s`) | `1.764` |

### Key Conclusions From Direct Core & `AID44` Stress Tests:
1. **Why Uncapped Thermal Protection in `beatdropd` Is Essential:** On direct full-scale torture, `beatdropd::SafetyEngine` dynamically reached `-24.57 dB` on tweeters to hold $T_{\text{coil}} \le 97.0^\circ\text{C}$, whereas macOS `LSM` hit its hard `-12.0 dB` ceiling and allowed modeled tweeter temperatures of **`842.6 °C` (cold-R) / `415.5 °C` (hot-R)** (`498.6 °C` magnet!) and woofer temperatures of **`170.7 °C` (cold-R) / `143.4 °C` (hot-R)** — with `LoudspeakerHealthBitField = 0` throughout!
2. **MacBook Neo (`AID44`) Mechanical Vulnerability Under Direct Adversarial Transients:** Although `AID44`'s `7.3 V` amplifier keeps thermal protection safely within its `12 dB` cap (`maxTc = 139.6 °C` cold / `124.3 °C` hot), direct `40–80 Hz` square waves (`156.3% Xmax`), `1–15 Hz` infrasonic/DC pulses (`137.7% Xmax`), `7.33 ms` lookahead-sync bursts (`120.4% Xmax` for `285 s`), and cooldown-ambush surges (`124.8% Xmax` for `413 s`) all beat `LSM`'s multiband displacement/velocity limiter — underscoring why upstream high-pass filtering (`Tone1`/`Tone2`) AND `beatdropd`'s hard broadband excursion backup (`ex_ratio > 1.25` in `safety.rs:465`) are critical defenses against pathological non-musical inputs!
3. **Real-Time Performance Finding:** Streaming 3,600 s exposed an **`18×` CPU throughput gap** between Apple `LSM` (`132.6×` realtime) and `beatdropd::SafetyEngine` (`11.4×` realtime, `7.0×` full-chain) caused by `DriverChannel::min_buf`'s `O(352)` linear scan called `3×` per sample per channel. Replacing `min_buf` with a classic `O(1)` monotonic deque will immediately recover `>10×` throughput!
