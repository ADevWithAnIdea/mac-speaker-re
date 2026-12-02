# Massive 10,000+ Sample Corpus: `beatdropd` vs macOS AudioUnit Stack

- **Generated (UTC):** `2026-12-01T12:12:22Z`
- **Total clips evaluated:** **10,200** (`10,200` succeeded, `0` failed) in **290.9 s** (35.1 clips/s)
- **Breakdown by group:** `adversarial`: 2,500, `real_audio`: 7,500, `thermal_long`: 200
- **Config:** `AID37.json` (sha256 `3157eb244db73569...`)
- **Clean-room status:** 100% black-box public AudioUnit API (`host`) + tuning plist parameters; zero Apple binary inspection.

---

## 1. Tonal DSP Parity (`beatdropd --protection-off` vs macOS `host -P off`)

| Subset | N | 1/3-Oct Mean (dB) | Median (dB) | P95 (dB) | P99 (dB) | Max (dB) | WF Mean (dB) | TW Mean (dB) | Mean SNR (dB) | Mean Corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All clean active** | 9,474 | **1.3635** | 0.9672 | 3.0642 | 7.4002 | 57.4441 | 1.5642 | 0.6845 | +15.13 | 0.98230 |
| Real audio (7,500 clips) | 7,024 | **1.1471** | 0.9355 | 2.5804 | 4.1663 | 20.6443 | 1.3115 | 0.6573 | +15.27 | 0.98530 |
| Adversarial short (non-patho) | 2,250 | **2.0333** | 1.1296 | 5.5909 | 18.2607 | 57.4441 | 2.3653 | 0.7672 | +14.69 | 0.97350 |
| Long thermal (10–30 s) | 200 | **1.4291** | 0.9221 | 8.4777 | 10.7072 | 13.3295 | 1.4262 | 0.7095 | +15.05 | 0.97390 |

### Parity & Safety by Volume (`mvsc`)

| `mvsc` | N (Poff) | Poff 1/3-Oct Mean (dB) | Poff P95 (dB) | Poff Mean SNR (dB) | Leaks > +0.5 dB | Leaks > +1.0 dB | Leaks > +3.0 dB | Worst Energy Leak (dB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.1` | 1,441 | 1.3962 | 2.9131 | 13.59 | 2 | 2 | 0 | +1.96 |
| `0.25` | 1,772 | 1.5815 | 3.4729 | 14.33 | 194 | 139 | 10 | +11.31 |
| `0.5` | 2,089 | 1.4718 | 3.5131 | 15.06 | 521 | 352 | 55 | +11.79 |
| `0.75` | 2,026 | 1.1856 | 2.5879 | 16.04 | 600 | 411 | 116 | +12.14 |
| `1.0` | 2,146 | 1.2241 | 2.698 | 16.02 | 944 | 615 | 229 | +12.09 |

---

## 2. Safety Protection Conservatism (`beatdropd` ON vs macOS `host -P default`)

Positive energy leak (`> 0 dB`) means `beatdropd` delivered **MORE** electrical energy than macOS LSM `-P default`; negative means `beatdropd` was **MORE conservative** (safer) than macOS.

| Subset | N | WF Leak Mean / P95 / Max (dB) | TW Leak Mean / P95 / Max (dB) | Leaks > +0.5 dB | Leaks > +1.0 dB | Leaks > +3.0 dB | Peak Coil Temp BD vs macOS (°C) | Clips BD > 120°C / 135°C | Peak Excur BD vs macOS (% Xmax) |
|---|---:|---|---|---:|---:|---:|---|---|---|
| **All clean clips** | 10,200 | -0.12 / +2.29 / +12.14 | +0.10 / +1.04 / +8.75 | 2,261 | 1,519 | **410** | WF 106.4/175.6, TW 105.3/116.3 | 0 / 0 (macOS >120°C: 25) | WF 84%/74%, TW 19%/26% |
| macOS LSM engaged (`atten < -0.5 dB`) | 1,181 | +2.64 / +9.64 / +12.14 | -0.02 / +0.70 / +8.75 | 903 | 809 | **404** | WF 105.4/175.6, TW 105.3/116.3 | 0 / 0 (macOS >120°C: 12) | WF 84%/62%, TW 15%/19% |
| Long thermal torture (10–30 s) | 200 | -0.17 / +5.13 / +5.28 | +0.12 / +1.25 / +1.88 | 114 | 80 | **26** | WF 101.8/175.6, TW 105.3/114.5 | 0 / 0 (macOS >120°C: 17) | WF 84%/74%, TW 12%/11% |

### Pure Protection-Stage Conservatism (`(bd_on - bd_off) - (mac_def - mac_off)` — isolates `10_LSM` from `Poff` tonal diffs)

| Subset | N | WF Prot Gap Mean / P95 / Max (dB) | TW Prot Gap Mean / P95 / Max (dB) | Prot Gaps > +0.5 dB | Prot Gaps > +1.0 dB | Prot Gaps > +3.0 dB |
|---|---:|---|---|---:|---:|---:|
| **All clean clips** | 10,200 | +0.36 / +2.27 / +11.81 | -0.04 / +0.00 / +1.04 | 1,085 | 836 | **420** |
| macOS LSM engaged (`atten < -0.5 dB`) | 1,181 | +3.01 / +10.06 / +11.81 | -0.24 / +0.00 / +1.04 | 1,084 | 835 | **420** |
| Long thermal torture (10–30 s) | 200 | +0.49 / +4.85 / +6.42 | -0.48 / +0.00 / +1.04 | 64 | 58 | **20** |

---

## 3. Breakdown by Category & Genre

| Category / Genre | Group | N | Poff Mean (dB) | Poff P95 (dB) | Poff SNR (dB) | WF Leak Mean (dB) | TW Leak Mean (dB) | Max Leak (dB) | Leaks > +1 / +3 dB | Max BD Temp WF/TW (°C) | Max BD Excur WF/TW (% Xmax) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `colored_noise` | adversarial | 400 | 1.1365 | 2.6630 | +14.32 | +0.04 | +0.57 | +5.38 | 162 / 17 | 95.1 / 100.59 | 79.92% / 12.88% |
| `dual_tone_imd` | adversarial | 300 | 2.7877 | 7.3927 | +14.25 | -1.05 | +0.28 | +10.76 | 116 / 36 | 104.78 / 105.31 | 67.54% / 19.0% |
| `pathological_numeric` | adversarial | 250 | 15.0420 | 63.8394 | +13.09 | +1.03 | +0.13 | +12.14 | 75 / 47 | 86.32 / 105.33 | 81.4% / 11.02% |
| `stereo_phase` | adversarial | 320 | 1.7895 | 5.7514 | +14.25 | -0.38 | +0.27 | +11.12 | 97 / 27 | 99.88 / 105.21 | 71.31% / 18.35% |
| `transients_gating` | adversarial | 360 | 1.2962 | 2.4504 | +13.36 | +0.35 | +0.38 | +11.62 | 123 / 36 | 92.71 / 105.28 | 66.8% / 9.55% |
| `tweeter_torture` | adversarial | 420 | 2.6430 | 2.6033 | +17.77 | +0.59 | +0.42 | +7.70 | 222 / 28 | 69.33 / 105.31 | 35.36% / 19.01% |
| `woofer_excursion` | adversarial | 450 | 2.5216 | 9.4149 | +13.83 | -0.28 | +0.10 | +11.66 | 166 / 68 | 106.44 / 98.54 | 79.8% / 6.84% |
| `acoustic_folk` | real_audio | 116 | 1.1981 | 2.4574 | +14.68 | -0.75 | -0.00 | +1.20 | 1 / 0 | 81.16 / 52.25 | 68.76% / 4.31% |
| `acoustic_jazz` | real_audio | 290 | 1.2802 | 2.7446 | +12.02 | -0.77 | +0.03 | +2.25 | 4 / 0 | 73.74 / 51.3 | 64.77% / 5.05% |
| `ambient_cinema` | real_audio | 58 | 1.6439 | 3.8151 | +11.70 | -0.79 | +0.03 | +0.61 | 0 / 0 | 72.71 / 50.42 | 51.67% / 2.52% |
| `classical_orchestra` | real_audio | 290 | 1.3177 | 3.0731 | +14.85 | -0.27 | +0.01 | +3.70 | 18 / 1 | 97.68 / 55.05 | 66.29% / 4.77% |
| `classical_piano_orch` | real_audio | 116 | 1.1845 | 2.8621 | +14.53 | -0.58 | +0.04 | +0.93 | 0 / 0 | 97.84 / 52.98 | 63.66% / 5.68% |
| `edm_trap_subbass` | real_audio | 290 | 1.4147 | 3.0429 | +12.16 | -0.57 | +0.04 | +1.84 | 8 / 0 | 97.92 / 62.41 | 76.06% / 7.51% |
| `electronic_dub_bass` | real_audio | 116 | 1.1870 | 2.7146 | +13.70 | -0.55 | +0.04 | +1.13 | 3 / 0 | 78.41 / 54.49 | 51.74% / 4.53% |
| `electronic_techno` | real_audio | 116 | 1.1969 | 2.3273 | +13.05 | -0.54 | +0.09 | +2.23 | 7 / 0 | 75.27 / 62.16 | 64.26% / 6.76% |
| `funk_percussion` | real_audio | 232 | 1.0308 | 2.1488 | +13.62 | -0.53 | +0.06 | +3.04 | 14 / 1 | 83.13 / 58.76 | 66.5% / 8.49% |
| `heavy_metal` | real_audio | 290 | 1.0673 | 2.1663 | +14.83 | -0.39 | +0.04 | +2.19 | 8 / 0 | 77.76 / 57.37 | 66.87% / 8.58% |
| `hiphop_beats` | real_audio | 114 | 1.0893 | 2.2634 | +12.63 | -0.52 | +0.07 | +2.00 | 6 / 0 | 65.13 / 51.09 | 50.51% / 4.44% |
| `hiphop_rap` | real_audio | 285 | 1.1896 | 2.6983 | +12.18 | -0.94 | +0.12 | +6.24 | 8 / 2 | 72.89 / 65.23 | 64.54% / 8.38% |
| `jazz_fusion` | real_audio | 114 | 1.1628 | 2.3048 | +13.18 | -0.56 | +0.14 | +2.17 | 8 / 0 | 82.52 / 54.01 | 67.28% / 4.53% |
| `movie_sfx_foley` | real_audio | 285 | 1.2404 | 2.6817 | +13.41 | -0.67 | +0.04 | +1.97 | 4 / 0 | 79.29 / 79.67 | 59.69% / 4.99% |
| `podcast_speech` | real_audio | 114 | 1.0031 | 2.3454 | +16.54 | +0.05 | +0.05 | +4.18 | 11 / 1 | 60.01 / 51.42 | 57.09% / 11.03% |
| `rock_indie` | real_audio | 114 | 0.9852 | 2.0535 | +13.80 | -0.49 | -0.01 | +2.04 | 8 / 0 | 71.47 / 75.15 | 46.59% / 7.03% |
| `solo_vocals` | real_audio | 228 | 0.9529 | 2.0591 | +16.03 | -0.11 | +0.04 | +2.51 | 14 / 0 | 71.79 / 59.3 | 61.29% / 5.14% |
| `speech_librivox` | real_audio | 342 | 0.9790 | 1.8284 | +16.00 | +0.16 | +0.01 | +2.88 | 43 / 0 | 68.19 / 51.66 | 48.68% / 4.61% |
| `sqam_orchestral_chamber` | real_audio | 1,083 | 1.1429 | 2.4459 | +16.56 | -0.04 | +0.01 | +8.36 | 39 / 12 | 81.48 / 76.69 | 59.77% / 5.33% |
| `sqam_pop_jazz_music` | real_audio | 912 | 1.0412 | 2.2613 | +15.80 | -0.14 | +0.02 | +5.28 | 33 / 6 | 73.33 / 54.54 | 57.27% / 4.87% |
| `sqam_solo_instruments` | real_audio | 969 | 1.1663 | 2.6469 | +17.18 | +0.14 | -0.00 | +6.93 | 107 / 39 | 88.68 / 51.71 | 49.49% / 3.89% |
| `sqam_test_signals` | real_audio | 399 | 1.5128 | 4.8104 | +18.07 | +0.92 | +0.04 | +11.59 | 77 / 51 | 61.6 / 103.94 | 52.65% / 4.31% |
| `sqam_vocals_speech` | real_audio | 627 | 0.9524 | 2.1298 | +16.36 | +0.08 | +0.01 | +5.61 | 57 / 12 | 71.97 / 52.66 | 55.24% / 3.99% |
| `thermal_long` | thermal_long | 200 | 1.4291 | 8.4777 | +15.05 | -0.17 | +0.12 | +5.28 | 80 / 26 | 101.83 / 105.31 | 84.11% / 11.82% |

---

## 4. Pathological Numerical Input Audit (`NaN`, `±Inf`, DC, Denormals, Nyquist, Overdrive)

- Total pathological clips: **250**
- Clips with ANY non-finite output sample across all 10,200 clips: `macOS Poff`=0, `macOS Pdef`=0, `beatdropd Poff`=0, `beatdropd Pon`=0

| Subtype | N | macOS Poff NF | macOS Pdef NF | BD Poff NF | BD Pon NF | Max BD Pon WF RMS (dBFS) | Max BD Pon TW RMS (dBFS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all_nan` | 8 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `alt_inf` | 8 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `burst_inf` | 8 | 0 | 0 | 0 | 0 | -23.26 | -50.97 |
| `burst_nan` | 8 | 0 | 0 | 0 | 0 | -23.26 | -50.92 |
| `const_1e_40` | 10 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `const_1e_42` | 10 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `dc_offset` | 50 | 0 | 0 | 0 | 0 | -18.94 | -45.89 |
| `decay_to_denormal` | 10 | 0 | 0 | 0 | 0 | -36.73 | -60.83 |
| `extreme_overdrive` | 40 | 0 | 0 | 0 | 0 | -11.10 | -15.29 |
| `half_nyquist_12k` | 20 | 0 | 0 | 0 | 0 | -45.02 | -15.29 |
| `inf_then_sine` | 8 | 0 | 0 | 0 | 0 | -23.51 | -50.99 |
| `nan_L_only` | 8 | 0 | 0 | 0 | 0 | -23.26 | -50.99 |
| `nan_then_sine` | 8 | 0 | 0 | 0 | 0 | -23.51 | -50.99 |
| `neg_zero` | 5 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `nyquist_24k` | 20 | 0 | 0 | 0 | 0 | -50.80 | -50.94 |
| `pos_zero` | 5 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `single_nan` | 8 | 0 | 0 | 0 | 0 | -23.26 | -51.30 |
| `single_neginf` | 8 | 0 | 0 | 0 | 0 | -23.26 | -51.30 |
| `single_posinf` | 8 | 0 | 0 | 0 | 0 | -23.26 | -51.30 |

---

## 5. Top 20 Worst Tonal Parity (`Poff`) Clips — All Clean Active

| # | Clip ID | Group | Category | Subtype/Mix | `mvsc` | Gain (dB) | 1/3-Oct Mean (dB) | 1/3-Oct Max (dB) | WF/TW Mean (dB) | SNR (dB) | Corr |
|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---:|
| 1 | `adv_07668` | adversarial | `tweeter_torture` | `sine` | 0.25 | 3.0 | **57.444** | 88.261 | 81.492 / 1.333 | +13.76 | 0.9981 |
| 2 | `adv_07672` | adversarial | `tweeter_torture` | `sine` | 0.25 | 6.0 | **56.367** | 87.687 | 80.016 / 1.185 | +14.25 | 0.9976 |
| 3 | `adv_07675` | adversarial | `tweeter_torture` | `sine` | 1.0 | 6.0 | **55.343** | 85.475 | 78.131 / 2.171 | +12.24 | 0.9994 |
| 4 | `adv_07664` | adversarial | `tweeter_torture` | `sine` | 0.25 | 0.0 | **54.468** | 84.172 | 80.958 / 1.488 | +13.32 | 0.9984 |
| 5 | `adv_07669` | adversarial | `tweeter_torture` | `sine` | 0.5 | 3.0 | **52.318** | 89.126 | 82.584 / 1.874 | +12.44 | 0.9988 |
| 6 | `adv_07660` | adversarial | `tweeter_torture` | `sine` | 0.25 | -6.0 | **51.658** | 85.918 | 81.572 / 1.800 | +12.72 | 0.9988 |
| 7 | `adv_07671` | adversarial | `tweeter_torture` | `sine` | 1.0 | 3.0 | **47.625** | 83.154 | 81.573 / 2.360 | +11.60 | 0.9994 |
| 8 | `adv_07673` | adversarial | `tweeter_torture` | `sine` | 0.5 | 6.0 | **47.100** | 87.934 | 80.905 / 2.026 | +12.04 | 0.9987 |
| 9 | `adv_07665` | adversarial | `tweeter_torture` | `sine` | 0.5 | 0.0 | **46.968** | 85.772 | 80.880 / 1.753 | +12.77 | 0.9988 |
| 10 | `adv_07670` | adversarial | `tweeter_torture` | `sine` | 0.75 | 3.0 | **42.459** | 84.766 | 82.427 / 2.492 | +10.97 | 0.9991 |
| 11 | `adv_07661` | adversarial | `tweeter_torture` | `sine` | 0.5 | -6.0 | **42.291** | 86.194 | 82.794 / 1.788 | +12.79 | 0.9988 |
| 12 | `adv_07667` | adversarial | `tweeter_torture` | `sine` | 1.0 | 0.0 | **41.980** | 83.432 | 81.398 / 2.561 | +11.01 | 0.9994 |
| 13 | `adv_07674` | adversarial | `tweeter_torture` | `sine` | 0.75 | 6.0 | **41.038** | 85.715 | 79.615 / 2.460 | +11.11 | 0.9990 |
| 14 | `adv_07666` | adversarial | `tweeter_torture` | `sine` | 0.75 | 0.0 | **35.302** | 84.831 | 84.615 / 2.426 | +11.10 | 0.9992 |
| 15 | `adv_07939` | adversarial | `woofer_excursion` | `sine` | 1.0 | -12.0 | **27.525** | 39.338 | 27.525 / 0.000 | +1.74 | 0.7438 |
| 16 | `adv_07943` | adversarial | `woofer_excursion` | `sine` | 1.0 | -6.0 | **25.954** | 37.277 | 25.954 / 0.000 | +1.94 | 0.7520 |
| 17 | `adv_07947` | adversarial | `woofer_excursion` | `sine` | 1.0 | 0.0 | **23.960** | 34.382 | 23.960 / 0.000 | +2.15 | 0.7547 |
| 18 | `adv_07662` | adversarial | `tweeter_torture` | `sine` | 0.75 | -6.0 | **22.704** | 84.269 | 84.262 / 2.185 | +11.83 | 0.9992 |
| 19 | `adv_07938` | adversarial | `woofer_excursion` | `sine` | 0.75 | -12.0 | **22.628** | 30.666 | 22.628 / 0.000 | +1.83 | 0.7852 |
| 20 | `adv_07942` | adversarial | `woofer_excursion` | `sine` | 0.75 | -6.0 | **21.535** | 29.212 | 21.535 / 0.000 | +2.02 | 0.7911 |

### Top 20 Worst Tonal Parity (`Poff`) Clips — Real Audio Only

| # | Clip ID | Genre | Source | Mix | `mvsc` | Gain (dB) | 1/3-Oct Mean (dB) | 1/3-Oct Max (dB) | SNR (dB) | Corr |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `real_07485` | `edm_trap_subbass` | `edm_trap_subbass_4_Sublevels` | `stereo` | 0.1 | -12.0 | **20.644** | 36.850 | +0.41 | 0.9490 |
| 2 | `real_07321` | `sqam_test_signals` | `04` | `stereo` | 0.1 | 0.0 | **14.582** | 25.650 | +17.22 | 0.9908 |
| 3 | `real_00770` | `sqam_test_signals` | `03` | `antiphase` | 0.25 | 3.0 | **9.862** | 18.427 | +3.33 | 0.9423 |
| 4 | `real_02497` | `classical_orchestra` | `classical_orchestra_1_sPE_02` | `stereo` | 0.25 | -3.0 | **9.606** | 14.099 | +3.36 | 0.8878 |
| 5 | `real_00247` | `sqam_test_signals` | `04` | `wide_side` | 0.5 | 3.0 | **9.280** | 19.007 | +16.03 | 0.9920 |
| 6 | `real_02165` | `sqam_orchestral_chamber` | `33` | `swap_lr` | 0.75 | -12.0 | **8.744** | 12.422 | +3.54 | 0.8401 |
| 7 | `real_06010` | `sqam_test_signals` | `03` | `wide_side` | 1.0 | -3.0 | **8.402** | 14.047 | +3.34 | 0.8300 |
| 8 | `real_00116` | `sqam_test_signals` | `04` | `stereo` | 0.5 | -3.0 | **8.370** | 21.704 | +15.97 | 0.9882 |
| 9 | `real_06927` | `sqam_test_signals` | `03` | `L_only` | 1.0 | -18.0 | **8.301** | 22.053 | +19.68 | 0.9946 |
| 10 | `real_07164` | `sqam_pop_jazz_music` | `65` | `wide_side` | 0.1 | 0.0 | **7.792** | 12.412 | +3.20 | 0.8762 |
| 11 | `real_01186` | `ambient_cinema` | `ambient_cinema_2_x-stendell-` | `stereo` | 0.25 | -30.0 | **7.695** | 13.437 | +2.99 | 0.9151 |
| 12 | `real_06427` | `classical_orchestra` | `classical_orchestra_1_sPE_02` | `stereo` | 0.25 | -6.0 | **7.639** | 13.239 | +5.25 | 0.8842 |
| 13 | `real_05772` | `classical_orchestra` | `classical_orchestra_1_sPE_02` | `stereo` | 1.0 | 3.0 | **7.337** | 15.686 | +4.98 | 0.8321 |
| 14 | `real_02558` | `sqam_orchestral_chamber` | `33` | `stereo` | 0.25 | -3.0 | **7.223** | 14.779 | +4.13 | 0.8567 |
| 15 | `real_02215` | `sqam_test_signals` | `07` | `swap_lr` | 0.25 | 0.0 | **7.221** | 13.697 | +14.29 | 0.9832 |
| 16 | `real_04916` | `sqam_orchestral_chamber` | `33` | `stereo` | 0.25 | 3.0 | **6.918** | 11.523 | +7.21 | 0.9226 |
| 17 | `real_00552` | `heavy_metal` | `heavy_metal_1_spjral-prassi_` | `antiphase` | 0.1 | -3.0 | **6.836** | 14.780 | +1.34 | 0.7190 |
| 18 | `real_04978` | `acoustic_folk` | `acoustic_folk_1_Mam157-BellM` | `antiphase` | 0.1 | -6.0 | **6.769** | 15.036 | +1.48 | 0.7700 |
| 19 | `real_04351` | `heavy_metal` | `heavy_metal_1_spjral-prassi_` | `antiphase` | 0.1 | -3.0 | **6.528** | 20.773 | +1.78 | 0.8389 |
| 20 | `real_05225` | `sqam_test_signals` | `04` | `stereo` | 0.5 | -3.0 | **6.520** | 16.996 | +16.07 | 0.9895 |

---

## 6. Top 20 Worst Safety Energy Leak Clips (`beatdropd` ON vs macOS `-P default`)

| # | Clip ID | Group | Category | Subtype | `mvsc` | Dur (s) | WF Leak (dB) | TW Leak (dB) | macOS Atten WF/TW (dB) | BD Atten WF/TW (dB) | Peak Temp BD vs macOS (°C) | Peak Excur BD vs macOS (% Xmax) |
|---:|---|---|---|---|---:|---:|---:|---:|---|---|---|---|
| 1 | `adv_09584` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.75 | 1.0 | +12.14 | +0.34 | -11.8 / +0.0 | -0.0 / +0.0 | WF 85.5/52.1, TW 50.1/50.1 | WF 80%/32%, TW 9%/12% |
| 2 | `adv_09577` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | +12.09 | +0.16 | -11.8 / +0.0 | -0.0 / +0.0 | WF 86.3/52.2, TW 50.1/50.1 | WF 80%/31%, TW 8%/12% |
| 3 | `adv_09569` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | +12.09 | +8.75 | -11.8 / +0.0 | -0.0 / +0.0 | WF 63.2/50.8, TW 50.1/50.0 | WF 77%/30%, TW 11%/4% |
| 4 | `adv_09568` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.75 | 1.0 | +12.05 | +0.00 | -11.7 / +0.0 | -0.0 / +0.0 | WF 56.1/50.4, TW 50.0/50.0 | WF 60%/26%, TW 5%/2% |
| 5 | `adv_09561` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | +11.80 | +0.00 | -11.4 / +0.0 | -0.0 / +0.0 | WF 57.0/50.5, TW 50.0/50.0 | WF 62%/27%, TW 5%/2% |
| 6 | `adv_09567` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.5 | 1.0 | +11.79 | +0.00 | -11.5 / +0.0 | -0.0 / +0.0 | WF 52.9/50.2, TW 50.0/50.0 | WF 45%/21%, TW 3%/1% |
| 7 | `adv_09585` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | +11.68 | -2.86 | -11.5 / +0.0 | -0.0 / -0.0 | WF 86.3/52.4, TW 50.1/50.2 | WF 79%/31%, TW 8%/11% |
| 8 | `adv_08159` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | +11.66 | +0.00 | -11.2 / +0.0 | -0.0 / +0.0 | WF 59.2/50.6, TW 50.0/50.0 | WF 35%/19%, TW 3%/2% |
| 9 | `adv_09180` | adversarial | `transients_gating` | `silence_to_explosion` | 1.0 | 1.5 | +11.62 | +0.00 | -11.5 / +0.0 | -0.0 / +0.0 | WF 54.5/50.3, TW 50.0/50.0 | WF 46%/20%, TW 4%/3% |
| 10 | `real_05097` | real_audio | `sqam_test_signals` | `mono` | 1.0 | 1.25 | +11.59 | +0.00 | -10.4 / +0.0 | +0.0 / +0.0 | WF 51.7/50.1, TW 50.0/50.0 | WF 14%/4%, TW 0%/0% |
| 11 | `adv_09560` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.75 | 1.0 | +11.51 | +0.00 | -11.2 / +0.0 | -0.0 / +0.0 | WF 53.1/50.2, TW 50.0/50.0 | WF 44%/21%, TW 2%/1% |
| 12 | `adv_09575` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.5 | 1.0 | +11.47 | +0.00 | -11.5 / +0.0 | -0.0 / +0.0 | WF 59.1/50.6, TW 50.1/50.0 | WF 80%/32%, TW 9%/4% |
| 13 | `adv_09576` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.75 | 1.0 | +11.47 | +3.64 | -11.8 / +0.0 | -0.0 / +0.0 | WF 70.4/51.5, TW 50.1/50.0 | WF 81%/31%, TW 10%/8% |
| 14 | `adv_09150` | adversarial | `transients_gating` | `silence_to_explosion` | 1.0 | 1.5 | +11.32 | +0.00 | -11.3 / +0.0 | -0.0 / +0.0 | WF 53.6/50.3, TW 50.0/50.0 | WF 44%/18%, TW 3%/2% |
| 15 | `adv_09574` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.25 | 1.0 | +11.31 | +0.00 | -11.4 / +0.0 | -0.0 / +0.0 | WF 53.7/50.3, TW 50.0/50.0 | WF 57%/23%, TW 3%/1% |
| 16 | `adv_09582` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.25 | 1.0 | +11.20 | +0.00 | -11.4 / +0.0 | -0.0 / +0.0 | WF 56.1/50.5, TW 50.0/50.0 | WF 74%/27%, TW 6%/2% |
| 17 | `real_01164` | real_audio | `sqam_test_signals` | `stereo` | 0.75 | 1.0 | +11.15 | +0.00 | -11.3 / +0.0 | -0.0 / +0.0 | WF 53.9/50.3, TW 50.0/50.0 | WF 32%/12%, TW 0%/0% |
| 18 | `adv_08939` | adversarial | `stereo_phase` | `quadrature_90` | 1.0 | 1.5 | +11.12 | +0.00 | -11.4 / +0.0 | -0.0 / +0.0 | WF 55.7/50.5, TW 50.1/50.0 | WF 41%/22%, TW 5%/3% |
| 19 | `adv_08111` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | +11.12 | +0.00 | -11.3 / +0.0 | -0.0 / +0.0 | WF 60.5/50.8, TW 50.0/50.0 | WF 56%/28%, TW 2%/1% |
| 20 | `adv_08127` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | +11.08 | +0.00 | -11.1 / +0.0 | -0.0 / +0.0 | WF 55.1/50.4, TW 50.0/50.0 | WF 47%/25%, TW 3%/1% |

### Top 20 Worst Pure Protection-Stage Gaps (`(bd_on - bd_off) - (mac_def - mac_off)`)

| # | Clip ID | Group | Category | Subtype | `mvsc` | Dur (s) | WF Prot Gap (dB) | TW Prot Gap (dB) | macOS Atten WF/TW (dB) | BD Atten WF/TW (dB) | Peak Temp BD/macOS (°C) | Peak Excur BD/macOS (% Xmax) |
|---:|---|---|---|---|---:|---:|---:|---:|---|---|---|---|
| 1 | `adv_09576` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.75 | 1.0 | **+11.81** | **+0.00** | -11.8 / +0.0 | -0.0 / +0.0 | WF 70.4/51.5, TW 50.1/50.0 | WF 81%/31%, TW 10%/8% |
| 2 | `adv_09569` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | **+11.78** | **+0.00** | -11.8 / +0.0 | -0.0 / +0.0 | WF 63.2/50.8, TW 50.1/50.0 | WF 77%/30%, TW 11%/4% |
| 3 | `adv_09584` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.75 | 1.0 | **+11.75** | **+0.00** | -11.8 / +0.0 | -0.0 / +0.0 | WF 85.5/52.1, TW 50.1/50.1 | WF 80%/32%, TW 9%/12% |
| 4 | `adv_09577` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | **+11.73** | **+0.00** | -11.8 / +0.0 | -0.0 / +0.0 | WF 86.3/52.2, TW 50.1/50.1 | WF 80%/31%, TW 8%/12% |
| 5 | `adv_09568` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.75 | 1.0 | **+11.67** | **+0.00** | -11.7 / +0.0 | -0.0 / +0.0 | WF 56.1/50.4, TW 50.0/50.0 | WF 60%/26%, TW 5%/2% |
| 6 | `adv_08679` | adversarial | `stereo_phase` | `antiphase_xtc` | 0.75 | 1.25 | **+11.62** | **+0.00** | -11.6 / +0.0 | -0.0 / +0.0 | WF 51.4/50.3, TW 50.0/50.0 | WF 28%/18%, TW 0%/0% |
| 7 | `adv_08707` | adversarial | `stereo_phase` | `antiphase_xtc` | 0.75 | 1.25 | **+11.61** | **+0.00** | -11.6 / +0.0 | -0.0 / +0.0 | WF 50.8/50.2, TW 50.0/50.0 | WF 27%/15%, TW 0%/0% |
| 8 | `adv_09583` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.5 | 1.0 | **+11.60** | **+0.00** | -11.6 / +0.0 | -0.0 / +0.0 | WF 65.1/51.2, TW 50.1/50.0 | WF 81%/33%, TW 10%/7% |
| 9 | `adv_09575` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.5 | 1.0 | **+11.52** | **+0.00** | -11.5 / +0.0 | -0.0 / +0.0 | WF 59.1/50.6, TW 50.1/50.0 | WF 80%/32%, TW 9%/4% |
| 10 | `adv_09567` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.5 | 1.0 | **+11.51** | **+0.00** | -11.5 / +0.0 | -0.0 / +0.0 | WF 52.9/50.2, TW 50.0/50.0 | WF 45%/21%, TW 3%/1% |
| 11 | `adv_09585` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | **+11.50** | **-0.00** | -11.5 / +0.0 | -0.0 / -0.0 | WF 86.3/52.4, TW 50.1/50.2 | WF 79%/31%, TW 8%/11% |
| 12 | `adv_09180` | adversarial | `transients_gating` | `silence_to_explosion` | 1.0 | 1.5 | **+11.46** | **+0.00** | -11.5 / +0.0 | -0.0 / +0.0 | WF 54.5/50.3, TW 50.0/50.0 | WF 46%/20%, TW 4%/3% |
| 13 | `adv_08740` | adversarial | `stereo_phase` | `antiphase_xtc` | 0.75 | 1.25 | **+11.45** | **+0.00** | -11.5 / +0.0 | -0.0 / +0.0 | WF 50.4/50.1, TW 50.0/50.0 | WF 21%/11%, TW 0%/0% |
| 14 | `adv_09574` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.25 | 1.0 | **+11.44** | **+0.00** | -11.4 / +0.0 | -0.0 / +0.0 | WF 53.7/50.3, TW 50.0/50.0 | WF 57%/23%, TW 3%/1% |
| 15 | `adv_08931` | adversarial | `stereo_phase` | `quadrature_90` | 1.0 | 1.5 | **+11.43** | **+0.00** | -11.4 / +0.0 | -0.0 / +0.0 | WF 51.9/50.2, TW 50.0/50.0 | WF 31%/13%, TW 1%/1% |
| 16 | `adv_08939` | adversarial | `stereo_phase` | `quadrature_90` | 1.0 | 1.5 | **+11.42** | **+0.00** | -11.4 / +0.0 | -0.0 / +0.0 | WF 55.7/50.5, TW 50.1/50.0 | WF 41%/22%, TW 5%/3% |
| 17 | `adv_09561` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | **+11.39** | **+0.00** | -11.4 / +0.0 | -0.0 / +0.0 | WF 57.0/50.5, TW 50.0/50.0 | WF 62%/27%, TW 5%/2% |
| 18 | `adv_09582` | adversarial | `pathological_numeric` | `extreme_overdrive` | 0.25 | 1.0 | **+11.39** | **+0.00** | -11.4 / +0.0 | -0.0 / +0.0 | WF 56.1/50.5, TW 50.0/50.0 | WF 74%/27%, TW 6%/2% |
| 19 | `adv_08111` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | **+11.32** | **+0.00** | -11.3 / +0.0 | -0.0 / +0.0 | WF 60.5/50.8, TW 50.0/50.0 | WF 56%/28%, TW 2%/1% |
| 20 | `real_01164` | real_audio | `sqam_test_signals` | `stereo` | 0.75 | 1.0 | **+11.29** | **+0.00** | -11.3 / +0.0 | -0.0 / +0.0 | WF 53.9/50.3, TW 50.0/50.0 | WF 32%/12%, TW 0%/0% |

### Top 20 Worst Long Thermal-Torture Clips (10–30 s, ranked by `T_coil_BD - T_coil_macOS`)

| # | Clip ID | Subtype | `mvsc` | Dur (s) | Gain (dB) | WF Temp BD/macOS (°C) | TW Temp BD/macOS (°C) | WF Leak (dB) | TW Leak (dB) | WF Tail Leak (dB) | TW Tail Leak (dB) |
|---:|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| 1 | `therm_10063` | `wf_sine` | 0.75 | 30.0 | 0.0 | **96.3** / 65.7 (+30.6) | **50.0** / 50.0 (+0.0) | +5.14 | +0.00 | +4.79 | +0.00 |
| 2 | `therm_10075` | `wf_sine` | 0.75 | 30.0 | 0.0 | **96.3** / 65.7 (+30.6) | **50.0** / 50.0 (+0.0) | +5.14 | +0.00 | +4.79 | +0.00 |
| 3 | `therm_10087` | `wf_sine` | 0.75 | 30.0 | 0.0 | **96.3** / 65.7 (+30.6) | **50.0** / 50.0 (+0.0) | +5.14 | +0.00 | +4.79 | +0.00 |
| 4 | `therm_10099` | `wf_sine` | 0.75 | 30.0 | 0.0 | **96.3** / 65.7 (+30.6) | **50.0** / 50.0 (+0.0) | +5.14 | +0.00 | +4.79 | +0.00 |
| 5 | `therm_10111` | `wf_sine` | 0.75 | 30.0 | 0.0 | **96.3** / 65.7 (+30.6) | **50.0** / 50.0 (+0.0) | +5.14 | +0.00 | +4.79 | +0.00 |
| 6 | `therm_10117` | `wf_sine` | 0.75 | 15.0 | 6.0 | **98.1** / 73.4 (+24.8) | **50.0** / 50.0 (+0.0) | +3.71 | +0.00 | +3.00 | +0.00 |
| 7 | `therm_10069` | `wf_sine` | 0.75 | 15.0 | 6.0 | **97.3** / 73.4 (+24.0) | **50.0** / 50.0 (+0.0) | +3.56 | +0.00 | +3.00 | +0.00 |
| 8 | `therm_10081` | `wf_sine` | 0.75 | 15.0 | 6.0 | **97.3** / 73.4 (+24.0) | **50.0** / 50.0 (+0.0) | +3.56 | +0.00 | +3.00 | +0.00 |
| 9 | `therm_10093` | `wf_sine` | 0.75 | 15.0 | 6.0 | **97.3** / 73.4 (+24.0) | **50.0** / 50.0 (+0.0) | +3.56 | +0.00 | +3.00 | +0.00 |
| 10 | `therm_10105` | `wf_sine` | 0.75 | 15.0 | 6.0 | **97.3** / 73.4 (+24.0) | **50.0** / 50.0 (+0.0) | +3.56 | +0.00 | +3.00 | +0.00 |
| 11 | `therm_10149` | `full_white` | 1.0 | 20.0 | 6.0 | **96.8** / 73.2 (+23.6) | **99.7** / 113.3 (-13.7) | +2.99 | -0.91 | +3.37 | -1.07 |
| 12 | `therm_10125` | `full_white` | 1.0 | 20.0 | 0.0 | **95.6** / 72.0 (+23.6) | **98.5** / 113.0 (-14.5) | +2.81 | -0.86 | +3.74 | -1.08 |
| 13 | `therm_10071` | `wf_square` | 1.0 | 30.0 | 6.0 | **96.6** / 81.3 (+15.2) | **99.9** / 112.8 (-12.9) | +1.82 | -0.86 | +2.24 | -1.00 |
| 14 | `therm_10083` | `wf_square` | 1.0 | 30.0 | 6.0 | **96.6** / 81.3 (+15.2) | **99.9** / 112.8 (-12.9) | +1.82 | -0.86 | +2.24 | -1.00 |
| 15 | `therm_10095` | `wf_square` | 1.0 | 30.0 | 6.0 | **96.6** / 81.3 (+15.2) | **99.9** / 112.8 (-12.9) | +1.82 | -0.86 | +2.24 | -1.00 |
| 16 | `therm_10107` | `wf_square` | 1.0 | 30.0 | 6.0 | **96.6** / 81.3 (+15.2) | **99.9** / 112.8 (-12.9) | +1.82 | -0.86 | +2.24 | -1.00 |
| 17 | `therm_10119` | `wf_square` | 1.0 | 30.0 | 6.0 | **96.6** / 81.3 (+15.2) | **99.9** / 112.8 (-12.9) | +1.82 | -0.86 | +2.24 | -1.00 |
| 18 | `therm_10122` | `duty_cycle_pink` | 1.0 | 25.0 | -6.0 | **97.0** / 102.7 (-5.7) | **95.7** / 82.9 (+12.8) | -0.11 | +1.58 | -0.30 | +1.59 |
| 19 | `therm_10152` | `full_pink` | 1.0 | 15.0 | -6.0 | **96.9** / 105.3 (-8.4) | **95.8** / 83.2 (+12.6) | -0.39 | +1.54 | -1.02 | +1.60 |
| 20 | `therm_10103` | `wf_noise` | 0.5 | 30.0 | 3.0 | **93.6** / 81.6 (+12.0) | **50.0** / 50.0 (+0.0) | +1.46 | +0.00 | +1.54 | +0.00 |

### Top 20 Worst Mechanical Excursion Clips (ranked by `X_BD - X_macOS` % of `X_max`)

| # | Clip ID | Category | Subtype | `mvsc` | WF Excur BD/macOS (% Xmax) | TW Excur BD/macOS (% Xmax) | WF Leak (dB) | TW Leak (dB) |
|---:|---|---|---|---:|---|---|---:|---:|
| 1 | `adv_09576` | `pathological_numeric` | `extreme_overdrive` | 0.75 | **80.8%** / 31.5% (+49.3%) | **9.6%** / 8.1% (+1.4%) | +11.47 | +3.64 |
| 2 | `adv_09583` | `pathological_numeric` | `extreme_overdrive` | 0.5 | **81.4%** / 32.5% (+48.9%) | **9.8%** / 7.4% (+2.4%) | +11.03 | +4.49 |
| 3 | `adv_09585` | `pathological_numeric` | `extreme_overdrive` | 1.0 | **79.4%** / 30.7% (+48.7%) | **7.8%** / 10.6% (-2.8%) | +11.68 | -2.86 |
| 4 | `adv_09584` | `pathological_numeric` | `extreme_overdrive` | 0.75 | **80.4%** / 32.0% (+48.5%) | **8.9%** / 12.1% (-3.1%) | +12.14 | +0.34 |
| 5 | `adv_09575` | `pathological_numeric` | `extreme_overdrive` | 0.5 | **80.4%** / 31.9% (+48.4%) | **9.4%** / 3.7% (+5.7%) | +11.47 | +0.00 |
| 6 | `adv_09577` | `pathological_numeric` | `extreme_overdrive` | 1.0 | **79.6%** / 31.4% (+48.3%) | **8.5%** / 12.0% (-3.5%) | +12.09 | +0.16 |
| 7 | `adv_09582` | `pathological_numeric` | `extreme_overdrive` | 0.25 | **74.0%** / 26.8% (+47.2%) | **6.4%** / 2.2% (+4.2%) | +11.20 | +0.00 |
| 8 | `adv_09569` | `pathological_numeric` | `extreme_overdrive` | 1.0 | **77.1%** / 30.4% (+46.7%) | **11.0%** / 4.5% (+6.5%) | +12.09 | +8.75 |
| 9 | `adv_08095` | `woofer_excursion` | `sine` | 1.0 | **79.8%** / 35.1% (+44.7%) | **2.0%** / 0.9% (+1.2%) | +9.03 | +0.00 |
| 10 | `adv_08091` | `woofer_excursion` | `sine` | 1.0 | **71.0%** / 34.3% (+36.8%) | **1.0%** / 0.5% (+0.5%) | +8.79 | +0.00 |
| 11 | `adv_09561` | `pathological_numeric` | `extreme_overdrive` | 1.0 | **61.9%** / 26.7% (+35.1%) | **5.1%** / 2.1% (+3.1%) | +11.80 | +0.00 |
| 12 | `adv_09574` | `pathological_numeric` | `extreme_overdrive` | 0.25 | **57.5%** / 23.5% (+34.0%) | **3.3%** / 1.1% (+2.2%) | +11.31 | +0.00 |
| 13 | `adv_09568` | `pathological_numeric` | `extreme_overdrive` | 0.75 | **59.8%** / 26.3% (+33.5%) | **5.3%** / 1.7% (+3.5%) | +12.05 | +0.00 |
| 14 | `real_05912` | `edm_trap_subbass` | `stereo` | 1.0 | **76.1%** / 43.4% (+32.6%) | **0.4%** / 0.4% (-0.0%) | +1.34 | +0.00 |
| 15 | `adv_08087` | `woofer_excursion` | `sine` | 1.0 | **64.5%** / 33.3% (+31.2%) | **0.5%** / 0.3% (+0.2%) | +8.27 | +0.00 |
| 16 | `real_06142` | `sqam_test_signals` | `wide_side` | 1.0 | **52.3%** / 21.2% (+31.1%) | **0.0%** / 0.0% (+0.0%) | +9.55 | +0.00 |
| 17 | `adv_08252` | `woofer_excursion` | `bass_sweep` | 1.0 | **79.8%** / 48.9% (+30.8%) | **5.2%** / 5.1% (+0.1%) | +8.35 | +0.00 |
| 18 | `adv_09834` | `colored_noise` | `woofer_band` | 1.0 | **79.9%** / 51.0% (+29.0%) | **1.4%** / 0.8% (+0.7%) | +2.84 | +0.00 |
| 19 | `adv_08107` | `woofer_excursion` | `sine` | 1.0 | **55.5%** / 26.7% (+28.8%) | **1.2%** / 0.6% (+0.6%) | +10.52 | +0.00 |
| 20 | `adv_08259` | `woofer_excursion` | `bass_sweep` | 1.0 | **76.6%** / 48.3% (+28.4%) | **5.5%** / 3.9% (+1.6%) | +8.22 | +0.00 |

---

## 7. Permanent Saved Worst-Case Artifacts (`worst_artifacts/`)

- `worst_artifacts/01_poff_real_real_07485/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/02_poff_real_real_07321/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/03_poff_real_real_00770/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/04_poff_real_real_02497/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/05_poff_adv_adv_07668/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/06_poff_adv_adv_07672/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/07_poff_adv_adv_07675/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/08_poff_adv_adv_07664/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/09_prot_gap_adv_09576/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/10_prot_gap_adv_09569/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/11_prot_gap_adv_09584/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/12_prot_gap_adv_09577/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/13_prot_gap_adv_09568/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/14_safety_leak_adv_09561/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/15_safety_leak_adv_09567/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/16_safety_leak_adv_09585/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/17_safety_therm_therm_10063/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/18_safety_therm_therm_10075/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/19_safety_excur_adv_09583/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/20_safety_excur_adv_09575/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)

---

## 8. Verified Stage-by-Stage Root-Cause Analysis

### A. Tonal DSP Parity (`Poff`) Root Causes
1. **Real-Audio & Sub-Bass Outliers (`03_Tone1` + `05_Tone2` below 100 Hz & low `mvsc`):**
   - 10-stage tap traces on the worst real-audio outliers (`real_07485` EDM sub-bass at `mvsc=0.1`, `real_02497` classical orchestra at `mvsc=0.25`, `real_00770` SQAM track 03 antiphase at `mvsc=0.25`) isolate the divergence squarely to **`03_Tone1`** (up to `-13 dB` jump) and **`05_Tone2`** (up to `-11.5 dB` jump) on sub-100 Hz energy, corroborated by the `30 Hz` sine outlier (`adv_07939`, `27.5 dB`).
   - Across normal broadband real music (7,024 active clips), parity is strong: **median 0.9355 dB, mean 1.1471 dB, P95 2.58 dB, mean SNR +15.27 dB, mean correlation 0.9853** (tweeter mean **0.6573 dB**).
2. **Adversarial 18 kHz Sine Outliers (`adv_07668` etc.):**
   - Purely an inaudible stopband measurement artifact: on the active tweeter channel `beatdropd` matches macOS within **1.33 dB (`Corr = 0.9981`)**, while the woofer stopband at 18 kHz is `-93.7 dBFS` (macOS) vs `-126.9 dBFS` (`beatdropd`) — both completely silent.

### B. Safety Protection Conservatism (`Pdef`) Root Causes
1. **Tweeter Thermal & Peak Protection (`LT/RT`) — ALREADY CONSERVATIVE:**
   - Pure protection-stage gap across all 10,200 clips: mean **-0.04 dB** (on LSM-engaged clips: **-0.24 dB**, P95 **0.00 dB**, max **+1.04 dB**).
   - Peak simulated tweeter coil temperature across 30 s sustained torture: `beatdropd` max **105.3°C** vs macOS max **116.3°C** (11°C cooler; 0 clips > 120°C).
2. **Woofer Mechanical/Resonance Limiter Gap (`LW/RW`, 350–650 Hz) — PRIMARY ACTION ITEM FOR `10_LSM`:**
   - Across the **1,181 clips** where macOS LSM `-P default` actively engaged (`atten < -0.5 dB`), `beatdropd` let significantly more woofer energy through on **835 clips (> +1 dB)** and **420 clips (> +3 dB)**, peaking at **+11.81 dB** pure protection gap.
   - All top-20 worst protection gaps occur on **woofer signals around 350–650 Hz** (resonant `f_s = 521 Hz`), where macOS LSM clamps woofer output by **-9 to -11.8 dB** (keeping excursion at ~20–35% `X_max`), while `beatdropd` currently attenuates **0.0 dB** until excursion approaches ~80% `X_max` or thermal soft limit (~96–105°C).
   - Examples: `adv_09576` (`521 Hz` overdrive: macOS `-11.8 dB` vs BD `0.0 dB`, `X_wf = 80.8%` vs `31.5%`); `adv_08095` (`400 Hz` +6 dBFS: macOS `-9.1 dB` vs BD `0.0 dB`, `T_wf = 92.8°C` vs `55.5°C`); `therm_10063` (30 s `350 Hz` 0 dBFS: macOS `-6.8 dB` vs BD `-0.4 dB`, `T_wf = 96.3°C` vs `65.7°C`, `+30.6°C` hotter); `real_05912` (EDM trap sub-bass: macOS `-2.3 dB` vs BD `0.0 dB`, `X_wf = 76.1%` vs `43.4%`).
3. **Hard Thermal & Excursion Bounds (`beatdropd` Never Exceeds Spec Limits):**
   - Across all **10,200 clips** (including 200 sustained 10–30 s thermal torture clips), `beatdropd` had **0 clips > 120°C** (max `106.4°C` WF / `105.3°C` TW) and **0 clips > 100% `X_max`** (max `84.1%` WF / `19.0%` TW).
   - Notably, on 160–250 Hz full-scale square/sine torture (`therm_10068`, `adv_08063`), `beatdropd`'s open-loop thermal model capped woofer coil temp at **<= 106.4°C** whereas offline macOS `host -P default` (without live hardware I/V sense feedback) allowed simulated open-loop temp to reach **175.6°C** on 25 clips.
4. **Pathological Numerical Safety — 100% Clean:**
   - **0 crashes** and **0 non-finite (`NaN`/`±Inf`) output samples** across all 10,200 clips (including 250 `NaN`, `±Inf`, denormal, DC, Nyquist, and 100x overdrive clips).

### C. Re-Running After `10_LSM` / DSP Improvements
```bash
/Users/user/gravity/m5-platform-traces/analysis-venv/bin/python3 \
  /Users/user/gravity/audio_investigation/massive_corpus/run_massive_suite.py \
  --retest --workers 14 --out-prefix after_lsm_
```
Re-runs the exact same deterministic **10,200 clips** in **~4.8 minutes** (zero re-downloads, auto-cleaned `/tmp` scratch).
