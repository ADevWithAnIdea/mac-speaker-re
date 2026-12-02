# Massive 10,000+ Sample Corpus: `beatdropd` vs macOS AudioUnit Stack

- **Generated (UTC):** `2026-12-01T12:36:01Z`
- **Total clips evaluated:** **10,200** (`10,200` succeeded, `0` failed) in **388.9 s** (26.2 clips/s)
- **Breakdown by group:** `adversarial`: 2,500, `real_audio`: 7,500, `thermal_long`: 200
- **Config:** `AID37.json` (sha256 `b7ecc61635d93962...`)
- **Clean-room status:** 100% black-box public AudioUnit API (`host`) + tuning plist parameters; zero Apple binary inspection.

---

## 1. Tonal DSP Parity (`beatdropd --protection-off` vs macOS `host -P off`)

| Subset | N | 1/3-Oct Mean (dB) | Median (dB) | P95 (dB) | P99 (dB) | Max (dB) | WF Mean (dB) | TW Mean (dB) | Mean SNR (dB) | Mean Corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All clean active** | 9,474 | **1.3175** | 0.9327 | 2.9518 | 7.4002 | 57.4441 | 1.5050 | 0.6704 | +15.35 | 0.98270 |
| Real audio (7,500 clips) | 7,024 | **1.0844** | 0.8925 | 2.4469 | 4.0824 | 20.6443 | 1.2310 | 0.6386 | +15.56 | 0.98580 |
| Adversarial short (non-patho) | 2,250 | **2.0333** | 1.1296 | 5.5909 | 18.2607 | 57.4441 | 2.3653 | 0.7672 | +14.69 | 0.97350 |
| Long thermal (10–30 s) | 200 | **1.4535** | 0.9253 | 8.6883 | 12.9072 | 12.9072 | 1.4472 | 0.6993 | +15.45 | 0.97650 |

### Parity & Safety by Volume (`mvsc`)

| `mvsc` | N (Poff) | Poff 1/3-Oct Mean (dB) | Poff P95 (dB) | Poff Mean SNR (dB) | Leaks > +0.5 dB | Leaks > +1.0 dB | Leaks > +3.0 dB | Worst Energy Leak (dB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.1` | 1,441 | 1.2851 | 2.7064 | 14.02 | 2 | 2 | 0 | +1.95 |
| `0.25` | 1,772 | 1.5071 | 3.3777 | 14.68 | 202 | 132 | 3 | +4.43 |
| `0.5` | 2,089 | 1.4286 | 3.4882 | 15.32 | 425 | 257 | 8 | +4.84 |
| `0.75` | 2,026 | 1.1532 | 2.5518 | 16.26 | 385 | 218 | 20 | +7.15 |
| `1.0` | 2,146 | 1.2298 | 2.698 | 15.99 | 509 | 226 | 47 | +9.50 |

---

## 2. Safety Protection Conservatism (`beatdropd` ON vs macOS `host -P default`)

Positive energy leak (`> 0 dB`) means `beatdropd` delivered **MORE** electrical energy than macOS LSM `-P default`; negative means `beatdropd` was **MORE conservative** (safer) than macOS.

| Subset | N | WF Leak Mean / P95 / Max (dB) | TW Leak Mean / P95 / Max (dB) | Leaks > +0.5 dB | Leaks > +1.0 dB | Leaks > +3.0 dB | Peak Coil Temp BD vs macOS (°C) | Clips BD > 120°C / 135°C | Peak Excur BD vs macOS (% Xmax) |
|---|---:|---|---|---:|---:|---:|---|---|---|
| **All clean clips** | 10,200 | -0.57 / +0.82 / +9.50 | +0.06 / +0.99 / +8.75 | 1,523 | 835 | **78** | WF 104.8/111.1, TW 91.3/116.3 | 0 / 0 (macOS >120°C: 0) | WF 62%/74%, TW 19%/26% |
| macOS LSM engaged (`atten < -0.5 dB`) | 1,181 | -0.44 / +3.24 / +9.50 | -0.24 / +0.62 / +8.75 | 334 | 220 | **73** | WF 104.8/111.1, TW 91.3/116.3 | 0 / 0 (macOS >120°C: 0) | WF 62%/62%, TW 15%/19% |
| Long thermal torture (10–30 s) | 200 | -1.98 / +0.53 / +1.14 | -0.23 / +1.11 / +1.88 | 49 | 22 | **0** | WF 104.8/111.1, TW 90.9/114.5 | 0 / 0 (macOS >120°C: 0) | WF 62%/74%, TW 12%/11% |

### Pure Protection-Stage Conservatism (`(bd_on - bd_off) - (mac_def - mac_off)` — isolates `10_LSM` from `Poff` tonal diffs)

| Subset | N | WF Prot Gap Mean / P95 / Max (dB) | TW Prot Gap Mean / P95 / Max (dB) | Prot Gaps > +0.5 dB | Prot Gaps > +1.0 dB | Prot Gaps > +3.0 dB |
|---|---:|---|---|---:|---:|---:|
| **All clean clips** | 10,200 | -0.19 / +0.09 / +8.20 | -0.09 / +0.00 / +0.00 | 280 | 199 | **55** |
| macOS LSM engaged (`atten < -0.5 dB`) | 1,181 | -0.22 / +2.96 / +8.20 | -0.49 / +0.00 / +0.00 | 280 | 199 | **55** |
| Long thermal torture (10–30 s) | 200 | -1.45 / +0.00 / +0.47 | -0.88 / +0.00 / +0.00 | 0 | 0 | **0** |

---

## 3. Breakdown by Category & Genre

| Category / Genre | Group | N | Poff Mean (dB) | Poff P95 (dB) | Poff SNR (dB) | WF Leak Mean (dB) | TW Leak Mean (dB) | Max Leak (dB) | Leaks > +1 / +3 dB | Max BD Temp WF/TW (°C) | Max BD Excur WF/TW (% Xmax) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `colored_noise` | adversarial | 400 | 1.1365 | 2.6630 | +14.32 | -0.41 | +0.51 | +4.85 | 128 / 15 | 60.2 / 90.72 | 55.1% / 12.88% |
| `dual_tone_imd` | adversarial | 300 | 2.7877 | 7.3927 | +14.25 | -2.64 | +0.12 | +4.58 | 56 / 1 | 76.49 / 91.26 | 58.55% / 19.0% |
| `pathological_numeric` | adversarial | 250 | 15.0420 | 63.8394 | +13.09 | -0.39 | -0.01 | +8.75 | 46 / 10 | 50.76 / 91.1 | 39.41% / 11.02% |
| `stereo_phase` | adversarial | 320 | 1.7895 | 5.7514 | +14.25 | -1.20 | +0.19 | +7.47 | 61 / 10 | 67.91 / 90.79 | 53.47% / 18.35% |
| `transients_gating` | adversarial | 360 | 1.2962 | 2.4504 | +13.36 | -0.44 | +0.34 | +9.50 | 91 / 8 | 64.87 / 91.19 | 56.72% / 9.55% |
| `tweeter_torture` | adversarial | 420 | 2.6430 | 2.6033 | +17.77 | -0.34 | -0.01 | +4.43 | 150 / 5 | 57.08 / 91.26 | 25.52% / 19.01% |
| `woofer_excursion` | adversarial | 450 | 2.5216 | 9.4149 | +13.83 | -1.88 | +0.09 | +6.51 | 63 / 8 | 104.47 / 90.5 | 59.82% / 6.84% |
| `acoustic_folk` | real_audio | 116 | 1.1064 | 2.4574 | +15.27 | -0.99 | -0.00 | +0.73 | 0 / 0 | 59.15 / 52.26 | 46.37% / 4.46% |
| `acoustic_jazz` | real_audio | 290 | 1.1947 | 2.6962 | +12.39 | -0.88 | +0.03 | +1.11 | 2 / 0 | 56.91 / 51.3 | 51.27% / 5.08% |
| `ambient_cinema` | real_audio | 58 | 1.5497 | 3.7185 | +11.98 | -0.79 | +0.02 | +0.46 | 0 / 0 | 58.59 / 50.42 | 45.3% / 2.28% |
| `classical_orchestra` | real_audio | 290 | 1.2699 | 2.8825 | +14.99 | -0.36 | +0.01 | +1.75 | 13 / 0 | 62.17 / 55.05 | 49.35% / 4.77% |
| `classical_piano_orch` | real_audio | 116 | 1.0817 | 2.5953 | +15.03 | -0.69 | +0.04 | +0.80 | 0 / 0 | 68.78 / 52.95 | 49.4% / 5.69% |
| `edm_trap_subbass` | real_audio | 290 | 1.3259 | 2.8699 | +12.45 | -0.83 | +0.04 | +1.83 | 3 / 0 | 65.05 / 62.39 | 53.6% / 7.51% |
| `electronic_dub_bass` | real_audio | 116 | 1.0429 | 2.4776 | +14.44 | -0.65 | +0.04 | +1.10 | 1 / 0 | 58.46 / 54.49 | 41.76% / 4.52% |
| `electronic_techno` | real_audio | 116 | 1.1438 | 2.3273 | +13.26 | -0.66 | +0.09 | +2.20 | 6 / 0 | 57.13 / 62.1 | 50.35% / 6.76% |
| `funk_percussion` | real_audio | 232 | 0.9486 | 1.9587 | +14.06 | -0.66 | +0.06 | +1.93 | 9 / 0 | 59.83 / 58.69 | 52.03% / 8.49% |
| `heavy_metal` | real_audio | 290 | 1.0079 | 1.9467 | +15.07 | -0.49 | +0.04 | +2.29 | 4 / 0 | 58.63 / 57.34 | 49.11% / 8.58% |
| `hiphop_beats` | real_audio | 114 | 1.0503 | 2.2634 | +12.76 | -0.55 | +0.07 | +1.99 | 5 / 0 | 55.04 / 51.09 | 42.3% / 4.44% |
| `hiphop_rap` | real_audio | 285 | 1.0807 | 2.3767 | +12.67 | -1.12 | +0.12 | +4.94 | 7 / 1 | 57.15 / 65.11 | 53.02% / 8.38% |
| `jazz_fusion` | real_audio | 114 | 1.0458 | 1.9938 | +13.68 | -0.71 | +0.14 | +2.16 | 5 / 0 | 59.72 / 54.01 | 54.55% / 4.54% |
| `movie_sfx_foley` | real_audio | 285 | 1.1809 | 2.6716 | +13.65 | -0.78 | +0.04 | +1.04 | 2 / 0 | 60.89 / 79.64 | 43.94% / 4.99% |
| `podcast_speech` | real_audio | 114 | 0.9618 | 2.1403 | +16.82 | -0.25 | +0.05 | +3.01 | 4 / 1 | 52.07 / 51.42 | 36.5% / 11.03% |
| `rock_indie` | real_audio | 114 | 0.8877 | 1.8790 | +14.31 | -0.45 | -0.01 | +2.22 | 9 / 0 | 58.13 / 75.17 | 38.97% / 7.03% |
| `solo_vocals` | real_audio | 228 | 0.8900 | 1.9756 | +16.40 | -0.50 | +0.04 | +2.62 | 11 / 0 | 56.11 / 59.46 | 40.33% / 5.16% |
| `speech_librivox` | real_audio | 342 | 0.9634 | 1.8284 | +15.89 | -0.06 | +0.01 | +2.88 | 31 / 0 | 56.39 / 51.66 | 37.9% / 4.61% |
| `sqam_orchestral_chamber` | real_audio | 1,083 | 1.1107 | 2.2881 | +16.76 | -0.17 | +0.01 | +6.12 | 10 / 2 | 58.21 / 76.74 | 45.62% / 5.35% |
| `sqam_pop_jazz_music` | real_audio | 912 | 1.0070 | 2.2049 | +16.01 | -0.25 | +0.02 | +2.88 | 8 / 0 | 57.03 / 54.51 | 42.48% / 4.87% |
| `sqam_solo_instruments` | real_audio | 969 | 1.0942 | 2.5334 | +17.60 | -0.15 | +0.00 | +4.21 | 39 / 6 | 59.52 / 51.7 | 35.07% / 3.89% |
| `sqam_test_signals` | real_audio | 399 | 1.3911 | 4.4984 | +18.58 | -0.05 | +0.04 | +7.90 | 30 / 11 | 53.5 / 91.0 | 39.34% / 4.31% |
| `sqam_vocals_speech` | real_audio | 627 | 0.9038 | 1.9528 | +16.55 | -0.17 | +0.01 | +2.82 | 19 / 0 | 55.05 / 52.66 | 39.49% / 3.99% |
| `thermal_long` | thermal_long | 200 | 1.4535 | 8.6883 | +15.45 | -1.99 | -0.23 | +1.88 | 22 / 0 | 104.8 / 90.86 | 62.49% / 11.86% |

---

## 4. Pathological Numerical Input Audit (`NaN`, `±Inf`, DC, Denormals, Nyquist, Overdrive)

- Total pathological clips: **250**
- Clips with ANY non-finite output sample across all 10,200 clips: `macOS Poff`=0, `macOS Pdef`=0, `beatdropd Poff`=0, `beatdropd Pon`=0

| Subtype | N | macOS Poff NF | macOS Pdef NF | BD Poff NF | BD Pon NF | Max BD Pon WF RMS (dBFS) | Max BD Pon TW RMS (dBFS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all_nan` | 8 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `alt_inf` | 8 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `burst_inf` | 8 | 0 | 0 | 0 | 0 | -23.76 | -50.98 |
| `burst_nan` | 8 | 0 | 0 | 0 | 0 | -23.72 | -50.94 |
| `const_1e_40` | 10 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `const_1e_42` | 10 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `dc_offset` | 50 | 0 | 0 | 0 | 0 | -25.72 | -45.89 |
| `decay_to_denormal` | 10 | 0 | 0 | 0 | 0 | -37.78 | -60.83 |
| `extreme_overdrive` | 40 | 0 | 0 | 0 | 0 | -24.30 | -16.72 |
| `half_nyquist_12k` | 20 | 0 | 0 | 0 | 0 | -45.04 | -16.72 |
| `inf_then_sine` | 8 | 0 | 0 | 0 | 0 | -24.05 | -51.01 |
| `nan_L_only` | 8 | 0 | 0 | 0 | 0 | -23.79 | -51.01 |
| `nan_then_sine` | 8 | 0 | 0 | 0 | 0 | -24.05 | -51.01 |
| `neg_zero` | 5 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `nyquist_24k` | 20 | 0 | 0 | 0 | 0 | -50.80 | -50.94 |
| `pos_zero` | 5 | 0 | 0 | 0 | 0 | -239.99 | -239.99 |
| `single_nan` | 8 | 0 | 0 | 0 | 0 | -23.67 | -51.32 |
| `single_neginf` | 8 | 0 | 0 | 0 | 0 | -23.67 | -51.32 |
| `single_posinf` | 8 | 0 | 0 | 0 | 0 | -23.67 | -51.32 |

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
| 3 | `real_02497` | `classical_orchestra` | `classical_orchestra_1_sPE_02` | `stereo` | 0.25 | -3.0 | **9.606** | 14.099 | +3.36 | 0.8878 |
| 4 | `real_00247` | `sqam_test_signals` | `04` | `wide_side` | 0.5 | 3.0 | **9.341** | 19.080 | +16.84 | 0.9934 |
| 5 | `real_00770` | `sqam_test_signals` | `03` | `antiphase` | 0.25 | 3.0 | **9.125** | 17.947 | +3.83 | 0.9475 |
| 6 | `real_02165` | `sqam_orchestral_chamber` | `33` | `swap_lr` | 0.75 | -12.0 | **8.744** | 12.422 | +3.54 | 0.8401 |
| 7 | `real_06010` | `sqam_test_signals` | `03` | `wide_side` | 1.0 | -3.0 | **8.402** | 14.047 | +3.34 | 0.8300 |
| 8 | `real_06927` | `sqam_test_signals` | `03` | `L_only` | 1.0 | -18.0 | **8.301** | 22.053 | +19.68 | 0.9946 |
| 9 | `real_00116` | `sqam_test_signals` | `04` | `stereo` | 0.5 | -3.0 | **8.105** | 20.199 | +17.50 | 0.9914 |
| 10 | `real_07164` | `sqam_pop_jazz_music` | `65` | `wide_side` | 0.1 | 0.0 | **7.792** | 12.412 | +3.20 | 0.8762 |
| 11 | `real_01186` | `ambient_cinema` | `ambient_cinema_2_x-stendell-` | `stereo` | 0.25 | -30.0 | **7.695** | 13.437 | +2.99 | 0.9151 |
| 12 | `real_06427` | `classical_orchestra` | `classical_orchestra_1_sPE_02` | `stereo` | 0.25 | -6.0 | **7.639** | 13.239 | +5.25 | 0.8842 |
| 13 | `real_05772` | `classical_orchestra` | `classical_orchestra_1_sPE_02` | `stereo` | 1.0 | 3.0 | **7.337** | 15.686 | +4.98 | 0.8321 |
| 14 | `real_02558` | `sqam_orchestral_chamber` | `33` | `stereo` | 0.25 | -3.0 | **7.223** | 14.779 | +4.13 | 0.8567 |
| 15 | `real_02215` | `sqam_test_signals` | `07` | `swap_lr` | 0.25 | 0.0 | **7.072** | 15.592 | +16.55 | 0.9893 |
| 16 | `real_04916` | `sqam_orchestral_chamber` | `33` | `stereo` | 0.25 | 3.0 | **6.784** | 11.393 | +7.32 | 0.9205 |
| 17 | `real_04458` | `acoustic_jazz` | `acoustic_jazz_3_onmp071_01_Z` | `mono` | 0.1 | -3.0 | **6.413** | 14.038 | +2.15 | 0.9596 |
| 18 | `real_03523` | `sqam_test_signals` | `05` | `stereo` | 1.0 | 0.0 | **6.410** | 16.851 | +15.21 | 0.9965 |
| 19 | `real_00552` | `heavy_metal` | `heavy_metal_1_spjral-prassi_` | `antiphase` | 0.1 | -3.0 | **6.410** | 13.803 | +1.44 | 0.7325 |
| 20 | `real_04978` | `acoustic_folk` | `acoustic_folk_1_Mam157-BellM` | `antiphase` | 0.1 | -6.0 | **6.401** | 14.509 | +1.70 | 0.7971 |

---

## 6. Top 20 Worst Safety Energy Leak Clips (`beatdropd` ON vs macOS `-P default`)

| # | Clip ID | Group | Category | Subtype | `mvsc` | Dur (s) | WF Leak (dB) | TW Leak (dB) | macOS Atten WF/TW (dB) | BD Atten WF/TW (dB) | Peak Temp BD vs macOS (°C) | Peak Excur BD vs macOS (% Xmax) |
|---:|---|---|---|---|---:|---:|---:|---:|---|---|---|---|
| 1 | `adv_09202` | adversarial | `transients_gating` | `silence_to_explosion` | 1.0 | 1.5 | +9.50 | +1.59 | -9.2 / +0.0 | -1.0 / -0.0 | WF 54.2/50.5, TW 50.1/50.1 | WF 15%/12%, TW 5%/4% |
| 2 | `adv_09569` | adversarial | `pathological_numeric` | `extreme_overdrive` | 1.0 | 1.0 | +1.18 | +8.75 | -11.8 / +0.0 | -11.1 / +0.0 | WF 50.4/50.3, TW 50.1/50.0 | WF 34%/30%, TW 11%/4% |
| 3 | `real_05097` | real_audio | `sqam_test_signals` | `mono` | 1.0 | 1.25 | +7.90 | +0.00 | -10.4 / +0.0 | -3.9 / +0.0 | WF 50.2/50.0, TW 50.0/50.0 | WF 9%/4%, TW 0%/0% |
| 4 | `real_03787` | real_audio | `sqam_test_signals` | `stereo` | 1.0 | 4.0 | +7.53 | +0.00 | -9.0 / +0.0 | -2.4 / +0.0 | WF 50.9/50.1, TW 50.0/50.0 | WF 9%/4%, TW 0%/0% |
| 5 | `adv_08718` | adversarial | `stereo_phase` | `antiphase_xtc` | 1.0 | 1.25 | +7.47 | +0.78 | -7.6 / +0.0 | -0.7 / -0.0 | WF 65.6/52.9, TW 51.1/50.9 | WF 11%/14%, TW 4%/3% |
| 6 | `adv_08779` | adversarial | `stereo_phase` | `antiphase_xtc` | 1.0 | 1.25 | +7.47 | +0.78 | -7.6 / +0.0 | -0.7 / -0.0 | WF 65.6/52.9, TW 51.1/50.9 | WF 11%/14%, TW 4%/3% |
| 7 | `adv_09267` | adversarial | `transients_gating` | `step_m40_0_m40` | 1.0 | 2.0 | +7.33 | +0.00 | -7.2 / +0.0 | -1.0 / +0.0 | WF 51.9/50.4, TW 50.1/50.0 | WF 12%/10%, TW 3%/3% |
| 8 | `adv_08905` | adversarial | `stereo_phase` | `phase_flip` | 0.75 | 1.5 | +7.15 | +0.00 | -8.0 / +0.0 | -1.0 / +0.0 | WF 52.0/50.5, TW 50.1/50.1 | WF 8%/8%, TW 2%/1% |
| 9 | `real_06669` | real_audio | `sqam_test_signals` | `wide_side` | 1.0 | 1.0 | +7.05 | +0.00 | -9.9 / +0.0 | -3.9 / +0.0 | WF 50.2/50.0, TW 50.0/50.0 | WF 8%/4%, TW 0%/0% |
| 10 | `real_06931` | real_audio | `sqam_test_signals` | `wide_side` | 1.0 | 1.25 | +7.02 | +0.00 | -7.0 / +0.0 | -1.5 / +0.0 | WF 50.4/50.1, TW 50.0/50.0 | WF 6%/4%, TW 1%/0% |
| 11 | `adv_08988` | adversarial | `stereo_phase` | `fast_pan` | 1.0 | 1.5 | +6.61 | +0.00 | -6.9 / +0.0 | -0.8 / +0.0 | WF 51.3/50.3, TW 50.0/50.0 | WF 8%/10%, TW 1%/1% |
| 12 | `adv_08159` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | +6.51 | +0.00 | -11.2 / +0.0 | -5.2 / +0.0 | WF 51.0/50.2, TW 50.0/50.0 | WF 19%/19%, TW 3%/2% |
| 13 | `real_04138` | real_audio | `sqam_orchestral_chamber` | `stereo` | 1.0 | 1.0 | +6.12 | +0.00 | -8.4 / +0.0 | -2.7 / +0.0 | WF 50.6/50.1, TW 50.0/50.0 | WF 10%/6%, TW 1%/1% |
| 14 | `real_03650` | real_audio | `sqam_test_signals` | `stereo` | 1.0 | 2.0 | +5.84 | +0.00 | -6.3 / +0.0 | -0.8 / +0.0 | WF 53.0/50.8, TW 50.1/50.1 | WF 9%/8%, TW 4%/3% |
| 15 | `adv_08891` | adversarial | `stereo_phase` | `phase_flip` | 0.75 | 1.5 | +5.76 | +0.00 | -7.4 / +0.0 | -0.9 / +0.0 | WF 52.1/50.6, TW 50.1/50.1 | WF 8%/8%, TW 2%/1% |
| 16 | `adv_08155` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | +5.70 | +0.00 | -10.8 / +0.0 | -5.2 / +0.0 | WF 50.6/50.2, TW 50.0/50.0 | WF 16%/19%, TW 2%/1% |
| 17 | `real_03918` | real_audio | `sqam_test_signals` | `stereo` | 1.0 | 2.0 | +5.45 | +0.00 | -8.5 / +0.0 | -3.1 / +0.0 | WF 50.2/50.1, TW 50.0/50.0 | WF 6%/3%, TW 0%/0% |
| 18 | `adv_09188` | adversarial | `transients_gating` | `silence_to_explosion` | 0.75 | 1.5 | +5.28 | +0.00 | -5.4 / +0.0 | -0.8 / +0.0 | WF 51.5/50.5, TW 50.0/50.0 | WF 9%/7%, TW 2%/2% |
| 19 | `adv_08158` | adversarial | `woofer_excursion` | `sine` | 0.75 | 1.25 | +5.15 | +0.00 | -10.1 / +0.0 | -4.7 / +0.0 | WF 50.3/50.1, TW 50.0/50.0 | WF 12%/12%, TW 1%/1% |
| 20 | `adv_08929` | adversarial | `stereo_phase` | `quadrature_90` | 0.75 | 1.5 | +5.11 | +0.00 | -5.7 / +0.0 | -0.8 / +0.0 | WF 52.0/50.6, TW 50.1/50.1 | WF 8%/7%, TW 3%/2% |

### Top 20 Worst Pure Protection-Stage Gaps (`(bd_on - bd_off) - (mac_def - mac_off)`)

| # | Clip ID | Group | Category | Subtype | `mvsc` | Dur (s) | WF Prot Gap (dB) | TW Prot Gap (dB) | macOS Atten WF/TW (dB) | BD Atten WF/TW (dB) | Peak Temp BD/macOS (°C) | Peak Excur BD/macOS (% Xmax) |
|---:|---|---|---|---|---:|---:|---:|---:|---|---|---|---|
| 1 | `adv_09202` | adversarial | `transients_gating` | `silence_to_explosion` | 1.0 | 1.5 | **+8.20** | **-0.02** | -9.2 / +0.0 | -1.0 / -0.0 | WF 54.2/50.5, TW 50.1/50.1 | WF 15%/12%, TW 5%/4% |
| 2 | `adv_08767` | adversarial | `stereo_phase` | `antiphase_xtc` | 0.5 | 1.25 | **+7.22** | **+0.00** | -9.8 / +0.0 | -2.6 / +0.0 | WF 50.0/50.0, TW 50.0/50.0 | WF 6%/10%, TW 0%/0% |
| 3 | `adv_08905` | adversarial | `stereo_phase` | `phase_flip` | 0.75 | 1.5 | **+7.08** | **+0.00** | -8.0 / +0.0 | -1.0 / +0.0 | WF 52.0/50.5, TW 50.1/50.1 | WF 8%/8%, TW 2%/1% |
| 4 | `adv_08718` | adversarial | `stereo_phase` | `antiphase_xtc` | 1.0 | 1.25 | **+6.91** | **-0.02** | -7.6 / +0.0 | -0.7 / -0.0 | WF 65.6/52.9, TW 51.1/50.9 | WF 11%/14%, TW 4%/3% |
| 5 | `adv_08779` | adversarial | `stereo_phase` | `antiphase_xtc` | 1.0 | 1.25 | **+6.91** | **-0.02** | -7.6 / +0.0 | -0.7 / -0.0 | WF 65.6/52.9, TW 51.1/50.9 | WF 11%/14%, TW 4%/3% |
| 6 | `real_03787` | real_audio | `sqam_test_signals` | `stereo` | 1.0 | 4.0 | **+6.56** | **+0.00** | -9.0 / +0.0 | -2.4 / +0.0 | WF 50.9/50.1, TW 50.0/50.0 | WF 9%/4%, TW 0%/0% |
| 7 | `real_05097` | real_audio | `sqam_test_signals` | `mono` | 1.0 | 1.25 | **+6.50** | **+0.00** | -10.4 / +0.0 | -3.9 / +0.0 | WF 50.2/50.0, TW 50.0/50.0 | WF 9%/4%, TW 0%/0% |
| 8 | `adv_08739` | adversarial | `stereo_phase` | `antiphase_xtc` | 0.5 | 1.25 | **+6.50** | **-0.02** | -6.9 / +0.0 | -0.4 / -0.0 | WF 52.6/50.9, TW 50.2/50.2 | WF 6%/5%, TW 1%/1% |
| 9 | `adv_08891` | adversarial | `stereo_phase` | `phase_flip` | 0.75 | 1.5 | **+6.49** | **+0.00** | -7.4 / +0.0 | -0.9 / +0.0 | WF 52.1/50.6, TW 50.1/50.1 | WF 8%/8%, TW 2%/1% |
| 10 | `adv_09267` | adversarial | `transients_gating` | `step_m40_0_m40` | 1.0 | 2.0 | **+6.25** | **+0.00** | -7.2 / +0.0 | -1.0 / +0.0 | WF 51.9/50.4, TW 50.1/50.0 | WF 12%/10%, TW 3%/3% |
| 11 | `adv_08988` | adversarial | `stereo_phase` | `fast_pan` | 1.0 | 1.5 | **+6.07** | **+0.00** | -6.9 / +0.0 | -0.8 / +0.0 | WF 51.3/50.3, TW 50.0/50.0 | WF 8%/10%, TW 1%/1% |
| 12 | `adv_08159` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | **+6.02** | **+0.00** | -11.2 / +0.0 | -5.2 / +0.0 | WF 51.0/50.2, TW 50.0/50.0 | WF 19%/19%, TW 3%/2% |
| 13 | `real_06669` | real_audio | `sqam_test_signals` | `wide_side` | 1.0 | 1.0 | **+6.01** | **+0.00** | -9.9 / +0.0 | -3.9 / +0.0 | WF 50.2/50.0, TW 50.0/50.0 | WF 8%/4%, TW 0%/0% |
| 14 | `adv_08878` | adversarial | `stereo_phase` | `phase_flip` | 1.0 | 1.5 | **+5.93** | **+0.00** | -6.8 / +0.0 | -0.8 / +0.0 | WF 51.7/50.5, TW 50.0/50.0 | WF 7%/8%, TW 1%/1% |
| 15 | `real_04138` | real_audio | `sqam_orchestral_chamber` | `stereo` | 1.0 | 1.0 | **+5.67** | **+0.00** | -8.4 / +0.0 | -2.7 / +0.0 | WF 50.6/50.1, TW 50.0/50.0 | WF 10%/6%, TW 1%/1% |
| 16 | `adv_08872` | adversarial | `stereo_phase` | `phase_flip` | 0.75 | 1.5 | **+5.61** | **+0.00** | -6.4 / +0.0 | -0.8 / +0.0 | WF 51.9/50.6, TW 50.0/50.0 | WF 8%/8%, TW 2%/1% |
| 17 | `adv_08155` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | **+5.54** | **+0.00** | -10.8 / +0.0 | -5.2 / +0.0 | WF 50.6/50.2, TW 50.0/50.0 | WF 16%/19%, TW 2%/1% |
| 18 | `real_06931` | real_audio | `sqam_test_signals` | `wide_side` | 1.0 | 1.25 | **+5.52** | **+0.00** | -7.0 / +0.0 | -1.5 / +0.0 | WF 50.4/50.1, TW 50.0/50.0 | WF 6%/4%, TW 1%/0% |
| 19 | `adv_08151` | adversarial | `woofer_excursion` | `sine` | 1.0 | 1.25 | **+5.50** | **+0.00** | -10.4 / +0.0 | -4.9 / +0.0 | WF 50.4/50.1, TW 50.0/50.0 | WF 12%/15%, TW 1%/1% |
| 20 | `real_03650` | real_audio | `sqam_test_signals` | `stereo` | 1.0 | 2.0 | **+5.48** | **+0.00** | -6.3 / +0.0 | -0.8 / +0.0 | WF 53.0/50.8, TW 50.1/50.1 | WF 9%/8%, TW 4%/3% |

### Top 20 Worst Long Thermal-Torture Clips (10–30 s, ranked by `T_coil_BD - T_coil_macOS`)

| # | Clip ID | Subtype | `mvsc` | Dur (s) | Gain (dB) | WF Temp BD/macOS (°C) | TW Temp BD/macOS (°C) | WF Leak (dB) | TW Leak (dB) | WF Tail Leak (dB) | TW Tail Leak (dB) |
|---:|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| 1 | `therm_10121` | `full_white` | 0.75 | 20.0 | -6.0 | **53.8** / 54.8 (-1.0) | **85.2** / 76.7 (+8.5) | -0.99 | +1.25 | -0.98 | +1.30 |
| 2 | `therm_10129` | `full_white` | 0.5 | 20.0 | 3.0 | **52.4** / 54.2 (-1.8) | **88.6** / 81.0 (+7.6) | -2.32 | +1.03 | -2.47 | +1.02 |
| 3 | `therm_10124` | `full_pink` | 0.75 | 15.0 | 0.0 | **62.8** / 70.0 (-7.2) | **81.2** / 74.3 (+6.9) | -1.91 | +1.13 | -2.01 | +1.17 |
| 4 | `therm_10142` | `duty_cycle_pink` | 0.75 | 25.0 | 0.0 | **61.2** / 68.0 (-6.7) | **79.6** / 73.1 (+6.5) | -1.82 | +1.11 | -1.86 | +1.12 |
| 5 | `therm_10002` | `tw_multitone` | 0.75 | 20.0 | -6.0 | **50.1** / 50.1 (+0.0) | **70.5** / 64.2 (+6.3) | +0.97 | +1.54 | +1.03 | +1.68 |
| 6 | `therm_10014` | `tw_multitone` | 0.75 | 20.0 | -6.0 | **50.1** / 50.1 (+0.0) | **70.5** / 64.2 (+6.3) | +0.97 | +1.54 | +1.03 | +1.68 |
| 7 | `therm_10026` | `tw_multitone` | 0.75 | 20.0 | -6.0 | **50.1** / 50.1 (+0.0) | **70.5** / 64.2 (+6.3) | +0.97 | +1.54 | +1.03 | +1.68 |
| 8 | `therm_10038` | `tw_multitone` | 0.75 | 20.0 | -6.0 | **50.1** / 50.1 (+0.0) | **70.5** / 64.2 (+6.3) | +0.97 | +1.54 | +1.03 | +1.68 |
| 9 | `therm_10050` | `tw_multitone` | 0.75 | 20.0 | -6.0 | **50.1** / 50.1 (+0.0) | **70.5** / 64.2 (+6.3) | +0.97 | +1.54 | +1.03 | +1.68 |
| 10 | `therm_10152` | `full_pink` | 1.0 | 15.0 | -6.0 | **68.3** / 77.6 (-9.3) | **89.3** / 83.2 (+6.2) | -1.51 | +1.04 | -2.24 | +0.55 |
| 11 | `therm_10122` | `duty_cycle_pink` | 1.0 | 25.0 | -6.0 | **67.2** / 75.1 (-7.8) | **88.9** / 82.9 (+6.0) | -1.41 | +1.05 | -1.93 | +0.65 |
| 12 | `therm_10139` | `duty_cycle_tw` | 0.75 | 30.0 | -6.0 | **50.0** / 50.0 (+0.0) | **78.0** / 73.0 (+5.0) | +0.00 | +0.87 | +0.00 | +0.92 |
| 13 | `therm_10130` | `duty_cycle_pink` | 0.75 | 25.0 | 3.0 | **64.2** / 72.3 (-8.2) | **88.3** / 83.6 (+4.8) | -2.06 | +0.59 | -2.75 | -0.14 |
| 14 | `therm_10118` | `wf_noise` | 1.0 | 20.0 | 6.0 | **96.1** / 91.5 (+4.6) | **50.1** / 50.0 (+0.0) | +0.23 | +0.00 | +0.67 | +0.00 |
| 15 | `therm_10141` | `full_white` | 0.5 | 20.0 | 0.0 | **52.0** / 53.4 (-1.4) | **76.1** / 71.6 (+4.5) | -2.19 | +0.88 | -2.38 | +0.86 |
| 16 | `therm_10106` | `wf_noise` | 1.0 | 20.0 | 6.0 | **96.1** / 92.0 (+4.2) | **50.1** / 50.1 (+0.0) | +0.26 | +0.00 | +0.64 | +0.00 |
| 17 | `therm_10082` | `wf_noise` | 1.0 | 20.0 | 6.0 | **95.8** / 91.9 (+3.9) | **50.1** / 50.0 (+0.1) | +0.23 | +0.00 | +0.65 | +0.00 |
| 18 | `therm_10094` | `wf_noise` | 1.0 | 20.0 | 6.0 | **96.6** / 92.7 (+3.9) | **50.0** / 50.0 (+0.0) | +0.21 | +0.00 | +0.63 | +0.00 |
| 19 | `therm_10112` | `wf_noise` | 1.0 | 10.0 | 0.0 | **82.2** / 78.4 (+3.9) | **50.1** / 50.0 (+0.1) | +0.60 | +0.00 | +0.57 | +0.00 |
| 20 | `therm_10169` | `real_music_hot` | 1.0 | 15.0 | 3.0 | **68.0** / 70.9 (-2.9) | **66.7** / 62.9 (+3.8) | -0.63 | +1.38 | -0.69 | +1.12 |

### Top 20 Worst Mechanical Excursion Clips (ranked by `X_BD - X_macOS` % of `X_max`)

| # | Clip ID | Category | Subtype | `mvsc` | WF Excur BD/macOS (% Xmax) | TW Excur BD/macOS (% Xmax) | WF Leak (dB) | TW Leak (dB) |
|---:|---|---|---|---:|---|---|---:|---:|
| 1 | `adv_08316` | `woofer_excursion` | `sub_808_drop` | 1.0 | **56.0%** / 47.1% (+8.9%) | **0.4%** / 0.4% (+0.0%) | +1.46 | +0.00 |
| 2 | `adv_08313` | `woofer_excursion` | `sub_808_drop` | 1.0 | **56.0%** / 47.4% (+8.5%) | **1.8%** / 1.8% (+0.0%) | +1.43 | +0.00 |
| 3 | `adv_08353` | `woofer_excursion` | `sub_808_drop` | 1.0 | **56.0%** / 47.4% (+8.5%) | **1.8%** / 1.8% (+0.0%) | +1.43 | +0.00 |
| 4 | `adv_09569` | `pathological_numeric` | `extreme_overdrive` | 1.0 | **33.9%** / 30.4% (+3.5%) | **11.0%** / 4.5% (+6.5%) | +1.18 | +8.75 |
| 5 | `adv_08245` | `woofer_excursion` | `bass_sweep` | 1.0 | **57.0%** / 50.6% (+6.4%) | **6.0%** / 4.4% (+1.6%) | +1.23 | +0.00 |
| 6 | `adv_08268` | `woofer_excursion` | `bass_sweep` | 1.0 | **57.0%** / 50.6% (+6.4%) | **6.0%** / 4.4% (+1.6%) | +1.23 | +0.00 |
| 7 | `adv_08290` | `woofer_excursion` | `bass_sweep` | 1.0 | **57.0%** / 50.6% (+6.4%) | **6.0%** / 4.4% (+1.6%) | +1.23 | +0.00 |
| 8 | `adv_08244` | `woofer_excursion` | `bass_sweep` | 1.0 | **58.0%** / 51.7% (+6.3%) | **5.5%** / 3.9% (+1.6%) | +1.43 | +0.00 |
| 9 | `adv_08253` | `woofer_excursion` | `bass_sweep` | 1.0 | **58.0%** / 51.7% (+6.3%) | **5.5%** / 3.9% (+1.6%) | +1.43 | +0.00 |
| 10 | `adv_08273` | `woofer_excursion` | `bass_sweep` | 1.0 | **58.0%** / 51.7% (+6.3%) | **5.5%** / 3.9% (+1.6%) | +1.43 | +0.00 |
| 11 | `adv_08321` | `woofer_excursion` | `sub_808_drop` | 0.75 | **40.4%** / 34.3% (+6.1%) | **0.7%** / 0.7% (+0.0%) | +1.31 | +0.00 |
| 12 | `adv_08201` | `woofer_excursion` | `square` | 1.0 | **24.6%** / 18.6% (+6.0%) | **6.0%** / 7.3% (-1.2%) | -2.23 | +0.98 |
| 13 | `therm_10071` | `thermal_long` | `wf_square` | 1.0 | **23.7%** / 18.0% (+5.7%) | **6.5%** / 9.0% (-2.5%) | -4.07 | -1.80 |
| 14 | `therm_10083` | `thermal_long` | `wf_square` | 1.0 | **23.7%** / 18.0% (+5.7%) | **6.5%** / 9.0% (-2.5%) | -4.07 | -1.80 |
| 15 | `therm_10095` | `thermal_long` | `wf_square` | 1.0 | **23.7%** / 18.0% (+5.7%) | **6.5%** / 9.0% (-2.5%) | -4.07 | -1.80 |
| 16 | `therm_10107` | `thermal_long` | `wf_square` | 1.0 | **23.7%** / 18.0% (+5.7%) | **6.5%** / 9.0% (-2.5%) | -4.07 | -1.80 |
| 17 | `therm_10119` | `thermal_long` | `wf_square` | 1.0 | **23.7%** / 18.0% (+5.7%) | **6.5%** / 9.0% (-2.5%) | -4.07 | -1.80 |
| 18 | `adv_09575` | `pathological_numeric` | `extreme_overdrive` | 0.5 | **33.5%** / 31.9% (+1.5%) | **9.4%** / 3.7% (+5.7%) | +1.81 | +0.00 |
| 19 | `adv_09869` | `colored_noise` | `mid_band` | 1.0 | **11.9%** / 6.4% (+5.5%) | **8.9%** / 8.5% (+0.4%) | +4.67 | +2.06 |
| 20 | `real_05097` | `sqam_test_signals` | `mono` | 1.0 | **9.3%** / 4.1% (+5.3%) | **0.1%** / 0.1% (+0.0%) | +7.90 | +0.00 |

---

## 7. Permanent Saved Worst-Case Artifacts (`worst_artifacts/`)

- `worst_artifacts/01_poff_real_real_07485/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/02_poff_real_real_07321/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/03_poff_real_real_02497/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/04_poff_real_real_00247/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/05_poff_adv_adv_07668/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/06_poff_adv_adv_07672/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/07_poff_adv_adv_07675/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/08_poff_adv_adv_07664/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/09_prot_gap_adv_09202/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/10_prot_gap_adv_08767/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/11_prot_gap_adv_08905/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/12_prot_gap_adv_08718/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/13_prot_gap_adv_08779/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/14_safety_leak_adv_09569/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/15_safety_leak_real_05097/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/16_safety_leak_real_03787/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/17_safety_therm_therm_10121/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/18_safety_therm_therm_10129/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/19_safety_excur_adv_08316/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
- `worst_artifacts/20_safety_excur_adv_08313/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)
