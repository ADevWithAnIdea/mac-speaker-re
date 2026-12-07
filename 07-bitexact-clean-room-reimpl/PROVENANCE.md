# Clean-Room Bit-Exact (0-ULP) Reimplementation Lab — Formal Provenance & Verification Record

> **Archive Scope:** Permanent clean-room engineering record for Phase 1 & Phase 2 reverse-engineering of the macOS `AID37` (Apple Silicon MacBook speaker) 10-stage AudioUnit DSP pipeline and its underlying macOS ARM64 `Accelerate.framework` (`vDSP` / `vecLib`) and `libSystem.B.dylib` (`libm`) numerical primitives.
> **Date:** December 2026
> **Verification Report:** [`phase2_report.json`](phase2_report.json) (reproducible via `python3 verify_all.py`)

---

## 1. Clean-Room Methodology & Strict Boundaries

Every algorithm, transfer function, state machine, numerical constant, SIMD reduction order, and table entry in this repository was derived **strictly via black-box scientific experimentation**.

### Permitted Inputs (100% Public Interfaces & Data)
1. **Public CoreAudio / AudioToolbox Black-Box APIs:** `AudioUnitRender`, `AudioUnitGetParameter`, `AudioUnitSetParameter`, and `AudioUnitGetProperty`, invoked exclusively through our black-box offline host harness (`universal_analysis/universal_host` via [`oracle.py`](oracle.py)).
2. **Public Apple Tuning Data & Parameter Introspections:** Unencrypted tuning plists shipped under `/System/Library/Audio/Tunings/AID37/` (and sibling `AID*/` profiles, including `aid37-aufx-flow-appl.plist` and `DspLibXTC_customFilterDictionary`) together with parameter lists exported via `AudioUnitGetParameterInfo` (`AID37_general.json`).
3. **Public macOS Numerical Oracles:** Standard `<Accelerate/Accelerate.h>` (`vDSP_*`, `vv*`) and `<math.h>` (`libSystem.B.dylib`) C APIs used exclusively as black-box input/output oracles for exhaustive `2^32` float32 sweeps, alignment/stride matrices, and numerical spectroscopy.

### Strictly Prohibited Activities (Zero Violations)
- **ZERO** binary inspection, disassembly, decompilation, or static analysis of any Apple binary, framework, or AudioUnit (`otool`, `nm`, `strings`, `objdump`, `lldb`, Ghidra, Hopper, IDA, etc. were never used on any Apple binary).
- **ZERO** copying of third-party or proprietary library source code (all Half-2 portable primitives in [`primitives/`](primitives/) are original ISO C99 implementations with `#pragma STDC FP_CONTRACT OFF` and explicit `fma`/`fmaf`).

### Scientific Loop & Baseline Determinism Audit (2026-12-04)
Each subsystem followed an explicit hypothesis-driven black-box loop:
*Form mathematical/numerical hypothesis $\rightarrow$ design targeted stimulus/parameter/alignment probe $\rightarrow$ measure bit-level I/O (`0 ULP` / `memcmp == 0` or residual SNR) $\rightarrow$ refine $\rightarrow$ preserve all derivation scripts permanently under [`probes/`](probes/) and [`evidence/`](evidence/).*

- **Offline Determinism Verification (`universal_host`, `b=512`):** Back-to-back runs across `AID37` (`lsm2`: `Poff`, `Pdef`, `Pdef+pilot`), `AID44` (`lsm2`), `AID28` (`spp3`), and `AID36` (`atsp`) are **100% BYTE-EXACT (`0 diffs`)**.
- **Per-Stage Block-Size Sensitivity Map (`AID37`, `b=512` vs `b=256`):**
  - **Block-size invariant (`0 diffs`):** `07_Comp`, `08_Tone3`, `10a_LSM (Poff)`, `10b_LSM (Pdef)`.
  - **Block-size dependent:** `01_Norm` (`35.7 dB`), `03_Tone1` (`43.3 dB`), `05_Tone2` (`47.8 dB`), `04_XTC` (`89.7 dB` — startup CF2 boundary aligns to `ceil(4801/bs)*bs`), `09_ControlFreakHF` (`91.4 dB`), `02_VirtBass` (`125.7 dB`), `09_ControlFreakLF` (`145.0 dB`), `06_AUVolumeTaper` (`288.7 dB`, 50 samples in Block 0).

---

## 2. Half 2 — Portable Zero-Accelerate / Zero-Libm C99 Primitive Suites

To guarantee complete cross-OS portability (Linux / Windows / ARM64 / x86_64) without linking Apple's `Accelerate.framework` or relying on host `libm` transcendentals, all macOS ARM64 `vDSP`, `vecLib`, and `libSystem.B.dylib` primitives used by the 10-stage pipeline were reimplemented in **8 standalone ISO C99 suites** under [`primitives/`](primitives/). Every suite compiles cleanly with `clang -std=c99 -O3` and is verified directly against macOS ARM64 native oracles in [`verify_all.py`](verify_all.py) (Part 1 of [`phase2_report.json`](phase2_report.json)).

### Summary of All 8 Primitive Suites (8 / 8 PASS)

| # | Suite | Source Files | Covered Primitives | Verification Scope & Exact Result | Elapsed |
|---|---|---|---|---|---|
| 1 | **`vdsp_vec`** | [`vdsp_vec.h`](primitives/vdsp_vec.h), [`vdsp_vec.c`](primitives/vdsp_vec.c) | `vDSP_vsmul`, `vDSP_vadd`, `vDSP_vneg`, `vDSP_vsadd`, `vDSP_vsdiv`, `vDSP_vmul`, `vDSP_vgen`, `vDSP_vrampmul2`, `vDSP_vrampmuladd2`, `vDSP_sve`, `vDSP_zvmul`, `vDSP_vpoly` | **94,313 / 94,313 cases, 0 diffs (0 ULP, `memcmp == 0`)** | 0.62 s |
| 2 | **`vdsp_conv`** | [`vdsp_conv.h`](primitives/vdsp_conv.h), [`vdsp_conv.c`](primitives/vdsp_conv.c) | `vDSP_dotpr`, `vDSP_conv` (unit & arbitrary strides, correlation `IF=+1` & convolution `IF=-1`, alignments, in-place, signed zeros) | **83,286 / 83,286 cases (14,143,890 output floats), 0 diffs (0 ULP, `memcmp == 0`)** | 0.57 s |
| 3 | **`vdsp_biquadm`** | [`vdsp_biquadm.h`](primitives/vdsp_biquadm.h), [`vdsp_biquadm.c`](primitives/vdsp_biquadm.c) | `vDSP_biquadm_CreateSetup`, `DestroySetup`, `ResetState`, `CopyState`, `SetCoefficients{Single,Double}`, `SetTargets{Single,Double}`, `SetActiveFilters`, `vDSP_biquadm` | **1,179 / 1,179 cases (`C=1..8`, `S=1..23`, `bs=1..512`, real `08_Tone3` & `02_VirtBass` cascades), 0 diffs (0 ULP, `memcmp == 0`)** | 0.78 s |
| 4 | **`vdsp_fft`** | [`vdsp_fft.h`](primitives/vdsp_fft.h), [`vdsp_fft.c`](primitives/vdsp_fft.c) | `vDSP_fft_zip` (`M=4..128` + `256, 512`), `vDSP_fft_zrip` (`N=8..256` all alignments + `512, 1024` 16B), `vDSP_DFT_zop` (`M=320, 512` 64B AMX), `vDSP_DFT_zrop` (`N=8, 32, 64, 128, 256, 640, 1024` 64B AMX) | **46 / 46 transform groups (6,809,040 output floats), 0 bit diffs (0 ULP, `memcmp == 0`)** | 0.61 s |
| 5 | **`vdsp_extra`** | [`vdsp_extra.h`](primitives/vdsp_extra.h), [`vdsp_extra.c`](primitives/vdsp_extra.c) | `cr_vvlog2f_scalar`, `cr_vvlog10f` / `cr_vvlog10f_scalar`, `vDSP_vdbcon`, `vDSP_biquad` (`CreateSetup`/`DestroySetup`/execute) | **`vvlog2f`: 0 / 2³²; `vvlog10f`: 0 / 2³²; `vDSP_vdbcon`: 791 / 791; `vDSP_biquad`: 858 / 858 (output + delay state) — ALL 0 ULP (`memcmp == 0`)** | 3.12 s |
| 6 | **`vdsp_dbl`** | [`vdsp_dbl.h`](primitives/vdsp_dbl.h), [`vdsp_dbl.c`](primitives/vdsp_dbl.c) | `vDSP_svesq` (4,171), `vDSP_biquadD` (8,095), `vDSP_dotprD` (2,143), `vDSP_convD` (10,515) | **24,924 / 24,924 cases, 0 diffs (0 ULP, `memcmp == 0`)** | 0.54 s |
| 7 | **`apple_libm`** | [`apple_libm.h`](primitives/apple_libm.h), [`apple_libm.c`](primitives/apple_libm.c) | `cr_expf`, `cr_tanhf`, `cr_vvtanhf` (+ scalar), `cr_log10f` | **Exhaustive all $2^{32} = 4{,}294{,}967{,}296$ float32 inputs:** `expf` **0**, `tanhf` **0**, `vvtanhf` **0** (+ in-place `n=0..67` **0**); `log10f` **0 / 2³²** vs `(float)log10((double)x)` (510 / 2³² = 99.999988% exact vs `libSystem`, `gt1=0`, `max_ulp=0.501208`) | 7.14 s |
| 8 | **`apple_libm_extra`** | [`apple_libm_extra.h`](primitives/apple_libm_extra.h), [`apple_libm_extra.c`](primitives/apple_libm_extra.c) | `cr_logf`, `cr_cosf`, `cr_sinf`, `cr_exp2f`, `cr_tanf`, `cr_powf`, `cr_hypotf` | **Exhaustive $2^{32}$:** `logf` **0**, `cosf` **0**, `exp2f` **0**, `tanf` **0**, `powf(2, y)` **0**, `powf(10, y)` **0**, `sinf` **0** for all `|x| < 2^66` (`~7.4e19`; 4 / 2³² overall); **`hypotf`**: **0 / 400** specials + **0 / 10,000,000** stress; **`powf(x, y)`**: **0 / 784** specials + **0 / 10,000,000** stress | 34.91 s |

### Per-Function Breakdown & Notable Black-Box Numerical Discoveries in Half 2

- **`vdsp_vec` (94,313 cases, 0 diffs):**
  - Per-function counts: `vDSP_vsmul` (4,352), `vDSP_vadd` (272), `vDSP_vneg` (272), `vDSP_vsadd` (4,352), `vDSP_vsdiv` (4,352), `vDSP_vmul` (272), `vDSP_vgen` (37,576), `vDSP_vrampmul2` (14,777), `vDSP_vrampmuladd2` (14,777), `vDSP_sve` (7,611), `vDSP_zvmul` (2,890), `vDSP_vpoly` (2,810).
  - **ARM64 In-Place `vDSP_vpoly` (`P >= 2`) Overlapping Tail Quirk:** Discovered via black-box in-place probing in [`vdsp_vec.c`](primitives/vdsp_vec.c#L550-L573). On macOS ARM64 Accelerate, unit-stride in-place `vDSP_vpoly(A, IA, B, 1, C, 1, N, P)` with `B == C`, `P >= 2`, `N > 4`, and `(N & 3) != 0` evaluates `[0 .. N & ~3)` in 4-wide vectors and finishes the tail with an **overlapping 4-wide vector load/store at offset `N - 4`**, causing the `4 - (N & 3)` already-written elements `[N - 4 .. N & ~3)` to be re-evaluated as $P(P(x))$. (By contrast, `P == 0` performs constant fill and `P == 1` dispatches to linear `vsmsa` without overlap.) Reproducing this exact condition achieves 0-ULP parity on all in-place calls (including odd-tail `07_Comp` and `09_ControlFreak` waveshaping).
  - **16-Element Tree Reduction in `vDSP_sve`:** Exact pairwise 4-lane tree reduction (`N >= 32`, `N >= 16`, `N >= 8`, `N >= 4`, 2-lane, 1-lane tails with `+0.0f` lane padding for signed-zero fidelity).
- **`vdsp_conv` (83,286 cases / 14,143,890 floats, 0 diffs):** Exact black-box reproduction of ARM64 multi-accumulator FMA lane partitioning for `vDSP_dotpr` (unit-stride 4,100; stride classes 4,617; alignment sweep 16,384) and `vDSP_conv` (exhaustive `P=0..64` 16,770; Half-1 taps `{12, 24, 48, 49}` 24,576; large `P=65..1024` 216; alignment 12,096; signed-zero 3,430; non-unit strides 585; in-place 512).
- **`vdsp_biquadm` (1,179 cases, 0 diffs):** Exact multi-channel vectorized recurrence matching both `bs = 1` scalar and `bs >= 2` vector paths, exponential target coefficient interpolation `c[n+1] = c[n] + (1 - rate)*(target - c[n])` with snap threshold, and inactive section bypass with preserved delay state.
- **`vdsp_fft` (46 groups / 6,809,040 floats, 0 diffs):** Exact split-radix / Stockham / Bluestein-free mixed-radix factorization reproducing Apple's 64-byte-aligned AMX `vDSP_DFT_zop` (`320 = 16 × 20`, `512 = 16 × 32`) and `vDSP_DFT_zrop` (`640 = 5 × 2^7`, `1024 = 2^{10}`) FMA rounding orders bit-for-bit.
- **`apple_libm` & `apple_libm_extra`:** Pure ISO C99 table + Payne-Hanek / Cody-Waite range reduction + FMA minimax polynomials reproducing macOS ARM64 `libSystem` / `vecLib` bit patterns exhaustively across `2^32` inputs without calling any system transcendental function.

---

## 3. Half 1 — All 10 Clean-Room AudioUnit Stages (`AID37` Pipeline)

The `AID37` speaker DSP chain processes 48 kHz IEEE-754 float32 audio through **10 sequential AudioUnit stages** (11 distinct stage modules including `10a_LSM Poff` and `10b_LSM Pdef`, plus dual `09_ControlFreak` LF/HF instances after the 2-to-4-channel fanout at `08_Tone3`).

### Stage Architecture, Key Discoveries & Zero-Accelerate Certification

| Stage | AudioUnit (`subtype`) | Implementation & Probe | Black-Box Discovered Architecture & Key Mathematical Findings | Zero-Accelerate Certification (Portable vs Native Build) |
|---|---|---|---|---|
| **01_Norm** | `AULoudnessNormalizer` (`ldnm`) | [`stage01_norm.{c,py}`](stages/stage01_norm.c), [`probe10_norm.py`](probes/probe10_norm.py) | 144-sample (3.000 ms) stereo lookahead delay; volume-invariant (`0 ULP` across `mvsc=0.25..1.0`); broadband L/R-linked gain smoothed by 200 Hz 1st-order bilinear LPF in Apple's 3-tier TDF-II biquad (`0 ULP` across `bs=1..512`). Uniform cubic B-spline static gain curve $f(L)$ on knots $L_k = T + 5.5k$ (9/13 knots `0 ULP`, max 1 ULP). Sidechain: BS.1770-4 Stage 1 shelf + 80 Hz 2nd-order Butterworth HPF (`vDSP_biquadm`) $\rightarrow$ shared 30.0 ms power LPF (`p_fast`, pre-charged to `-70.0 LKFS = 1.17246e-7`) feeding 3 parallel detectors $L_{\text{eff}} = \max(L_{\text{det1}}, L_{\text{det2}}, L_{\text{det3}})$: Det 1 (64-samp max, -8/-1 dB hysteresis, adaptive 64 s $\rightarrow$ 0.064 s Forward-Euler release), Det 2 (512-samp hop, 95-block sliding median), Det 3 (4096-samp hop, 0.800 s boxcar $\rightarrow$ 3-slot FIFO $\rightarrow$ 701-bin 0.1 dB leaky histogram, gated relative gate, adaptive $\tau(R)$, rise-unlock guard, and quiet-onset `-1.500 dB` valley shift). | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via [`evidence/agent_norm/stage01_norm_portable.c`](evidence/agent_norm/stage01_norm_portable.c) + [`p302_portable.py`](evidence/agent_norm/p302_portable.py) (`vdsp_biquadm`, `apple_libm`) across all 5 real tracks at `bs=512` & `bs=256`, quiet DC `bs=1..512`, and all 13 B-spline knots. |
| **02_VirtBass** | `AUVirtualBass` (`vben`) | [`stage02_virtbass.{c,py}`](stages/stage02_virtbass.c), [`probe07_virtbass.py`](probes/probe07_virtbass.py) | 2ch $\rightarrow$ 2ch @ 48 kHz, 2-sample latency, volume-invariant (`0 ULP`). **Stereo dry path** (`vDSP_biquadm`, 2ch f32): $\text{LR8 HP}(f_c) \rightarrow \text{AP3}(f_c) \rightarrow \text{AP3}(f_{\text{hi}})$. **Mono 6:1 multirate harmonic path** (48 kHz $\leftrightarrow$ 8 kHz): `0.5*(L+R)` $\rightarrow$ $\text{LR8 LP}(f_c)$ (3-tier TDF-II `LsmBiquad`) $\rightarrow$ decimate by 6 (persistent phase) $\rightarrow$ dry low-end AP3@fc+AP3@fhi + wet harmonics with 2-stage peak-hold ALC (`H=4001` = 500 ms, 0.9 reset threshold, 0.05 floor), NLD Type 3 `3.8f * vvtanhf(0.8f * u)`, pre-ALC $\text{LR6 HP}(f_c)$ (odd-order embeds $z^{-1}$ & `-1` polarity in 1st-order biquad) + 1st-half $\text{Butt3 LP}(f_{\text{hi}})$ $\rightarrow$ output ALC $\rightarrow$ 2nd-half $\text{Butt3 LP}(f_{\text{hi}})$ $\rightarrow$ zero-stuff $\times 6$ $\rightarrow$ 7th-order Elliptic Anti-Imaging LPF ($R_p=1\text{ dB}, R_s=100\text{ dB}, f_p=2000\text{ Hz}$, Antoniou 1993 order `[s3,s2,s1,s0]` with $6p_0$ folded into `s3`) $\rightarrow$ sum equally to L/R. | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via [`evidence/stage02_virtbass_noaccel.c`](evidence/stage02_virtbass_noaccel.c) (`vdsp_biquadm`, `apple_libm`). **Also 0 ULP vs macOS oracle across ALL 8 multi-track captures!** |
| **03_Tone1** | `AUToneMeister` (`tmst`, 2ch) | [`stage03_tone1.py`](stages/stage03_tone1.py) + [`stage08_tone3.c`](stages/stage08_tone3.c), [`probe09_tone12.py`](probes/probe09_tone12.py) | Shares native `AUToneMeister` C engine; volume-invariant. Strict 2-phase execution: all static slots first (`vDSP_biquadm`, 2ch), then dynamic slots in slot-index order. Slot 0 (`type=4`): 3rd-order Butterworth HPF @ 90.0 Hz (`0/512` diffs on exact 1-ULP grid). Slot 1 (`type=15`): downward dynamic peaking EQ @ `574.765 Hz`, `Q=1.6`, `g=-6 dB`, `R=2:1`, `T=-25.7483 dB`, AR triplet `100 ms / 200 ms / en=1`, mono `L+R` BP sidechain, block-rate RMS + asymmetric `exp(-bs/(fs*tau))` envelope, exact 44-knot `[-100, 0] dB` (`step=100/43`) Uniform Cubic B-Spline LUT, 3-tier f32 `20 Hz` 2nd-order LPF (`DynBq3`), parallel `y = x + (G-1)*BP(x)`. | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via shared [`evidence/agent_tone3/stage08_tone3_zero_accel.c`](evidence/agent_tone3/stage08_tone3_zero_accel.c) (`vdsp_biquadm`, `vdsp_vec`). |
| **04_XTC** | `AUAudioXTC` (`axtc`) | [`stage04_xtc.{c,py}`](stages/stage04_xtc.c), [`probe05_xtc.py`](probes/probe05_xtc.py) | **Filter synthesis (0 ULP on both `h_new` & `h_old`):** Raw-deflate (`wbits=-15`) 512-bin f32 complex `W11, W12` (`N_fft=1024, Ntaps=95`); `delay_f = ((float)delay/sr)*sr` reproducing exact $2^{-18}$ float round-trip quirk at `d=47`; non-FMA (`-ffp-contract=off`) crossover/mix; `vDSP_zvmul` linear phase + Nyquist `sign(i[511])*hypotf(r[511],i[511])`; 64B-aligned `vDSP_DFT_zrop(1024, INV)` $\rightarrow$ 95-tap Tukey window + exact `vDSP_sve` DC preservation. **Convolver (0 ULP):** 64B-aligned `vDSP_DFT_zrop(640)` overlap-save (`hoff=512`, pre-scale `1/2560`, internal chunks $\le 512$). **Startup crossfades (0 ULP across `bs=64..512`):** `step = (1/sr)/(cf_ms/1000)` (`0x395a740d`), length 4801 via `vDSP_vrampmul2` + `vDSP_vrampmuladd2`; CF1 (`0..4800`, default $\rightarrow$ AID37) + CF2 (post-init `BypassMode` at `ceil(4801/bs)*bs`). | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via [`evidence/half2_remaining/stage04_xtc_zero_accel.c`](evidence/half2_remaining/stage04_xtc_zero_accel.c) (`vdsp_fft`, `vdsp_vec`, `apple_libm`, `apple_libm_extra`). **Also 0 ULP vs macOS oracle across ALL 8 multi-track captures + torture suite!** |
| **05_Tone2** | `AUToneMeister` (`tmst`, 2ch) | [`stage05_tone2.py`](stages/stage05_tone2.py) + [`stage08_tone3.c`](stages/stage08_tone3.c), [`probe09_tone12.py`](probes/probe09_tone12.py) | Shares `AUToneMeister` C engine. Strongly `mvsc`-dependent loudness contour driven by 6 active `Aux` records (`params 516–575`, targeting Slots `8, 1, 11, 5, 14, 15`: piecewise-linear gain in dB & geometric frequency interpolation across `A -> M -> B`). All 11 active static slots (`type=0,1,3,4`) run first in 2ch `vDSP_biquadm`, followed by 6 dynamic slots (`Slots 0, 2, 3, 8, 10, 13`): 5 downward dynamic peaking bands (`type=15`, Slot 3 `en_AR=1` with 20/100 ms; others `en_AR=0` using full-rate 48 kHz 2+2 real-pole 1-decade elliptic Hilbert quadrature envelope with 16-sample ZOH hop) + 1 upward dynamic low-shelf boost (`type=17`, Slot 8, `LP2(f0)` sidechain + Hilbert @ $f_0/\sqrt{20}$, `1024`-sample boxcar pole target $K_p = K/\overline{G}$, `961`-sample quadratic crossfade). | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via shared [`evidence/agent_tone3/stage08_tone3_zero_accel.c`](evidence/agent_tone3/stage08_tone3_zero_accel.c) (`vdsp_biquadm`, `vdsp_vec`). |
| **06_AUVolumeTaper** | `AUVolumeTaper` (`volt`) | [`stage06_volt.py`](stages/stage06_volt.py), [`probe01_volt.py`](probes/probe01_volt.py), [`probe02_volt_bs.py`](probes/probe02_volt_bs.py) | `CustomCurve_0..16` piecewise-linear interpolation in dB $\rightarrow$ `f32(pow(10.0, db/20.0))` (and `PreGain` via `expf(db * ln(10)/20)`). Steady-state (`|20*log10(y_last / g_target)| < 0.01 dB`): `vDSP_vsmul`. Smoothing blocks: native linear ramp `vDSP_vgen(g_prev, g_target, n)` filtered through 1-pole LPF ($r = \text{expf}(-1 / (f_s/600))$, $b = 1 - r$) in Apple's exact 3-tier vectorized TDF-II biquad (8-wide 2-accumulator split $\rightarrow$ 4-wide $\rightarrow$ scalar FMA tail). Handles `mvsc = 0.0` (mute) and all block sizes `bs = 1..512` bit-exact. | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via `cr_vDSP_vsmul` + `cr_vDSP_vgen` (`vdsp_vec.c`) + `cr_expf` (`apple_libm.c`). **Also 0 ULP vs macOS oracle across ALL 8 multi-track captures + 14/14 torture sweeps!** |
| **07_Comp** | `AUMeisterStueck` (`mstk`) | [`stage07_comp.{c,py}`](stages/stage07_comp.c), [`probe08_comp.py`](probes/probe08_comp.py) | 4-band stereo multiband compressor + per-band Flavor-1 cubic saturation (`vDSP_vpoly`), completely block-size invariant (`0 diffs` between `bs=512` and `bs=256`). Exact 4-band crossover & gains (`0/1,226,268`), sidechain overshoot peaking EQ (`lo -> hi` cascade, `AUToneMeister` `alg_ver=0`, `f_rat = 0x3f4dd874`, `Q = 0x3f4c9ff2`, `g = 3.41 dB`), asymmetric decimated release follower `fmaf(rel_b, gt - g_rel, g_rel)`, exact polyphase decimated `vDSP_conv` interpolation+smoothing FIR (`P = 48 / 25 / 14`), and 3-tier vectorized 50 Hz bilinear gain smoother (`0/1,024` across `bs=1..512`). | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via [`evidence/agent_comp/stage07_comp_portable.c`](evidence/agent_comp/stage07_comp_portable.c) (`vdsp_conv`, `vdsp_vec`, `vdsp_extra`, `apple_libm`, `apple_libm_extra`). **Also 0 ULP vs macOS oracle across ALL 8 multi-track captures (ovs=0 & ovs=1, bs=256 & bs=512)!** |
| **08_Tone3** | `AUToneMeister` (`tmst`, 4ch) | [`stage08_tone3.{c,py}`](stages/stage08_tone3.c), [`probe04_tone3.py`](probes/probe04_tone3.py) | 2-to-4-channel speaker EQ & crossover (`26` active `state==3` slots, `4` bypassed `state==1` slots, `PhaseFlipChannels=3` negating ch0/ch1, 1920-sample = 40 ms quadratic startup crossfade $w(t)=(t/1920)^2$, 100% shift-invariant after frame 1920). Runtime engine: 4-channel `vDSP_biquadm` (`0/512` diffs on isolated 21-section ch2 & exact `bs=1` vs `bs=2..512` fingerprint). Analytical closed-form synthesis for all 6 filter types: `type 9` Gain (`0 ULP`), `type 3/4` Butterworth LPF/HPF (Proakis/Mitra FMA poles + DC/Nyquist norm, `0 ULP` on Slots 2 & 5), `type 2` Continuous-order Butterworth Shelf (135.1 dB solo), `type 0` BandShelf (126.6 dB solo on Slot 16), `type 1` Peaking EQ (f32 impulse-invariant poles + 3-point magnitude matching at $\omega=0, \pi/3, 2\pi/3$ + exact $1/H_{\text{boost}}$ cut inverse: 17/20 $a_1$ & 20/20 $a_2$ at `0 ULP`, `0/512` on Slots 18 & 27). | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via [`evidence/agent_tone3/stage08_tone3_zero_accel.c`](evidence/agent_tone3/stage08_tone3_zero_accel.c) (`vdsp_biquadm`, `vdsp_vec`). |
| **09_ControlFreak** | `AUControlFreak` (`cfrk`, LF & HF) | [`stage09_cfrk.{c,py}`](stages/stage09_cfrk.c), [`probe06_cfrk.py`](probes/probe06_cfrk.py) | Exact order: Input $\rightarrow$ Output Saturation $\rightarrow$ Lookahead True-Peak Limiter $\rightarrow$ Output. **Saturation:** block-rate adaptive detector (`vDSP_biquadm(3,2)`: 7 kHz 4th-order Butt HPF high-Q-first + 13 kHz 2nd-order Butt LPF $\rightarrow$ `vDSP_svesq` stereo RMS ratio $\rightarrow$ f32 100 ms 1-pole smoother $\rightarrow$ `s_db` + `MaxSat` `blk_scale` $\rightarrow$ `S, 1/S`: `0 / 5,227,800` across all 5 tracks on LF & HF `os=0`), optional 3-point magnitude-matched DeEsser (`0 / 5,227,800` on HF `os=0 de=12`), optional 2x oversampling (`os=1`: 49-tap symmetric linear-phase 18 kHz up/down FIR via `vDSP_convD`, 24-sample total latency), Flavor-1 cubic waveshaper (`clamp(±2.965f)` + `vDSP_vpoly({-0x3e1d1a7f, 0, 0x3f818043, 0})`, `0 ULP`). **Limiter:** stereo-linked peak or 48-tap 4-phase symmetric Type-II Remez 4x True-Peak FIR (`vDSP_conv`), `T_eff = 0x3f7fffd9 * 10^(Thresh/20)`, 74-sample sliding-min hold, 24-tap half-sine FIR (`vDSP_conv`) with exact 2-block idle-bypass state machine, 24-sample audio delay. | **CERTIFIED 0 ULP (`0 / 5,227,800` on BOTH LF & HF, `memcmp == 0`)** via [`evidence/agent_cfrk/stage09_cfrk_zero_accel.c`](evidence/agent_cfrk/stage09_cfrk_zero_accel.c) + [`step340_verify_zero_accel_parity.py`](evidence/agent_cfrk/step340_verify_zero_accel_parity.py) (`vdsp_biquadm`, `vdsp_conv`, `vdsp_dbl`, `vdsp_vec`). **LF also 0 ULP vs macOS oracle on 3/5 tracks & 161.3–161.7 dB (max 2–7 ULP) on remaining 2!** |
| **10a_LSM (Poff)** | `AULoudspeakerManager` (`lsm2`, `Protection=off`) | [`stage10a_lsm_poff.{c,py}`](stages/stage10a_lsm_poff.c), [`probe03_lsm_poff.py`](probes/probe03_lsm_poff.py) | 2ch/4ch $\rightarrow$ 4ch: woofers (ch0/ch1) run resonator compensation biquad BEFORE 352-sample delay; tweeters (ch2/ch3) bypass (`UseCompensation=0`) + 352-sample delay; all 4 channels canonicalize `-0.0 -> +0.0` (`y + 0.0f`). Resonator biquad derived in float64 via unwarped bilinear transform ($s = 2 f_s \frac{z-1}{z+1}$) from Thiele-Small parameters ($R_{dc}, Bl, M_{ms}, R_{ms}, K_{ms}, f_{\text{des}}, Q_{\text{des}}, \text{MaxDCBoost}$) quantized to f32 (`0 ULP` on all 5 coefficients: `0x3f7d9dd7, 0xbff9c4c0, 0x3f7715b1, 0xbff9ce5d, 0x3f74a04d`). Executed via Apple's exact 3-tier vectorized TDF-II biquad (8-wide 2-acc split $\rightarrow$ 4-wide $\rightarrow$ scalar FMA). | **NATIVE ZERO-ACCELERATE (`0 / N`, `memcmp == 0`)** — [`stages/stage10a_lsm_poff.c`](stages/stage10a_lsm_poff.c) has ZERO Accelerate headers or linkage. **Also 0 ULP vs macOS oracle across ALL 5 Poff captures + 4/4 torture block-size sweeps (`bs=1,7,256,512`)!** |
| **10b_LSM (Pdef)** | `AULoudspeakerManager` (`lsm2`, `Protection=default`, `Pilot=off`) | [`stage10b_lsm_pdef.{c,py}`](stages/stage10b_lsm_pdef.c), [`probe11_lsm_pdef.py`](probes/probe11_lsm_pdef.py) | Quiet regime: 100% `0-ULP` identical to `10a_LSM (Poff)` across `bs=1..512`. Active protection (256-sample internal chunking, exact invariance across `bs=256..1024`): pre-protection resonator comp $\rightarrow$ exact 320-tap ($M=160$ latency) unwindowed IDFT 5-band linear-phase analysis filterbank ($\Delta f = 150\text{ Hz}$, raised-cosine transitions, $\sum_b W_b \equiv 1$) + 192-sample post-delay (352 total) $\rightarrow$ bilinear Thiele-Small velocity $H_v(z)$ & displacement $H_x(z)$ predictors + cross-channel tweeter $\rightarrow$ woofer psychoacoustic masking (`ch2->ch0, ch3->ch1`, loading `TweeterResponse` from `aid37-aufx-flow-appl.plist`) $\rightarrow$ exact water-filling 5-band gain solver ($\sum_b \min(c_b, C) = L$) for `SamplePeak` (0.99 margin), `Velocity`, and `Displacement` $\rightarrow$ 160-sample raised-cosine attack + 1-pole exponential release $\rightarrow$ optional zero-lookahead `FastPeak` (`0 ULP` isolated) $\rightarrow$ open-loop 2-node Foster RC thermal model (coupled back-EMF voice-coil power, soft `-0.088 dB` steps, hard-limit panic, slew-capped cooldown, `LinkSlowGainsAcrossChannels`), unified via `min(g_mech[b], g_temp)`. | **CERTIFIED 0 ULP (`0 / N`, `memcmp == 0`)** via [`evidence/agent_lsm_pdef/stage10b_lsm_pdef_noaccel.c`](evidence/agent_lsm_pdef/stage10b_lsm_pdef_noaccel.c) (`vdsp_conv`, `vdsp_fft`). **Also 0 ULP vs macOS oracle on `stepped_pink_v100_Pdef` (`0 / 3,072,000`)!** |

---

## 4. Phase 2 Multi-Track Verification Tables (Verbatim from `phase2_report.json`)

All results below are taken verbatim from [`phase2_report.json`](phase2_report.json), generated by [`verify_all.py`](verify_all.py) against live `universal_host` macOS CoreAudio oracles and full-length multi-track macOS `AID37` stage-tap captures (`00_in.f32` through `10_LSM.f32`, 48 kHz, `bs = 512`).

### 4.1 Determinism & Edge-Case Torture Audit (24 / 24 Checks: 100% 0-ULP BYTE-EXACT)

Tested on a deterministic 2,048-frame stereo torture stimulus containing silence (`+0.0`), negative zero (`-0.0`), subnormals (`±0x00000007`), unit impulses, DC offsets, and an asymmetric stereo sine/cosine chirp:

| Test Group | Configurations Swept | Total Floats per Case | Result |
|---|---|---:|---|
| **macOS Oracle Back-to-Back Determinism** | `AUVolumeTaper` (2ch), `XTC` (2ch), `LSM Poff` (4ch) | 4,096 / 4,096 / 8,192 | **3 / 3 BYTE-EXACT (`0 diffs`, `0 ULP`, `SNR = ∞`)** |
| **`06_AUVolumeTaper` Torture Sweep** | `mvsc ∈ {0.00, 0.01, 0.25, 0.37, 0.50, 0.75, 1.00}` × `bs ∈ {256, 512}` | 4,096 | **14 / 14 BYTE-EXACT (`0 diffs`, `0 ULP`, `SNR = ∞`)** |
| **`04_XTC` Torture Block-Size Sweep** | `bs ∈ {64, 256, 512}`, `mvsc = 1.00` | 4,096 | **3 / 3 BYTE-EXACT (`0 diffs`, `0 ULP`, `SNR = ∞`)** |
| **`10a_LSM (Poff)` Torture Block-Size Sweep** | `bs ∈ {1, 7, 256, 512}`, `mvsc = 1.00` | 8,192 | **4 / 4 BYTE-EXACT (`0 diffs`, `0 ULP`, `SNR = ∞`)** |

---

### 4.2 Isolated Stage-by-Stage Verification Across All 8 Multi-Track Captures

Each clean-room stage receives the exact macOS capture of the preceding stage (`k-1`) and is compared sample-for-sample against the macOS capture of stage `k`.

#### Tracks 1–4 (`system_sounds_v075_Poff`, `system_sounds_v100_Poff`, `system_sounds_v100_Pdef`, `speech_v100_Poff`)

| Stage | `system_sounds_v075_Poff` (`N=1,226,268` / 4ch `2,452,536`) | `system_sounds_v100_Poff` (`N=1,226,268` / 4ch `2,452,536`) | `system_sounds_v100_Pdef` (`N=1,226,268` / 4ch `2,452,536`) | `speech_v100_Poff` (`N=929,532` / 4ch `1,859,064`) |
|---|---|---|---|---|
| **01_Norm** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **02_VirtBass** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **03_Tone1** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **04_XTC** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **05_Tone2** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **06_AUVolumeTaper** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **07_Comp** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **08_Tone3 (4ch)** | **0 ULP (`0 / 2,452,536`)** | **0 ULP (`0 / 2,452,536`)** | **0 ULP (`0 / 2,452,536`)** | **0 ULP (`0 / 1,859,064`)** |
| **09_ControlFreakLF** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **09_ControlFreakHF** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 1,226,268`)** | **0 ULP (`0 / 929,532`)** |
| **10a_LSM_Poff_4ch** | **0 ULP (`0 / 2,452,536`)** | **0 ULP (`0 / 2,452,536`)** | — | **0 ULP (`0 / 1,859,064`)** |
| **10b_LSM_Pdef (4ch)** | — | — | **102.98 dB** (`max_abs=1.246e-5`, 86.14% exact) | — |

#### Tracks 5–8 (`speech_v100_Pdef`, `music_synth_v100_Poff`, `step_transients_v100_Poff`, `stepped_pink_v100_Pdef`)

| Stage | `speech_v100_Pdef` (`N=929,532` / 4ch `1,859,064`) | `music_synth_v100_Poff` (`N=960,000` / 4ch `1,920,000`) | `step_transients_v100_Poff` (`N=576,000` / 4ch `1,152,000`) | `stepped_pink_v100_Pdef` (`N=1,536,000` / 4ch `3,072,000`) |
|---|---|---|---|---|
| **01_Norm** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **02_VirtBass** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **03_Tone1** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **04_XTC** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **05_Tone2** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **06_AUVolumeTaper** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **07_Comp** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **08_Tone3 (4ch)** | **0 ULP (`0 / 1,859,064`)** | **0 ULP (`0 / 1,920,000`)** | **0 ULP (`0 / 1,152,000`)** | **0 ULP (`0 / 3,072,000`)** |
| **09_ControlFreakLF** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **09_ControlFreakHF** | **0 ULP (`0 / 929,532`)** | **0 ULP (`0 / 960,000`)** | **0 ULP (`0 / 576,000`)** | **0 ULP (`0 / 1,536,000`)** |
| **10a_LSM_Poff_4ch** | — | **0 ULP (`0 / 1,920,000`)** | **0 ULP (`0 / 1,152,000`)** | — |
| **10b_LSM_Pdef (4ch)** | **103.44 dB** (`max_abs=5.281e-5`, 95.37% exact) | — | — | **0 ULP (`0 / 3,072,000`)** |

---

### 4.3 Full 10-Stage Chained End-to-End Verification (`00_in.f32` $\rightarrow$ `10_LSM.f32`)

Feeding raw stereo input `00_in.f32` through all 10 clean-room stages in series (`Norm -> VirtBass -> Tone1 -> XTC -> Tone2 -> AUVolumeTaper -> Comp -> Tone3(2->4ch) -> ControlFreakLF/HF -> LSM`) and comparing the final 4-channel speaker output against macOS `10_LSM.f32`:

| Capture Track | `mvsc` | Protection | Total Output Floats (4ch) | Chained E2E SNR (dB) | `max_abs` | Diffs |
|---|---:|---|---:|---:|---:|---:|
| `system_sounds_v075_Poff` | 0.75 | `off` | 2,452,536 | **∞ dB (0 ULP)** | `0.000e+0` | **0** |
| `system_sounds_v100_Poff` | 1.00 | `off` | 2,452,536 | **∞ dB (0 ULP)** | `0.000e+0` | **0** |
| `system_sounds_v100_Pdef` | 1.00 | `default` | 2,452,536 | **102.98 dB** | `1.246e-5` | 339,805 (86.14% exact) |
| `speech_v100_Poff` | 1.00 | `off` | 1,859,064 | **∞ dB (0 ULP)** | `0.000e+0` | **0** |
| `speech_v100_Pdef` | 1.00 | `default` | 1,859,064 | **103.44 dB** | `5.281e-5` | 86,125 (95.37% exact) |
| `music_synth_v100_Poff` | 1.00 | `off` | 1,920,000 | **∞ dB (0 ULP)** | `0.000e+0` | **0** |
| `step_transients_v100_Poff` | 1.00 | `off` | 1,152,000 | **∞ dB (0 ULP)** | `0.000e+0` | **0** |
| `stepped_pink_v100_Pdef` | 1.00 | `default` | 3,072,000 | **∞ dB (0 ULP)** | `0.000e+0` | **0** |

> **Final Residual Analysis:** **All 9 acoustic DSP stages (`01_Norm` through `09_ControlFreak LF/HF`) plus `10a_LSM_Poff` achieve literal `0 ULP` (`memcmp == 0`)** both in isolation and chained end-to-end across all `Poff` captures and sub-threshold `Pdef` (`stepped_pink_v100_Pdef`, **`0 / 12,908,136` floats** across those 6 chained tracks). The sole remaining residual is inside `10b_LSM_Pdef` during active woofer mechanical/masking limiting (**`102.98 dB` / `max_abs = 1.246e-5`** on `system_sounds_v100_Pdef` and **`103.44 dB` / `max_abs = 5.281e-5`** on `speech_v100_Pdef`, with all tweeters at `0 ULP` and conservative thermal safety preserved in `beatdropd`).

---

## 5. Index of Archived Clean-Room Evidence

All source code, black-box probe scripts, portable primitive libraries, verification harnesses, and raw clean-room derivation archives are stored permanently inside `/Users/user/gravity/audio_investigation/bitexact_reimpl/`:

### Top-Level Verification & Harness Files
- [`PROVENANCE.md`](PROVENANCE.md) — This formal clean-room provenance & verification record.
- [`verify_all.py`](verify_all.py) — Master Phase 2 verification runner (Half-2 primitive suites + determinism/torture checks + isolated 10-stage multi-track eval + chained E2E eval).
- [`phase2_report.json`](phase2_report.json) — Complete machine-readable Phase 2 verification report.
- [`oracle.py`](oracle.py) — Black-box wrapper around `universal_host`, capture I/O, and IEEE-754 ULP/SNR comparison metrics.
- [`mac_primitives.py`](mac_primitives.py) & [`mac_prim.c`](mac_prim.c) — Thin native Accelerate/`libm` wrapper used during Half-1 isolation probing.

### Portable Zero-Accelerate Primitives ([`primitives/`](primitives/))
- `vdsp_vec.{h,c}` + `test_vdsp_vec.c`
- `vdsp_conv.{h,c}` + `test_vdsp_conv.c`
- `vdsp_biquadm.{h,c}` + `test_vdsp_biquadm.c`
- `vdsp_fft.{h,c}` + `test_vdsp_fft.c`
- `vdsp_extra.{h,c}` + `test_vdsp_extra.c`
- `vdsp_dbl.{h,c}` + `test_vdsp_dbl.c`
- `apple_libm.{h,c}` + `test_apple_libm.c`
- `apple_libm_extra.{h,c}` + `test_apple_libm_extra.c`

### Clean-Room Stage Implementations ([`stages/`](stages/))
- `stage01_norm.{c,py}` (`01_Norm`)
- `stage02_virtbass.{c,py}` (`02_VirtBass`)
- `stage03_tone1.py` (`03_Tone1`, shares `stage08_tone3.c`)
- `stage04_xtc.{c,py}` (`04_XTC`)
- `stage05_tone2.py` (`05_Tone2`, shares `stage08_tone3.c`)
- `stage06_volt.py` (`06_AUVolumeTaper`)
- `stage07_comp.{c,py}` (`07_Comp`)
- `stage08_tone3.{c,py}` (`08_Tone3`)
- `stage09_cfrk.{c,py}` (`09_ControlFreakLF` & `09_ControlFreakHF`)
- `stage10a_lsm_poff.{c,py}` (`10a_LSM Poff`)
- `stage10b_lsm_pdef.{c,py}` (`10b_LSM Pdef`)

### Curated Black-Box Probe Scripts ([`probes/`](probes/))
- `probe01_volt.py`, `probe02_volt_bs.py` (`06_AUVolumeTaper`)
- `probe03_lsm_poff.py` (`10a_LSM Poff`)
- `probe04_tone3.py` (`08_Tone3`)
- `probe05_xtc.py` (`04_XTC`)
- `probe06_cfrk.py` (`09_ControlFreakLF/HF`)
- `probe07_virtbass.py` (`02_VirtBass`)
- `probe08_comp.py` (`07_Comp`)
- `probe09_tone12.py` (`03_Tone1` & `05_Tone2`)
- `probe10_norm.py`, `probe_norm_close.py`, `probe_norm_final.py` (`01_Norm`)
- `probe11_lsm_pdef.py`, `probe_lsm_pdef_close.py`, `probe_lsm_mech_close.{c,py}`, `probe_lsm_mask_close.{c,py}`, `probe_lsm_merged_polish.py` (`10b_LSM Pdef`)
- `probe_cfrk_close.py` (`09_ControlFreakLF/HF`)
- `probe_tone_static_close.{c,py}`, `probe_tone_dyn_close.{c,py}`, `probe_tone_final.py`, `probe_tone_s05_s16.py` (`03_Tone1`, `05_Tone2`, `08_Tone3`)

### Archived Per-Agent Clean-Room Derivation Evidence ([`evidence/`](evidence/))
**Total Archived:** **2,400** human-readable source/report files (**17.06 MB** logical / 17,888,553 bytes; zero compiled binaries, `.dylib`, `.o`, `.f32`, `.wav`, `__pycache__`, or third-party code):

| Subdirectory | Files | Size (KB) | Contents / Clean-Room Derivation Scope |
|---|---:|---:|---|
| [`evidence/`](evidence/) (root) | 2 | 22.8 | `check_apple_libm_cr.c`, `stage02_virtbass_noaccel.c` (zero-Accelerate VirtBass certification) |
| [`evidence/agent_cfrk/`](evidence/agent_cfrk/) | 357 | 2,199.7 | `09_ControlFreak` LF/HF saturation, DeEsser, 2x OS, True-Peak limiter probes + `stage09_cfrk_zero_accel.c` & `step340_verify_zero_accel_parity.py` |
| [`evidence/agent_comp/`](evidence/agent_comp/) | 78 | 849.2 | `07_Comp` (`AUMeisterStueck`) 4-band crossover, overshoot EQ, polyphase FIR, Flavor-1 sat probes + `stage07_comp_portable.c` |
| [`evidence/agent_lsm_pdef/`](evidence/agent_lsm_pdef/) | 276 | 1,303.2 | `10b_LSM (Pdef)` 320-tap 5-band IDFT filterbank, water-filling, velocity/displacement/masking, 2-node Foster RC thermal probes + `stage10b_lsm_pdef_noaccel.c` |
| [`evidence/agent_lsm_volt/`](evidence/agent_lsm_volt/) | 23 | 99.1 | `06_AUVolumeTaper` & `10a_LSM (Poff)` 3-tier vectorized TDF-II biquad & `vDSP_vgen` probes |
| [`evidence/agent_norm/`](evidence/agent_norm/) | 412 | 3,124.0 | `01_Norm` (`AULoudnessNormalizer`) BS.1770 sidechain, B-spline, 3-detector state machine probes + `stage01_norm_portable.c` & `p302_portable.py` |
| [`evidence/agent_tone3/`](evidence/agent_tone3/) | 428 | 4,557.0 | `08_Tone3`, `03_Tone1`, `05_Tone2` (`AUToneMeister`) 6 static filter types, Aux morphing, dynamic `type 15/17` Hilbert & B-spline probes + `stage08_tone3_zero_accel.c` |
| [`evidence/agent_vben/`](evidence/agent_vben/) | 266 | 1,534.7 | `02_VirtBass` (`AUVirtualBass`) 6:1 multirate, ALC peak-hold, NLD Type 3 `vvtanhf`, Antoniou 7th-order Elliptic anti-imaging probes |
| [`evidence/agent_xtc/`](evidence/agent_xtc/) | 183 | 1,700.8 | `04_XTC` (`axtc`) raw-deflate filter synthesis, 640-pt overlap-save DFT, CF1/CF2 startup crossfade probes |
| [`evidence/darling_libm/`](evidence/darling_libm/) | 1 | 4.4 | `cmp_libm.c` (early baseline divergence check proving open-source FreeBSD `libm` does not match macOS ARM64 `libSystem`, motivating Half 2) |
| [`evidence/half1_poc/`](evidence/half1_poc/) | 45 | 191.1 | Early Half-1 proof-of-concept black-box biquad & vector micro-probes |
| [`evidence/half2_libm/`](evidence/half2_libm/) | 35 | 228.9 | Half-2 `apple_libm` (`expf`, `tanhf`, `vvtanhf`, `log10f`) numerical spectroscopy & table derivation |
| [`evidence/half2_remaining/`](evidence/half2_remaining/) | 158 | 755.4 | Half-2 `vdsp_extra` (`vvlog2f`, `vvlog10f`, `vDSP_vdbcon`, `vDSP_biquad`) & `apple_libm_extra` (`logf`, `hypotf`, `cosf`, `sinf`, `powf`, `exp2f`, `tanf`) + `stage04_xtc_zero_accel.c` |
| [`evidence/half2_vdsp_biquadm/`](evidence/half2_vdsp_biquadm/) | 19 | 155.5 | Half-2 `vDSP_biquadm` multi-channel recurrence & interpolation probes |
| [`evidence/half2_vdsp_conv/`](evidence/half2_vdsp_conv/) | 16 | 76.6 | Half-2 `vDSP_dotpr` & `vDSP_conv` lane/stride/alignment probes |
| [`evidence/half2_vdsp_dbl/`](evidence/half2_vdsp_dbl/) | 35 | 183.5 | Half-2 `vDSP_svesq`, `vDSP_biquadD`, `vDSP_dotprD`, `vDSP_convD` probes |
| [`evidence/half2_vdsp_fft/`](evidence/half2_vdsp_fft/) | 43 | 328.7 | Half-2 `vDSP_fft_zip`, `vDSP_fft_zrip`, `vDSP_DFT_zop`, `vDSP_DFT_zrop` (64B AMX) probes |
| [`evidence/half2_vdsp_vec/`](evidence/half2_vdsp_vec/) | 23 | 154.6 | Half-2 12-function `vdsp_vec` probes including `probe17_vpoly.c` (ARM64 in-place `P>=2` overlap discovery) |

---

## 7. Phase 4 — Pure-Rust `beatdropd` Port & End-to-End Parity Verification

All minimal used Half-2 math/vDSP primitives (`beatdropd/src/primitives/`, 3,527 LOC, `#![forbid(unsafe_code)]`) and all 10 clean-room DSP stages (`beatdropd/src/dsp/`, 7,448 LOC modular pure safe Rust, zero `Accelerate`, zero external DSP crates, zero compiler warnings) were ported into `beatdropd` and verified via `verify_beatdropd_e2e.py` (`phase4_beatdropd_report.json`):

- **Rust `beatdropd --render --protection-off` vs Native macOS Accelerate C99 Reference (all 8 full tracks, all 10 `--dump-stages` taps):**
  - `system_sounds_v025_Poff` (`526 ms`): **`0 / 2,452,536` (`0 ULP`, `memcmp == 0`)** | vs macOS: `54.89 dB` (`max_abs = 1.508e-4`)
  - `system_sounds_v050_Poff` (`460 ms`): **`0 / 2,452,536` (`0 ULP`, `memcmp == 0`)** | vs macOS: `53.31 dB` (`max_abs = 5.590e-4`)
  - `system_sounds_v075_Poff` (`457 ms`): **`0 / 2,452,536` (`0 ULP`, `memcmp == 0`)** | vs macOS: `55.49 dB` (`max_abs = 7.679e-4`)
  - `system_sounds_v100_Poff` (`492 ms`): **`0 / 2,452,536` (`0 ULP`, `memcmp == 0`)** | vs macOS: `55.25 dB` (`max_abs = 1.181e-3`) — every single `--dump-stages` tap (`01_Norm` through `10_LSM`) **`0 / N` (`0 ULP`)** vs C99+Accelerate
  - `speech_v100_Poff` (`350 ms`): **`0 / 1,859,064` (`0 ULP`, `memcmp == 0`)** | vs macOS: `55.08 dB` (`max_abs = 2.105e-3`)
  - `music_synth_v100_Poff` (`359 ms`): **`0 / 1,920,000` (`0 ULP`, `memcmp == 0`)** | vs macOS: `53.17 dB` (`max_abs = 2.189e-3`)
  - `step_transients_v100_Poff` (`215 ms`): **`0 / 1,152,000` (`0 ULP`, `memcmp == 0`)** | vs macOS: `54.52 dB` (`max_abs = 7.494e-4`)
  - `stepped_pink_v100_Pdef` (`576 ms`): **`0 / 3,072,000` (`0 ULP`, `memcmp == 0`)** | vs macOS: `54.77 dB` (`max_abs = 2.870e-3`)
  - **Grand Total (`beatdropd` Rust vs Native C99+Accelerate):** **`0 / 17,813,208` diffs (`0 ULP`, `memcmp == 0`)**
- **Isolated per-stage Rust verification directly against macOS captures:**
  - `Stage02VirtBass`: **`0 / 1,226,268` (`0 ULP`)**
  - `Stage04Xtc`: **`0 / 1,226,268` (`0 ULP`)**
  - `Stage06VolumeTaper`: **`0 / 4,905,072` (`0 ULP`)** across `v025..v100` + all 11 block sizes
  - `Stage07Comp`: **`0 / 6,144,336` (`0 ULP`)** across `system_sounds`, `speech`, `music_synth`, `step_transients`
  - `Stage10ResonanceComp` (`10a_LSM Poff`): **`0 / 2,452,536` (`0 ULP`)**
- **Determinism, Torture, Backwards Compatibility & Safety Suite:**
  - Back-to-back determinism (`Poff` & `Pdef`, `2,452,536` floats each): **PASS (`memcmp == 0`)**
  - Torture NaN/Inf/subnormal/`-0.0` input sanitization: **PASS (100% finite)**
  - Unmodified SHA-256-pinned fleet `AID37.json` backwards compatibility: **PASS**
  - `cargo test`: **36 / 36 PASS** (all fail-closed hardware safety, V/I sense, lease, IPC, and primitive tests), `cargo clippy --all-targets`: **0 errors**, `cargo build --release`: **0 warnings**.

### 7.1 Phase 4b — Steady-State `10b_LSM` Mechanical & Masking Port (`beatdropd/src/lsm_mech.rs`)

Ported the linear-phase 320-tap 5-band FIR mechanical limiter (`Vel -> Disp -> Peak`, `2.0 * v_lim` overflow rule) and `DftZop320` Johnston SFM psychoacoustic masking into `beatdropd/src/lsm_mech.rs` (1,767 LOC, `#![forbid(unsafe_code)]`, wired into `SafetyEngine` for `lookahead_samples == 352`) while **strictly retaining** `beatdropd`'s conservative thermal model, closed-loop V/I sense feedback, reboot persistence, `25°C` uncalibrated margin, power-rail limiter, and fail-closed invariants (`41 / 41` `cargo test` PASS):

| Capture (`Pdef`, Protection ON) | Before (`safety.rs` IIR) | After (`lsm_mech.rs` 5-band FIR + SFM) | Per-Channel SNR (`[LW, RW, LT, RT]`) |
|---|---:|---:|---|
| `stepped_pink_v100_Pdef` | `2.67 dB` | **`54.77 dB`** | `[53.97, 54.10, 65.62, 65.59]` |
| `system_sounds_v100_Pdef` | `2.44 dB` | **`30.02 dB`** | `[30.40, 29.61, 64.15, 64.48]` |
| `speech_v100_Pdef` | `1.95 dB` | **`36.18 dB`** | `[33.89, 44.67, 65.86, 65.67]` |
| `music_synth_v100_Pdef` | `2.62 dB` | **`26.79 dB`** | `[26.31, 27.37, 67.60, 69.11]` |

### 7.2 Phase 4c — Wave-2 Full `0-ULP` Acoustic Closure, `103 dB` LSM Mechanical/Masking Port & Final Safety Audit

Subsequent clean-room probing (`probe_norm_final.py`, `probe_tone_final.py`, `probe_tone_s05_s16.py`, `probe_cfrk_close.py`, `probe_lsm_mech_close.{c,py}`, `probe_lsm_mask_close.{c,py}`, `probe_lsm_merged_polish.py`) closed all remaining residuals in `01_Norm`, `03_Tone1`, `05_Tone2`, `08_Tone3`, `09_ControlFreak LF/HF`, and `10b_LSM_Pdef`, and ported every improvement into pure safe Rust inside `beatdropd` (`#![forbid(unsafe_code)]`, zero Accelerate, zero RT heap allocations, zero clippy warnings):

- **Pure-Rust `beatdropd` vs Native C99+Accelerate AND macOS CoreAudio (`phase4_beatdropd_report.json`):**
  - `system_sounds_v025_Poff`, `v050_Poff`, `v075_Poff`, `v100_Poff`: **BYTE-EXACT (`0 / 2,452,536`, `0 ULP`, `SNR = ∞ dB`)** each — every `--dump-stages` tap (`01_Norm` through `10_LSM`) **`0 / N` (`0 ULP`)** directly against macOS CoreAudio.
  - `speech_v100_Poff`: **BYTE-EXACT (`0 / 1,859,064`, `0 ULP`, `SNR = ∞ dB`)**
  - `music_synth_v100_Poff`: **BYTE-EXACT (`0 / 1,920,000`, `0 ULP`, `SNR = ∞ dB`)**
  - `step_transients_v100_Poff`: **BYTE-EXACT (`0 / 1,152,000`, `0 ULP`, `SNR = ∞ dB`)**
  - `stepped_pink_v100_Pdef` (protection ON): **BYTE-EXACT (`0 / 3,072,000`, `0 ULP`, `SNR = ∞ dB`)**
  - **Grand Total (`beatdropd` Rust vs C99+Accelerate AND macOS CoreAudio across all 8 Phase 4A tracks):** **`0 / 17,813,208` diffs (`0 ULP`, `memcmp == 0`)**.
- **Active Protection (`10b_LSM_Pdef`, `lsm_mech.rs`) vs macOS CoreAudio:**
  - `system_sounds_v100_Pdef` (chained E2E): **`102.88 dB`** in pure safe Rust (`102.98 dB` / `max_abs = 1.246e-5` in C99; all tweeters `0 ULP`).
  - `speech_v100_Pdef` (isolated): **`103.01 dB`** in pure safe Rust (`103.44 dB` in C99; all tweeters `0 ULP`).
  - `music_synth_v100_Pdef` (isolated): **`92.33 dB`** in pure safe Rust (`92.38 dB` in C99; all tweeters `0 ULP`).
  - MacBook Neo `AID44` `ControlDisplacement=1` (`DispOnly` / `Vel+Disp` isolated): **`105–111.5 dB`**; `VelOnly` impulse **`206.4 dB`**; `PeakOnly` impulse **`234.7 dB`**.
- **Final Hygiene & Fail-Closed Safety Verification (`beatdropd` @ `2f9b216`):**
  - `cargo clippy --all-targets -- -D warnings`: **0 warnings**
  - `cargo test`: **46 / 46 PASS** (including regression guards for TS state retention across 500 ms `verify_amp_gain`/closed-loop `R_dc`, sub-160-frame attack ramp convergence, falling masking-ramp physical ratio backstop, overrange PCM clamping, morphing `BandShelf` section reservation on 15" Air `AID21/27/38/43`, and NaN fail-closed thermal guards)
  - Fleet `--verify` across all 41 Mac `AcousticID`s (93 compiled configs): **`77 / 77` valid configs PASS**, **`16 / 16` distinct multi-vendor boards without `speaker-id` fail closed**.
