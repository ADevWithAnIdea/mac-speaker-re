# The macOS speaker stack on the M4 MacBook Air: what we know

**Status:** 17 November 2026. **Machine:** MacBook Air 13" M4 (J713, Mac16,12, SoC T8132), macOS 26.6.2 (25G83), unless a
section says otherwise. The Mac mini (J773g) is covered only in §2.7.

**Scope.** This document collects everything we learned about the macOS speaker path from our own experiments. The sources
are:
- black-box runs of Apple's processing units, both on the Air and on a separate Mac;
- m1n1 hypervisor (HV) traces of the I²C bus and the DMA buffers;
- the Apple tuning *data* files, the public AudioUnit API (parameter names, ranges, property sizes), exported symbol
  names, ADT/DT data, and public Asahi sources.

None of it comes from disassembly or decompilation. Apple's preset files are described, not reproduced.

**Evidence tags.** Every claim carries one of these:

| Tag | Meaning |
|---|---|
| **[M]** | Measured: our captures, register reads or black-box runs |
| **[D]** | Read from data: tuning files, graph file, ADT/DT, the HV I²C write trace, or public AU parameter names and values |
| **[I]** | Inferred: our interpretation, not directly observed |

**Names used throughout.**
- **LW / RW / LT / RT** are the four drivers: left and right woofer, left and right tweeter. A *feed* is the digital
  signal sent to one driver's amplifier.
- **UI50 / UI100** is the macOS output volume slider at 50% or 100%.
- **AID37** ("Acoustic ID 37") is the tuning set coreaudiod selects for this machine.
- **V/I** is the voltage and current sense data the amplifiers return. *Telemetry* is the same thing as the graph sees it.
- Box names such as LSM, SysID and XTC are the display names in Apple's graph file (§3).
- **Clip names** such as piano-50 or pink-100 are test clips (20–30 s music excerpts, noise bands, the login chime, a 29 s "report" clip) played
  at UI50 or UI100. The **14 Nov corpus** is our audible capture set; the **16 Nov session** is a paired audible/muted
  capture set with continuous V/I (§5.1).
- **freakJoin** is the graph's name for the four-channel signal just before LSM, our "pre-LSM tap".
- **dB errors** are the absolute difference between two renders or captures, per third-octave band, unless stated
  otherwise. The **resonance band** is the 397, 500 and 630 Hz third-octave centres, around the woofer resonance.

---

## 1. Summary

**What the path is [D, M].**
- macOS takes a stereo 48 kHz stream through one fixed AudioUnit graph, `builtin_speaker_out` from AID37. The graph
  turns it into four feeds (LW, RW, LT, RT).
- The feeds go to four TI SN012776 (TAS2764-family) amplifiers on I²C3. They travel as 24-in-32-bit TDM at 48 kHz, and
  the amplifiers return eight S16 V/I channels on the same TDM link.
- **Stereo stages.** These run in this order: non-finite protection, loudness normalisation, virtual bass, EQ,
  crosstalk cancellation (XTC), more EQ, the volume taper, and a 4-band compressor.
- **Four-channel stages.** The stereo signal is then duplicated to four channels. A per-driver EQ does the crossover
  near 2.5 kHz, then two per-driver-pair level controllers run.
- **Last stage: LSM** (subtype `lsm2`, a loudspeaker model and protection unit). It applies a woofer
  resonance compensator, injects low-level pilot tones, and does protection limiting.
- **The feedback loop.** The V/I telemetry goes through a delay into a system-identification unit (SysID). SysID feeds
  LSM through a single *model property*, ID 6630. No telemetry audio reaches LSM directly.

**Three surprises.**
1. **The audible effect of feedback is adaptive EQ, not limiting [M].**
   - In ordinary listening, live V/I mostly changes one thing: the woofer resonance compensator near 500 Hz. That
     filter is fully described by two numbers per woofer, resonance frequency and Q.
   - Across our saved states it moves the woofer response by up to **4.4 dB at about 484 Hz** within one woofer, and
     4.7 dB across both.
   - Much of that movement appears to be estimator scatter released by the update gates when the measured coil
     resistance changes, rather than a real mechanical change [I, supported by controlled tests in §4.4].
2. **macOS adds signals of its own [M].** LSM injects pilot tones: about 46.875 Hz on the woofers and about 31.25 Hz on
   the tweeters. They scale with programme level and fade out in silence. They are not in the source audio and are the
   largest residual in any naive comparison.
3. **Apple's units run unmodified in our own program on any Mac [M].**
   - Two exported registration functions make the internal units visible. After that, the public AudioUnit API runs the
     whole graph file-to-file at about **30× real time**.
   - The offline output matches the Air's own muted output within **0.14 dB** in the programme bands. The same render
     agrees between macOS 15.3.1 and 26.6.2 within **0.06 dB**.
   - The one non-obvious fix: the crosstalk unit must be re-told its own preset mode after initialisation. Without that
     it is about 3 dB off around 2 kHz.

**What we can reproduce today [M].**
- **Every stage except the live feedback**, offline and silently, at about 30× real time per process.
- **The feedback effect, for a given woofer state.** We set resonance and Q per woofer directly on LSM. This matches a
  replay of real recorded feedback within **0.006 dB** in the resonance band.
- **The real pipeline on the Air with the speakers physically muted,** including live V/I, captured from the DMA
  buffers under the HV, in real time.

**What we cannot reproduce [M, I].**
- **The state an unseen speaker would reach for new audio.** Our best predictors miss the real woofer state by
  1.0–1.3 dB median and about 4 dB worst case.
- **The exact native estimator history,** and the runtime calibration values coreaudiod hands LSM (`spts`, `cpms`,
  `tdso`; §3.4).
- **Sustained thermal behaviour,** minutes long with protection active.
- **A Linux-native implementation of LSM and SysID.** The laws of the dynamic EQ, normaliser, compressor and
  ControlFreak stages are not identified; we reproduce them only by running Apple's units.

---

## 2. Hardware path as macOS drives it

**Confidence: high.** The chips, addresses, slots and formats are read from the ADT/DT and confirmed by HV traces and
DMA captures. The register differences against Linux come from one fresh macOS initialisation trace (316 I²C writes).

### 2.1 Amplifiers and bus [D]

| Driver | Amp (7-bit I²C addr) | Playback TDM slot | V-sense byte slot | I-sense byte slot | Feedback channel (V, I) |
|---|---|---|---|---|---|
| LW | 0x38 | 0 | 0 | 2 | 0, 1 |
| RW | 0x3b | 1 | 4 | 6 | 2, 3 |
| LT | 0x39 | 2 | 8 | 10 | 4, 5 |
| RT | 0x3c | 3 | 12 | 14 | 6, 7 |

**Chips and bus.**
- Four SN012776 amplifiers (DT compatible `ti,sn012776`/`ti,tas2764`), all on I²C3 (`i2c@3ad01c000`). M2/M3 machines
  split their amplifiers across I²C1 and I²C3.
- macOS writes every configuration register to all four, in the order 0x38, 0x3b, 0x39, 0x3c [D, HV trace].
- One shared shutdown line (SDZ), AP GPIO 15, active high, 2 ms start-up delay (ADT `function-reset`, DT
  `regulator-speaker-sdz`). The ADT gives the amps IRQ 14; the Linux DT nodes omit it.

**Feedback order [M, on all 54 Linux sweep steps].** V comes before I on each amplifier, which is the reverse of M2/M3.
The ADT `speaker-config` encodes (playback slot, V slot, I slot) per amp as `00 0f 00 02 | 01 0f 04 06 | 02 0f 08 0a |
03 0f 0c 0e`.

**Port sharing [D, I].**
- The ADT `amp-tx-zd-config` gives idle-slot zero-fill masks 0xfff0f0f0 (first amp) and 0xff0f0f0f (second).
- With the DT codec order, LW+LT appear to share one SDOUT line and RW+RT the other.
- The first amp on each line should drive zeros into the other line's slots. This matters for §2.3.

### 2.2 TDM format [D, M]

**Frame.** 48 kHz, 250 fs frame (12 MHz BCLK). The same speaker clock is used on macOS and Linux.
- **Playback:** 4 slots of 32 bits carrying S24. MCA TX serdes cfg 0x00017503, mask 0xfffffff0 [D, HV MCA snapshot].
- **Feedback:** 8 × S16. RX cfg 0x0001b047, mask 0xffffff00.

**Who programs what [M].** On T8132 the MCA and audio power are programmed by the AOP's `AOPAudioService`; the AP made
no MCA or `pmgr_audio` accesses in our trace. The AP does write the ADMAC descriptors and the amplifier I²C.

**Buffers [M].** One macOS RX DMA buffer held 15,840 frames (about 330 ms). We have no direct record of macOS's period
size.

**What CoreAudio exposes [M].** "MacBook Air Speakers" is a 2-channel 48 kHz 32-bit device. The 4-channel feeds exist
only inside the DSP graph and the DMA buffers.

**Scales [D, M].**
- **Command scale:** 11.9 V peak per digital full scale. Amp gain level 15 = 18.5 dBV, and 10^(18.5/20)·√2 ≈ 11.9 V;
  LSM's `VoltsFullScale` reads 11.9/11.9/11.89/11.9 and the flow file's `AnalogGain`/`TweeterGain` 11.885 [D]; fits of
  intact quiet macOS feedback give 11.75–11.89 V/FS [M].
- **Sense scales:** 14 V and 3.75 A per S16 full scale. These are SysID's `VoltageSenseCalibrationVoltsPerFullScale`
  and `CurrentSenseCalibrationAmperesPerFullScale` [D], the same pair the Linux daemon uses.
- **What the units see:** the AU receives raw words / 32768 as float.

**Sense delay [M].** V sense lags the playback command by 14–16 frames (0.3 ms). Fits gave 16/15/15/15 and 16/14/15/15
LW/RW/LT/RT. There is also some frequency-dependent shaping.

**Largest command peaks seen under macOS [M]** (lower bounds, not limits): woofer 9.09 V (bass burst, 14 Nov; 9.01 V in
the 16 Nov session), tweeter 5.67–5.77 V. One-second resistive-power proxies reached 2.84 W (woofer), 1.18 W (tweeter).

### 2.3 What macOS programs differently from Linux [D: HV I²C write trace vs Linux register reads]

| Reg (page 0) | macOS | Linux (our 7.3.0-519 kernel) | Meaning (TAS2764 datasheet / driver) |
|---|---|---|---|
| 0x02 MODE_CTRL | 0x82 at init, then 0x81, then 0x80 for playback, and back | 0x80 | bits[1:0]: 0 active, 1 mute, 2 shutdown; bit 7 BOP source |
| 0x03 CHNL_0 (amp gain) | 0x1e = level 15, 18.5 dBV | 0x1e (release plan: 9, see §2.6) | 0.5 dB steps from 11 dBV |
| 0x04 DC blocker / spread spectrum | **0x01 on all four (2 Hz HPF), spread spectrum off** | 0x21 woofers, **0x26 tweeters (800 Hz HPF)**, spread spectrum on | ADT `amp-dcblocker-config` = `01 41` matches macOS |
| 0x07 | 0x68 (slower DVC ramp) | 0x20 | |
| 0x08 | 0x48 (class-D sync bit set) | 0x08 | |
| 0x0c TDM_CFG3 | 0x10/0x11/0x12/0x13 | 0x00/0x11/0x22/0x33 | Low nibble (RX slot) matches; only the high nibble differs |
| 0x0e / 0x0f | 0x40/44/48/4c and 0x42/46/4a/4e | same | V and I sense slot plus enable |
| DVC (0x1a) | never written; post-reset value is 0 dB | 0x00 (an emergency build used 0x1c/0x2c) | |
| 0x1d–0x34 BOP | written | same preset as our driver | ADT `bop-config` matches |
| page 1: 0x19, 0x33, 0x37, 0x47 | 0x40, 0x80, 0x3a, 0x02 | | |
| page 1: 0x45 (SDOUT zero-fill enable) | **never written** | 0x80 on the first amp of each port | see below |

macOS also writes a few registers on pages 0xfd and 6 during initialisation [D]. We have not interpreted them.

**Idle-slot zero-fill and the feedback bit fault [M].**
- **The symptom.** Under our HV boot, macOS never sets page 1 reg 0x45 bit 7. Its own feedback DMA then shows a fault:
  - the RW and RT voltage words (channels 2 and 6) read 0xffff in 100% of frames where the preceding current word's
    LSB is 1;
  - LT V had its upper 12 bits forced in one session.
- **The cause.** Linux showed the same pattern after a codec re-probe lost its cached mask. Restoring only the zero-fill
  on the first amp of each port removed it, both on Linux and when we forced it on the HV guest. We forced it with
  masks 0xf0f0 on 0x38 and 0x0f0f on 0x3b, plus 0x45 bit 7.
- **What stays open.** Whether a native, non-HV macOS boot gets zero-fill from earlier firmware is unknown. Every macOS
  feedback recording made before the 16 Nov mask fix has corrupt right-side V/I (§5.1).

### 2.4 The mute we use for silent capture [M]

**What the helper does.**
- Our HV helper parses the guest's I²C3 controller FIFO writes. Bit 8 marks start+address, bit 10 marks a read count;
  other entries are data bytes with an auto-incrementing register pointer.
- It tracks page (reg 0) and book (page 0, reg 0x7f) per amplifier.
- On page 0 / book 0, register 0x02, it rewrites a requested *active* mode (0x80) to *active mute* (0x81) while a hold
  flag is set. A diagnostic mode (above 2) is forced to shutdown.
- MODE_CTRL reads return the guest's requested value. All other reads are physical.
- A software reset (reg 0x01 bit 0) or SDZ low (AP GPIO 15) resets the shadow state.
- Code: m1n1 branch `wip/j713-audible-mute`, file `src/hv_silent_amp.h`.

**Why active mute, not shutdown.** Per the public TAS2764 datasheet, active mute keeps the class-D stage switching with
no audio content. That keeps TDM, the sense ADCs and the device alive, so the V/I stream continues and carries ADC noise.

**Physical readback during capture.** MODE_CTRL 0x81, gain 0x1e and DVC 0x00 on all four amplifiers.

**Evidence of silence.**
- Muted V/I noise: about 3.2–3.4 mV RMS and 1.5–2.4 mA RMS, with mean V×I near zero (±0.016 µW).
- Microphone level 38.8 dB below the audible take, correlation with the programme 0.009–0.04.

**Limitations.** macOS never read MODE_CTRL back in our runs, so the shadow-read path is tested only by our parser tests.
macOS can still see muted V/I, die temperature or fault status.

**Silencing methods that do not work:** macOS master mute (`mmut` is wired into the volume taper, so it changes the
output); removing the speaker nodes from the ADT (removes the whole pipeline); holding SDZ low (kills I²C and feedback).

### 2.5 Pilot tones [M, D]

LSM adds tones to the feeds after the pre-LSM tap. They are absent from the source and from every upstream stage.

| | Woofers | Tweeters |
|---|---|---|
| Measured frequency | 46.875 Hz | ≈ 31.25 Hz |
| Level in an isolated probe | 0.0109 FS RMS | 0.0217 FS RMS |
| Matching LSM parameter group [D] | ID 1024 group: `PilotToneDesiredFrequency_Hz` 46.88, `PilotToneAmplitude_dB` −36, `IVSampleRateDesired_Hz` 12000 | ID 22528 group: 46 Hz, −30 dB, 16 kHz IV rate |

**Assigning the groups [I].** The 6 dB level ratio between the two measured tones matches the −36/−30 dB amplitudes. The
measured 31.25 Hz equals 16000/512, and 46.875 equals 12000/256. That suggests frequency snapping to an analysis grid.
This is untested.

A third group (ID 23552, 11 Hz, −36 dB) is at default values. The generator turns all three off.

**Level dependence [M].** In a stepped probe the tone is absent at −80 dBFS content, appears as content rises,
saturates around −36/−30 dBFS peak, and fades out again around −70 dBFS on the quiet tail. The named controls are
`PilotToneFadeInThreshold_dB` −24, `FadeOut` −50 (woofer) / −60 (tweeter), `PilotToneAdaptionEnable` 1 and
`PilotToneToContentRatio_dB` 0 [D]. The exact fade law is not identified.

**What the pilot is for [M].** It is useful excitation, not a requirement. Pilot-only V/I lets SysID track coil
resistance but not a changed resonance. Broadband programme alone can track both.

**Separate unexplained component [M].** A small (about −62 dB) 20–40 Hz component on the tweeters also appears in
offline renders. Parameter 1024 does not remove it. It is likely the tweeter pilot, but this is not confirmed.

### 2.6 How this relates to the shipping Linux path (J713) [D]

**Shipping graph.** "Graph D" is the J413-derived PipeWire graph (FIR EQ, Bankstown bass, compressors, LSP limiters)
plus a 4th-order Linkwitz-Riley crossover at 2.8 kHz and a −3.5 dB input trim.

**Amp gain.** "Amp gain 9" sets CHNL_0 to level 9 (15.5 dBV), 3 dB below macOS's level 15. The command scale becomes
about 8.42 V/FS, and the graph's 9 V / 6 V clamps become about 6.37 V / 4.25 V at the amplifier. This was decided on
15–16 Nov on a wip kernel branch; check the current integration ref before quoting it as shipped.

**Differences from macOS.**
- **Crossover placement.** macOS crosses over inside its DSP (Tone3, 2.5 kHz, 4th order) and keeps a 2 Hz amp HPF on all
  drivers. Linux keeps an 800 Hz amp HPF on the tweeters plus its own digital crossover.
- **Protection model.** macOS has an online V/I-driven model (SysID→LSM). Linux has `speakersafetyd`, a thermal-only
  daemon.
- **Shared thermal constants.** The J713 daemon config uses the same coil/magnet constants and 50 °C ambient that
  macOS's LSM preset carries (§4.6).
- **Temperature limits.** Linux uses 130/120 °C by our own policy. macOS's per-output LSM records read hard 135 °C /
  soft 120 °C [D; mapping records to drivers is I].
- **Loudness.** On a stepped level test, Linux 519 at 100% was about 2.1 dB louder than macOS at the top step. Above
  that, macOS compresses: +9 dB in gave +2.55 dB out on macOS versus +8.63 dB on Linux [M, 13 Nov].

### 2.7 Mac mini (J773g) and other machines [D]

**Mac mini.**
- One SN012776 at I²C3 0x38 driving a mono speaker, shutdown on AP GPIO 15.
- ADT `speaker-protection = 0` and no RX (V/I) channel. Its codec ADT node is byte-identical to J713's.
- Its tuning set is AID36 (per our local daemon config). The thermal constants we decoded from its preset with upstream
  `audump.py` are 40 / 60 °C/W and 3.4 / 210 s, with ambient 50 °C.
- We have not examined the mini's macOS DSP graph. Nothing in §3–§5 applies to it.

**MacBook Neo (T8140).** The kernel's `neo_thermal.h` is a copy of the same thermal model. It has no macOS observations
of its own here.

---

## 3. The processing graph

**Confidence:** topology, channel counts, bindings and stored values are **[D]**, read from the graph and strip files.
Stage roles for LSM, XTC, Tone and taper are well supported by measurement. The internal laws of Norm, VirtBass, Comp,
ControlFreak and the dynamic EQ records are **unknown**; we reproduce them only by running Apple's units.

### 3.1 The tuning files [D]

**Location and selection.** The files live in `/System/Library/Audio/Tunings/AID37/`. coreaudiod's logs and its
resource-file accesses select AID37 on this machine [M]. We copied the AID37 and Generic trees (169 files, 25 MB) from a
read-only single-user boot of the Air's 26.6.2 install. Every SHA-256 matched the source.

| File | Format | Contents |
|---|---|---|
| `DSP/Graphs/builtin_speaker_out.dspg` | Plain-text graph language, 5.5 kB | Macros (`numChansIn 2`, `numChansOut 4`, `DEVICE_BRING_UP 0`), `box` declarations (name, AU type/subtype or a built-in primitive, bus-port counts), `wire` lines with channel counts, parameter bindings to host controls, property wires, and comments naming the controls |
| `DSP/Strips/builtin_speaker_out_general.austrip` | Binary plist, 69 kB | `strips[0].effects[]`, 17 entries, each `{displayname, unit{type,subtype,manufacturer}, aupreset, bypass=0}`. The `aupreset` is a normal AU ClassInfo dictionary, about 5,700 numeric parameters in all; LSM alone has 963 and Tone1/2/3 766 each. The XTC preset carries DEFLATE-compressed 2×2 complex filter arrays. Entries are alphabetical, not in execution order |
| `DSP/Strips/builtin_speaker_out_general.propstrip` | Binary plist, 209 B | Sets LSM property 6632 to the path of the flow plist, and LSM property 64004 = 1 |
| `DSP/Strips/aid37-aufx-flow-appl.plist` | Binary plist, 17 kB | `Acoustic ID` 37, plus two `ChannelData` entries. Each has a `ThieleSmall` dict (Reb 4.046 / 3.999 Ω, Bl 0.823, Mms 0.748 / 0.690 g, Kms 7903 / 7735 N/m, Rms 0.90 / 0.93, plus front-port values), 4 KiB `PressureResponse` and `TweeterResponse` blobs, and `AnalogGain` = `TweeterGain` = 11.885. Which entry belongs to which woofer is not established |
| `DSP/Graphs/builtin_speaker_out_raw.dspg` and `.../builtin_speaker_out_diagnostic.austrip` | | 4-in/4-out pass-through graph with no AUs, for a diagnostic or raw mode |
| `ADM/config.plist` | | Only spatial-audio preset overrides; nothing for the stereo speaker graph |

**What the flow plist does [M, I].** Loading it into LSM matters: on piano-50 it moved the woofer residual from about −8
dB to −15/−17 dB. Its response arrays are *not* wired as playback FIRs. We take them to be plant-model data [I].

**How the system loads the graph, as far as we observed.**
- The host (coreaudiod) interprets the `.dspg`, instantiates each box as an AudioUnit, applies the matching `aupreset`
  through ClassInfo, and applies the propstrip properties.
- It binds UI controls to parameters, and at runtime sets three more LSM properties itself: `tdso`, `spts` and `cpms`
  (§3.4).
- We have not driven Apple's own graph interpreter. Its entry points (`CADSPGraphInterpreterCreate`, the `AUDSPGraph`
  unit) have no public signature or keys, so we rebuilt the graph wiring in our own host (§5.2).

### 3.2 Stage table [D, M]

The main path is read from the wires. The channel count is the signal width at that stage.

| # | Box (AU type/subtype) | Ch | What it does | Kind | Bound to volume? | Evidence |
|---|---|---|---|---|---|---|
| 1 | NFP (`nfnp`, graph primitive) | 2 | Replaces non-finite samples (class name NonFiniteProtectionBox) | static | no | D |
| 2 | Norm (`ldnm`, AULoudnessNormalizer), preset `LN_090524` | 2 | Broadband loudness normalisation. A slow gain rise at start-up is visible in captures | level-dependent | has an `svol` parameter, but the graph does **not** bind it | D; role I |
| 3 | VirtBass (`vben`, AUVirtualBass) | 2 | Virtual bass; values 119.7 Hz and 375 Hz | level-dependent? | no | D; law unknown |
| 4 | Tone1 (`tmst`, AUToneMeister) | 2 | 90 Hz 3rd-order high-pass, plus one enabled dynamic band at 575 Hz | static + dynamic | `mvsc` → param 3 | D, M |
| 5 | leftBalance / rightBalance (`dbgn`) | 1+1 | Per-side dB gain, 0 dB; bound to `lbal`/`rbal` | static | no | D |
| 6 | XTC (`axtc`, AUXTC), preset `newXTC` | 2 | Symmetric 2×2 crosstalk cancellation, active roughly 800 Hz–9 kHz (preset crossover 800 Hz HP / 9 kHz LP, 4th order), 2 ms FIR | static | has `svol`, unbound | D, M |
| 7 | Tone2 (`tmst`) | 2 | 19 records: 80 Hz 4th-order HP, 15.8 kHz LP, static EQ, and six dynamic records at 120/207/400/611/948/1910 Hz | static + dynamic | `mvsc` → param 3 | D, M |
| 8 | AUVolumeTaper (`volt`) | 2 | 17-point dB table from −63.5 to 0 dB; the system volume | volume | `mvsc` → param 4; `mmut` → param 0 | D, M |
| 9 | Comp (`mstk`, AUMeisterStueck) | 2 | 4-band compressor, band edges 200 / 1102.8 / 7982.1 Hz. Per-band threshold-like values −34.8 / −25.0 / −19.4 / −28.4 dB and ratio-like 4.5 / 4.7 / 3.3 / 2.3 (positional reading) | level-dependent | no | D; law unknown |
| 10 | EQSplit → toneJoin | 2→4 | **Stereo becomes four feeds:** L → channels 0 and 2, R → 1 and 3 (wire comments: 0 LW, 1 RW, 2 LT, 3 RT) | routing | | D |
| 11 | Tone3 (`tmst`) | 4 | **Crossover:** woofer LP 2495 Hz 4th order (mask LW+RW), tweeter HP 2500 Hz 4th order (mask LT+RT). Per-driver EQ, including a RW-only −4.6 dB band at 918 Hz | static (+mvsc) | `mvsc` → param 3 | D, M |
| 12 | ControlFreakLF / ControlFreakHF (`cfrk`, AUControlFreak) | 2+2 | Level controllers on the woofer pair and the tweeter pair. They differ only in params 1, 3, 17 and 19 (−6 / −3 dB, among others) | level-dependent | no | D; law unknown |
| 13 | LSM (`lsm2`, AULoudspeakerManagerV2) | 4 | Woofer resonance compensation, pilot tones, protection (thermal, excursion, power), 352-frame latency | fixed + feedback-dependent + level-dependent | no | D, M (§4) |
| 14 | Ramp (`dbgn`) | 4 | Start/stop pop avoidance (graph comment), bound to `rpss` | event-driven | no | D |
| — | TelemetryDeInterleaver → telemetryDelay (`cdly`, AUChannelSpecificDelay; global param 1 = 0.02) → SysID (`lsid`, AULoudspeakerSystemIDV2) → dead end | 8 | Feedback path; only SysID's model property 6630 leaves it | feedback | no | D |

**Parameter facts behind the table [D, M].**
- **Tone record layout.** Header IDs 0–13. Then 50 slots of 10 values, `[flags, type, gain_dB, f_Hz, Q, order,
  threshold_dB, channel_mask, dyn_mode, group]`. Then an auxiliary region from 514.
- **What fitting showed [M].** Type 1 is a peaking filter with Q. Types 3/4 are Butterworth LP/HP with the order in
  field 5. Types 15/17 are level-dependent (inactive at −35 dBFS). The Tone3 mask bits are 0 LW, 1 RW, 2 LT, 3 RT.
  Flag bit 1 means enabled.
- **Still guessed:** types 0, 2 and 9 as plateau, low-shelf and high-shelf.
- **Correction.** An early report counted eight Tone2 dynamic records. The verified count is six.

### 3.3 Volume binding [D, M]

**The controls.** Host control `mvsc` (default 1) is the CoreAudio volume scalar; it drives AUVolumeTaper param 4
and Tone1/2/3 param 3. CoreAudio reports scalar 0.5 = −18.5987 dB at UI50 and 0 dB at UI100. `mmut` drives the taper's
mute, `rpss` drives Ramp, `lbal`/`rbal` the balance boxes; `mvol` is declared but unwired.

**Offline check [M].** `mvsc` 0.5 reproduces UI50: best-fit woofer gain 0.99, against 1.11 at 0.45 and 0.86 at 0.55.

**Consequence.** All three Tone boxes are volume-aware, including the two before the taper. The dynamic EQ therefore
depends on both signal level and the UI volume.

**Not bound.** The `svol` parameters inside Norm and XTC are not bound by this graph. Re-asserting them offline changed
the output by only about −108 dB.

### 3.4 Properties set by the host, and the alternative branch [D]

| Control | Target | Comment in the graph | Status |
|---|---|---|---|
| SysID 6630 → LSM 6630 | property wire (literal `true`) | DspLibLoudspeakerSystemIDModel | Opaque 1600-byte payload; we pass it through unchanged |
| `tdso` | LSM 64005 | SpeakerInputDataSourceOrder | Not recovered. On 15.3.1 LSM lacks 64005 (SysID has it) |
| `spts` | LSM 64009 | TransducerCalibrationCF | Not recovered. A per-unit calibration, by name; LSM has a `BypassSptsKey` parameter |
| `cpms` | LSM 64008 | CPMSPowerBudget | Not recovered. LSM has `IgnoreCPMS` |
| `mspw` / `mdpw` (outputs) | SysID / LSM param 1073741824 | SpkMeasuredPwr / SpkModelPwr | Readable offline |

**Bring-up branch.** With `DEVICE_BRING_UP=1`, the graph replaces LSM with a −20 dB `bringUpGain` and sends telemetry
straight to the dead end. This is not the shipping branch.

---

## 4. Speaker protection and the measurement loop

**Confidence.** The loop topology is **[D]**. The behaviour of SysID and LSM comes from black-box tests of Apple's units
with known inputs **[M]**, using their public parameter names **[D]**. Physical interpretations are **[I]**.

### 4.1 The loop

```text
amp V/I (8 × S16, 48 kHz) → deinterleave → telemetryDelay (param 0.02) → SysID ──6630 model──▶ LSM
                                                                              (UpdatePeriod 0.1 s)
feeds (pre-LSM, "freakJoin") ─────────────────────────────────────────────────▶ LSM → Ramp → amps
```

**SysID [D: public parameter names and preset values].**
- **Rdc estimate.** Coherent coil-resistance estimate: `EnableRdcAdaptation` 1, `RdcCoherenceThreshold` 0.99, default
  4.04 Ω, bounds 3.0–6.4 Ω, fast/slow smoothing 0.04 / 0.4 s.
- **Mechanical estimate in 350–800 Hz.** This band contains the woofer resonance. Mass adaptation is off, so mass is
  fixed at 0.756 g. Bounds: Bl 0.1–1.2 T·m, Kms 2000–8000 N/m, Rms 0.2–1 kg/s, Fc default 520 Hz, Qms 1.2–10 (default
  2.2).
- **Inductance estimate** (`Zlr2`) in 1.5–2.5 kHz.
- **Other.** Pilot frequency 46.88 Hz, impedance update rate 0.1 s, coil temperature coefficient 0.0037836 /°C.
- **Persistence?** Names such as `NvmTimeBetweenUpdatesBeforeDecayInSeconds` (5 s) and `NvmDecayTimeConstantInSeconds`
  (1 s) suggest SysID can persist state [I]. We have not tested that.

**LSM: what the model property changes [D, M].**
- The woofer bank (IDs 15360–15388) holds the speaker model: `RdcOhms` 4.211, `BlTeslaMeterResonator1` 0.778,
  `MmsGramsResonator1` 0.756, `RmsKiloGramsPerSecondsResonator1` 0.804, `KmsNewtonPerMeterResonator1` 8109. That puts
  the preset resonance at 521 Hz, Q 2.6.
- Compensation settings in the same bank: `UseCompensation` 1, `DesiredResonatorFrequency` 300 Hz,
  `DesiredResonatorQuality` 1.4, `MaxDCBoost` 1.2 dB, `MaxResonanceCut` 7 dB.
- The tweeter bank (16384…) has `UseCompensation` 0.
- Model updates are gated by `RdcChangeNeededForModelUpdateInPercent` 0.25 and `KmsChangeNeededForModelUpdateInPercent`
  0.5.

### 4.2 The resonance compensator: the audible adaptive effect [M]

**Fixed part.** With no feedback, LSM always reshapes the woofers: about +1.2 dB at 50–100 Hz, −4.6 dB at 500 Hz and
−1.1 dB at 1 kHz.

**Filter shape.** Measured as a delayed biquad ratio:
- 352-frame delay. This equals LSM's `Latency` parameter of 7.333 ms [I: match].
- Zeros that follow the effective speaker resonance (f0, Q).
- Poles with Q 1.4. The pole frequency is set by the 1.2 dB DC-boost limit.
- This identity reproduces sampled LSM responses within 0.0004 dB. In effect LSM cancels the speaker's own resonance and
  substitutes a target one.

**What the adaptive part reduces to.** Of everything SysID can send, only the woofer resonance frequency and Q (with Rdc,
Bl and mass held) change the audible output in our tests.
- Injecting those through LSM's public woofer-bank parameters reproduces real-feedback replay within 0.006 dB (LW) and
  0.0025 dB (RW) in 397–630 Hz.
- The tweeters are unaffected, within 0.0007 dB.

**Observed woofer states.** 748 signal-active windows from 24 replay trajectories of real recorded feedback:

| | Resonance (Hz) min / median / max | Q min / median / max | Rdc (Ω) min / median / max |
|---|---|---|---|
| LW (538 windows) | 487.7 / 519.8 / 535.3 | 1.70 / 2.23 / 2.65 | 3.64 / 4.05 / 4.56 |
| RW (210 windows) | 519.3 / 521.3 / 524.0 | 1.61 / 2.33 / 2.61 | 4.04 / 4.18 / 4.56 |

Fewer RW windows are usable because right-side feedback was corrupt before the 16 Nov mask fix.

**Typical state used by the generator.** LW 514.5 Hz / Q 2.13 / Rdc 4.29 Ω; RW 520.3 Hz / Q 2.02 / Rdc 4.20 Ω.

**Rates.** The 95th-percentile rate of change is 2.5 Hz/s in resonance and 0.165 Q/s, at 0.5 s sampling. These are
observed rates, not limits.

**Size of the effect, by band.** Each cell is the maximum change in that band when only one model number moves across
its observed range [M]. The contributions are not additive.

| Model number (range observed) | 20–160 Hz | 160–315 | 315–630 | 630–1250 | 1.25–5 kHz | 5–20 kHz |
|---|---|---|---|---|---|---|
| Rdc 3.64–4.56 Ω | 0.01 | 0.04 | 0.28 | 0.15 | 0.01 | 0.00 |
| Bl 0.680–0.893 T·m | 0.01 | 0.09 | 0.63 | 0.34 | 0.03 | 0.00 |
| Effective damping 0.75–1.39 kg/s | 0.12 | 0.78 | 4.59 | 2.58 | 0.24 | 0.01 |
| Effective stiffness 7098–8552 N/m | 0.01 | 0.12 | 1.13 | 1.03 | 0.12 | 0.01 |
| All observed states jointly | 0.13 | 1.00 | **4.67** | 2.39 | 0.23 | 0.01 |

**Span within one woofer.** 4.41 dB (LW) and 4.19 dB (RW) near 484 Hz.
- A fixed per-side state at the theoretical midpoint still misses by at least 2.20 / 2.09 dB. The best observed fixed
  state misses by 2.34 / 2.22 dB.
- Resistance alone (thermal Rdc) explains only about 6% of the dB span. **Temperature compensation is not the main
  audible adaptation [M].**

### 4.3 What SysID estimates, and how fast [M]

These are black-box probes: 18 synthetic V/I inputs of 24 s each, with known passive plants and S16 quantisation.

- **Resistance.** A step from 4.04 to 3.232 or 4.848 Ω is reported correctly and reaches 63% in **0.27 s**. A ±10%
  current-sense gain error moves the apparent resistance inversely.
- **Mechanics.** Damping or stiffness ±20% steps are tracked with t63 of **0.67–0.88 s**, but biased against the known
  plant: final Q +7…+17%, f0 −1.8…−2.2%, and a pure damping step also shifts the apparent f0. Mass is fixed, so a mass
  change shows up as changed Bl and damping.
- **Invalid input.** Out-of-range loads (2.02 or 8.08 Ω), an all-zero voltage, and weak or absent feedback keep the
  *previous valid* model; nothing is clamped to the 3–6.4 Ω bounds.
- **Silence.** When the drive stops the model settles briefly (≤0.22 dB in the implied filter) and then **holds**, with
  no drift back towards the factory state within 45 s. A physical change made during silence is missed entirely.

**Off-resonance excitation.** With only 1.8 kHz content plus the pilot, f0 and Q freeze: the Q change was below 0.0033%
despite a real damping or stiffness step. Pilot-only excitation tracks resistance but not resonance.

**Scatter on a fixed speaker.** An unchanged linear plant yields programme-dependent estimates (reported f0
499.5–520.5 Hz, loaded Q 1.93–2.67 at UI100 with sensor noise). With the preset update gates, those estimates move the audible filter by less than 0.0004 dB. With the gates set to zero
they move it by up to 2.55 dB.

### 4.4 Update gates: why the adaptation looks large [M, I]

**Rdc gate.** On the same piano100 model recording:
- zeroing only the Rdc gate permits 2.08 / 1.28 dB (LW/RW) of filter movement;
- zeroing only the Kms gate leaves less than 0.001 / 0.25 dB.

**Counterfactual: resistance rises, mechanics unchanged.** We raised resistance 12% on an otherwise fixed plant, a
plausible warm-coil change. The real units then moved the filter **1.99 / 1.45 dB**. The ideal physical change is only
0.11 / 0.12 dB.

**Interpretation [I].** A resistance change re-opens the gate, and the mechanical estimates refresh to whatever biased
value the current programme produces. This mechanism can explain a large part of the real 4.4 dB range without any
physical change in the suspension. We cannot say what fraction of the real range is physical.

**Can the state be predicted from the audio? [M]** We used leave-one-clip-out ridge regression on 748 windows, with
causal level, band-energy, UI and elapsed-time features. The error is the worst filter error in 400–630 Hz per window.

| Predictor | Median | 95th | Worst (dB) |
|---|---|---|---|
| One fixed typical state | 1.47 | 2.60 | 4.04 |
| Per-side fixed typical state | 1.32 | 2.56 | 4.18 |
| Side + UI + elapsed time | 1.03 | 2.29 | 3.85 |
| + smoothed level near resonance | 1.01 | 2.25 | 3.76 |
| Random draw from observed states | 1.35 | 3.56 | 4.31 |

Signal level adds only 0.02 dB beyond UI and time, and no stable time constant emerged. Only three distinct clips were
usable on the right side, so the RW generalisation estimate is weak.

### 4.5 Limiting ("mitigation") and how to switch it off separately [M]

**The switch.** LSM global parameter **1048579 `EnableMitigation`**, set to 0, removes protection and leaves the fixed
processing intact.
- At −60 dB input, the four-channel output is **byte-identical** to the stock setting.
- With mitigation and pilots off, the −60, 0 and +12 dB probes scale to within 0.000001 dB (waveform residual −111 dB on
  woofers, −145 dB on tweeters).
- Turning mitigation off does **not** turn off feedback adaptation. `EnableModelUpdates`, `EnableClosedLoopTemperature`
  and `CompensateResonators` still read 1.

**Switch tests.** Output increase versus stock, LW/RW/LT/RT in dB, isolated 12 s four-channel noise, no feedback:

| Switch turned off | At 0 dB input | At +12 dB input |
|---|---|---|
| `EnableMitigation` (1048579) | +7.23 / +7.23 / +7.24 / +7.24 | +12.07 on all four |
| `ControlTemperature` | same as mitigation | +3.25 / +3.28 / +12.07 / +12.07 |
| `EnableModelUpdates` (param 0) | same as mitigation | +2.59 / +2.59 / +4.48 / +4.48 |
| `CompensateResonators` or `UseCompensation` | +0.10 / +0.11 / 0 / 0 (a fixed woofer change) | same |
| Sample-peak, displacement, velocity, power, closed-loop, `BypassSysId`, pilot | 0 | 0 |

**What the tests show.**
- The 12.07 dB ceiling matches `MaxTemperatureAttenuation` = 12 dB in the preset [I: match].
- Without any feedback, LSM still limits from its stored or predicted state (open loop).

**Ordinary programme without feedback.** Reduction removed by mitigation-off (maximum 100 ms window / energy average,
dB): piano woofers 3.7–4.4 / 0.9–1.5; login chime woofers up to 2.9 / 1.9; full-level tweeter noise 2.76 / 1.23 on all
four drivers (linked); pink-50 and tweeters on music 0. So ordinary listening at UI50/100 does trigger protection on the woofers.

**Dead end.** An early note claimed that bypassing LSM leaves the tweeters full-band. It was not reproduced and is
withdrawn: the crossover is upstream in Tone3, and LSM is flat on the tweeters apart from its delay.

### 4.6 Thermal and other protection parameters read from the LSM preset [D]

These values come from public parameter names. Which driver uses which record is **[I]** from per-channel
`ChNSpeakerType` / `ChNTuning` (channels 0 and 1 use tuning 0, channels 2 and 3 use tuning 1).

| Parameter | Woofer record (18432…) | Tweeter record (19456…) |
|---|---|---|
| Voice-coil thermal resistance / period | 32.1 °C/W / 4.7 s | 140 °C/W / 1.47 s |
| Magnet thermal resistance / period | 20 °C/W / 66.5 s | 200 °C/W / 52 s |
| Ambient | 50 °C | 50 °C |
| Coil α at 20 / 35 °C | 0.0037004 / 0.0035135 | 0.0037105 / 0.0035044 |
| Calibration resistance bounds | 2.8–6.2 Ω | 2.7–5.7 Ω |

**Calibration placeholders.** `VoiceCoilResistanceAtCalibrationTemperatureOhms` is 3.93 Ω at 65 °C, the parameter's
default value in every record. Real per-unit calibration presumably arrives through `spts` [I].

**Per-output records (first four, 1058816…):** `VoltsFullScale` 11.9 / 11.9 / 11.89 / 11.9, `ParasiticResistance`
0.18–0.27 Ω, `TemperatureHardLimit`/`SoftLimit` 135 / 120 °C, `MaxTemperatureAttenuation` 12 dB, `DisplacementLimit`
0.38–0.40 mm. Records 4–7 (12.2 V/FS, 105/80 °C) do not appear to be used by the four-channel graph [I].

**Global limiter fields:** attack 3.33 ms, look-ahead 0.667 ms, fast/slow release 200 ms / 100 s, `LinkSlowGains` 1,
`NumSystems` 2, `ControlDisplacement` 0, `ControlPower` 0, `MaxPowerAttenuation` 3 dB; power-rail fields include
crossover voltages 2.55 / 5.125 V.

**Measured heating [M].** In well-excited piano at UI100, coil resistance measured from the coherent pilot rose
LW 4.14 → 4.30 Ω and RW 4.28 → 4.53 Ω, with single-pole rise times of 5.5 / 6.8 s. The largest live/cold resistance
ratio in the 16 Nov session was 1.12–1.21. These are effective electrical estimates, not calibrated temperatures.

### 4.7 Still unknown

- The exact estimator equations, the meaning of most fields in the 1600-byte 6630 payload, and its quality fields.
  Payload offsets 4 and 204 look like resistances (3.67–4.57); this is unlabelled.
- The runtime `spts`, `cpms` and `tdso` values and how they shift the calibration.
- The sustained-thermal controller over minutes, and whether native macOS behaves the same over long playback.
- Whether the native estimator history starts from persisted state at boot (the `Nvm*` names).
- The pilot fade law, and the tweeter pilot frequency of 31.25 Hz against the configured 46 Hz.

---

## 5. How we observe and reproduce it

Four routes. The reference for "audible" is the 14 and 16 Nov HV captures of normal playback with the speakers
audible.

### 5.1 Hypervisor capture of the real pipeline, amplifiers muted [M]

**Setup.** macOS 26.6.2 runs as a guest under m1n1. A helper inside m1n1 (`src/hv_audio_cursor.h`) watches the guest's
ADMAC descriptor writes: TX ch0 at 0x393810000, RX ch1 at 0x393814000.

**Capture.** It computes the live cursor from the descriptor start and the residue register, and every 750 µs
double-copies 256 frames around the cursor from ordinary RAM, flagging rows where the copies disagree. RX feedback is
captured continuously, 32 frames behind its cursor, double-copied, with a per-frame validity byte. All reads are gated
on the `pmgr_audio` power state (reading MCA while gated raises an SError). Combined with the I²C mute (§2.4), macOS
plays normally while the speakers stay silent.

**Products per clip:** `playback.npy` (four feeds as float; ×11.9 gives command volts), `valid.npy`, `feedback.npz`
(eight S16 channels LW_V, LW_I, RW_V, RW_I, …) and `mic.wav` (silence proof).

**What it proves.** It produces the real pipeline's output for arbitrary input, including whatever feedback the muted
amplifiers produce. With validity masks: TX 99.90–99.93% verified, RX 100% transfer-valid.

**Muting is not transparent.** It removes real speaker feedback, but it does not reset the model history.

| Comparison at 500 Hz (signed dB, test minus reference) | LW | RW |
|---|---|---|
| Muted vs muted repeat (clean session) | ≤0.08 | ≤0.05 |
| Audible vs audible repeat | −1.71 … +0.32 | −0.67 … +0.52 |
| Audible vs muted | −1.88 … −0.43 | −1.79 … −0.01 |

- Total RMS stays within 0.13 dB of audible.
- Before the idle-slot mask fix, only LW (valid feedback) varied. After it, RW varied too, which confirms that the
  variation is feedback-driven.

**Throughput.** Real time only. Our short-file schedule gave 35.5 PCM minutes per wall hour, or 22 minutes of programme.
Several client streams mix into one nonlinear pipeline, so they are not independent examples.

**Limitations.** It needs the Air and an HV boot. Three boots hit a platform `Ni9 PIOGW ADDR_DECODE` panic; keeping
the guest awake with `caffeinate -dimsu` held for a whole session (cause not proved). Reading an I²C controller while its
clock is gated faults the helper; arming broad MMIO traces from boot panicked XNU.

### 5.2 The offline host: Apple's units in our program [M]

**How it is hosted.** All of this uses public API plus exported names; no code was read.
1. `dlopen` `/System/Library/Components/AudioDSP.component/Contents/MacOS/AudioDSP` and call the two exported functions
   `RegisterAudioUnits_Internal` and `RegisterAudioUnits_InternalUnsearchable`, with no arguments. Before this,
   `AudioComponentFindNext` finds none of the graph's units under any flag combination; after it, 93 more units
   register, including `axtc vben tmst ldnm mstk volt cfrk lsm2 lsid cdly`.
2. Create each unit with `AudioComponentInstanceNew`. Set float non-interleaved 48 kHz formats, 512 max frames, the
   strip's `aupreset` via `kAudioUnitProperty_ClassInfo` (status 0), and an input render callback. All of the roughly
   5,700 preset parameters read back as written, except Tone param 3 (SystemVolume), which is set at runtime.
3. Set LSM property 6632 to the flow plist **as a CFDictionary**; on 15.3.1 a path string or URL is rejected. Set 64004
   to 1.
4. **XTC fix.** After `AudioUnitInitialize`, read XTC global parameter 0 (`BypassMode`, which reads 2) and set the same
   value again. Without this, XTC reports its preset values but processes as if not configured. Other unchanged XTC
   setters (orientation, FIR bypass, mix) also work; an unchanged SystemVolume does not. The cause is unknown; the fix
   needs no new data.
5. Apply the graph bindings: `mvsc` → taper param 4 and Tone1/2/3 param 3, `mmut` = 0.
6. Implement the graph primitives ourselves: NFP (non-finite → 0), balance and Ramp at 0 dB, split/join, the telemetry
   deinterleaver.
7. Render 512-frame blocks in graph order. Give each unit a private copy of its input, because units may process in
   place; an aliasing bug here cost −113 dB on the woofers.
8. Optional SysID path: telemetry → telemetryDelay → SysID, then copy SysID property 6630 to LSM 6630 every block.

**What it proves.** With the same binary and data on two OSes:
- 15.3.1 (an M1 Mac mini) and 26.6.2 (the Air, as an HV guest) agree. Whole-clip RMS is within **0.001 dB**, and music
  bands within **0.063 dB**.
- One exception: 79/99 Hz components of up to 1.9 dB in LW tweeter-noise renders, at µV levels, already before LSM.

**Against the native muted pipeline in the same guest boot** (protection on, pilots notched out of the comparison):

| | Error |
|---|---|
| Max band error, 250 Hz–16 kHz | ≤0.14 dB (piano, pink); ≤0.39 dB (tweeter-noise stress) |
| Same-guest pink, after the XTC fix | −43 dB woofer / −47 dB tweeter waveform residual (before the fix: −13 dB, +3.3 dB at 2 kHz) |
| 500 Hz | ≤0.023 dB |

**Against audible playback without feedback,** the woofer resonance band misses by up to 2.4 dB (median 0.94 dB over
8 clean takes × 2 woofers); tweeters and woofer bands away from resonance are mostly within 0.3 dB.

**Speed.** 28–35× real time per process unpaced; four parallel processes each still run at about 30×. The generator
end to end with all taps does 9–10 audio-hours per hour locally; over SSH to the Air it is network-bound at 5×.

**Determinism.** Every unit except LSM is bit-deterministic. On 15.3.1, unpaced LSM runs land on a few discrete
variants (−58 to −113 dB apart), consistent with an asynchronous model update (`UpdatePeriod` 0.1 s); sleeping 0.5–1 ms
per block on performance cores made 10 of 10 runs identical. On 26.6.2, seven piano renders (paced, unpaced, parallel)
were byte-identical. Of the generator repeats, three were byte-identical and one differed at −61 dB (tiny XTC rounding
amplified downstream). Repeatability is good; bit-exactness is not guaranteed.

**Blocks.** 512, 1024, 2048 and 4096-frame blocks give identical output. Blocks of 128, 256 or 480 differ at −26 to −43
dB (block-quantised control updates). The device uses 512.

**Limitations.** No runtime `spts`, `cpms` or `tdso`. Fresh unit state per render, so native history is not
reproduced (a `--warmup` input conditions history continuously). Cutting one long stream into chunks is not equivalent
to rendering it whole.

**Dead ends.** Zero telemetry into SysID matched the no-telemetry output and was sometimes very slow. Driving
`AUDSPGraph` or `CADSPGraphInterpreterCreate` would need guessed signatures, so we stopped.

### 5.3 Feeding the feedback path [M]

| Mode | What goes in | Error vs audible, resonance band (LW/RW worst per take) | Use |
|---|---|---|---|
| None | No SysID; LSM uses its stored model | median 0.94, worst 2.43 dB | Feedback-free reference |
| Replay | The recorded 8-channel V/I of that exact audible take, aligned by DMA frame indices plus one common lag, through telemetryDelay → SysID → LSM | median **0.20**, worst 1.45 dB | Strongest measured reference; needs a matching recording |
| Synthetic ("stand-in") | Our electromechanical plant per driver (fitted Re/f0/Q, fixed mass, 48-tap sensor FIR, ADC noise and quantisation, 2 Hz amp HPF, two-pole thermal model using the preset constants) driven by each output block, one block later | median 0.56, worst 1.86 dB | Experimental; not faithful |
| Recorded model transfer | SysID 6630 payloads saved from one replay, played into LSM for another clip | median 0.67 dB (own replay 0.27) | Does not transfer; programme-dependent |
| **State injection** | Resonance and Q (with Rdc, Bl, mass) per woofer, set on LSM's public woofer-bank parameters 15361/15364–15367 | within **0.006 dB** of real replay (mitigation and pilots off) | Generator default |

**Fitted plant values for the stand-in [M: clean pink V/I fit].**

| Driver | Re (Ω) | f0 (Hz) | Q |
|---|---|---|---|
| LW | 4.108 | 520 | 2.43 |
| RW | 4.229 | 542 | 2.72 |
| LT | 3.536 | 2354 | 2.95 |
| RT | 3.591 | 2355 | 3.11 |

These are effective electrical fits. The RW 542 Hz figure differs from the LSM-filter-equivalent 520 Hz in §4.2; the two
methods measure different things.

**Replay details.** The replay error depends little on alignment: ±512 frames moved LW by 0.07 dB. A fresh offline SysID
is not the native estimator with its accumulated history, which explains the 1.45 dB outlier.

**Thermal tests on the stand-in.** Starting the plant at 50 versus 110 °C changes piano's 400–630 Hz feed by only
−0.54 / +0.25 dB, and imposing the measured resistance trajectory still leaves a 1.98 dB worst error: heating is not the
missing ingredient.

**Why state injection needs two LSM instances [I: from the code].** One LSM instance applies a single woofer bank to
both woofers. The generator therefore runs a second LSM instance for RW, with the same preset and settings, and takes
channel 1 from it.

### 5.4 The dataset generator [M]

**What it is.** `dsp-model/generator/generate.py` drives our compiled `host` (from `generator/src/host.m`, built by
`build.sh`) over a directory of stereo 48 kHz WAVs. It runs on macOS, either locally or on a remote Mac over SSH. It
never opens an audio device.

**Per input × volume.** One output directory, `<stem>-v<vol>-<settings hash>`, containing:
- four mono float32 WAVs (LW, RW, LT, RT), the same length as the input;
- `taps/*.f32` (interleaved float32);
- `manifest.json` with hashes of input, program, strip, flow, graph and state, OS/platform, settings, output hashes and
  timings.

Re-runs resume and verify every file by hash. Corrupt or partial output is refused, not overwritten.

| Option | Default | Effect |
|---|---|---|
| `--host --strip --flow --input-dir --output-dir` | required | Program, AID37 strip, flow plist, I/O |
| `--graph` | none | Hashed into the manifest only |
| `--volumes` | 0.5 1.0 | `mvsc` scalars (0.5 = UI50) |
| `--feedback none\|replay\|stand-in\|state` | `state` | §5.3. `state` forces protection off, pilots off and LSM `EnableModelUpdates` = 0 |
| `--speaker-state FILE` | `speaker-states/typical.json` | JSON `trajectory` of knots `{time_s, LW{…}, RW{…}}`, each with `Rdc_ohm`, `Bl_Tm`, `Mms_g` and either `resonance_Hz` + `Q` or `Rms_kg_s` + `Kms_N_m`; `interpolation` is `hold` or `linear`. `sample_states.py` draws observed joint L/R states |
| `--protection default\|off` | off | `off` sets LSM 1048579 = 0 |
| `--pilot on\|off` | on (ignored in `state` mode) | `off` zeroes LSM 1024, 22528 and 23552 |
| `--taps training\|all` | training | `training`: only the 4-channel pre-LSM tap (`freakJoin`). `all`: 25 taps (every box and wire), plus telemetryDelay and SysID for replay/stand-in |
| `--warmup WAV` | none | Process this first and drop it from the output (state time includes it) |
| `--replay-index` | — | JSON of recordings keyed by input hash and volume, 8 ch normalised float32 |
| `--plant-model`, `--starting-temperature` (1 or 4 values), `--starting-magnet-temperature`, `--ambient` | `heated.json`, 50 °C | stand-in only |
| `--jobs` | 4 (1–4) | Parallel renders |
| `--pace-us` | 500 | Per-block sleep, for repeatability (§5.2) |
| `--memory-limit-mib` / `--disk-limit-mib` / `--timeout-seconds` | 3072 / 2048 / 300 | Budget guards; a batch larger than the disk budget is refused up front |
| `--ssh-target --remote-dir --remote-host --remote-strip --remote-flow` | — | Remote backend; verifies remote program and data hashes first |

**Sizes.** Feeds only take 2.76 GB per source hour per volume. Feeds plus the pre-LSM tap take 5.53 GB. All taps take
44.2 GB.

**Corpus plan.** `dsp-model/corpus/plan.json` plans 8 h of unique, licence-tracked sources (music, speech, film,
games, UI and synthetic) and at most 24 h of renders, split 80/10/10 by artist, speaker or project. The dimensions are
5 UI scalars, 4 input gains, 3 speaker states and 2 histories, sampled rather than taken as a Cartesian product.
Limiting, pilots and the measurement unit are off. Only a 110 s pilot set has been rendered.

**What it proves, and the caveat.** Given a woofer state, it produces the pipeline's output with real feedback-driven
compensation and without limiting. It does **not** choose the state a real speaker would be in. Per-side fixed typical
states cost 1.3 dB median and 4.2 dB worst near 500 Hz (§4.4).

**Superseded route.** A hand-written NumPy forward model of the graph (`dsp-model/scripts/forward_model.py`) reached
1.2 dB on the quiet response but 6–8 dB on held-out band energy. Running Apple's units is the route that works.

---

## 6. Numbers worth keeping

| Quantity | Value | Tag |
|---|---|---|
| Sample rate / block | 48 kHz / 512 frames | M |
| Command scale | 11.9 V peak per FS (gain level 15, 18.5 dBV) | D, M |
| Sense scales | 14 V, 3.75 A per S16 FS | D |
| V-sense delay vs command | 14–16 frames | M |
| UI50 | `mvsc` 0.5, −18.5987 dB | M |
| Taper range | −63.5 … 0 dB, 17 points | D |
| Highest macOS command peaks | woofer 9.09 V, tweeter 5.67–5.77 V | M |
| Tone1 HP | 90 Hz, 3rd order | D |
| Tone2 HP / LP | 80 Hz 4th order / 15.8 kHz | D |
| Dynamic EQ records | Tone1 575 Hz; Tone2 120, 207, 400, 611, 948, 1910 Hz | D |
| XTC active band | 800 Hz – 9 kHz | D |
| Comp band edges | 200 / 1102.8 / 7982.1 Hz | D |
| Crossover | woofer LP 2495 Hz, tweeter HP 2500 Hz, both 4th order | D, M |
| LSM latency | 352 frames (7.33 ms) | M, D |
| Fixed woofer compensation | +1.2 dB (50–100 Hz), −4.6 dB (500 Hz), −1.1 dB (1 kHz) | M |
| Woofer resonance, preset model | 521 Hz, Q 2.6 (Kms 8109, Mms 0.756 g) | D |
| Woofer resonance, observed LSM states | LW 488–535 Hz, Q 1.70–2.65; RW 519–524 Hz, Q 1.61–2.61 | M |
| Woofer resonance, electrical fit | LW 520 Hz Q 2.43; RW 542 Hz Q 2.72 | M |
| Tweeter resonance, electrical fit | about 2354 Hz, Q 2.95–3.11 | M |
| Coil resistance, live | woofers 3.6–4.6 Ω; tweeters about 3.4–3.6 Ω | M |
| Adaptive woofer span | 4.41 (LW) / 4.19 (RW) dB near 484 Hz; 4.67 dB jointly | M |
| SysID t63 | Rdc 0.27 s; f0/Q 0.67–0.88 s | M |
| Update gates | Rdc 0.25%, Kms 0.5% | D |
| Pilots | woofer 46.875 Hz (−36 dB setting); tweeter about 31.25 Hz (−30 dB setting) | M, D |
| Mitigation ceiling | 12.07 dB at +12 dB input; 7.23 dB at 0 dB | M |
| Thermal, woofer | 32.1 °C/W, 4.7 s; 20 °C/W, 66.5 s; ambient 50 °C | D |
| Thermal, tweeter | 140 °C/W, 1.47 s; 200 °C/W, 52 s | D |
| Temperature limits (per output) | hard 135 °C, soft 120 °C | D (mapping I) |
| Muted V/I noise | about 3.2–3.4 mV, 1.5–2.4 mA RMS | M |

**Error of each reproduction route against audible playback** (resonance band, worst per take, LW/RW pooled):

| Route | Median | Worst | Other bands |
|---|---|---|---|
| Native, muted (\|audible − muted\| at 500 Hz) | LW 0.43–1.88, RW 0.01–1.79 | 1.88 | ≤0.3 dB mostly |
| Offline, no feedback | 0.94 | 2.43 | ≤0.14 dB vs muted native |
| Offline, real-feedback replay | 0.20 | 1.45 | same |
| Offline, synthetic plant | 0.56 | 1.86 | same |
| Offline, state injection with per-side typical state | 1.32 (window-level) | 4.18 | same |
| Offline, state injection with the true state | ≈ replay (0.006 dB from it) | | same |

**Throughput.** Native capture is real time only (about 0.4–0.6 PCM hours per hour). The offline host renders at 28–35×
per process with four processes in parallel. The generator end to end does 9–10 audio-hours per hour.

---

## 7. Open questions and what would answer them

1. **What are `spts`, `cpms` and `tdso`?** They are the remaining calibration difference to native. Find their sources
   as data (an `spts`-named calibration key in IORegistry or NVRAM; LSM has `BypassSptsKey`), pass them to LSM offline,
   and compare against same-guest native.
2. **Does a native (non-HV) macOS boot set the amplifiers' idle-slot zero-fill?** All pre-16 Nov macOS feedback was
   corrupt under the HV. An I²C trace starting before XNU, or a V/I-validity check on an untouched cold HV boot, would
   show whether anything before XNU sets it.
3. **How much of the 4.4 dB woofer adaptation is physical?** Needs long audible sessions with continuous clean V/I, a
   reference microphone, and an independent impedance sweep at the same moments. A prepared 9-minute session
   (`dsp-model/speaker-state/DAY-SESSION.json`, `day_session.py`) has not been run.
4. **What state should a training corpus assume?** Fixed per-side, observed draws and signal-predicted states all leave
   1–1.3 dB median. A good answer needs native state trajectories for long, varied programme (item 3, longer).
5. **Sustained protection behaviour.** How hard does mitigation act over minutes of loud playback with real feedback?
   Needs long runs with protection on (audible, or muted with replay). Protection-off renders can exceed
   native-protected levels and are training data, not safe playback material.
6. **Laws of the dynamic EQ (Tone types 15/17), Norm, Comp, ControlFreak and VirtBass.** These matter only for a
   Linux-native reimplementation. A prepared stimulus plan (`dsp-model/PROBE-SESSION.md`, 40 actions at 5 volumes) was
   set aside in favour of learning from offline renders, whose taps isolate every box without an audible session.
7. **The pilot law and the tweeter pilot frequency** (31.25 versus 46 Hz configured). This can be answered offline with
   level-stepped renders and different `IVSampleRateDesired_Hz` values.
8. **Does SysID persist state across boots?** (`Nvm*` parameters.) Compare the first-seconds model after two boots
   with different prior playback.
9. **Mac mini (AID36).** Its graph has not been examined. Without V/I it presumably runs open-loop only; read its
   graph and strip the same way.

---

## 8. Where things are

All paths are relative to the workspace root, `/home/nsheth/Projects/asahi`.

| Path | What |
|---|---|
| `tmp/claude-day/dsp-model/SILENT-PIPELINE.md` | Main lab record: muted capture, feedback format, masks, audible/muted tables, LSM switches, stand-in, state injection. Newest sections are at the top |
| `tmp/claude-day/dsp-model/OFFLINE-HOST.md` | First offline-host report (15.3.1). Its claim that bypassing LSM makes the tweeters full-band is withdrawn |
| `tmp/claude-day/dsp-model/MODEL-PLAN.md` | 17 Nov: state origin and adaptation size (top), then the older NumPy forward model |
| `tmp/claude-day/dsp-model/ROUTING.md`, `BOXES.md` | Graph wiring and bindings; per-box parameter survey (BOXES is historical where ROUTING disagrees) |
| `tmp/claude-day/dsp-model/PROBE-SESSION.md` | Unrun identification-capture plan |
| `tmp/claude-day/dsp-model/graph-topology.json`, `graph-parameters.json`, `graph-box-map.json` | Decoded graph and preset values |
| `tmp/claude-day/dsp-model/offline-host/` | Original host (`host.m`, `common.h`, `run-batch.sh`), comparison scripts, `introspect.txt` (public parameter names and values per unit), results in `out/fin/` |
| `tmp/claude-day/dsp-model/generator/` | Generator: `generate.py`, `src/{host.m,common.h,state.h,synth.h,audit.m}`, `build.sh`, `speaker-states/`, `feedback-model/`, `sample_states.py`, `validation/` (unit audit, LSM switch tests, paired comparisons, replay) |
| `tmp/claude-day/dsp-model/speaker-state/` | State-injection fits, 18 SysID probes (`measurement-summary.json`), state ranges (`filter-range-*.json`), prepared day session |
| `tmp/claude-day/dsp-model/state-origin/` | Gate, step-response and predictor experiments with their summaries |
| `tmp/claude-day/dsp-model/heating/`, `model-transfer/` | Synthetic-plant and model-transfer experiments |
| `tmp/claude-day/dsp-model/audible-session/`, `silent-session/`, `final-profile-check/`, `offline-air26/` | Native captures (16 Nov audible/muted pairs with V/I) and same-guest offline comparisons |
| `tmp/claude-day/dsp-model/silent-source/` | Exported HV mute helper and patch |
| `tmp/claude-day/dsp-model/corpus/` | Corpus plan, fetch and manifests, pilot renders |
| `tmp/claude-day/macos-data/Tunings/` | AID37 and Generic tuning trees copied from 26.6.2; `FETCH-RECEIPT.json` has hashes and the method |
| `tmp/claude-day/macos-data-tools/` | Scripts used for the read-only tuning fetch |
| `artifacts/j713-macos-speaker-captures-20261114/` | 14 Nov audible capture corpus (feeds, validity, source WAVs); README |
| `tmp/m4-air-speaker-macos-20261113/` | 13 Nov investigation: `INVESTIGATION.txt` (register comparison), `run/amp-writes.txt` (HV I²C trace), `followup/REPORT.txt` (zero-fill fault), `feedback-macos/` |
| `tmp/claude-air-audio/HV-TRACE.md` | 7 Nov MCA/AOP trace notes (speaker and headphone clusters) |
| `tmp/claude-speakers/` | Linux-side work: `ELECTRICAL.md` (V/I layout and impedance), `LIMITER.md` and `SOUND-TESTS.md` (macOS peaks and power, graph D), `COMPRESSOR.md` |
| `tmp/claude-day/mini-speaker-protection.md` | Mac mini speaker and thermal notes |
| m1n1 branches `research/j713-pcm-cursor` (c64e43fa), `wip/j713-silent-pipeline` (c39ef9dd), `wip/j713-audible-mute` (039d768b, newest) | HV PCM cursor capture, RX capture and amp mute. `hv/air-audio-trace-20261107` is the evtlog base; its only audio tracer is HDMI audio (`trace_sio_audio.py`) |

**How to rerun the offline host** on any Apple-silicon Mac. It has been tested on macOS 15.3.1 and 26.6.2; it needs no
privileges and never opens an audio device.

```sh
cd tmp/claude-day/dsp-model/generator && ./build.sh && mkdir -p taps   # clang -fobjc-arc, AudioToolbox + Foundation
T=../../macos-data/Tunings/AID37/DSP
./host -s $T/Strips/builtin_speaker_out_general.austrip \
       -f $T/Strips/aid37-aufx-flow-appl.plist \
       -v 0.5 -b 512 -t none -P off -q off -d 500 \
       -T taps/ in48k_stereo.wav out.f32                   # out.f32: interleaved float32 LW,RW,LT,RT
```

**Host flags:** `-t none|zero|file:x.f32|synth:plant.json|state:state.json` (feedback source), `-P default|off`
(mitigation), `-q on|off` (pilots), `-p Box:id=value` (any global parameter after the preset), `-x Box,...` (bypass),
`-w warm.wav` (condition history first), `-L Box,...` (limit taps), `-T dir` (write taps; the directory must exist).

**How to run the generator** from the generator directory, on the Mac:

```sh
python3 generate.py --host ./host \
  --strip ../../macos-data/Tunings/AID37/DSP/Strips/builtin_speaker_out_general.austrip \
  --flow  ../../macos-data/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist \
  --graph ../../macos-data/Tunings/AID37/DSP/Graphs/builtin_speaker_out.dspg \
  --input-dir INPUT --output-dir OUTPUT --volumes .5 1 --jobs 4 \
  --feedback state --speaker-state speaker-states/typical.json --taps training
```

Use `--feedback none --protection default --pilot on` for the stock no-feedback pipeline. Size the disk budget
(`--disk-limit-mib`) for the tap profile before large runs.
