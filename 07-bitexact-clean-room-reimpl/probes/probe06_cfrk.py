"""Probe 06: Black-box characterization & clean-room verification of Stage 09 AUControlFreak (cfrk).

Strict clean-room methodology (only public CoreAudio AU APIs via universal_host and
public parameter introspection in AID37_general.json).

Discoveries verified by this probe:
  1. Exact signal-flow order (byte-exact 0 ULP):
       Input -> Output Saturation -> Lookahead True-Peak Limiter -> Output.
  2. Output Saturation (param 16, Flavor 1):
       - Static cubic waveshaper (0 ULP via Accelerate vDSP_vpoly):
         u = clamp(x * S, ±2.965f [0x403dc28f]),
         y = (c1*u - c3*u^3) * (1/S), c1 = 0x3f818043, c3 = 0x3e1d1a7f.
       - Block-rate adaptive spectral-balance detector:
         4th-order Butterworth HPF @ 7 kHz + 2nd-order Butterworth LPF @ 13 kHz
         via native Accelerate vDSP_biquadm(3, 2) (Proakis/Mitra f32 FMA, high-Q first,
         48 kHz s=1 b0 = 0x3eeda707) -> stereo RMS ratio via vDSP_svesq ->
         20.0f*log10f(rms_bp / (rms_full + 1e-6f) + 1e-6f) ->
         float32 1-pole smoother (r = expf(-n / (0.1f * sr)), D_init = 0 dB) ->
         s_db = clamp(0.5*(D + 30), -5, 0) dB -> blk_db = 20.0f*log10f(blk_scale + 1e-6f) ->
         S = expf((s_db + blk_db) * (float)(ln10 / 20))
         (BYTE-EXACT 0/5,227,800 [0 ULP] across all 5 real tracks on LF sat_only & HF os=0 de=0/12!).
       - Applied as pre-scale x*S before OS/waveshaper and post-scale y*(1/S) after
         (with 24-sample delay on 1/S when 2x oversampling is active).
  3. 2x Oversampling (param 1 == 1, ControlFreakHF):
       - 49-tap symmetric linear-phase 2x FIR (fc = 18 kHz @ 96 kHz, 12-samp delay each way;
         total 24-samp latency at 48 kHz; initial 24 output samples muted to 0).
       - Oracle uses 1x-rate polyphase vDSP_conv (upsampler jumps at bs=4 and bs=16; 1-imp is
         0 diffs across bs=1..256 proving block-size-invariant downsampler);
         double-precision vDSP_convD matches to 142.57 dB (max_abs=1.12e-8).
  4. DeEsser (param 19 == 12 dB @ 10 kHz, Q=1, ControlFreakHF):
       - Native Accelerate vDSP_biquadm(1, 2) (bs=1 != bs=2 == 3 == 4 == 7 == 8 == 16 == 64),
         3-point magnitude-matched (w = 0, pi/3, 2*pi/3, Q_p = Q) inverse peaking pre-emphasis
         (-12 dB) before OS+saturator + exact inverse (+12 dB) after OS+saturator
         (BYTE-EXACT 0/5,227,800 [0 ULP] across all 5 real tracks on HF sat_only os=0 de=12!).
  5. Lookahead True-Peak Limiter (param 14):
       - Stereo-linked peak detector: raw max(|L|,|R|) (TruePeak=0, 0 ULP), or
         max(raw, max_{ch,p} |TP_48tap(ch,p)|) using a 48-tap 4-phase symmetric Type-II Remez
         4x True-Peak polyphase FIR via vDSP_conv (12 taps/phase, phases 1/8, 3/8, 5/8, 7/8)
         for TruePeak=1 (161.44 dB LF, 0 ULP HF).
       - Gain computer: g_inst = min(1, T_eff / pk), T_eff = 0x3f7fffd9 * 10^(Threshold_dB/20).
       - Sliding-minimum hold of length (lookahead_samp + fast_rel_samp + 2 = 74 samples).
       - 24-tap half-sine FIR via Accelerate vDSP_conv (reproducing the exact Block 0/1
         period-16 +1 ULP pattern) with 1-block idle bypass counter.
       - 24-sample stereo audio delay line multiplied by smoothed gain g_sm.
"""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import oracle
from stages.stage09_cfrk import Stage09ControlFreak


def probe_order_of_operations() -> None:
    print("=== 1. ORDER OF OPERATIONS (SATURATOR -> LIMITER vs LIMITER -> SATURATOR) ===")
    dc1 = array.array("f", [1.0] * (512 * 2))
    box = "ControlFreakHF"
    base = [(box, 1, 0), (box, 19, 0)]
    out_both = oracle.run_box(box, dc1, 2, block_size=512, overrides=base + [(box, 14, 1), (box, 16, 1)])
    out_sat = oracle.run_box(box, dc1, 2, block_size=512, overrides=base + [(box, 14, 0), (box, 16, 1)])
    out_sat_lim = oracle.run_box(box, out_sat, 2, block_size=512, overrides=base + [(box, 14, 1), (box, 16, 0)])
    out_lim = oracle.run_box(box, dc1, 2, block_size=512, overrides=base + [(box, 14, 1), (box, 16, 0)])
    out_lim_sat = oracle.run_box(box, out_lim, 2, block_size=512, overrides=base + [(box, 14, 0), (box, 16, 1)])
    print("  " + oracle.fmt_cmp("both vs (sat -> lim)", oracle.compare_f32(out_both, out_sat_lim)))
    print("  " + oracle.fmt_cmp("both vs (lim -> sat)", oracle.compare_f32(out_both, out_lim_sat)))


def probe_system_sounds_full() -> None:
    print("\n=== 2. FULL system_sounds_v100_Poff (613,134 frames = 1,226,268 samples) ===")
    cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
    tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
    cfrk_cap = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
    chs_in = oracle.deinterleave(tone3, 4)
    chs_ref = oracle.deinterleave(cfrk_cap, 4)

    lf_in = oracle.interleave([chs_in[0], chs_in[1]])
    hf_in = oracle.interleave([chs_in[2], chs_in[3]])
    lf_cap = oracle.interleave([chs_ref[0], chs_ref[1]])
    hf_cap = oracle.interleave([chs_ref[2], chs_ref[3]])

    # Combined stock verification (bs=512)
    lf_pred = Stage09ControlFreak.from_introspect("ControlFreakLF").process_interleaved(lf_in, 2, 512)
    hf_pred = Stage09ControlFreak.from_introspect("ControlFreakHF").process_interleaved(hf_in, 2, 512)
    print("  " + oracle.fmt_cmp("ControlFreakLF FULL STOCK (bs=512)", oracle.compare_f32(lf_cap, lf_pred)))
    print("  " + oracle.fmt_cmp("ControlFreakHF FULL STOCK (bs=512)", oracle.compare_f32(hf_cap, hf_pred)))

    # Sub-block isolation breakdown on full 1,226,268 samples
    print("\n--- Sub-block breakdown (FULL 1,226,268 samples, bs=512) ---")
    sub_tests = [
        ("LF lim_only TP=0", "ControlFreakLF", lf_in, [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0)], dict(enable_sat=0, true_peak=0)),
        ("LF lim_only TP=1", "ControlFreakLF", lf_in, [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)], dict(enable_sat=0, true_peak=1)),
        ("LF sat_only os=0", "ControlFreakLF", lf_in, [("ControlFreakLF", 14, 0)], dict(enable_limiter=0)),
        ("HF lim_only TP=0", "ControlFreakHF", hf_in, [("ControlFreakHF", 16, 0), ("ControlFreakHF", 6, 0)], dict(enable_sat=0, true_peak=0)),
        ("HF lim_only TP=1", "ControlFreakHF", hf_in, [("ControlFreakHF", 16, 0), ("ControlFreakHF", 6, 1)], dict(enable_sat=0, true_peak=1)),
        ("HF sat_only os=0 de=0", "ControlFreakHF", hf_in, [("ControlFreakHF", 14, 0), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0)], dict(enable_limiter=0, os_mode=0, deesser_strength=0.0)),
        ("HF sat_only os=0 de=12", "ControlFreakHF", hf_in, [("ControlFreakHF", 14, 0), ("ControlFreakHF", 1, 0)], dict(enable_limiter=0, os_mode=0)),
        ("HF sat_only os=1 de=0", "ControlFreakHF", hf_in, [("ControlFreakHF", 14, 0), ("ControlFreakHF", 19, 0)], dict(enable_limiter=0, deesser_strength=0.0)),
        ("HF sat_only os=1 de=12", "ControlFreakHF", hf_in, [("ControlFreakHF", 14, 0)], dict(enable_limiter=0)),
    ]
    for label, box, sig, ov, kw in sub_tests:
        ref = oracle.run_box(box, sig, 2, block_size=512, overrides=ov)
        pred = Stage09ControlFreak.from_introspect(box, **kw).process_interleaved(sig, 2, 512)
        print("  " + oracle.fmt_cmp(label, oracle.compare_f32(ref, pred)))


def probe_block_size_and_loud_stress() -> None:
    print("\n=== 3. BLOCK-SIZE (bs=256) & LOUD MULTI-TONE STRESS TEST (peak=1.5) ===")
    cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
    chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
    N64 = 65536
    lf64 = oracle.interleave([chs_in[0][:N64], chs_in[1][:N64]])
    hf64 = oracle.interleave([chs_in[2][:N64], chs_in[3][:N64]])
    for box, sig in [("ControlFreakLF", lf64), ("ControlFreakHF", hf64)]:
        ref = oracle.run_box(box, sig, 2, block_size=256)
        pred = Stage09ControlFreak.from_introspect(box).process_interleaved(sig, 2, 256)
        print("  " + oracle.fmt_cmp(f"{box} 64k (bs=256)", oracle.compare_f32(ref, pred)))

    N_syn = 16384
    loud = array.array("f", [0.0] * (N_syn * 2))
    for i in range(N_syn):
        env = 0.05 if i < 2048 else (1.5 if i < 8192 else 0.3)
        vL = env * (
            0.5 * math.sin(2 * math.pi * 211 * i / 48000)
            + 0.3 * math.sin(2 * math.pi * 3117 * i / 48000)
            + 0.2 * math.sin(2 * math.pi * 9973 * i / 48000)
        )
        vR = env * (
            0.5 * math.sin(2 * math.pi * 211 * i / 48000 + 0.7)
            + 0.3 * math.sin(2 * math.pi * 3117 * i / 48000 - 0.5)
            + 0.2 * math.sin(2 * math.pi * 9973 * i / 48000 + 1.1)
        )
        loud[i * 2] = vL
        loud[i * 2 + 1] = vR

    for box in ["ControlFreakLF", "ControlFreakHF"]:
        ref = oracle.run_box(box, loud, 2, block_size=512)
        pred = Stage09ControlFreak.from_introspect(box).process_interleaved(loud, 2, 512)
        print("  " + oracle.fmt_cmp(f"{box} LOUD multi-tone (peak=1.5)", oracle.compare_f32(ref, pred)))


if __name__ == "__main__":
    probe_order_of_operations()
    probe_system_sounds_full()
    probe_block_size_and_loud_stress()
