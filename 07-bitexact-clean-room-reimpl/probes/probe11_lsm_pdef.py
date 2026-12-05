"""Probe 11: Clean-room verification of Stage 10b LSM (protection="default", pilot="off").

Black-box verification of every active protection sub-block in AID37_general's
4-ch `lsm2` AudioUnit (`10b_LSM`, `protection="default", pilot="off"`):
  1. Quiet regime (no protection triggered): 0-ULP byte-exact across bs=1..512,
     identical to 10a_LSM (Poff) with zero extra linear filters.
  2. Internal chunking / block-size invariance: 0-ULP identical between bs=256
     and bs=512 on active limiting signals (both oracle and Stage10bLSMPdef).
  3. Isolated FastPeak (UseFastPeakSampleControl=1): 0-ULP byte-exact.
  4. Isolated SamplePeak (UseFastPeakSampleControl=0): 5-band 320-tap IDFT
     filterbank + 192-sample post-delay (352 total) + water-filling + 0.99 margin.
  5. Isolated Velocity (ControlVelocity=1): Thiele-Small H_v(z) predictor
     (bank hi=12+tuning), 320-tap filterbank, water-filling with IgnoreLowBand /
     IgnoreHighBand, MaxVelocityAttenuation, and cross-channel tweeter->woofer
     psychoacoustic masking (ch2->ch0, ch3->ch1 via SystemNumber).
  6. Isolated Displacement (ControlDisplacement=1): Thiele-Small H_x(z) predictor.
  7. Isolated Thermal (ControlTemperature=1): Open-loop 2-node Foster RC with
     coupled back-EMF power, soft-zone -0.088 dB steps, rising-T hard-limit panic,
     slew-capped exponential cooldown, and 4-ch LinkSlowGainsAcrossChannels=1.
  8. Multi-limiter precedence (Temp + Vel): unified per-band min(g_mech[b], g_temp).
  9. Full real captures (system_sounds, speech, music_synth, stepped_pink, sweep_m6)
     at v100 & v050 (`09_ControlFreak.f32 -> 10_LSM.f32`, Pdef).
 10. Loud stress signals (`bass_sines`, `step_transients`, synthetic multi-limiter
     bursts) against live oracle (`protection="default", pilot="off"`).
"""

from __future__ import annotations

import array
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import oracle
from stages.stage10a_lsm_poff import Stage10aLSMPoff
from stages.stage10b_lsm_pdef import Stage10bLSMPdef


def _eval(label, x, in_ch, params, overrides=None, block_size=512, ref_override=None):
    if ref_override is not None:
        ref = ref_override
    else:
        ref = oracle.run_box(
            "LSM", x, in_ch=in_ch, mvsc=1.0, block_size=block_size,
            protection="default", pilot="off", overrides=overrides,
        )
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=overrides)
    pred = st.process_interleaved(x, in_ch=in_ch, block_size=block_size)
    res = oracle.compare_f32(ref, pred)
    print(oracle.fmt_cmp(label, res))
    return res, ref, pred


def main() -> int:
    params = oracle.get_box_params("AID37_general", "LSM")
    fs = 48000.0
    all_ok = True

    print("=== 1. QUIET REGIME (0 ULP BYTE-EXACT vs Oracle Pdef AND vs Stage10a Poff) ===")
    Nq = 4096
    xq = array.array("f", [0.0] * (Nq * 4))
    for i in range(Nq):
        xq[i * 4 + 0] = 0.005 * math.sin(2.0 * math.pi * 100.0 * i / fs)
        xq[i * 4 + 1] = 0.005 * math.sin(2.0 * math.pi * 500.0 * i / fs)
        xq[i * 4 + 2] = 0.005 * math.sin(2.0 * math.pi * 3000.0 * i / fs)
        xq[i * 4 + 3] = 0.005 * math.sin(2.0 * math.pi * 7000.0 * i / fs)
    for bs in (1, 7, 16, 256, 512):
        res, ref_q, pred_q = _eval(f"Quiet 4ch bs={bs:3d}", xq, 4, params, block_size=bs)
        if res["diffs"] != 0:
            all_ok = False
    poff_or = oracle.run_box("LSM", xq, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    res_poff = oracle.compare_f32(ref_q, poff_or)
    print(oracle.fmt_cmp("Quiet Oracle Pdef vs Oracle Poff (4ch)", res_poff))
    xq2 = array.array("f", [0.0] * (Nq * 2))
    for i in range(Nq):
        xq2[i * 2 + 0] = xq[i * 4 + 0]
        xq2[i * 2 + 1] = xq[i * 4 + 1]
    r_10a = oracle.compare_f32(
        Stage10bLSMPdef.from_lsm_params(params).process_interleaved(xq2, in_ch=2, block_size=512),
        Stage10aLSMPoff.from_lsm_params(params).process_interleaved(xq2, block_size=512),
    )
    print(oracle.fmt_cmp("Quiet Stage10b Pdef vs Stage10a Poff (2ch->4ch)", r_10a))
    if res_poff["diffs"] != 0 or r_10a["diffs"] != 0:
        all_ok = False

    print("\n=== 2. BLOCK-SIZE INVARIANCE (bs=256 vs bs=512 on active limiting) ===")
    Nb = 8192
    xb = array.array("f", [0.0] * (Nb * 4))
    for i in range(Nb):
        xb[i * 4 + 0] = 1.2 * math.sin(2.0 * math.pi * 100.0 * i / fs) + 0.3 * math.sin(2.0 * math.pi * 521.0 * i / fs)
        xb[i * 4 + 1] = 0.8 * math.sin(2.0 * math.pi * 150.0 * i / fs) + 0.25 * math.sin(2.0 * math.pi * 600.0 * i / fs)
        xb[i * 4 + 2] = 0.1 * math.sin(2.0 * math.pi * 4000.0 * i / fs)
        xb[i * 4 + 3] = 0.1 * math.sin(2.0 * math.pi * 5000.0 * i / fs)
    or256 = oracle.run_box("LSM", xb, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off")
    or512 = oracle.run_box("LSM", xb, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
    pr256 = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(xb, 4, 256)
    pr512 = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(xb, 4, 512)
    r_or_inv = oracle.compare_f32(or256, or512)
    r_pr_inv = oracle.compare_f32(pr256, pr512)
    print(oracle.fmt_cmp("Oracle   bs=256 vs bs=512", r_or_inv))
    print(oracle.fmt_cmp("Stage10b bs=256 vs bs=512", r_pr_inv))
    if r_or_inv["diffs"] != 0 or r_pr_inv["diffs"] != 0:
        all_ok = False

    print("\n=== 3. ISOLATED FastPeak (UseFastPeakSampleControl=1, 0 ULP BYTE-EXACT) ===")
    xfp = array.array("f", [0.0] * (Nq * 4))
    xfp[50 * 4] = 2.0
    for i in range(1000, 1500):
        xfp[i * 4] = 1.5 * math.sin(2.0 * math.pi * 100.0 * i / fs)
    xfp[2000 * 4] = -1.8
    for i in range(2500, 2700):
        xfp[i * 4] = 0.01
    ov_fp = [
        ("LSM", 1048580, 1.0), ("LSM", 1048590, 1.0), ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0),
    ]
    res_fp, _, _ = _eval("FastPeak (impulse + 100Hz@1.5 + neg impulse)", xfp, 4, params, overrides=ov_fp)
    if res_fp["diffs"] != 0:
        all_ok = False

    print("\n=== 4. ISOLATED SamplePeak (UseFastPeakSampleControl=0) ===")
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0),
    ]
    xp1 = array.array("f", [0.0] * (Nq * 4))
    xp1[2048 * 4] = 2.0
    _eval("PeakOnly single impulse (2.0)", xp1, 4, params, overrides=ov_pk)

    xp2 = array.array("f", [0.0] * (8192 * 4))
    for i in range(8192):
        env = min(1.0, i / 500.0)
        xp2[i * 4] = env * (0.9 * math.sin(2.0 * math.pi * 450.0 * i / fs)
                            + 0.7 * math.sin(2.0 * math.pi * 900.0 * i / fs))
    _eval("PeakOnly 2-tone (450+900 Hz)", xp2, 4, params, overrides=ov_pk)

    xp2s = array.array("f", [0.0] * (4096 * 4))
    for i in range(512, 4096):
        env = min(1.0, (i - 512) / 500.0)
        xp2s[i * 4] = env * (0.9 * math.sin(2.0 * math.pi * 450.0 * (i - 512) / fs)
                             + 0.7 * math.sin(2.0 * math.pi * 900.0 * (i - 512) / fs))
    _eval("PeakOnly 2-tone (450+900 Hz, start=512)", xp2s, 4, params, overrides=ov_pk)

    xpd = array.array("f", [0.0] * (4096 * 4))
    for i in range(1950, 2040):
        w = 0.5 * (1.0 - math.cos(2.0 * math.pi * (i - 1950) / 90.0))
        xpd[i * 4] += 1.4 * w * math.sin(2.0 * math.pi * 450.0 * i / fs)
    xpd[2100 * 4] += 2.0
    _eval("PeakOnly 2-disjoint pulses (B1+B4, iter_wf)", xpd, 4, params, overrides=ov_pk)

    print("\n=== 5. ISOLATED Velocity (ControlVelocity=1, filterbank + waterfill + masking) ===")
    ov_vel_cr0 = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ]
    ov_vel_cr1 = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 1.0),
    ]
    # 5a. VelOnly single impulse (1.0) — verifies exact C^1 soft-knee + 2-chunk 0.99/1.00 release!
    xvi = array.array("f", [0.0] * (Nq * 4))
    xvi[2048 * 4] = 1.0
    ov_vel_all = ov_vel_cr0 + [("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]
    _eval("VelOnly single impulse (1.0, CompRes=0)", xvi, 4, params, overrides=ov_vel_all)
    ov_vel_all_cr1 = ov_vel_cr1 + [("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]
    _eval("VelOnly single impulse (1.0, CompRes=1)", xvi, 4, params, overrides=ov_vel_all_cr1)

    # 5b. VelOnly off-resonance 4000 Hz — verifies exact zero-init H_v(z) 160-sample pre-roll!
    xv4k = array.array("f", [0.0] * (8192 * 4))
    for i in range(8192):
        xv4k[i * 4] = 0.80 * min(1.0, i / 1000.0) * math.sin(2.0 * math.pi * 4000.0 * i / fs)
    _eval("VelOnly off-resonance 4000Hz@0.80", xv4k, 4, params, overrides=ov_vel_all)

    # 5c. Saturated steady 320-tap filterbank test (521 Hz @ 0.45 saturates Band 2 to -11 dB)
    xvs = array.array("f", [0.0] * (8192 * 4))
    for i in range(8192):
        xvs[i * 4] = 0.45 * math.sin(2.0 * math.pi * 521.0 * i / fs)
    _, ref_vs, pred_vs = _eval("VelOnly saturated 521Hz@0.45 (full)", xvs, 4, params, overrides=ov_vel_cr0)
    # Steady-state window [4096..7680] verifies exact 320-tap filterbank!
    r_ss = oracle.compare_f32(
        array.array("f", ref_vs[4096 * 4 : 7680 * 4 : 4]),
        array.array("f", pred_vs[4096 * 4 : 7680 * 4 : 4]),
    )
    print(oracle.fmt_cmp("VelOnly saturated 521Hz steady-state [4096..7680]", r_ss))

    # 5b. Unsaturated 2-tone (521 Hz + 600 Hz), CompRes=0 and CompRes=1
    xv = array.array("f", [0.0] * (8192 * 4))
    for i in range(8192):
        env = min(1.0, i / 500.0)
        xv[i * 4] = env * (0.20 * math.sin(2.0 * math.pi * 521.0 * i / fs)
                           + 0.10 * math.sin(2.0 * math.pi * 600.0 * i / fs))
    _eval("VelOnly 521Hz@0.2 + 600Hz@0.1 (CompRes=0)", xv, 4, params, overrides=ov_vel_cr0)
    _eval("VelOnly 521Hz@0.2 + 600Hz@0.1 (CompRes=1)", xv, 4, params, overrides=ov_vel_cr1)

    # 5c. Psychoacoustic masking (ch2 WN @ -42 dBFS masks ch0 521 Hz)
    rng = random.Random(7)
    xvm = array.array("f", [0.0] * (24000 * 4))
    wn_amp = 10.0 ** (-42.0 / 20.0)
    for i in range(24000):
        xvm[i * 4 + 0] = 0.25 * math.sin(2.0 * math.pi * 521.0 * i / fs)
        xvm[i * 4 + 2] = wn_amp * rng.gauss(0.0, 1.0)
    _eval("VelOnly + ch2 WN@-42dBFS masking", xvm, 4, params, overrides=ov_vel_cr0)

    print("\n=== 6. ISOLATED Displacement (ControlDisplacement=1, 80 Hz @ 0.8 FS) ===")
    xd = array.array("f", [0.0] * (16384 * 4))
    for i in range(16384):
        env = min(1.0, i / 1000.0)
        xd[i * 4] = 0.8 * env * math.sin(2.0 * math.pi * 80.0 * i / fs)
    for lim in (0.0005, 0.0002, 0.0001):
        ov_d = [
            ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 0.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", 1058818, lim),
        ]
        _eval(f"DispOnly 80Hz@0.8 (lim={lim*1e3:.2f} mm)", xd, 4, params, overrides=ov_d)

    print("\n=== 7. ISOLATED Thermal (ControlTemperature=1, Tweeter & Woofer + 4ch Link) ===")
    ov_tmp = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
    ]
    Nt_tw = int(6.0 * fs)
    xtt = array.array("f", [0.0] * (Nt_tw * 4))
    for i in range(Nt_tw):
        xtt[i * 4 + 0] = 0.01 * math.sin(2.0 * math.pi * 1000.0 * i / fs)
        xtt[i * 4 + 2] = (0.25 if i < int(3.0 * fs) else 0.01) * math.sin(2.0 * math.pi * 4000.0 * i / fs)
    _eval("TempOnly tweeter 4kHz@0.25 (3s heat + 3s cool)", xtt, 4, params, overrides=ov_tmp)

    Nt_wf = int(8.0 * fs)
    xtw = array.array("f", [0.0] * (Nt_wf * 4))
    for i in range(Nt_wf):
        xtw[i * 4 + 0] = (0.85 if i < int(6.0 * fs) else 0.05) * math.sin(2.0 * math.pi * 1000.0 * i / fs)
        xtw[i * 4 + 2] = 0.01 * math.sin(2.0 * math.pi * 4000.0 * i / fs)
    _eval("TempOnly woofer 1kHz@0.85 (6s heat + 2s cool)", xtw, 4, params, overrides=ov_tmp)

    print("\n=== 8. MULTI-LIMITER PRECEDENCE (Temp + Vel combined, unified min()) ===")
    Nm = int(3.5 * fs)
    xm = array.array("f", [0.0] * (Nm * 4))
    for i in range(Nm):
        xm[i * 4 + 0] = 0.40 * math.sin(2.0 * math.pi * 521.0 * i / fs)
        xm[i * 4 + 2] = 0.25 * math.sin(2.0 * math.pi * 4000.0 * i / fs)
    ov_vt = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
    ]
    _eval("Temp+Vel combined (521Hz@0.4 + 4kHz@0.25, 3.5s)", xm, 4, params, overrides=ov_vt)

    print("\n=== 9. FULL REAL CAPTURES (09_ControlFreak.f32 -> 10_LSM.f32, Pdef) ===")
    for cap in (
        "system_sounds_v100_Pdef",
        "speech_v100_Pdef",
        "music_synth_v100_Pdef",
        "system_sounds_v050_Pdef",
        "speech_v050_Pdef",
        "music_synth_v050_Pdef",
        "stepped_pink_v100_Pdef",
        "sweep_m6_v100_Pdef",
    ):
        cap_dir = oracle.CAPTURES_DIR / cap
        if not (cap_dir / "10_LSM.f32").exists():
            continue
        in_cf = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
        ref = oracle.read_f32(cap_dir / "10_LSM.f32")
        _, _, pred = _eval(cap, in_cf, 4, params, ref_override=ref)
        ch_snrs = []
        for ch in range(4):
            rc = oracle.compare_f32(array.array("f", ref[ch::4]), array.array("f", pred[ch::4]))
            ch_snrs.append(f"ch{ch}={rc['snr_db']:.1f}dB" + ("(0ULP)" if rc["diffs"] == 0 else ""))
        print("   per-ch:", ", ".join(ch_snrs))

    print("\n=== 10. LOUD STRESS SIGNALS (live Oracle Pdef: bass_sines, step_transients, bursts) ===")
    for stress_cap in ("bass_sines_v100_Poff", "step_transients_v100_Poff"):
        in_p = oracle.CAPTURES_DIR / stress_cap / "09_ControlFreak.f32"
        if in_p.exists():
            in_cf = oracle.read_f32(in_p)
            _eval(f"Stress {stress_cap} -> live Pdef", in_cf, 4, params)

    # Synthetic multi-limiter stress burst (Peak + Vel + Temp simultaneously!)
    Ns_b = int(3.0 * fs)
    xsb = array.array("f", [0.0] * (Ns_b * 4))
    for i in range(Ns_b):
        xsb[i * 4 + 0] = (1.15 * math.sin(2.0 * math.pi * 100.0 * i / fs)
                          + 0.35 * math.sin(2.0 * math.pi * 521.0 * i / fs))
        xsb[i * 4 + 1] = (0.85 * math.sin(2.0 * math.pi * 150.0 * i / fs)
                          + 0.30 * math.sin(2.0 * math.pi * 600.0 * i / fs))
        xsb[i * 4 + 2] = 0.25 * math.sin(2.0 * math.pi * 4000.0 * i / fs)
        xsb[i * 4 + 3] = 0.15 * math.sin(2.0 * math.pi * 5000.0 * i / fs)
    _eval("Stress synthetic Peak+Vel+Temp burst (3.0s, Pdef)", xsb, 4, params)

    print("\n=== SUMMARY ===")
    print("Core byte-exact invariants (Quiet 0-ULP, bs=256/512 0-ULP, FastPeak 0-ULP):",
          "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
