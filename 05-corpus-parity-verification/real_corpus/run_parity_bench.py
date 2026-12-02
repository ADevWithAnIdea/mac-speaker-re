#!/usr/bin/env python3
"""
Side-by-side waveform & spectral parity test:
  Our compiled Rust `beatdropd --render` binary
    VS
  Apple's real macOS AudioUnit speaker stack (`host`)
across our full 35-track (700 s = 11.7 min) multi-genre real-audio corpus!
"""
import hashlib
import json
import math
import os
import plistlib
import struct
import subprocess
import time
import zlib
import numpy as np

CORPUS_DIR = "/Users/user/gravity/audio_investigation/real_corpus"
MANIFEST_PATH = os.path.join(CORPUS_DIR, "corpus_manifest.json")
AID37_STRIP = "/System/Library/Audio/Tunings/AID37/DSP/Strips/builtin_speaker_out_general.austrip"
MACOS_HOST = "/Users/user/gravity/audio_investigation/stage_analysis/host"
BEATDROPD_BIN = "/Users/user/gravity/beatdropd/target/release/beatdropd"
OUT_DIR = os.path.join(CORPUS_DIR, "parity_outputs")
os.makedirs(OUT_DIR, exist_ok=True)
SR = 48000


def parse_aupreset_params(aupreset):
    data = aupreset.get("data", b"")
    if len(data) < 12:
        return {}
    scope, cnt = struct.unpack(">II", data[4:12])
    if scope != 0 or 12 + cnt * 8 > len(data):
        return {}
    params = {}
    pos = 12
    for _ in range(cnt):
        pid, val = struct.unpack(">If", data[pos : pos + 8])
        params[pid] = float(val)
        pos += 8
    return params


def _get_w_arr(val):
    if isinstance(val, (bytes, bytearray)):
        return np.frombuffer(zlib.decompress(val, -15), "<f4").astype(np.float64)
    return np.asarray(val, dtype=np.float64)


def _tukey_periodic(N, alpha):
    M = N + 1
    n = np.arange(M)
    per = alpha * (M - 1) / 2.0
    w = np.ones(M)
    if per > 0:
        w[n < per] = 0.5 * (1.0 + np.cos(np.pi * (n[n < per] / per - 1.0)))
        w[n > (M - 1) - per] = 0.5 * (
            1.0 + np.cos(np.pi * ((n[n > (M - 1) - per] - (M - 1)) / per + 1.0))
        )
    return w[1:]


def extract_tone_bank(pm, n_ch):
    tp_map = {
        0: "band_shelf",
        1: "peaking",
        2: "first_order_shelf",
        3: "low_pass",
        4: "high_pass",
        7: "tilt",
        9: "scalar_gain",
        11: "low_shelf",
        12: "high_shelf",
        14: "resonant_high_pass",
        15: "dynamic_peaking",
        17: "dynamic_low_shelf",
        18: "dynamic_high_shelf",
    }
    atk_ms = 50.0
    rel_ms = 150.0
    for a_id in (616, 622):
        if pm.get(a_id + 2, 0.0) > 0.5:
            atk_ms = max(pm.get(a_id, 50.0), 1.0)
            rel_ms = max(pm.get(a_id + 1, 150.0), 5.0)
            break

    grp_bypass = int(round(pm.get(1, 0)))
    slots = []
    for slot in range(50):
        base = 14 + slot * 10
        st = int(round(pm.get(base, 0)))
        if not (st & 2):
            continue
        grp = int(round(pm.get(base + 9, 0)))
        if grp_bypass & (1 << grp):
            continue
        tp = int(round(pm.get(base + 1, 0)))
        if tp not in tp_map:
            continue
        gain = pm.get(base + 2, 0.0)
        f0 = pm.get(base + 3, 1000.0)
        Q = pm.get(base + 4, 1.0)
        order = pm.get(base + 5, 2.0)
        thresh = pm.get(base + 6, -20.0)
        ch_mask = int(round(pm.get(base + 7, (1 << n_ch) - 1)))

        # Extract non-degenerate Aux morphing records targeting this slot
        morph_points = []
        for abase in range(516, 606, 10):
            tgt = int(round(pm.get(abase, -1)))
            ast = int(round(pm.get(abase + 1, 0)))
            if tgt == slot and ast == 2:
                pA = pm.get(abase + 2, 0.0)
                pB = pm.get(abase + 3, 1.0)
                if abs(pB - pA) < 1e-6:
                    continue
                gB = pm.get(abase + 4, gain)
                fB = pm.get(abase + 5, f0)
                m_en = int(round(pm.get(abase + 6, 0)))
                pM = pm.get(abase + 7, 0.5)
                gM = pm.get(abase + 8, gain)
                fM = pm.get(abase + 9, f0)
                pts = [
                    {"mvsc": float(pA), "gain_db": float(gain), "freq_hz": float(max(f0, 10.0))},
                    {"mvsc": float(pB), "gain_db": float(gB), "freq_hz": float(max(fB, 10.0))},
                ]
                if m_en and min(pA, pB) < pM < max(pA, pB):
                    pts.append({"mvsc": float(pM), "gain_db": float(gM), "freq_hz": float(max(fM, 10.0))})
                pts.sort(key=lambda d: d["mvsc"])
                morph_points = pts

        slots.append(
            {
                "filter_type": tp_map[tp],
                "channel_mask": ch_mask,
                "freq_hz": float(f0),
                "q": float(Q),
                "gain_db": float(gain),
                "order": float(order),
                "threshold_db": float(thresh),
                "attack_ms": float(atk_ms) if tp in (15, 17, 18) else None,
                "release_ms": float(rel_ms) if tp in (15, 17, 18) else None,
                "morph_points": morph_points,
            }
        )
    return {
        "phase_flip_mask": int(round(pm.get(9, 0))),
        "input_gain_db": float(pm.get(4, 0.0)),
        "output_gain_db": float(pm.get(13, 0.0)),
        "slots": slots,
    }


def compile_aid37_json(out_path):
    """Compile Apple AID37 austrip into beatdropd's strict typed JSON config."""
    with open(AID37_STRIP, "rb") as f:
        strip = plistlib.load(f)
    boxes = {}
    for eff in strip["strips"][0]["effects"]:
        name = eff.get("displayname")
        ap = eff.get("aupreset", {})
        boxes[name] = (parse_aupreset_params(ap), ap)

    # Stage 01: Norm
    pm_norm, _ = boxes["Norm"]
    norm_cfg = {
        "lookahead_samples": int(round(pm_norm.get(6, 3.0) * SR / 1000.0)),
        "sidechain_hpf_hz": float(pm_norm.get(11, 80.0)),
        "target_lkfs": float(pm_norm.get(2, -12.0)),
        "max_gain_db": float(pm_norm.get(4, 8.0)),
        "upwards_range_db": float(pm_norm.get(9, 9.0)),
        "downwards_range_db": float(pm_norm.get(5, 10.0)),
        "expected_reset_lkfs": float(pm_norm.get(28, -18.0)),
        "algo_version": int(round(pm_norm.get(13, 3))),
        "input_gain_db": float(pm_norm.get(55, 0.0)),
        "output_gain_db": float(pm_norm.get(56, 0.0)),
    }

    # Stage 02: VirtBass
    pm_vb, _ = boxes["VirtBass"]
    vb_cfg = {
        "crossover_hz": float(pm_vb.get(2, 119.653)),
        "crossover_order": float(pm_vb.get(3, 6.88)),
        "wet_high_hz": float(pm_vb.get(4, 374.98)),
        "wet_lo_order": int(round(pm_vb.get(6, 5.0))),
        "wet_hi_order": int(round(pm_vb.get(5, 5.0))),
        "harmonic_gain_db": float(pm_vb.get(7, -15.0)),
        "low_end_blend_db": float(pm_vb.get(8, 0.0)),
        "alc_enabled": bool(int(round(pm_vb.get(0, 1)))),
        "nld_type": int(round(pm_vb.get(1, 3))),
        "input_gain_db": float(pm_vb.get(13, 0.0)),
        "output_gain_db": float(pm_vb.get(14, 0.0)),
    }

    # Stage 03: Tone1
    tone1_cfg = extract_tone_bank(boxes["Tone1"][0], 2)

    # Stage 04: XTC (100% parameter + W dict analytical FIR)
    pm_xtc, ap_xtc = boxes["XTC"]
    W = ap_xtc["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]
    W11 = _get_w_arr(W["W11real"]) + 1j * _get_w_arr(W["W11imag"])
    W12 = _get_w_arr(W["W12real"]) + 1j * _get_w_arr(W["W12imag"])
    lp_f = pm_xtc.get(4, 9000.0); lp_o = pm_xtc.get(5, 4.0)
    hp_f = pm_xtc.get(6, 800.0);  hp_o = pm_xtc.get(7, 4.0)
    N_fir = int(round(pm_xtc.get(12, 2.0) * SR / 1000.0))
    tuk_a = pm_xtc.get(13, 0.2)
    gd_pct = pm_xtc.get(14, 10.48)
    delay = int(math.floor(N_fir * gd_pct / 100.0))
    mix = pm_xtc.get(18, 50.0) / 100.0
    trim = 10.0 ** (pm_xtc.get(21, 0.0) / 20.0)
    nfft = len(W12) * 2
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    fs = np.maximum(f, 1e-6)
    M = (1.0 / (1.0 + (hp_f / fs) ** hp_o)) * (1.0 / (1.0 + (fs / lp_f) ** lp_o))
    win = _tukey_periodic(N_fir, tuk_a)
    hrl = np.roll(np.fft.irfft(mix * M * np.append(W12, 0.0)), delay)[:N_fir] * win * trim
    hll = (mix * np.roll(np.fft.irfft(M * (np.append(W11, 0.0) - 1.0)), delay)[:N_fir] * win) * trim
    hll[delay] += trim
    xtc_cfg = {
        "speaker_spacing_cm": float(pm_xtc.get(35, 19.0)),
        "listening_distance_cm": float(pm_xtc.get(36, 60.0)),
        "opening_angle_deg": float(pm_xtc.get(37, 60.0)),
        "group_delay_percent": float(gd_pct),
        "wet_mix_percent": float(pm_xtc.get(18, 50.0)),
        "h_same": [float(v) for v in hll],
        "h_cross": [float(v) for v in hrl],
    }

    # Stage 05: Tone2
    tone2_cfg = extract_tone_bank(boxes["Tone2"][0], 2)

    # Stage 06: VolumeTaper
    pm_vt, _ = boxes["AUVolumeTaper"]
    vt_offset = pm_vt.get(5, 0.0) + pm_vt.get(3075, 0.0)
    vt_cfg = {"curve_db": [float(pm_vt.get(1024 + i, -63.5 + i * 3.96875) + vt_offset) for i in range(17)]}

    # Stage 07: Comp
    pm_comp, _ = boxes["Comp"]
    rel_ms = max(pm_comp.get(62, 50.0), 5.0)
    comp_bands = []
    for k in range(4):
        base = 10 + 13 * k
        comp_bands.append(
            {
                "input_gain_db": float(pm_comp.get(65 + k, 0.0)),
                "makeup_gain_db": float(pm_comp.get(base + 12, 0.0)),
                "threshold_db": float(pm_comp.get(base + 4, -10.0)),
                "ratio": float(max(pm_comp.get(base + 5, 1.0), 1.0)),
                "max_cut_db": float(pm_comp.get(base + 6, -10.0)),
                "knee_db": 28.0,
                "attack_ms": 0.5,
                "release_ms": float(rel_ms),
            }
        )
    comp_cfg = {
        "input_gain_db": float(pm_comp.get(1, 0.0)),
        "output_gain_db": float(pm_comp.get(2, 0.0)),
        "bandwidth_comp": bool(int(round(pm_comp.get(3, 1)))),
        "crossover_hz": [float(pm_comp.get(4, 200.0)), float(pm_comp.get(6, 1102.79)), float(pm_comp.get(8, 7982.11))],
        "bands": comp_bands,
    }

    # Stage 08: Tone3 (4ch)
    tone3_cfg = extract_tone_bank(boxes["Tone3"][0], 4)

    # Stage 09: ControlFreakLF (ch 0,1 = mask 3) & ControlFreakHF (ch 2,3 = mask 12)
    cf_list = []
    for bname, mask in [("ControlFreakLF", 0b0011), ("ControlFreakHF", 0b1100)]:
        pmc, _ = boxes[bname]
        cf_list.append(
            {
                "channel_mask": mask,
                "lookahead_samples": max(1, int(round(pmc.get(7, 0.5) * SR / 1000.0))),
                "limiter_threshold_db": float(pmc.get(3, 0.0)),
                "release_ms": float(pmc.get(5, 10.0)),
                "oversampling_mode": int(round(pmc.get(1, 0))),
                "saturation_enabled": bool(int(round(pmc.get(16, 0)))),
                "saturation_flavor": int(round(pmc.get(10, 1))),
                "max_saturation_db": float(pmc.get(17, 1.0)),
                "input_gain_db": float(pmc.get(2, 0.0)) if int(round(pmc.get(11, 1))) else 0.0,
                "output_gain_db": float(pmc.get(8, 0.0)) if int(round(pmc.get(15, 1))) else 0.0,
            }
        )

    # Stage 10a: LSM resonance biquads + 352-samp exact delay
    pm_lsm, _ = boxes["LSM"]
    bank_w = 15360
    Rdc = pm_lsm.get(bank_w + 1, 4.21123)
    Bl = pm_lsm.get(bank_w + 4, 0.777516)
    Mms = pm_lsm.get(bank_w + 5, 0.756) * 1e-3
    Rms = pm_lsm.get(bank_w + 6, 0.804329)
    Kms = pm_lsm.get(bank_w + 7, 8109.35)
    f_des = pm_lsm.get(bank_w + 25, 300.0)
    Q_des = pm_lsm.get(bank_w + 26, 1.4)
    max_dc = pm_lsm.get(bank_w + 27, 1.2)
    f0 = math.sqrt(Kms / Mms) / (2.0 * math.pi)
    Q0 = math.sqrt(Kms * Mms) / (Rms + (Bl * Bl) / Rdc)
    fp = max(f_des, f0 * (10.0 ** (-max_dc / 40.0)))
    Qp = Q_des
    w0 = 2.0 * math.pi * f0
    wp = 2.0 * math.pi * fp
    c2 = 2.0 * SR
    b0 = c2 * c2 + (w0 / Q0) * c2 + w0 * w0
    b1 = -2.0 * c2 * c2 + 2.0 * w0 * w0
    b2 = c2 * c2 - (w0 / Q0) * c2 + w0 * w0
    a0 = c2 * c2 + (wp / Qp) * c2 + wp * wp
    a1 = -2.0 * c2 * c2 + 2.0 * wp * wp
    a2 = c2 * c2 - (wp / Qp) * c2 + wp * wp
    res_list = [
        {
            "channel_mask": 0b0011,  # LW, RW woofer resonance compensator + 352-samp delay
            "delay_samples": 352,
            "b": [b0 / a0, b1 / a0, b2 / a0],
            "a": [1.0, a1 / a0, a2 / a0],
        },
        {
            "channel_mask": 0b1100,  # LT, RT tweeter exact 352-samp pure delay
            "delay_samples": 352,
            "b": [1.0, 0.0, 0.0],
            "a": [1.0, 0.0, 0.0],
        },
    ]

    # Stage 10b: Safety specs (resolved dynamically from LSM speaker-type bank hi = 18 + Ch{c}SpeakerType)
    def read_thermal_bank(ch_idx):
        spk_type = int(round(pm_lsm.get(21504 + ch_idx, 0 if ch_idx < 2 else 1)))
        base_th = (18 + spk_type) * 1024
        return (
            float(pm_lsm.get(base_th + 3, 32.1 if spk_type == 0 else 140.0)),   # r_vc
            float(pm_lsm.get(base_th + 4, 4.70 if spk_type == 0 else 1.47)),   # tau_vc
            float(pm_lsm.get(base_th + 5, 20.0 if spk_type == 0 else 200.0)),  # r_mag
            float(pm_lsm.get(base_th + 6, 66.5 if spk_type == 0 else 52.0)),   # tau_mag
            float(pm_lsm.get(base_th + 7, 50.0)),                              # ambient_c
            float(pm_lsm.get(base_th + 8, 0.0037004)),                         # alpha_20c
        )

    def make_drv(ch_idx, name, spts_key, is_tw, vfs, rpar, t_soft, t_hard, xmax, rdc, bl, mms_g, rms, kms):
        r_vc, tau_vc, r_mag, tau_mag, amb, alpha = read_thermal_bank(ch_idx)
        return {
            "name": name,
            "spts_key": spts_key,
            "link_group": None,
            "thermal_link_group": 0,
            "thermal": {
                "r_coil_k_per_w": r_vc,
                "tau_coil_s": tau_vc,
                "r_magnet_k_per_w": r_mag,
                "tau_magnet_s": tau_mag,
                "ambient_c": amb,
                "soft_limit_c": float(t_soft),
                "hard_limit_c": float(t_hard),
                "alpha_20c": alpha,
                "parasitic_r_ohms": float(rpar),
                "headroom_c": 5.0,
                "slow_release_s": 100.0,
                "use_back_emf_power": (not is_tw),
            },
            "mechanical": {
                "rdc_ohms": float(rdc),
                "bl_tm": float(bl),
                "mms_kg": float(mms_g * 1e-3),
                "rms_kg_per_s": float(rms),
                "kms_n_per_m": float(kms),
                "x_max_m": float(xmax),
                "amplitude_limit": 1.0,
                "control_displacement": (not is_tw),
                "control_velocity": (not is_tw),
                "control_sample_peak": True,
                "velocity_limit_m_s": 0.058 if not is_tw else 0.0,
                "max_velocity_attenuation_db": 11.2,
                "velocity_band_hz": [350.0, 720.0],
                "displacement_band_hz": 220.0,
                "pilot_headroom": 0.015848932,
            },
            "amp": {
                "volts_full_scale": float(vfs),
                "sense_mode": "open_loop",
                "r_min_ohms": float(rdc * (0.72 if is_tw else 0.90)),
            },
            "calibration_bounds": {
                "r_min_ohms": 2.5,
                "r_max_ohms": 6.0,
                "t_min_c": 10.0,
                "t_max_c": 70.0,
                "default_t_ref_c": 25.0,
                "default_r_ref_ohms": float(rdc),
                "uncalibrated_margin_c": 25.0,
            },
        }

    cfg = {
        "schema_version": 1,
        "acoustic_id": 37,
        "speaker_id": None,
        "model_label": "AID37",
        "sample_rate_hz": SR,
        "input_channels": 2,
        "output_channels": 4,
        "safety": {
            "lookahead_samples": 352,
            "fast_attack_ms": 0.5,
            "fast_release_ms": 100.0,
            "thermal_release_ms": 500.0,
            "drivers": [
                make_drv(0, "lw", "spA0", False, 11.9, 0.246, 120.0, 135.0, 0.0004, Rdc, Bl, 0.756, Rms, Kms),
                make_drv(1, "rw", "spA1", False, 11.9, 0.178, 120.0, 135.0, 0.000378, Rdc, Bl, 0.756, Rms, Kms),
                make_drv(2, "lt", "spA2", True, 11.89, 0.268, 120.0, 135.0, 0.0004, 3.546, 0.213, 0.042, 0.0966, 8875.0),
                make_drv(3, "rt", "spA3", True, 11.9, 0.190, 120.0, 135.0, 0.000376, 3.546, 0.213, 0.042, 0.0966, 8875.0),
            ],
        },
        "dsp": {
            "norm": norm_cfg,
            "virt_bass": vb_cfg,
            "tone1": tone1_cfg,
            "xtc": xtc_cfg,
            "tone2": tone2_cfg,
            "volume_taper": vt_cfg,
            "multiband_comp": comp_cfg,
            "tone3": tone3_cfg,
            "control_freak": cf_list,
            "resonance_comp": res_list,
        },
    }
    raw = json.dumps(cfg, indent=2, sort_keys=True).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def third_octave_error(ref, test, sr=SR):
    """Mean and worst 1/3-octave band spectral error (dB) over 50 Hz .. 18 kHz across all channels."""
    # Trim first 150 ms (7200 samples) past XTC 100 ms post-init crossfade
    trim = 7200
    r = ref[trim:].astype(np.float64)
    t = test[trim:].astype(np.float64)
    nfft = 1 << int(math.ceil(math.log2(len(r))))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    R = np.abs(np.fft.rfft(r, n=nfft, axis=0)) ** 2
    T = np.abs(np.fft.rfft(t, n=nfft, axis=0)) ** 2

    # ISO 1/3-octave centers from 50 Hz to 16 kHz
    centers = [50 * (2 ** (k / 3.0)) for k in range(26)]
    errs = []
    per_ch_errs = [[] for _ in range(r.shape[1])]
    for fc in centers:
        fl, fh = fc / (2 ** (1 / 6.0)), fc * (2 ** (1 / 6.0))
        mask = (freqs >= fl) & (freqs <= fh)
        if not np.any(mask):
            continue
        pr = np.sum(R[mask], axis=0)
        pt = np.sum(T[mask], axis=0)
        # Skip bands > 55 dB below channel peak band (inaudible noise floor)
        tot_r = np.sum(R, axis=0)
        for c in range(r.shape[1]):
            if pr[c] > tot_r[c] * 1e-6:
                e = abs(10.0 * math.log10((pt[c] + 1e-30) / (pr[c] + 1e-30)))
                errs.append(e)
                per_ch_errs[c].append(e)

    # Waveform SNR and sample-level correlation (trimmed)
    diff = t - r
    sig_p = float(np.mean(r * r))
    err_p = float(np.mean(diff * diff))
    snr_db = 10.0 * math.log10((sig_p + 1e-30) / (err_p + 1e-30))
    corr = float(np.sum(r * t) / (math.sqrt(np.sum(r * r) * np.sum(t * t)) + 1e-30))

    # Check peak lag via cross-correlation on first 2s of channel 0 (and channel 2 if 4ch)
    lags = {}
    check_ch = [("ch0", 0), ("ch2", 2)] if r.shape[1] >= 4 else [("ch0", 0)]
    for cname, ci in check_ch:
        a = r[: SR * 2, ci]
        b = t[: SR * 2, ci]
        best_l = 0
        best_v = -1e30
        for l in range(-16, 17):
            if l >= 0:
                v = float(np.dot(a[l:], b[: len(b) - l]))
            else:
                v = float(np.dot(a[: len(a) + l], b[-l:]))
            if v > best_v:
                best_v = v
                best_l = l
        lags[cname] = best_l

    return {
        "oct3_mean_db": round(float(np.mean(errs)) if errs else 0.0, 4),
        "oct3_max_db": round(float(np.max(errs)) if errs else 0.0, 4),
        "ch_oct3_mean_db": [round(float(np.mean(x)) if x else 0.0, 4) for x in per_ch_errs],
        "snr_db": round(snr_db, 2),
        "corr": round(corr, 5),
        "lags": lags,
    }


STAGES = [
    ("01_Norm", 2),
    ("02_VirtBass", 2),
    ("03_Tone1", 2),
    ("04_XTC", 2),
    ("05_Tone2", 2),
    ("06_AUVolumeTaper", 2),
    ("07_Comp", 2),
    ("08_Tone3", 4),
    ("09_ControlFreak", 4),
    ("10_LSM", 4),
]


def main():
    json_path = os.path.join(CORPUS_DIR, "AID37.json")
    sha = compile_aid37_json(json_path)
    print(f"Compiled AID37.json ({os.path.getsize(json_path)} bytes), sha256={sha}")

    with open(MANIFEST_PATH) as f:
        corpus = json.load(f)
    print(
        f"Running side-by-side beatdropd vs macOS AudioUnit stack across "
        f"{len(corpus)} real tracks x 2 volumes x 10 stages = {len(corpus)*2*10} stage diffs..."
    )

    results = []
    stage_accum = {name: {"oct3": [], "max3": [], "snr": [], "corr": []} for name, _ in STAGES}
    bd_elapsed_total = 0.0
    t0 = time.time()
    for idx, track in enumerate(corpus):
        tid = track["id"]
        in_f32 = track["f32_path"]
        for mvsc in (0.5, 1.0):
            tag = f"{tid}_v{int(mvsc*100):03d}"
            mac_dir = os.path.join(OUT_DIR, f"mac_{tag}")
            bd_dir = os.path.join(OUT_DIR, f"bd_{tag}")
            os.makedirs(mac_dir, exist_ok=True)
            os.makedirs(bd_dir, exist_ok=True)
            mac_lsm = os.path.join(mac_dir, "10_LSM.f32")
            bd_out = os.path.join(bd_dir, "out.f32")

            # 1. Run real macOS AudioUnit stack (protection off, pilot off)
            if not os.path.exists(mac_lsm):
                cmd_mac = [
                    MACOS_HOST,
                    "-v", str(mvsc),
                    "-P", "off",
                    "-q", "off",
                    "-c", "2",
                    "-T", mac_dir,
                    in_f32,
                ]
                r = subprocess.run(cmd_mac, capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"  macOS host failed on {tag}: {r.stderr[:200]}")
                    continue

            # 2. Run compiled Rust beatdropd --render with full 10-stage tapping
            cmd_bd = [
                BEATDROPD_BIN,
                "--render", in_f32, bd_out,
                "--config", json_path,
                "--expected-sha256", sha,
                "--acoustic-id", "37",
                "--mvsc", str(mvsc),
                "--protection-off",
                "--dump-stages", bd_dir,
            ]
            tb0 = time.perf_counter()
            r2 = subprocess.run(cmd_bd, capture_output=True, text=True)
            bd_elapsed_total += time.perf_counter() - tb0
            if r2.returncode != 0:
                print(f"  beatdropd failed on {tag}: {r2.stderr[:300]}")
                continue

            per_stage = {}
            for sname, nch in STAGES:
                ref = np.fromfile(os.path.join(mac_dir, f"{sname}.f32"), dtype="<f4").reshape(-1, nch)
                test = np.fromfile(os.path.join(bd_dir, f"{sname}.f32"), dtype="<f4").reshape(-1, nch)
                n = min(len(ref), len(test))
                m = third_octave_error(ref[:n], test[:n])
                per_stage[sname] = m
                stage_accum[sname]["oct3"].append(m["oct3_mean_db"])
                stage_accum[sname]["max3"].append(m["oct3_max_db"])
                stage_accum[sname]["snr"].append(m["snr_db"])
                stage_accum[sname]["corr"].append(m["corr"])

            # Delete raw multi-MB f32 scratch files for tracks > 3 after scoring to save disk space
            if idx >= 3:
                for sname, _ in STAGES:
                    for d in (mac_dir, bd_dir):
                        p = os.path.join(d, f"{sname}.f32")
                        if os.path.exists(p):
                            os.remove(p)
                if os.path.exists(bd_out):
                    os.remove(bd_out)
                in_tap = os.path.join(mac_dir, "00_in.f32")
                if os.path.exists(in_tap):
                    os.remove(in_tap)

            m_final = per_stage["10_LSM"]
            results.append(
                {
                    "track": tid,
                    "genre": track["genre"],
                    "mvsc": mvsc,
                    "rms_dbfs": track["rms_dbfs"],
                    **m_final,
                    "stages": {k: {"oct3_mean_db": v["oct3_mean_db"], "snr_db": v["snr_db"], "corr": v["corr"]} for k, v in per_stage.items()},
                }
            )

        if (idx + 1) % 5 == 0 or idx + 1 == len(corpus):
            r50 = [x["oct3_mean_db"] for x in results if x["mvsc"] == 0.5]
            r100 = [x["oct3_mean_db"] for x in results if x["mvsc"] == 1.0]
            print(
                f"  [{idx+1:2d}/{len(corpus)}] elapsed={time.time()-t0:.1f}s | "
                f"E2E v050={np.mean(r50):.3f} dB | E2E v100={np.mean(r100):.3f} dB | "
                f"last={results[-1]['track']} v100: {results[-1]['oct3_mean_db']:.3f} dB (SNR {results[-1]['snr_db']} dB, lags={results[-1]['lags']})",
                flush=True,
            )

    stage_summary = {
        sname: {
            "oct3_mean_db": round(float(np.mean(stage_accum[sname]["oct3"])), 4),
            "oct3_median_db": round(float(np.median(stage_accum[sname]["oct3"])), 4),
            "oct3_max_mean_db": round(float(np.mean(stage_accum[sname]["max3"])), 4),
            "snr_mean_db": round(float(np.mean(stage_accum[sname]["snr"])), 2),
            "corr_mean": round(float(np.mean(stage_accum[sname]["corr"])), 5),
        }
        for sname, _ in STAGES
    }

    summary = {
        "n_tracks": len(corpus),
        "n_runs": len(results),
        "aid37_json_sha256": sha,
        "overall_oct3_mean_db": round(float(np.mean([r["oct3_mean_db"] for r in results])), 4),
        "overall_oct3_median_db": round(float(np.median([r["oct3_mean_db"] for r in results])), 4),
        "v100_oct3_mean_db": round(float(np.mean([r["oct3_mean_db"] for r in results if r["mvsc"] == 1.0])), 4),
        "v050_oct3_mean_db": round(float(np.mean([r["oct3_mean_db"] for r in results if r["mvsc"] == 0.5])), 4),
        "mean_snr_db": round(float(np.mean([r["snr_db"] for r in results])), 2),
        "mean_corr": round(float(np.mean([r["corr"] for r in results])), 5),
        "beatdropd_wall_s_for_1400s_audio": round(bd_elapsed_total, 2),
        "beatdropd_realtime_cpu_pct": round(100.0 * bd_elapsed_total / (len(results) * 20.0), 3),
        "stage_summary": stage_summary,
        "runs": results,
    }
    out_json = os.path.join(CORPUS_DIR, "beatdropd_vs_macos_parity.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PER-STAGE PARITY ACROSS ALL 70 REAL-AUDIO RUNS (35 TRACKS x 2 VOLS) ===")
    for sname, st in stage_summary.items():
        print(f"  {sname:18s} | 1/3-oct mean={st['oct3_mean_db']:6.3f} dB (med={st['oct3_median_db']:6.3f}) | SNR={st['snr_mean_db']:+6.2f} dB | corr={st['corr_mean']:.5f}")
    print("\n=== OVERALL E2E SUMMARY ===")
    for k, v in summary.items():
        if k not in ("runs", "stage_summary"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
