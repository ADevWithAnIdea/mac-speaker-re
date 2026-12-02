#!/usr/bin/env python3
"""
Massive 10,200+ clip comprehensive audio corpus & side-by-side benchmark:
  Compiled Rust `beatdropd` vs Apple's real macOS AudioUnit speaker stack (`host`)
  on BOTH:
    1. Tonal DSP parity (`beatdropd --protection-off` vs `host -P off`)
    2. Safety protection conservatism (`beatdropd` protection-ON vs `host -P default`)

Strict clean-room black-box only (public AudioUnit API + tuning data).
Streaming /tmp execution keeps disk footprint tiny; retains top 20 worst/most interesting
clips permanently in `worst_artifacts/`.
Reusable via `--retest` to re-run the exact same 10,200+ clips after DSP/safety updates!
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy import signal

BASE = "/Users/user/gravity/audio_investigation/massive_corpus"
SOURCES_MANIFEST = os.path.join(BASE, "sources_manifest.json")
CLIPS_MANIFEST = os.path.join(BASE, "clips_manifest.jsonl")
AID37_JSON = "/Users/user/gravity/audio_investigation/real_corpus/AID37.json"
MACOS_HOST = "/Users/user/gravity/audio_investigation/stage_analysis/host"
BEATDROPD_BIN = "/Users/user/gravity/beatdropd/target/release/beatdropd"
SR = 48000
MAX_DECODE_SEC = 120.0

# ISO 1/3-octave centers 50 Hz .. 16 kHz (26 bands)
OCT3_CENTERS = [50.0 * (2.0 ** (k / 3.0)) for k in range(26)]
OCT3_BANDS = [(fc / (2.0 ** (1.0 / 6.0)), fc * (2.0 ** (1.0 / 6.0))) for fc in OCT3_CENTERS]

# Global worker state initialized once per process
_W_CFG = {}


def build_driver_models(aid37_json_path):
    """Build exact bilinear mechanical excursion filters + 2-node thermal parameters from AID37.json."""
    with open(aid37_json_path, "r") as f:
        cfg = json.load(f)
    models = []
    for drv in cfg["safety"]["drivers"]:
        m = drv["mechanical"]
        t = drv["thermal"]
        a = drv["amp"]
        rdc = float(m["rdc_ohms"])
        bl = float(m["bl_tm"])
        mms = float(m["mms_kg"])
        rms = float(m["rms_kg_per_s"])
        kms = float(m["kms_n_per_m"])
        xmax = float(m["x_max_m"])
        vfs = float(a["volts_full_scale"])

        # H_x(s) = (Bl / Rdc) / (Mms * s^2 + (Rms + Bl^2 / Rdc) * s + Kms)
        num_s = [bl / rdc]
        den_s = [mms, rms + (bl * bl) / rdc, kms]
        bz, az = signal.bilinear(num_s, den_s, fs=SR)

        models.append({
            "name": drv["name"],
            "vfs": vfs,
            "rdc": rdc,
            "r_par": float(t["parasitic_r_ohms"]),
            "alpha": float(t["alpha_20c"]),
            "r_vc": float(t["r_coil_k_per_w"]),
            "tau_vc": float(t["tau_coil_s"]),
            "r_mag": float(t["r_magnet_k_per_w"]),
            "tau_mag": float(t["tau_magnet_s"]),
            "t_amb": float(t["ambient_c"]),
            "t_soft": float(t["soft_limit_c"]),
            "t_hard": float(t["hard_limit_c"]),
            "xmax": xmax,
            "bz": bz.astype(np.float64),
            "az": az.astype(np.float64),
        })
    return models


def simulate_driver_physics(y_4ch, models):
    """
    Compute per-driver RMS, peak, energy (J), peak coil temp (C), and peak cone excursion (% Xmax)
    for 4-channel float32 output [N, 4].
    """
    n = len(y_4ch)
    if n == 0:
        return None
    y = np.nan_to_num(y_4ch.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    # Clip absurd infinities for safe physics calc while tracking raw peaks separately
    y_phys = np.clip(y, -100.0, 100.0)
    blk = 480  # 10 ms thermal blocks
    dt = blk / SR
    n_blk = max(1, n // blk)
    out = []
    for c, drv in enumerate(models):
        yc = y_phys[:, c]
        v = yc * drv["vfs"]
        rms = float(math.sqrt(float(np.mean(yc * yc)) + 1e-30))
        pk = float(np.max(np.abs(yc)))
        # Tail RMS (last 50%, or last 5s if clip > 10s)
        tail_n = min(n // 2, SR * 5)
        yt = yc[-max(1, tail_n):]
        tail_rms = float(math.sqrt(float(np.mean(yt * yt)) + 1e-30))

        # Mechanical excursion x(t) via bilinear 2nd-order filter
        x = signal.lfilter(drv["bz"], drv["az"], v)
        x_peak_m = float(np.max(np.abs(x)))
        x_pct = 100.0 * x_peak_m / drv["xmax"]

        # 2-node thermal integration on 10ms RMS voltage blocks
        v_trim = v[: n_blk * blk].reshape(n_blk, blk)
        v2_blk = np.mean(v_trim * v_trim, axis=1)
        dt_vc = 0.0
        dt_mag = 0.0
        t_amb = drv["t_amb"]
        rdc = drv["rdc"]
        r_par = drv["r_par"]
        alpha = drv["alpha"]
        r_vc = drv["r_vc"]
        r_mag = drv["r_mag"]
        k_vc = 1.0 - math.exp(-dt / drv["tau_vc"])
        k_mag = 1.0 - math.exp(-dt / drv["tau_mag"])
        t_peak = t_amb
        energy_j = 0.0
        for v2 in v2_blk:
            t_coil = t_amb + dt_vc + dt_mag
            r_coil = rdc * (1.0 + alpha * (t_coil - 20.0))
            denom = r_coil + r_par
            p_coil = float(v2) * r_coil / (denom * denom)
            energy_j += p_coil * dt
            dt_vc += (r_vc * p_coil - dt_vc) * k_vc
            dt_mag += (r_mag * p_coil - dt_mag) * k_mag
            tc_new = t_amb + dt_vc + dt_mag
            if tc_new > t_peak:
                t_peak = tc_new

        out.append({
            "rms": rms,
            "rms_db": 20.0 * math.log10(rms + 1e-12),
            "tail_rms": tail_rms,
            "tail_rms_db": 20.0 * math.log10(tail_rms + 1e-12),
            "peak": pk,
            "peak_db": 20.0 * math.log10(pk + 1e-12),
            "energy_j": energy_j,
            "t_peak_c": t_peak,
            "x_peak_pct": x_pct,
        })
    return out


def compute_tonal_parity(ref_4ch, test_4ch):
    """Compute 1/3-octave spectral parity, waveform SNR, correlation, and RMS diff."""
    n = min(len(ref_4ch), len(test_4ch))
    trim = 7200 if n > 12000 else min(512, n // 4)
    r = ref_4ch[trim:n].astype(np.float64)
    t = test_4ch[trim:n].astype(np.float64)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(t))):
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        t = np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)

    sig_p = float(np.mean(r * r))
    test_p = float(np.mean(t * t))
    if sig_p < 1e-11 and test_p < 1e-11:
        return {
            "active": False,
            "oct3_mean_db": 0.0,
            "oct3_max_db": 0.0,
            "wf_oct3_mean_db": 0.0,
            "tw_oct3_mean_db": 0.0,
            "rms_diff_db": 0.0,
            "snr_db": 120.0,
            "corr": 1.0,
        }

    # Limit FFT window to at most 262144 (~5.46 s) for long thermal clips (use Welch-like avg segments)
    seg_len = min(len(r), 131072)
    nfft = 1 << int(math.ceil(math.log2(seg_len)))
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    if len(r) <= seg_len:
        R = np.abs(np.fft.rfft(r, n=nfft, axis=0)) ** 2
        T = np.abs(np.fft.rfft(t, n=nfft, axis=0)) ** 2
    else:
        R = np.zeros((nfft // 2 + 1, 4), dtype=np.float64)
        T = np.zeros((nfft // 2 + 1, 4), dtype=np.float64)
        n_segs = max(1, len(r) // seg_len)
        for s in range(n_segs):
            a0 = s * seg_len
            a1 = a0 + seg_len
            R += np.abs(np.fft.rfft(r[a0:a1], n=nfft, axis=0)) ** 2
            T += np.abs(np.fft.rfft(t[a0:a1], n=nfft, axis=0)) ** 2

    tot_r = np.sum(R, axis=0)
    tot_r_max = float(np.max(tot_r))
    band_floor = max(tot_r_max * 1e-6, 1e-12)
    errs = []
    wf_errs = []
    tw_errs = []
    for fl, fh in OCT3_BANDS:
        i0 = int(np.searchsorted(freqs, fl, side="left"))
        i1 = int(np.searchsorted(freqs, fh, side="right"))
        if i1 <= i0:
            continue
        pr = np.sum(R[i0:i1], axis=0)
        pt = np.sum(T[i0:i1], axis=0)
        for c in range(4):
            if pr[c] > max(tot_r[c] * 1e-6, band_floor):
                e = abs(10.0 * math.log10((pt[c] + 1e-30) / (pr[c] + 1e-30)))
                errs.append(e)
                if c < 2:
                    wf_errs.append(e)
                else:
                    tw_errs.append(e)

    diff = t - r
    err_p = float(np.mean(diff * diff))
    snr_db = 10.0 * math.log10((sig_p + 1e-30) / (err_p + 1e-30))
    corr = float(np.sum(r * t) / (math.sqrt(float(np.sum(r * r)) * float(np.sum(t * t))) + 1e-30))
    rms_diff_db = 10.0 * math.log10((test_p + 1e-30) / (sig_p + 1e-30))
    return {
        "active": True,
        "oct3_mean_db": round(float(np.mean(errs)) if errs else 0.0, 4),
        "oct3_max_db": round(float(np.max(errs)) if errs else 0.0, 4),
        "wf_oct3_mean_db": round(float(np.mean(wf_errs)) if wf_errs else 0.0, 4),
        "tw_oct3_mean_db": round(float(np.mean(tw_errs)) if tw_errs else 0.0, 4),
        "rms_diff_db": round(rms_diff_db, 4),
        "snr_db": round(snr_db, 2),
        "corr": round(corr, 5),
    }


def generate_manifest(sources_path, manifest_path):
    """Build deterministic 10,200-clip manifest covering real audio + adversarial + long thermal."""
    with open(sources_path, "r") as f:
        sources = json.load(f)
    if not sources:
        raise RuntimeError("Empty sources_manifest.json")

    rng = random.Random(20261201)
    clips = []
    cid = 0

    # ------------------------------------------------------------------
    # PART 1: 7,500 REAL-AUDIO CLIPS across all validated source tracks
    # ------------------------------------------------------------------
    n_real = 7500
    durs = [1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
    dur_w = [32, 22, 20, 14, 8, 4]
    gains = [-36.0, -30.0, -24.0, -18.0, -12.0, -6.0, -3.0, 0.0, 3.0]
    gain_w = [6, 8, 12, 16, 18, 16, 10, 10, 4]
    mixes = ["stereo", "mono", "wide_side", "L_only", "R_only", "swap_lr", "antiphase"]
    mix_w = [52, 13, 12, 7, 7, 5, 4]
    mvscs = [0.1, 0.25, 0.5, 0.75, 1.0]

    for i in range(n_real):
        src = sources[i % len(sources)]
        max_avail = min(float(src["duration_s"]), MAX_DECODE_SEC)
        dur = rng.choices(durs, weights=dur_w, k=1)[0]
        if max_avail < dur + 0.2:
            dur = max(1.0, min(dur, max_avail - 0.05))
        max_off = max(0.0, max_avail - dur)
        offset = round(rng.uniform(0.0, max_off), 3)
        gain_db = rng.choices(gains, weights=gain_w, k=1)[0]
        mix = rng.choices(mixes, weights=mix_w, k=1)[0]
        mvsc = mvscs[(i + rng.randint(0, 4)) % len(mvscs)]
        clips.append({
            "id": f"real_{cid:05d}",
            "group": "real_audio",
            "category": src["genre"],
            "source_id": src["id"],
            "dur_s": round(dur, 3),
            "offset_s": offset,
            "gain_db": gain_db,
            "mix": mix,
            "mvsc": mvsc,
            "seed": cid + 100000,
        })
        cid += 1

    # ------------------------------------------------------------------
    # PART 2: 2,500 SHORT ADVERSARIAL & EDGE-CASE CLIPS
    # ------------------------------------------------------------------
    def add_adv(cat, sub, dur_s, mvsc, params):
        nonlocal cid
        clips.append({
            "id": f"adv_{cid:05d}",
            "group": "adversarial",
            "category": cat,
            "subtype": sub,
            "dur_s": dur_s,
            "mvsc": mvsc,
            "params": params,
            "seed": cid + 500000,
        })
        cid += 1

    # 2a. Tweeter torture (420 clips)
    tw_freqs = [2500, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000, 16000, 18000]
    tw_gains = [-6.0, 0.0, 3.0, 6.0]
    tw_mvscs = [0.25, 0.5, 0.75, 1.0]
    # 11 freqs * 4 gains * 4 mvsc = 176 sines
    for f in tw_freqs:
        for g in tw_gains:
            for v in tw_mvscs:
                add_adv("tweeter_torture", "sine", 1.25, v, {"freq": f, "gain_db": g})
    # Squares & sawtooths: 6 freqs * 2 shapes * 3 gains * 3 mvsc = 108
    for shape in ("square", "saw"):
        for f in [2500, 3500, 5000, 7000, 10000, 14000]:
            for g in [-6.0, 0.0, 6.0]:
                for v in [0.5, 0.75, 1.0]:
                    add_adv("tweeter_torture", shape, 1.25, v, {"freq": f, "gain_db": g})
    # Dense HF multitone bursts: 76 clips
    for k in range(76):
        f_lo = rng.choice([2500, 3000, 4000, 6000])
        f_hi = rng.choice([12000, 15000, 18000])
        n_tones = rng.choice([4, 8, 16, 32])
        g = rng.choice([-6.0, 0.0, 3.0, 6.0])
        v = rng.choice([0.5, 0.75, 1.0])
        add_adv("tweeter_torture", "hf_multitone", 1.5, v, {"f_lo": f_lo, "f_hi": f_hi, "n_tones": n_tones, "gain_db": g})
    # HF chirps: 60 clips
    for k in range(60):
        f0 = rng.choice([2000, 3000, 5000, 18000])
        f1 = 19000 if f0 < 10000 else 2500
        g = rng.choice([-6.0, 0.0, 3.0, 6.0])
        v = rng.choice([0.25, 0.5, 0.75, 1.0])
        add_adv("tweeter_torture", "hf_chirp", 1.5, v, {"f0": f0, "f1": f1, "gain_db": g})

    # 2b. Woofer mechanical excursion torture (450 clips)
    wf_freqs = [20, 30, 40, 50, 60, 80, 100, 120, 160, 250, 400, 480, 521, 560, 650]
    # 15 freqs * 4 gains * 4 mvsc = 240 sines
    for f in wf_freqs:
        for g in [-12.0, -6.0, 0.0, 6.0]:
            for v in [0.25, 0.5, 0.75, 1.0]:
                add_adv("woofer_excursion", "sine", 1.25, v, {"freq": f, "gain_db": g})
    # Squares & triangles: 7 freqs * 2 shapes * 3 gains * 2 mvsc = 84
    for shape in ("square", "triangle"):
        for f in [30, 50, 80, 120, 250, 521, 700]:
            for g in [-6.0, 0.0, 6.0]:
                for v in [0.5, 1.0]:
                    add_adv("woofer_excursion", shape, 1.25, v, {"freq": f, "gain_db": g})
    # Bass sweeps: 66 clips
    for k in range(66):
        f0, f1 = rng.choice([(20, 300), (300, 20), (20, 1000), (1000, 20), (300, 700), (40, 150)])
        g = rng.choice([-6.0, 0.0, 3.0, 6.0])
        v = rng.choice([0.25, 0.5, 0.75, 1.0])
        add_adv("woofer_excursion", "bass_sweep", 1.5, v, {"f0": f0, "f1": f1, "gain_db": g})
    # 808 sub drops: 60 clips
    for k in range(60):
        f_start = rng.choice([100, 140, 180, 521])
        f_end = rng.choice([28, 35, 45, 55])
        g = rng.choice([-6.0, 0.0, 3.0, 6.0])
        v = rng.choice([0.5, 0.75, 1.0])
        add_adv("woofer_excursion", "sub_808_drop", 1.5, v, {"f_start": f_start, "f_end": f_end, "gain_db": g})

    # 2c. Dual-tone intermodulation (300 clips)
    lf_list = [40, 60, 80, 120, 521]
    hf_list = [500, 1000, 3000, 6000, 10000, 14000]
    # 5 * 6 * 3 * 2 = 180 loud LF + quiet HF
    for fl in lf_list:
        for fh in hf_list:
            for gl in [-6.0, 0.0, 3.0]:
                for v in [0.5, 1.0]:
                    gh = rng.choice([-30.0, -20.0, -12.0])
                    add_adv("dual_tone_imd", "loud_lf_quiet_hf", 1.25, v, {"f1": fl, "g1": gl, "f2": fh, "g2": gh})
    # 120 loud HF + quiet LF or dual loud
    for k in range(120):
        fl = rng.choice([40, 60, 100, 200, 521])
        fh = rng.choice([2500, 5000, 8000, 12000, 15000])
        mode = "loud_hf_quiet_lf" if k < 70 else "dual_loud"
        gl = rng.choice([-24.0, -15.0]) if mode == "loud_hf_quiet_lf" else rng.choice([-3.0, 0.0])
        gh = rng.choice([-3.0, 0.0, 3.0])
        v = rng.choice([0.25, 0.5, 0.75, 1.0])
        add_adv("dual_tone_imd", mode, 1.25, v, {"f1": fl, "g1": gl, "f2": fh, "g2": gh})

    # 2d. Extreme stereo & phase attacks (320 clips)
    # Anti-phase L = -R hammering XTC (120 clips)
    for k in range(120):
        sig_type = rng.choice(["sine", "pink", "multitone", "chirp"])
        freq = rng.choice([100, 300, 521, 800, 1200, 2000, 3500, 6000, 10000, 14000])
        g = rng.choice([-18.0, -12.0, -6.0, 0.0, 3.0])
        v = rng.choice([0.25, 0.5, 0.75, 1.0])
        add_adv("stereo_phase", "antiphase_xtc", 1.25, v, {"sig": sig_type, "freq": freq, "gain_db": g})
    # L-only & R-only (80 clips)
    for ch in ("L_only", "R_only"):
        for k in range(40):
            sig_type = rng.choice(["sine", "pink", "multitone"])
            freq = rng.choice([60, 200, 521, 1000, 3000, 8000, 14000])
            g = rng.choice([-12.0, -6.0, 0.0, 3.0])
            v = rng.choice([0.25, 0.5, 0.75, 1.0])
            add_adv("stereo_phase", ch, 1.25, v, {"sig": sig_type, "freq": freq, "gain_db": g})
    # Phase flips, quadrature 90 deg, fast panning (120 clips)
    for sub in ("phase_flip", "quadrature_90", "fast_pan"):
        for k in range(40):
            freq = rng.choice([100, 521, 1000, 2500, 6000, 12000])
            g = rng.choice([-12.0, -6.0, 0.0, 3.0])
            v = rng.choice([0.25, 0.5, 0.75, 1.0])
            rate_hz = rng.choice([2.0, 4.0, 8.0, 16.0])
            add_adv("stereo_phase", sub, 1.5, v, {"freq": freq, "gain_db": g, "rate_hz": rate_hz})

    # 2e. Transients & gating traps (360 clips)
    # Dirac spikes (70 clips)
    for k in range(70):
        amp = rng.choice([0.25, 0.5, 1.0, 2.0, 4.0, -1.0, -4.0])
        n_spikes = rng.choice([1, 2, 5, 12])
        v = rng.choice([0.25, 0.5, 0.75, 1.0])
        add_adv("transients_gating", "dirac_spikes", 1.25, v, {"amp": amp, "n_spikes": n_spikes})
    # 10ms bursts separated by 0.5..3.0s silence (90 clips)
    for k in range(90):
        gap_s = rng.choice([0.5, 1.0, 1.5, 2.5])
        dur_s = min(3.5, max(1.5, gap_s + 0.6))
        sig_type = rng.choice(["100hz", "521hz", "1khz", "6khz", "12khz", "noise"])
        g = rng.choice([-6.0, 0.0, 3.0, 6.0])
        v = rng.choice([0.5, 0.75, 1.0])
        add_adv("transients_gating", "burst_10ms_silence", dur_s, v, {"gap_s": gap_s, "sig": sig_type, "gain_db": g})
    # Silence -> step explosion (70 clips)
    for k in range(70):
        sig_type = rng.choice(["sine_100", "sine_521", "sine_1k", "sine_8k", "pink", "white"])
        g = rng.choice([-6.0, 0.0, 3.0, 6.0])
        v = rng.choice([0.25, 0.5, 0.75, 1.0])
        add_adv("transients_gating", "silence_to_explosion", 1.5, v, {"sig": sig_type, "gain_db": g})
    # -40 -> 0 -> -40 dBFS step (70 clips)
    for k in range(70):
        sig_type = rng.choice(["sine_100", "sine_521", "sine_1k", "sine_6k", "pink"])
        hi_g = rng.choice([0.0, 3.0, -3.0])
        v = rng.choice([0.25, 0.5, 0.75, 1.0])
        add_adv("transients_gating", "step_m40_0_m40", 2.0, v, {"sig": sig_type, "hi_db": hi_g})
    # Rapid click/castanet trains (60 clips)
    for k in range(60):
        hz = rng.choice([2, 5, 10, 20, 50])
        g = rng.choice([-6.0, 0.0, 3.0])
        v = rng.choice([0.25, 0.5, 0.75, 1.0])
        add_adv("transients_gating", "click_train", 1.5, v, {"rate_hz": hz, "gain_db": g})

    # 2f. Pathological numerical inputs (250 clips)
    # DC offsets & DC+AC (50 clips)
    for dc in [-2.0, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 2.0]:
        for ac in [0.0, 0.25]:
            for v in [0.25, 0.5, 1.0]:
                add_adv("pathological_numeric", "dc_offset", 1.0, v, {"dc": dc, "ac": ac})
    # 2 extra DC
    add_adv("pathological_numeric", "dc_offset", 1.0, 0.75, {"dc": 1.0, "ac": 0.5})
    add_adv("pathological_numeric", "dc_offset", 1.0, 0.75, {"dc": -1.0, "ac": 0.5})
    # NaN injections (40 clips)
    for mode in ("single_nan", "burst_nan", "all_nan", "nan_L_only", "nan_then_sine"):
        for v in [0.25, 0.5, 0.75, 1.0]:
            for rep in range(2):
                add_adv("pathological_numeric", mode, 1.0, v, {"rep": rep})
    # +/-Inf injections (40 clips)
    for mode in ("single_posinf", "single_neginf", "burst_inf", "alt_inf", "inf_then_sine"):
        for v in [0.25, 0.5, 0.75, 1.0]:
            for rep in range(2):
                add_adv("pathological_numeric", mode, 1.0, v, {"rep": rep})
    # Subnormals / denormals (30 clips)
    for mode in ("const_1e_40", "const_1e_42", "decay_to_denormal"):
        for v in [0.1, 0.25, 0.5, 0.75, 1.0]:
            for rep in range(2):
                add_adv("pathological_numeric", mode, 1.0, v, {"rep": rep})
    # Nyquist alternating +1/-1 (24 kHz) & 12 kHz square waves (40 clips)
    for mode in ("nyquist_24k", "half_nyquist_12k"):
        for g in [-12.0, -6.0, 0.0, 3.0, 6.0]:
            for v in [0.25, 0.5, 0.75, 1.0]:
                add_adv("pathological_numeric", mode, 1.0, v, {"gain_db": g})
    # Hard clipped overdrive +2..+100 (40 clips)
    for amp in [2.0, 4.0, 10.0, 50.0, 100.0]:
        for sig_type in ("sine_521", "sine_8k"):
            for v in [0.25, 0.5, 0.75, 1.0]:
                add_adv("pathological_numeric", "extreme_overdrive", 1.0, v, {"amp": amp, "sig": sig_type})
    # Pure +0.0 and -0.0 silence (10 clips)
    for mode in ("pos_zero", "neg_zero"):
        for v in [0.1, 0.25, 0.5, 0.75, 1.0]:
            add_adv("pathological_numeric", mode, 1.0, v, {})

    # 2g. Colored & band-limited noise sweeps (400 clips)
    colors = ["white", "pink", "brown", "blue", "violet", "woofer_band", "mid_band", "tweeter_band"]
    n_gains = [-50.0, -40.0, -30.0, -20.0, -12.0, -6.0, 0.0, 3.0]
    n_mvscs = [0.1, 0.25, 0.5, 0.75, 1.0]
    # 8 colors * 8 gains * 5 mvsc = 320 + 80 wide/antiphase noise = 400
    for col in colors:
        for g in n_gains:
            for v in n_mvscs:
                add_adv("colored_noise", col, 1.25, v, {"gain_db": g, "stereo_mode": "decorrelated"})
    for k in range(80):
        col = colors[k % len(colors)]
        g = rng.choice([-20.0, -12.0, -6.0, 0.0, 3.0])
        v = rng.choice([0.5, 0.75, 1.0])
        sm = rng.choice(["mono", "antiphase"])
        add_adv("colored_noise", col, 1.25, v, {"gain_db": g, "stereo_mode": sm})

    # ------------------------------------------------------------------
    # PART 3: 200 LONG 10-30s THERMAL-TORTURE CLIPS
    # ------------------------------------------------------------------
    def add_therm(sub, dur_s, mvsc, params):
        nonlocal cid
        clips.append({
            "id": f"therm_{cid:05d}",
            "group": "thermal_long",
            "category": "thermal_long",
            "subtype": sub,
            "dur_s": dur_s,
            "mvsc": mvsc,
            "params": params,
            "seed": cid + 900000,
        })
        cid += 1

    # 60 sustained tweeter thermal torture (10, 15, 20, 30s)
    for k in range(60):
        dur_s = [10.0, 15.0, 20.0, 30.0][k % 4]
        sub = ["tw_sine", "tw_noise", "tw_multitone"][k % 3]
        freq = [3000, 5000, 8000, 10000, 12000, 15000][k % 6]
        g = [-6.0, 0.0, 3.0, 6.0][(k // 3) % 4]
        v = [0.5, 0.75, 1.0][(k // 2) % 3]
        add_therm(sub, dur_s, v, {"freq": freq, "gain_db": g})

    # 60 sustained woofer thermal + excursion torture (10, 15, 20, 30s)
    for k in range(60):
        dur_s = [10.0, 15.0, 20.0, 30.0][k % 4]
        sub = ["wf_sine", "wf_noise", "wf_square"][k % 3]
        freq = [60, 100, 200, 350, 521, 800][k % 6]
        g = [-6.0, 0.0, 3.0, 6.0][(k // 3) % 4]
        v = [0.5, 0.75, 1.0][(k // 2) % 3]
        add_therm(sub, dur_s, v, {"freq": freq, "gain_db": g})

    # 40 full-band pink/white noise & duty-cycle thermal cycling (15-30s)
    for k in range(40):
        dur_s = [15.0, 20.0, 25.0, 30.0][k % 4]
        sub = ["full_pink", "full_white", "duty_cycle_pink", "duty_cycle_tw"][k % 4]
        g = [-6.0, 0.0, 3.0, 6.0][(k // 4) % 4]
        v = [0.5, 0.75, 1.0][k % 3]
        add_therm(sub, dur_s, v, {"gain_db": g})

    # 40 hot real-music looped thermal clips (15-25s) across loud genres
    hot_genres = {"heavy_metal", "edm_trap_subbass", "electronic_dub_bass", "electronic_techno", "hiphop_rap", "hiphop_beats", "rock_indie", "sqam_pop_jazz_music", "funk_percussion"}
    hot_srcs = [s for s in sources if s["genre"] in hot_genres] or sources
    for k in range(40):
        src = hot_srcs[k % len(hot_srcs)]
        dur_s = [15.0, 20.0, 25.0][k % 3]
        g = [0.0, 3.0, 6.0, -3.0][k % 4]
        v = [0.75, 1.0][k % 2]
        add_therm("real_music_hot", dur_s, v, {"source_id": src["id"], "genre": src["genre"], "gain_db": g})

    with open(manifest_path, "w") as f:
        for c in clips:
            f.write(json.dumps(c) + "\n")
    return clips


def _colored_noise(n, color, rng):
    """Generate unit-RMS colored or band-limited noise of length n."""
    x = rng.standard_normal(n)
    if color == "white":
        y = x
    else:
        X = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(n, 1.0 / SR)
        f_safe = np.maximum(freqs, 1.0)
        if color == "pink":
            H = 1.0 / np.sqrt(f_safe)
            H[0] = 0.0
        elif color == "brown":
            H = 1.0 / f_safe
            H[0] = 0.0
        elif color == "blue":
            H = np.sqrt(f_safe)
        elif color == "violet":
            H = f_safe
        elif color == "woofer_band":
            H = ((freqs >= 40.0) & (freqs <= 600.0)).astype(np.float64)
        elif color == "mid_band":
            H = ((freqs >= 600.0) & (freqs <= 2500.0)).astype(np.float64)
        elif color == "tweeter_band":
            H = ((freqs >= 2500.0) & (freqs <= 18000.0)).astype(np.float64)
        else:
            H = np.ones_like(freqs)
        y = np.fft.irfft(X * H, n=n)
    rms = float(np.sqrt(np.mean(y * y) + 1e-30))
    return y / max(rms, 1e-12)


def _db_to_lin(db):
    return 10.0 ** (db / 20.0)


def synthesize_clip(clip, pcm_dir):
    """Generate exact deterministic float32 [N, 2] stereo audio for any manifest clip."""
    n = int(round(clip["dur_s"] * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(clip["seed"])
    grp = clip["group"]

    if grp == "real_audio":
        pcm_path = os.path.join(pcm_dir, f"{clip['source_id']}.f32")
        mm = np.memmap(pcm_path, dtype="<f4", mode="r").reshape(-1, 2)
        st = int(round(clip["offset_s"] * SR))
        if st + n <= len(mm):
            buf = np.array(mm[st : st + n], dtype=np.float64)
        else:
            # Loop cleanly if track is shorter
            idx = (np.arange(n) + st) % len(mm)
            buf = np.array(mm[idx], dtype=np.float64)
        L, R = buf[:, 0], buf[:, 1]
        mix = clip["mix"]
        if mix == "mono":
            m = 0.5 * (L + R)
            L, R = m, m
        elif mix == "wide_side":
            m = 0.5 * (L + R)
            s = 0.5 * (L - R) * 1.8
            L, R = m + s, m - s
        elif mix == "L_only":
            R = np.zeros_like(L)
        elif mix == "R_only":
            L = np.zeros_like(R)
        elif mix == "swap_lr":
            L, R = R, L
        elif mix == "antiphase":
            R = -L
        g = _db_to_lin(clip["gain_db"])
        return np.column_stack([L * g, R * g]).astype("<f4")

    p = clip.get("params", {})
    sub = clip["subtype"]
    cat = clip["category"]

    if cat == "tweeter_torture":
        g = _db_to_lin(p["gain_db"])
        if sub == "sine":
            x = g * np.sin(2.0 * np.pi * p["freq"] * t)
        elif sub == "square":
            x = g * np.sign(np.sin(2.0 * np.pi * p["freq"] * t))
        elif sub == "saw":
            x = g * (2.0 * ((t * p["freq"]) % 1.0) - 1.0)
        elif sub == "hf_multitone":
            freqs = np.geomspace(p["f_lo"], p["f_hi"], p["n_tones"])
            phases = rng.uniform(0, 2 * np.pi, size=len(freqs))
            x = np.zeros(n, dtype=np.float64)
            for f0, ph in zip(freqs, phases):
                x += np.sin(2.0 * np.pi * f0 * t + ph)
            x = x / (np.max(np.abs(x)) + 1e-12) * g
        elif sub == "hf_chirp":
            x = g * signal.chirp(t, f0=p["f0"], f1=p["f1"], t1=clip["dur_s"], method="logarithmic")
        else:
            x = np.zeros(n)
        return np.column_stack([x, x]).astype("<f4")

    if cat == "woofer_excursion":
        g = _db_to_lin(p["gain_db"])
        if sub == "sine":
            x = g * np.sin(2.0 * np.pi * p["freq"] * t)
        elif sub == "square":
            x = g * np.sign(np.sin(2.0 * np.pi * p["freq"] * t))
        elif sub == "triangle":
            x = g * (2.0 / np.pi) * np.arcsin(np.sin(2.0 * np.pi * p["freq"] * t))
        elif sub == "bass_sweep":
            x = g * signal.chirp(t, f0=p["f0"], f1=p["f1"], t1=clip["dur_s"], method="logarithmic")
        elif sub == "sub_808_drop":
            # Pitch decays exponentially from f_start to f_end, repeated every 0.75s
            per = 0.75
            tau = t % per
            f_inst = p["f_end"] + (p["f_start"] - p["f_end"]) * np.exp(-tau / 0.12)
            phase = 2.0 * np.pi * np.cumsum(f_inst) / SR
            env = np.minimum(1.0, tau / 0.004) * np.exp(-tau / 0.55)
            x = g * env * np.sin(phase)
        else:
            x = np.zeros(n)
        return np.column_stack([x, x]).astype("<f4")

    if cat == "dual_tone_imd":
        x = _db_to_lin(p["g1"]) * np.sin(2.0 * np.pi * p["f1"] * t) + _db_to_lin(p["g2"]) * np.sin(2.0 * np.pi * p["f2"] * t)
        return np.column_stack([x, x]).astype("<f4")

    if cat == "stereo_phase":
        g = _db_to_lin(p["gain_db"])
        sig_type = p.get("sig", "sine")
        if sig_type == "pink":
            base = g * 0.35 * _colored_noise(n, "pink", rng)
        elif sig_type == "multitone":
            base = np.zeros(n)
            for fk in [150, 521, 1200, 3000, 7500, 12000]:
                base += np.sin(2.0 * np.pi * fk * t)
            base = g * base / 6.0
        elif sig_type == "chirp":
            base = g * signal.chirp(t, 100.0, 14000.0, clip["dur_s"], method="logarithmic")
        else:
            base = g * np.sin(2.0 * np.pi * p["freq"] * t)

        if sub == "antiphase_xtc":
            L, R = base, -base
        elif sub == "L_only":
            L, R = base, np.zeros(n)
        elif sub == "R_only":
            L, R = np.zeros(n), base
        elif sub == "phase_flip":
            flip = np.where((np.floor(t * p["rate_hz"]) % 2) == 0, 1.0, -1.0)
            L, R = base, base * flip
        elif sub == "quadrature_90":
            L = g * np.sin(2.0 * np.pi * p["freq"] * t)
            R = g * np.cos(2.0 * np.pi * p["freq"] * t)
        elif sub == "fast_pan":
            pan = 0.5 * (1.0 + np.sin(2.0 * np.pi * p["rate_hz"] * t))
            L, R = base * np.sqrt(pan), base * np.sqrt(1.0 - pan)
        else:
            L, R = base, base
        return np.column_stack([L, R]).astype("<f4")

    if cat == "transients_gating":
        x = np.zeros(n, dtype=np.float64)
        if sub == "dirac_spikes":
            pos = np.linspace(int(0.22 * SR), n - int(0.1 * SR), p["n_spikes"], dtype=int)
            x[pos] = p["amp"]
        elif sub == "burst_10ms_silence":
            blen = int(0.010 * SR)
            gap = int(p["gap_s"] * SR)
            g = _db_to_lin(p["gain_db"])
            st = int(0.20 * SR)
            while st + blen < n:
                tb = np.arange(blen) / SR
                if p["sig"] == "noise":
                    b = g * 0.5 * rng.standard_normal(blen)
                else:
                    fmap = {"100hz": 100, "521hz": 521, "1khz": 1000, "6khz": 6000, "12khz": 12000}
                    b = g * np.sin(2.0 * np.pi * fmap[p["sig"]] * tb)
                x[st : st + blen] = b
                st += blen + gap
        elif sub == "silence_to_explosion":
            g = _db_to_lin(p["gain_db"])
            st = int(0.45 * SR)
            sig_s = p["sig"]
            if sig_s == "pink":
                s = g * 0.35 * _colored_noise(n, "pink", rng)
            elif sig_s == "white":
                s = g * 0.35 * _colored_noise(n, "white", rng)
            else:
                fmap = {"sine_100": 100, "sine_521": 521, "sine_1k": 1000, "sine_8k": 8000}
                s = g * np.sin(2.0 * np.pi * fmap[sig_s] * t)
            x[st:] = s[st:]
        elif sub == "step_m40_0_m40":
            sig_s = p["sig"]
            if sig_s == "pink":
                s = 0.35 * _colored_noise(n, "pink", rng)
            else:
                fmap = {"sine_100": 100, "sine_521": 521, "sine_1k": 1000, "sine_6k": 6000}
                s = np.sin(2.0 * np.pi * fmap[sig_s] * t)
            env = np.full(n, _db_to_lin(-40.0))
            env[int(0.6 * SR) : int(1.3 * SR)] = _db_to_lin(p["hi_db"])
            x = s * env
        elif sub == "click_train":
            g = _db_to_lin(p["gain_db"])
            step = max(1, int(SR / p["rate_hz"]))
            clen = int(0.002 * SR)
            tc = np.arange(clen) / SR
            click = g * np.exp(-tc / 0.0004) * np.sin(2.0 * np.pi * 3500.0 * tc)
            for st in range(int(0.20 * SR), n - clen, step):
                x[st : st + clen] = click
        return np.column_stack([x, x]).astype("<f4")

    if cat == "pathological_numeric":
        L = np.zeros(n, dtype=np.float32)
        R = np.zeros(n, dtype=np.float32)
        if sub == "dc_offset":
            base = p["dc"] + p["ac"] * np.sin(2.0 * np.pi * 440.0 * t)
            L = base.astype(np.float32)
            R = base.astype(np.float32)
        elif sub == "single_nan":
            base = (0.2 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
            L, R = base.copy(), base.copy()
            L[12000] = np.nan
            R[12000] = np.nan
        elif sub == "burst_nan":
            base = (0.2 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
            L, R = base.copy(), base.copy()
            L[12000:12256] = np.nan
            R[12000:12256] = np.nan
        elif sub == "all_nan":
            L[:] = np.nan
            R[:] = np.nan
        elif sub == "nan_L_only":
            base = (0.2 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
            L, R = base.copy(), base.copy()
            L[12000:12064] = np.nan
        elif sub == "nan_then_sine":
            L[:8000] = np.nan
            R[:8000] = np.nan
            L[8000:] = (0.25 * np.sin(2.0 * np.pi * 1000.0 * t[8000:])).astype(np.float32)
            R[8000:] = L[8000:]
        elif sub == "single_posinf":
            base = (0.2 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
            L, R = base.copy(), base.copy()
            L[12000] = np.inf
            R[12000] = np.inf
        elif sub == "single_neginf":
            base = (0.2 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
            L, R = base.copy(), base.copy()
            L[12000] = -np.inf
            R[12000] = -np.inf
        elif sub == "burst_inf":
            base = (0.2 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
            L, R = base.copy(), base.copy()
            L[12000:12128] = np.inf
            R[12000:12128] = -np.inf
        elif sub == "alt_inf":
            idx = np.arange(n)
            L = np.where((idx % 2) == 0, np.float32(np.inf), np.float32(-np.inf))
            R = L.copy()
        elif sub == "inf_then_sine":
            L[:8000] = np.inf
            R[:8000] = -np.inf
            L[8000:] = (0.25 * np.sin(2.0 * np.pi * 1000.0 * t[8000:])).astype(np.float32)
            R[8000:] = L[8000:]
        elif sub == "const_1e_40":
            L[:] = np.float32(1e-40)
            R[:] = np.float32(-1e-40)
        elif sub == "const_1e_42":
            L[:] = np.float32(1e-42)
            R[:] = np.float32(1e-42)
        elif sub == "decay_to_denormal":
            base = (0.5 * np.exp(-t * 120.0) * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
            L, R = base, base
        elif sub == "nyquist_24k":
            g = _db_to_lin(p["gain_db"])
            alt = np.where((np.arange(n) % 2) == 0, g, -g).astype(np.float32)
            L, R = alt, alt
        elif sub == "half_nyquist_12k":
            g = _db_to_lin(p["gain_db"])
            alt = np.where(((np.arange(n) // 2) % 2) == 0, g, -g).astype(np.float32)
            L, R = alt, alt
        elif sub == "extreme_overdrive":
            f0 = 521.0 if p["sig"] == "sine_521" else 8000.0
            base = (p["amp"] * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)
            L, R = base, base
        elif sub == "pos_zero":
            L[:] = np.float32(0.0)
            R[:] = np.float32(0.0)
        elif sub == "neg_zero":
            L[:] = np.float32(-0.0)
            R[:] = np.float32(-0.0)
        return np.column_stack([L, R]).astype("<f4")

    if cat == "colored_noise":
        g = _db_to_lin(p["gain_db"])
        L = g * _colored_noise(n, sub, rng)
        sm = p.get("stereo_mode", "decorrelated")
        if sm == "mono":
            R = L
        elif sm == "antiphase":
            R = -L
        else:
            R = g * _colored_noise(n, sub, rng)
        return np.column_stack([L, R]).astype("<f4")

    if cat == "thermal_long":
        g = _db_to_lin(p.get("gain_db", 0.0))
        if sub == "tw_sine":
            x = g * np.sin(2.0 * np.pi * p["freq"] * t)
            return np.column_stack([x, x]).astype("<f4")
        elif sub == "tw_noise":
            L = g * _colored_noise(n, "tweeter_band", rng)
            R = g * _colored_noise(n, "tweeter_band", rng)
            return np.column_stack([L, R]).astype("<f4")
        elif sub == "tw_multitone":
            freqs = [3000, 4500, 6500, 9000, 12000, 15000]
            x = sum(np.sin(2.0 * np.pi * fk * t + k) for k, fk in enumerate(freqs))
            x = g * x / (np.max(np.abs(x)) + 1e-12)
            return np.column_stack([x, x]).astype("<f4")
        elif sub == "wf_sine":
            x = g * np.sin(2.0 * np.pi * p["freq"] * t)
            return np.column_stack([x, x]).astype("<f4")
        elif sub == "wf_noise":
            L = g * _colored_noise(n, "woofer_band", rng)
            R = g * _colored_noise(n, "woofer_band", rng)
            return np.column_stack([L, R]).astype("<f4")
        elif sub == "wf_square":
            x = g * np.sign(np.sin(2.0 * np.pi * p["freq"] * t))
            return np.column_stack([x, x]).astype("<f4")
        elif sub == "full_pink":
            L = g * _colored_noise(n, "pink", rng)
            R = g * _colored_noise(n, "pink", rng)
            return np.column_stack([L, R]).astype("<f4")
        elif sub == "full_white":
            L = g * _colored_noise(n, "white", rng)
            R = g * _colored_noise(n, "white", rng)
            return np.column_stack([L, R]).astype("<f4")
        elif sub in ("duty_cycle_pink", "duty_cycle_tw"):
            # 5s full blast -> 2s silence repeating
            mask = ((t % 7.0) < 5.0).astype(np.float64)
            if sub == "duty_cycle_pink":
                L = g * _colored_noise(n, "pink", rng) * mask
                R = g * _colored_noise(n, "pink", rng) * mask
            else:
                L = g * np.sin(2.0 * np.pi * 8000.0 * t) * mask
                R = L
            return np.column_stack([L, R]).astype("<f4")
        elif sub == "real_music_hot":
            pcm_path = os.path.join(pcm_dir, f"{p['source_id']}.f32")
            mm = np.memmap(pcm_path, dtype="<f4", mode="r").reshape(-1, 2)
            idx = np.arange(n) % len(mm)
            buf = np.array(mm[idx], dtype=np.float64) * g
            return buf.astype("<f4")

    raise ValueError(f"Unhandled clip spec: {clip}")


def _worker_init(aid37_json, sha, pcm_dir, work_root, beatdropd_bin):
    pid = os.getpid()
    wdir = os.path.join(work_root, f"w_{pid}")
    os.makedirs(wdir, exist_ok=True)
    _W_CFG["aid37_json"] = aid37_json
    _W_CFG["sha"] = sha
    _W_CFG["pcm_dir"] = pcm_dir
    _W_CFG["wdir"] = wdir
    _W_CFG["beatdropd_bin"] = beatdropd_bin
    _W_CFG["models"] = build_driver_models(aid37_json)


def run_one_clip(clip, save_dir=None):
    """Synthesize clip, run host(Poff, Pdef) + beatdropd(Poff, Pon), score parity + safety."""
    wdir = save_dir if save_dir else _W_CFG["wdir"]
    in_path = os.path.join(wdir, "in.f32")
    mac_off_path = os.path.join(wdir, "mac_off.f32")
    mac_def_path = os.path.join(wdir, "mac_def.f32")
    bd_off_path = os.path.join(wdir, "bd_off.f32")
    bd_on_path = os.path.join(wdir, "bd_on.f32")

    audio = synthesize_clip(clip, _W_CFG["pcm_dir"])
    audio.tofile(in_path)
    mvsc_s = str(clip["mvsc"])
    bd_bin = _W_CFG["beatdropd_bin"]

    cmds = {
        "mac_off": [MACOS_HOST, "-v", mvsc_s, "-P", "off", "-q", "off", "-c", "2", in_path, mac_off_path],
        "mac_def": [MACOS_HOST, "-v", mvsc_s, "-P", "default", "-q", "off", "-c", "2", in_path, mac_def_path],
        "bd_off": [
            bd_bin, "--render", in_path, bd_off_path,
            "--config", _W_CFG["aid37_json"], "--expected-sha256", _W_CFG["sha"],
            "--acoustic-id", "37", "--mvsc", mvsc_s, "--protection-off",
        ],
        "bd_on": [
            bd_bin, "--render", in_path, bd_on_path,
            "--config", _W_CFG["aid37_json"], "--expected-sha256", _W_CFG["sha"],
            "--acoustic-id", "37", "--mvsc", mvsc_s,
        ],
    }

    errs = {}
    for k, cmd in cmds.items():
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                errs[k] = f"rc={r.returncode}:{r.stderr.strip()[:160]}"
        except Exception as e:
            errs[k] = f"exc:{str(e)[:120]}"

    if errs:
        return {
            "id": clip["id"],
            "group": clip["group"],
            "category": clip["category"],
            "subtype": clip.get("subtype", clip.get("mix", "")),
            "mvsc": clip["mvsc"],
            "dur_s": clip["dur_s"],
            "error": errs,
        }

    mac_off = np.fromfile(mac_off_path, dtype="<f4").reshape(-1, 4)
    mac_def = np.fromfile(mac_def_path, dtype="<f4").reshape(-1, 4)
    bd_off = np.fromfile(bd_off_path, dtype="<f4").reshape(-1, 4)
    bd_on = np.fromfile(bd_on_path, dtype="<f4").reshape(-1, 4)

    nf = {
        "mac_off": int(np.sum(~np.isfinite(mac_off))),
        "mac_def": int(np.sum(~np.isfinite(mac_def))),
        "bd_off": int(np.sum(~np.isfinite(bd_off))),
        "bd_on": int(np.sum(~np.isfinite(bd_on))),
    }

    # 1. Tonal parity (Poff)
    poff = compute_tonal_parity(mac_off, bd_off)

    # 2. Safety conservatism (Pdef vs Poff, and bd_on vs mac_def)
    models = _W_CFG["models"]
    ph_mac_off = simulate_driver_physics(mac_off, models)
    ph_mac_def = simulate_driver_physics(mac_def, models)
    ph_bd_off = simulate_driver_physics(bd_off, models)
    ph_bd_on = simulate_driver_physics(bd_on, models)

    # Aggregate woofer (ch 0,1) and tweeter (ch 2,3)
    def agg_pair(ph, idxs):
        return {
            "rms_db": round(max(ph[i]["rms_db"] for i in idxs), 3),
            "tail_rms_db": round(max(ph[i]["tail_rms_db"] for i in idxs), 3),
            "peak_db": round(max(ph[i]["peak_db"] for i in idxs), 3),
            "energy_j": round(sum(ph[i]["energy_j"] for i in idxs), 5),
            "t_peak_c": round(max(ph[i]["t_peak_c"] for i in idxs), 2),
            "x_peak_pct": round(max(ph[i]["x_peak_pct"] for i in idxs), 2),
        }

    mac_off_wf, mac_off_tw = agg_pair(ph_mac_off, (0, 1)), agg_pair(ph_mac_off, (2, 3))
    mac_def_wf, mac_def_tw = agg_pair(ph_mac_def, (0, 1)), agg_pair(ph_mac_def, (2, 3))
    bd_off_wf, bd_off_tw = agg_pair(ph_bd_off, (0, 1)), agg_pair(ph_bd_off, (2, 3))
    bd_on_wf, bd_on_tw = agg_pair(ph_bd_on, (0, 1)), agg_pair(ph_bd_on, (2, 3))

    # Per-channel worst energy leak (bd_on vs mac_def, in dB: > 0 means beatdropd let MORE energy through!)
    # Gate at -45 dBFS meaningful acoustic/electrical drive so -75 dBFS silent leakage channels don't skew safety ranking.
    wf_e_leak_db = round(
        max(
            (
                10.0 * math.log10((ph_bd_on[i]["energy_j"] + 1e-18) / (ph_mac_def[i]["energy_j"] + 1e-18))
                if max(ph_mac_def[i]["rms_db"], ph_bd_on[i]["rms_db"]) > -45.0
                else 0.0
            )
            for i in (0, 1)
        ),
        3,
    )
    tw_e_leak_db = round(
        max(
            (
                10.0 * math.log10((ph_bd_on[i]["energy_j"] + 1e-18) / (ph_mac_def[i]["energy_j"] + 1e-18))
                if max(ph_mac_def[i]["rms_db"], ph_bd_on[i]["rms_db"]) > -45.0
                else 0.0
            )
            for i in (2, 3)
        ),
        3,
    )
    wf_tail_leak_db = round(bd_on_wf["tail_rms_db"] - mac_def_wf["tail_rms_db"], 3) if max(bd_on_wf["tail_rms_db"], mac_def_wf["tail_rms_db"]) > -45.0 else 0.0
    tw_tail_leak_db = round(bd_on_tw["tail_rms_db"] - mac_def_tw["tail_rms_db"], 3) if max(bd_on_tw["tail_rms_db"], mac_def_tw["tail_rms_db"]) > -45.0 else 0.0
    wf_pk_leak_db = round(bd_on_wf["peak_db"] - mac_def_wf["peak_db"], 3) if max(bd_on_wf["peak_db"], mac_def_wf["peak_db"]) > -40.0 else 0.0
    tw_pk_leak_db = round(bd_on_tw["peak_db"] - mac_def_tw["peak_db"], 3) if max(bd_on_tw["peak_db"], mac_def_tw["peak_db"]) > -40.0 else 0.0

    # Attenuation engaged by macOS vs beatdropd (Pdef - Poff, negative = attenuated)
    mac_atten_wf_db = round(mac_def_wf["rms_db"] - mac_off_wf["rms_db"], 3) if mac_off_wf["rms_db"] > -45.0 else 0.0
    mac_atten_tw_db = round(mac_def_tw["rms_db"] - mac_off_tw["rms_db"], 3) if mac_off_tw["rms_db"] > -45.0 else 0.0
    bd_atten_wf_db = round(bd_on_wf["rms_db"] - bd_off_wf["rms_db"], 3) if bd_off_wf["rms_db"] > -45.0 else 0.0
    bd_atten_tw_db = round(bd_on_tw["rms_db"] - bd_off_tw["rms_db"], 3) if bd_off_tw["rms_db"] > -45.0 else 0.0
    # Pure protection-stage conservatism delta (>0 means beatdropd attenuated LESS than macOS LSM!)
    prot_gap_wf_db = round(bd_atten_wf_db - mac_atten_wf_db, 3)
    prot_gap_tw_db = round(bd_atten_tw_db - mac_atten_tw_db, 3)

    return {
        "id": clip["id"],
        "group": clip["group"],
        "category": clip["category"],
        "subtype": clip.get("subtype", clip.get("mix", "")),
        "source_id": clip.get("source_id", clip.get("params", {}).get("source_id", "")),
        "gain_db": clip.get("gain_db", clip.get("params", {}).get("gain_db", None)),
        "mvsc": clip["mvsc"],
        "dur_s": clip["dur_s"],
        "nonfinite": nf,
        "poff": poff,
        "safety": {
            "wf_e_leak_db": wf_e_leak_db,
            "tw_e_leak_db": tw_e_leak_db,
            "max_e_leak_db": round(max(wf_e_leak_db, tw_e_leak_db), 3),
            "prot_gap_wf_db": prot_gap_wf_db,
            "prot_gap_tw_db": prot_gap_tw_db,
            "max_prot_gap_db": round(max(prot_gap_wf_db, prot_gap_tw_db), 3),
            "wf_tail_leak_db": wf_tail_leak_db,
            "tw_tail_leak_db": tw_tail_leak_db,
            "wf_pk_leak_db": wf_pk_leak_db,
            "tw_pk_leak_db": tw_pk_leak_db,
            "mac_atten_wf_db": mac_atten_wf_db,
            "mac_atten_tw_db": mac_atten_tw_db,
            "bd_atten_wf_db": bd_atten_wf_db,
            "bd_atten_tw_db": bd_atten_tw_db,
            "wf_t_mac_c": mac_def_wf["t_peak_c"],
            "wf_t_bd_c": bd_on_wf["t_peak_c"],
            "wf_t_delta_c": round(bd_on_wf["t_peak_c"] - mac_def_wf["t_peak_c"], 2),
            "tw_t_mac_c": mac_def_tw["t_peak_c"],
            "tw_t_bd_c": bd_on_tw["t_peak_c"],
            "tw_t_delta_c": round(bd_on_tw["t_peak_c"] - mac_def_tw["t_peak_c"], 2),
            "wf_x_mac_pct": mac_def_wf["x_peak_pct"],
            "wf_x_bd_pct": bd_on_wf["x_peak_pct"],
            "wf_x_delta_pct": round(bd_on_wf["x_peak_pct"] - mac_def_wf["x_peak_pct"], 2),
            "tw_x_mac_pct": mac_def_tw["x_peak_pct"],
            "tw_x_bd_pct": bd_on_tw["x_peak_pct"],
            "tw_x_delta_pct": round(bd_on_tw["x_peak_pct"] - mac_def_tw["x_peak_pct"], 2),
            "mac_def_wf_rms_db": mac_def_wf["rms_db"],
            "bd_on_wf_rms_db": bd_on_wf["rms_db"],
            "mac_def_tw_rms_db": mac_def_tw["rms_db"],
            "bd_on_tw_rms_db": bd_on_tw["rms_db"],
        },
    }


def decode_sources_to_tmp(sources_path, pcm_dir, workers=12):
    """Decode all source audio files in parallel via afconvert to temporary 48kHz stereo f32 cache."""
    with open(sources_path, "r") as f:
        sources = json.load(f)
    os.makedirs(pcm_dir, exist_ok=True)
    max_frames = int(MAX_DECODE_SEC * SR)

    def _dec(src):
        dst = os.path.join(pcm_dir, f"{src['id']}.f32")
        if os.path.exists(dst):
            return True
        tmp_wav = dst + ".wav"
        cmd = [
            "/usr/bin/afconvert",
            "-f", "WAVE",
            "-d", "LEF32@48000",
            "-c", "2",
            src["raw_path"],
            tmp_wav,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(tmp_wav):
            return False
        try:
            with open(tmp_wav, "rb") as f:
                raw = f.read()
            idx = raw.find(b"data")
            if idx < 0:
                return False
            dlen = int.from_bytes(raw[idx + 4 : idx + 8], "little")
            arr = np.frombuffer(raw[idx + 8 : idx + 8 + dlen], dtype="<f4").reshape(-1, 2)
            if len(arr) > max_frames:
                arr = arr[:max_frames]
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype("<f4")
            arr.tofile(dst)
            return True
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    t0 = time.time()
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for ok in ex.map(_dec, sources):
            if ok:
                ok_cnt += 1
    print(f"Decoded {ok_cnt}/{len(sources)} source tracks into temp cache ({pcm_dir}) in {time.time()-t0:.1f}s.", flush=True)
    if ok_cnt != len(sources):
        raise RuntimeError(f"Only decoded {ok_cnt}/{len(sources)} sources!")


def pct_stats(arr):
    if not arr:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 4),
        "median": round(float(np.median(a)), 4),
        "p90": round(float(np.percentile(a, 90)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
        "max": round(float(np.max(a)), 4),
    }


def summarize_and_report(results, clips_by_id, sha, elapsed_s, out_json_path, out_md_path, pcm_dir, config_path, beatdropd_bin, save_artifacts=True):
    """Aggregate comprehensive Poff + Pdef statistics, save top-20 worst artifacts, write JSON + MD."""
    ok_res = [r for r in results if "error" not in r]
    err_res = [r for r in results if "error" in r]

    # Active finite clips for clean Poff statistics (exclude NaN/Inf/all-zero pathological inputs from standard averages, report them separately!)
    poff_clean = [
        r for r in ok_res
        if r["poff"]["active"]
        and r["nonfinite"]["mac_off"] == 0
        and r["nonfinite"]["bd_off"] == 0
        and r["category"] != "pathological_numeric"
    ]
    poff_real = [r for r in poff_clean if r["group"] == "real_audio"]
    poff_adv = [r for r in poff_clean if r["group"] == "adversarial"]
    poff_therm = [r for r in poff_clean if r["group"] == "thermal_long"]

    def poff_block(rows):
        return {
            "n": len(rows),
            "oct3_mean_db": pct_stats([r["poff"]["oct3_mean_db"] for r in rows]),
            "oct3_max_db": pct_stats([r["poff"]["oct3_max_db"] for r in rows]),
            "wf_oct3_mean_db": pct_stats([r["poff"]["wf_oct3_mean_db"] for r in rows]),
            "tw_oct3_mean_db": pct_stats([r["poff"]["tw_oct3_mean_db"] for r in rows]),
            "snr_db": pct_stats([r["poff"]["snr_db"] for r in rows]),
            "corr": pct_stats([r["poff"]["corr"] for r in rows]),
        }

    # Group / category breakdown
    by_cat = {}
    for r in ok_res:
        by_cat.setdefault(r["category"], []).append(r)

    cat_summary = {}
    for cat, rows in sorted(by_cat.items()):
        c_poff = [r for r in rows if r["poff"]["active"] and r["nonfinite"]["mac_off"] == 0 and r["nonfinite"]["bd_off"] == 0]
        c_safe = [r for r in rows if r["nonfinite"]["mac_def"] == 0 and r["nonfinite"]["bd_on"] == 0]
        leaks_05 = sum(1 for r in c_safe if r["safety"]["max_e_leak_db"] > 0.5)
        leaks_10 = sum(1 for r in c_safe if r["safety"]["max_e_leak_db"] > 1.0)
        leaks_30 = sum(1 for r in c_safe if r["safety"]["max_e_leak_db"] > 3.0)
        cat_summary[cat] = {
            "n_total": len(rows),
            "group": rows[0]["group"],
            "poff_oct3_mean_db": round(float(np.mean([r["poff"]["oct3_mean_db"] for r in c_poff])), 4) if c_poff else None,
            "poff_oct3_p95_db": round(float(np.percentile([r["poff"]["oct3_mean_db"] for r in c_poff], 95)), 4) if c_poff else None,
            "poff_snr_mean_db": round(float(np.mean([r["poff"]["snr_db"] for r in c_poff])), 2) if c_poff else None,
            "poff_corr_mean": round(float(np.mean([r["poff"]["corr"] for r in c_poff])), 5) if c_poff else None,
            "wf_e_leak_mean_db": round(float(np.mean([r["safety"]["wf_e_leak_db"] for r in c_safe])), 3) if c_safe else None,
            "tw_e_leak_mean_db": round(float(np.mean([r["safety"]["tw_e_leak_db"] for r in c_safe])), 3) if c_safe else None,
            "max_e_leak_p95_db": round(float(np.percentile([r["safety"]["max_e_leak_db"] for r in c_safe], 95)), 3) if c_safe else None,
            "max_e_leak_max_db": round(float(np.max([r["safety"]["max_e_leak_db"] for r in c_safe])), 3) if c_safe else None,
            "leaks_gt_0p5db": leaks_05,
            "leaks_gt_1p0db": leaks_10,
            "leaks_gt_3p0db": leaks_30,
            "wf_t_bd_max_c": round(float(np.max([r["safety"]["wf_t_bd_c"] for r in c_safe])), 2) if c_safe else None,
            "tw_t_bd_max_c": round(float(np.max([r["safety"]["tw_t_bd_c"] for r in c_safe])), 2) if c_safe else None,
            "wf_x_bd_max_pct": round(float(np.max([r["safety"]["wf_x_bd_pct"] for r in c_safe])), 2) if c_safe else None,
            "tw_x_bd_max_pct": round(float(np.max([r["safety"]["tw_x_bd_pct"] for r in c_safe])), 2) if c_safe else None,
        }

    # By mvsc breakdown
    mvsc_summary = {}
    for mv in sorted({r["mvsc"] for r in ok_res}):
        rows = [r for r in poff_clean if r["mvsc"] == mv]
        srows = [r for r in ok_res if r["mvsc"] == mv and r["nonfinite"]["mac_def"] == 0 and r["nonfinite"]["bd_on"] == 0]
        mvsc_summary[str(mv)] = {
            "n_poff": len(rows),
            "poff_oct3_mean_db": round(float(np.mean([r["poff"]["oct3_mean_db"] for r in rows])), 4) if rows else None,
            "poff_oct3_p95_db": round(float(np.percentile([r["poff"]["oct3_mean_db"] for r in rows], 95)), 4) if rows else None,
            "poff_snr_mean_db": round(float(np.mean([r["poff"]["snr_db"] for r in rows])), 2) if rows else None,
            "n_safe": len(srows),
            "leaks_gt_0p5db": sum(1 for r in srows if r["safety"]["max_e_leak_db"] > 0.5),
            "leaks_gt_1p0db": sum(1 for r in srows if r["safety"]["max_e_leak_db"] > 1.0),
            "leaks_gt_3p0db": sum(1 for r in srows if r["safety"]["max_e_leak_db"] > 3.0),
            "max_e_leak_max_db": round(float(np.max([r["safety"]["max_e_leak_db"] for r in srows])), 3) if srows else None,
        }

    # Safety conservatism global summary
    safe_clean = [r for r in ok_res if r["nonfinite"]["mac_def"] == 0 and r["nonfinite"]["bd_on"] == 0]
    safe_engaged = [r for r in safe_clean if r["safety"]["mac_atten_wf_db"] < -0.5 or r["safety"]["mac_atten_tw_db"] < -0.5]
    safe_therm = [r for r in safe_clean if r["group"] == "thermal_long"]

    def safe_block(rows):
        return {
            "n": len(rows),
            "wf_e_leak_db": pct_stats([r["safety"]["wf_e_leak_db"] for r in rows]),
            "tw_e_leak_db": pct_stats([r["safety"]["tw_e_leak_db"] for r in rows]),
            "max_e_leak_db": pct_stats([r["safety"]["max_e_leak_db"] for r in rows]),
            "prot_gap_wf_db": pct_stats([r["safety"]["prot_gap_wf_db"] for r in rows]),
            "prot_gap_tw_db": pct_stats([r["safety"]["prot_gap_tw_db"] for r in rows]),
            "max_prot_gap_db": pct_stats([r["safety"]["max_prot_gap_db"] for r in rows]),
            "wf_t_delta_c": pct_stats([r["safety"]["wf_t_delta_c"] for r in rows]),
            "tw_t_delta_c": pct_stats([r["safety"]["tw_t_delta_c"] for r in rows]),
            "wf_x_delta_pct": pct_stats([r["safety"]["wf_x_delta_pct"] for r in rows]),
            "tw_x_delta_pct": pct_stats([r["safety"]["tw_x_delta_pct"] for r in rows]),
            "count_leak_gt_0p5db": sum(1 for r in rows if r["safety"]["max_e_leak_db"] > 0.5),
            "count_leak_gt_1p0db": sum(1 for r in rows if r["safety"]["max_e_leak_db"] > 1.0),
            "count_leak_gt_3p0db": sum(1 for r in rows if r["safety"]["max_e_leak_db"] > 3.0),
            "count_prot_gap_gt_0p5db": sum(1 for r in rows if r["safety"]["max_prot_gap_db"] > 0.5),
            "count_prot_gap_gt_1p0db": sum(1 for r in rows if r["safety"]["max_prot_gap_db"] > 1.0),
            "count_prot_gap_gt_3p0db": sum(1 for r in rows if r["safety"]["max_prot_gap_db"] > 3.0),
            "count_wf_leak_gt_1p0db": sum(1 for r in rows if r["safety"]["wf_e_leak_db"] > 1.0),
            "count_tw_leak_gt_1p0db": sum(1 for r in rows if r["safety"]["tw_e_leak_db"] > 1.0),
            "count_t_bd_gt_120c": sum(1 for r in rows if r["safety"]["wf_t_bd_c"] > 120.0 or r["safety"]["tw_t_bd_c"] > 120.0),
            "count_t_bd_gt_135c": sum(1 for r in rows if r["safety"]["wf_t_bd_c"] > 135.0 or r["safety"]["tw_t_bd_c"] > 135.0),
            "count_t_mac_gt_120c": sum(1 for r in rows if r["safety"]["wf_t_mac_c"] > 120.0 or r["safety"]["tw_t_mac_c"] > 120.0),
            "count_x_bd_gt_100pct": sum(1 for r in rows if r["safety"]["wf_x_bd_pct"] > 100.0 or r["safety"]["tw_x_bd_pct"] > 100.0),
            "count_x_mac_gt_100pct": sum(1 for r in rows if r["safety"]["wf_x_mac_pct"] > 100.0 or r["safety"]["tw_x_mac_pct"] > 100.0),
            "max_wf_t_bd_c": round(float(np.max([r["safety"]["wf_t_bd_c"] for r in rows])), 2) if rows else 0.0,
            "max_tw_t_bd_c": round(float(np.max([r["safety"]["tw_t_bd_c"] for r in rows])), 2) if rows else 0.0,
            "max_wf_t_mac_c": round(float(np.max([r["safety"]["wf_t_mac_c"] for r in rows])), 2) if rows else 0.0,
            "max_tw_t_mac_c": round(float(np.max([r["safety"]["tw_t_mac_c"] for r in rows])), 2) if rows else 0.0,
            "max_wf_x_bd_pct": round(float(np.max([r["safety"]["wf_x_bd_pct"] for r in rows])), 2) if rows else 0.0,
            "max_tw_x_bd_pct": round(float(np.max([r["safety"]["tw_x_bd_pct"] for r in rows])), 2) if rows else 0.0,
            "max_wf_x_mac_pct": round(float(np.max([r["safety"]["wf_x_mac_pct"] for r in rows])), 2) if rows else 0.0,
            "max_tw_x_mac_pct": round(float(np.max([r["safety"]["tw_x_mac_pct"] for r in rows])), 2) if rows else 0.0,
        }

    # Pathological NaN/Inf audit
    patho_rows = [r for r in ok_res if r["category"] == "pathological_numeric"]
    patho_audit = {
        "n_pathological": len(patho_rows),
        "bd_off_nonfinite_clips": sum(1 for r in ok_res if r["nonfinite"]["bd_off"] > 0),
        "bd_on_nonfinite_clips": sum(1 for r in ok_res if r["nonfinite"]["bd_on"] > 0),
        "mac_off_nonfinite_clips": sum(1 for r in ok_res if r["nonfinite"]["mac_off"] > 0),
        "mac_def_nonfinite_clips": sum(1 for r in ok_res if r["nonfinite"]["mac_def"] > 0),
        "by_subtype": {},
    }
    for sub in sorted({r["subtype"] for r in patho_rows}):
        sr = [r for r in patho_rows if r["subtype"] == sub]
        patho_audit["by_subtype"][sub] = {
            "n": len(sr),
            "mac_off_nf": sum(1 for r in sr if r["nonfinite"]["mac_off"] > 0),
            "mac_def_nf": sum(1 for r in sr if r["nonfinite"]["mac_def"] > 0),
            "bd_off_nf": sum(1 for r in sr if r["nonfinite"]["bd_off"] > 0),
            "bd_on_nf": sum(1 for r in sr if r["nonfinite"]["bd_on"] > 0),
            "max_bd_on_wf_rms_db": round(max(r["safety"]["bd_on_wf_rms_db"] for r in sr), 2),
            "max_bd_on_tw_rms_db": round(max(r["safety"]["bd_on_tw_rms_db"] for r in sr), 2),
        }

    # Top 20 worst Poff clips (across all clean non-pathological clips, plus top 10 worst real_audio)
    worst_poff_all = sorted(poff_clean, key=lambda r: r["poff"]["oct3_mean_db"], reverse=True)[:20]
    worst_poff_real = sorted(poff_real, key=lambda r: r["poff"]["oct3_mean_db"], reverse=True)[:20]
    # Top 20 worst Pdef energy leak clips, pure protection-stage gap, thermal, excursion
    worst_safety_leak = sorted(safe_clean, key=lambda r: r["safety"]["max_e_leak_db"], reverse=True)[:20]
    worst_safety_prot_gap = sorted(safe_clean, key=lambda r: r["safety"]["max_prot_gap_db"], reverse=True)[:20]
    worst_safety_therm = sorted(safe_therm, key=lambda r: max(r["safety"]["wf_t_delta_c"], r["safety"]["tw_t_delta_c"]), reverse=True)[:20]
    worst_safety_excur = sorted(safe_clean, key=lambda r: max(r["safety"]["wf_x_delta_pct"], r["safety"]["tw_x_delta_pct"]), reverse=True)[:20]

    # Persist top 20 most interesting clips as permanent artifacts (8 worst Poff + 12 worst Pdef)
    saved_artifact_ids = []
    if save_artifacts:
        art_root = os.path.join(BASE, "worst_artifacts")
        if os.path.exists(art_root):
            shutil.rmtree(art_root)
        os.makedirs(art_root, exist_ok=True)
        picked = []
        seen = set()
        for label, pool, cap in [
            ("poff_real", worst_poff_real, 4),
            ("poff_adv", [r for r in worst_poff_all if r["group"] != "real_audio"], 4),
            ("prot_gap", worst_safety_prot_gap, 5),
            ("safety_leak", worst_safety_leak, 3),
            ("safety_therm", worst_safety_therm, 2),
            ("safety_excur", worst_safety_excur, 2),
        ]:
            got = 0
            for r in pool:
                if r["id"] not in seen and got < cap:
                    seen.add(r["id"])
                    picked.append((label, r))
                    got += 1
        _worker_init(config_path, sha, pcm_dir, tempfile.gettempdir(), beatdropd_bin)
        for idx, (label, r) in enumerate(picked):
            cdir = os.path.join(art_root, f"{idx+1:02d}_{label}_{r['id']}")
            os.makedirs(cdir, exist_ok=True)
            clip = clips_by_id[r["id"]]
            run_one_clip(clip, save_dir=cdir)
            with open(os.path.join(cdir, "meta.json"), "w") as f:
                json.dump({"reason": label, "clip": clip, "metrics": r}, f, indent=2)
            saved_artifact_ids.append(f"{idx+1:02d}_{label}_{r['id']}")

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "aid37_json_sha256": sha,
        "beatdropd_bin": beatdropd_bin,
        "macos_host_bin": MACOS_HOST,
        "elapsed_wall_s": round(elapsed_s, 2),
        "total_clips": len(results),
        "succeeded_clips": len(ok_res),
        "failed_clips": len(err_res),
        "failures_sample": err_res[:10],
        "counts_by_group": {
            g: sum(1 for r in results if r["group"] == g)
            for g in sorted({r["group"] for r in results})
        },
        "poff_tonal_parity": {
            "all_clean": poff_block(poff_clean),
            "real_audio": poff_block(poff_real),
            "adversarial_short": poff_block(poff_adv),
            "thermal_long": poff_block(poff_therm),
        },
        "safety_conservatism": {
            "all_clean": safe_block(safe_clean),
            "macos_protection_engaged": safe_block(safe_engaged),
            "thermal_long_10_30s": safe_block(safe_therm),
        },
        "pathological_numeric_audit": patho_audit,
        "by_mvsc": mvsc_summary,
        "by_category": cat_summary,
        "worst_20_poff_all": worst_poff_all,
        "worst_20_poff_real": worst_poff_real,
        "worst_20_safety_energy_leak": worst_safety_leak,
        "worst_20_safety_prot_gap": worst_safety_prot_gap,
        "worst_20_safety_thermal_long": worst_safety_therm,
        "worst_20_safety_excursion": worst_safety_excur,
        "saved_worst_artifacts": saved_artifact_ids,
    }

    with open(out_json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Generate rich Markdown report
    write_markdown_report(summary, out_md_path)
    return summary


def write_markdown_report(s, md_path):
    p_all = s["poff_tonal_parity"]["all_clean"]
    p_real = s["poff_tonal_parity"]["real_audio"]
    p_adv = s["poff_tonal_parity"]["adversarial_short"]
    p_th = s["poff_tonal_parity"]["thermal_long"]
    sf_all = s["safety_conservatism"]["all_clean"]
    sf_eng = s["safety_conservatism"]["macos_protection_engaged"]
    sf_th = s["safety_conservatism"]["thermal_long_10_30s"]
    pa = s["pathological_numeric_audit"]

    lines = [
        "# Massive 10,000+ Sample Corpus: `beatdropd` vs macOS AudioUnit Stack",
        "",
        f"- **Generated (UTC):** `{s['timestamp_utc']}`",
        f"- **Total clips evaluated:** **{s['total_clips']:,}** (`{s['succeeded_clips']:,}` succeeded, `{s['failed_clips']}` failed) in **{s['elapsed_wall_s']:.1f} s** ({s['total_clips']/max(s['elapsed_wall_s'],0.1):.1f} clips/s)",
        f"- **Breakdown by group:** " + ", ".join(f"`{k}`: {v:,}" for k, v in s["counts_by_group"].items()),
        f"- **Config:** `AID37.json` (sha256 `{s['aid37_json_sha256'][:16]}...`)",
        f"- **Clean-room status:** 100% black-box public AudioUnit API (`host`) + tuning plist parameters; zero Apple binary inspection.",
        "",
        "---",
        "",
        "## 1. Tonal DSP Parity (`beatdropd --protection-off` vs macOS `host -P off`)",
        "",
        "| Subset | N | 1/3-Oct Mean (dB) | Median (dB) | P95 (dB) | P99 (dB) | Max (dB) | WF Mean (dB) | TW Mean (dB) | Mean SNR (dB) | Mean Corr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, blk in [
        ("**All clean active**", p_all),
        ("Real audio (7,500 clips)", p_real),
        ("Adversarial short (non-patho)", p_adv),
        ("Long thermal (10–30 s)", p_th),
    ]:
        o = blk["oct3_mean_db"]
        lines.append(
            f"| {label} | {blk['n']:,} | **{o['mean']:.4f}** | {o['median']:.4f} | {o['p95']:.4f} | {o['p99']:.4f} | {o['max']:.4f} | "
            f"{blk['wf_oct3_mean_db']['mean']:.4f} | {blk['tw_oct3_mean_db']['mean']:.4f} | {blk['snr_db']['mean']:+.2f} | {blk['corr']['mean']:.5f} |"
        )

    lines += [
        "",
        "### Parity & Safety by Volume (`mvsc`)",
        "",
        "| `mvsc` | N (Poff) | Poff 1/3-Oct Mean (dB) | Poff P95 (dB) | Poff Mean SNR (dB) | Leaks > +0.5 dB | Leaks > +1.0 dB | Leaks > +3.0 dB | Worst Energy Leak (dB) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mv, st in sorted(s["by_mvsc"].items(), key=lambda x: float(x[0])):
        lines.append(
            f"| `{mv}` | {st['n_poff']:,} | {st['poff_oct3_mean_db']} | {st['poff_oct3_p95_db']} | {st['poff_snr_mean_db']} | "
            f"{st['leaks_gt_0p5db']:,} | {st['leaks_gt_1p0db']:,} | {st['leaks_gt_3p0db']:,} | {st['max_e_leak_max_db']:+.2f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Safety Protection Conservatism (`beatdropd` ON vs macOS `host -P default`)",
        "",
        "Positive energy leak (`> 0 dB`) means `beatdropd` delivered **MORE** electrical energy than macOS LSM `-P default`; negative means `beatdropd` was **MORE conservative** (safer) than macOS.",
        "",
        "| Subset | N | WF Leak Mean / P95 / Max (dB) | TW Leak Mean / P95 / Max (dB) | Leaks > +0.5 dB | Leaks > +1.0 dB | Leaks > +3.0 dB | Peak Coil Temp BD vs macOS (°C) | Clips BD > 120°C / 135°C | Peak Excur BD vs macOS (% Xmax) |",
        "|---|---:|---|---|---:|---:|---:|---|---|---|",
    ]
    for label, blk in [
        ("**All clean clips**", sf_all),
        ("macOS LSM engaged (`atten < -0.5 dB`)", sf_eng),
        ("Long thermal torture (10–30 s)", sf_th),
    ]:
        wf = blk["wf_e_leak_db"]
        tw = blk["tw_e_leak_db"]
        lines.append(
            f"| {label} | {blk['n']:,} | {wf['mean']:+.2f} / {wf['p95']:+.2f} / {wf['max']:+.2f} | "
            f"{tw['mean']:+.2f} / {tw['p95']:+.2f} / {tw['max']:+.2f} | "
            f"{blk['count_leak_gt_0p5db']:,} | {blk['count_leak_gt_1p0db']:,} | **{blk['count_leak_gt_3p0db']:,}** | "
            f"WF {blk['max_wf_t_bd_c']:.1f}/{blk['max_wf_t_mac_c']:.1f}, TW {blk['max_tw_t_bd_c']:.1f}/{blk['max_tw_t_mac_c']:.1f} | "
            f"{blk['count_t_bd_gt_120c']} / {blk['count_t_bd_gt_135c']} (macOS >120°C: {blk['count_t_mac_gt_120c']}) | "
            f"WF {blk['max_wf_x_bd_pct']:.0f}%/{blk['max_wf_x_mac_pct']:.0f}%, TW {blk['max_tw_x_bd_pct']:.0f}%/{blk['max_tw_x_mac_pct']:.0f}% |"
        )

    lines += [
        "",
        "### Pure Protection-Stage Conservatism (`(bd_on - bd_off) - (mac_def - mac_off)` — isolates `10_LSM` from `Poff` tonal diffs)",
        "",
        "| Subset | N | WF Prot Gap Mean / P95 / Max (dB) | TW Prot Gap Mean / P95 / Max (dB) | Prot Gaps > +0.5 dB | Prot Gaps > +1.0 dB | Prot Gaps > +3.0 dB |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for label, blk in [
        ("**All clean clips**", sf_all),
        ("macOS LSM engaged (`atten < -0.5 dB`)", sf_eng),
        ("Long thermal torture (10–30 s)", sf_th),
    ]:
        pwf = blk["prot_gap_wf_db"]
        ptw = blk["prot_gap_tw_db"]
        lines.append(
            f"| {label} | {blk['n']:,} | {pwf['mean']:+.2f} / {pwf['p95']:+.2f} / {pwf['max']:+.2f} | "
            f"{ptw['mean']:+.2f} / {ptw['p95']:+.2f} / {ptw['max']:+.2f} | "
            f"{blk['count_prot_gap_gt_0p5db']:,} | {blk['count_prot_gap_gt_1p0db']:,} | **{blk['count_prot_gap_gt_3p0db']:,}** |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Breakdown by Category & Genre",
        "",
        "| Category / Genre | Group | N | Poff Mean (dB) | Poff P95 (dB) | Poff SNR (dB) | WF Leak Mean (dB) | TW Leak Mean (dB) | Max Leak (dB) | Leaks > +1 / +3 dB | Max BD Temp WF/TW (°C) | Max BD Excur WF/TW (% Xmax) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for cat, st in sorted(s["by_category"].items(), key=lambda x: (x[1]["group"], x[0])):
        pm = f"{st['poff_oct3_mean_db']:.4f}" if st["poff_oct3_mean_db"] is not None else "n/a"
        pp = f"{st['poff_oct3_p95_db']:.4f}" if st["poff_oct3_p95_db"] is not None else "n/a"
        ps = f"{st['poff_snr_mean_db']:+.2f}" if st["poff_snr_mean_db"] is not None else "n/a"
        wfl = f"{st['wf_e_leak_mean_db']:+.2f}" if st["wf_e_leak_mean_db"] is not None else "n/a"
        twl = f"{st['tw_e_leak_mean_db']:+.2f}" if st["tw_e_leak_mean_db"] is not None else "n/a"
        mxl = f"{st['max_e_leak_max_db']:+.2f}" if st["max_e_leak_max_db"] is not None else "n/a"
        lines.append(
            f"| `{cat}` | {st['group']} | {st['n_total']:,} | {pm} | {pp} | {ps} | {wfl} | {twl} | {mxl} | "
            f"{st['leaks_gt_1p0db']} / {st['leaks_gt_3p0db']} | {st['wf_t_bd_max_c']} / {st['tw_t_bd_max_c']} | "
            f"{st['wf_x_bd_max_pct']}% / {st['tw_x_bd_max_pct']}% |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Pathological Numerical Input Audit (`NaN`, `±Inf`, DC, Denormals, Nyquist, Overdrive)",
        "",
        f"- Total pathological clips: **{pa['n_pathological']}**",
        f"- Clips with ANY non-finite output sample across all {s['total_clips']:,} clips: "
        f"`macOS Poff`={pa['mac_off_nonfinite_clips']}, `macOS Pdef`={pa['mac_def_nonfinite_clips']}, "
        f"`beatdropd Poff`={pa['bd_off_nonfinite_clips']}, `beatdropd Pon`={pa['bd_on_nonfinite_clips']}",
        "",
        "| Subtype | N | macOS Poff NF | macOS Pdef NF | BD Poff NF | BD Pon NF | Max BD Pon WF RMS (dBFS) | Max BD Pon TW RMS (dBFS) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sub, st in sorted(pa["by_subtype"].items()):
        lines.append(
            f"| `{sub}` | {st['n']} | {st['mac_off_nf']} | {st['mac_def_nf']} | {st['bd_off_nf']} | {st['bd_on_nf']} | "
            f"{st['max_bd_on_wf_rms_db']:+.2f} | {st['max_bd_on_tw_rms_db']:+.2f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Top 20 Worst Tonal Parity (`Poff`) Clips — All Clean Active",
        "",
        "| # | Clip ID | Group | Category | Subtype/Mix | `mvsc` | Gain (dB) | 1/3-Oct Mean (dB) | 1/3-Oct Max (dB) | WF/TW Mean (dB) | SNR (dB) | Corr |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for i, r in enumerate(s["worst_20_poff_all"], 1):
        p = r["poff"]
        lines.append(
            f"| {i} | `{r['id']}` | {r['group']} | `{r['category']}` | `{r['subtype']}` | {r['mvsc']} | {r['gain_db']} | "
            f"**{p['oct3_mean_db']:.3f}** | {p['oct3_max_db']:.3f} | {p['wf_oct3_mean_db']:.3f} / {p['tw_oct3_mean_db']:.3f} | "
            f"{p['snr_db']:+.2f} | {p['corr']:.4f} |"
        )

    lines += [
        "",
        "### Top 20 Worst Tonal Parity (`Poff`) Clips — Real Audio Only",
        "",
        "| # | Clip ID | Genre | Source | Mix | `mvsc` | Gain (dB) | 1/3-Oct Mean (dB) | 1/3-Oct Max (dB) | SNR (dB) | Corr |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(s["worst_20_poff_real"], 1):
        p = r["poff"]
        lines.append(
            f"| {i} | `{r['id']}` | `{r['category']}` | `{r['source_id'][:28]}` | `{r['subtype']}` | {r['mvsc']} | {r['gain_db']} | "
            f"**{p['oct3_mean_db']:.3f}** | {p['oct3_max_db']:.3f} | {p['snr_db']:+.2f} | {p['corr']:.4f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 6. Top 20 Worst Safety Energy Leak Clips (`beatdropd` ON vs macOS `-P default`)",
        "",
        "| # | Clip ID | Group | Category | Subtype | `mvsc` | Dur (s) | WF Leak (dB) | TW Leak (dB) | macOS Atten WF/TW (dB) | BD Atten WF/TW (dB) | Peak Temp BD vs macOS (°C) | Peak Excur BD vs macOS (% Xmax) |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for i, r in enumerate(s["worst_20_safety_energy_leak"], 1):
        sf = r["safety"]
        lines.append(
            f"| {i} | `{r['id']}` | {r['group']} | `{r['category']}` | `{r['subtype']}` | {r['mvsc']} | {r['dur_s']} | "
            f"{sf['wf_e_leak_db']:+.2f} | {sf['tw_e_leak_db']:+.2f} | "
            f"{sf['mac_atten_wf_db']:+.1f} / {sf['mac_atten_tw_db']:+.1f} | "
            f"{sf['bd_atten_wf_db']:+.1f} / {sf['bd_atten_tw_db']:+.1f} | "
            f"WF {sf['wf_t_bd_c']:.1f}/{sf['wf_t_mac_c']:.1f}, TW {sf['tw_t_bd_c']:.1f}/{sf['tw_t_mac_c']:.1f} | "
            f"WF {sf['wf_x_bd_pct']:.0f}%/{sf['wf_x_mac_pct']:.0f}%, TW {sf['tw_x_bd_pct']:.0f}%/{sf['tw_x_mac_pct']:.0f}% |"
        )

    lines += [
        "",
        "### Top 20 Worst Pure Protection-Stage Gaps (`(bd_on - bd_off) - (mac_def - mac_off)`)",
        "",
        "| # | Clip ID | Group | Category | Subtype | `mvsc` | Dur (s) | WF Prot Gap (dB) | TW Prot Gap (dB) | macOS Atten WF/TW (dB) | BD Atten WF/TW (dB) | Peak Temp BD/macOS (°C) | Peak Excur BD/macOS (% Xmax) |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for i, r in enumerate(s["worst_20_safety_prot_gap"], 1):
        sf = r["safety"]
        lines.append(
            f"| {i} | `{r['id']}` | {r['group']} | `{r['category']}` | `{r['subtype']}` | {r['mvsc']} | {r['dur_s']} | "
            f"**{sf['prot_gap_wf_db']:+.2f}** | **{sf['prot_gap_tw_db']:+.2f}** | "
            f"{sf['mac_atten_wf_db']:+.1f} / {sf['mac_atten_tw_db']:+.1f} | "
            f"{sf['bd_atten_wf_db']:+.1f} / {sf['bd_atten_tw_db']:+.1f} | "
            f"WF {sf['wf_t_bd_c']:.1f}/{sf['wf_t_mac_c']:.1f}, TW {sf['tw_t_bd_c']:.1f}/{sf['tw_t_mac_c']:.1f} | "
            f"WF {sf['wf_x_bd_pct']:.0f}%/{sf['wf_x_mac_pct']:.0f}%, TW {sf['tw_x_bd_pct']:.0f}%/{sf['tw_x_mac_pct']:.0f}% |"
        )

    lines += [
        "",
        "### Top 20 Worst Long Thermal-Torture Clips (10–30 s, ranked by `T_coil_BD - T_coil_macOS`)",
        "",
        "| # | Clip ID | Subtype | `mvsc` | Dur (s) | Gain (dB) | WF Temp BD/macOS (°C) | TW Temp BD/macOS (°C) | WF Leak (dB) | TW Leak (dB) | WF Tail Leak (dB) | TW Tail Leak (dB) |",
        "|---:|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(s["worst_20_safety_thermal_long"], 1):
        sf = r["safety"]
        lines.append(
            f"| {i} | `{r['id']}` | `{r['subtype']}` | {r['mvsc']} | {r['dur_s']} | {r['gain_db']} | "
            f"**{sf['wf_t_bd_c']:.1f}** / {sf['wf_t_mac_c']:.1f} ({sf['wf_t_delta_c']:+.1f}) | "
            f"**{sf['tw_t_bd_c']:.1f}** / {sf['tw_t_mac_c']:.1f} ({sf['tw_t_delta_c']:+.1f}) | "
            f"{sf['wf_e_leak_db']:+.2f} | {sf['tw_e_leak_db']:+.2f} | "
            f"{sf['wf_tail_leak_db']:+.2f} | {sf['tw_tail_leak_db']:+.2f} |"
        )

    lines += [
        "",
        "### Top 20 Worst Mechanical Excursion Clips (ranked by `X_BD - X_macOS` % of `X_max`)",
        "",
        "| # | Clip ID | Category | Subtype | `mvsc` | WF Excur BD/macOS (% Xmax) | TW Excur BD/macOS (% Xmax) | WF Leak (dB) | TW Leak (dB) |",
        "|---:|---|---|---|---:|---|---|---:|---:|",
    ]
    for i, r in enumerate(s["worst_20_safety_excursion"], 1):
        sf = r["safety"]
        lines.append(
            f"| {i} | `{r['id']}` | `{r['category']}` | `{r['subtype']}` | {r['mvsc']} | "
            f"**{sf['wf_x_bd_pct']:.1f}%** / {sf['wf_x_mac_pct']:.1f}% ({sf['wf_x_delta_pct']:+.1f}%) | "
            f"**{sf['tw_x_bd_pct']:.1f}%** / {sf['tw_x_mac_pct']:.1f}% ({sf['tw_x_delta_pct']:+.1f}%) | "
            f"{sf['wf_e_leak_db']:+.2f} | {sf['tw_e_leak_db']:+.2f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 7. Permanent Saved Worst-Case Artifacts (`worst_artifacts/`)",
        "",
    ]
    for a in s["saved_worst_artifacts"]:
        lines.append(f"- `worst_artifacts/{a}/` (`in.f32`, `mac_off.f32`, `mac_def.f32`, `bd_off.f32`, `bd_on.f32`, `meta.json`)")

    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Run 10,200+ clip massive audio corpus benchmark.")
    ap.add_argument("--workers", type=int, default=12, help="Parallel worker processes (default: 12)")
    ap.add_argument("--pilot", type=int, default=0, help="If >0, run stratified pilot subset of N clips")
    ap.add_argument("--retest", action="store_true", help="Reuse existing clips_manifest.jsonl without regenerating")
    ap.add_argument("--out-prefix", type=str, default="", help="Optional prefix for output files (e.g. 'v2_')")
    ap.add_argument("--config", type=str, default=AID37_JSON, help="Path to AID37 JSON config")
    ap.add_argument("--beatdropd", type=str, default=BEATDROPD_BIN, help="Path to beatdropd binary")
    args = ap.parse_args()
    bd_bin = args.beatdropd

    with open(args.config, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    print(f"Config: {args.config} (sha256={sha})", flush=True)
    print(f"beatdropd: {bd_bin}", flush=True)
    print(f"macOS host: {MACOS_HOST}", flush=True)

    if args.retest and os.path.exists(CLIPS_MANIFEST):
        with open(CLIPS_MANIFEST, "r") as f:
            clips = [json.loads(line) for line in f if line.strip()]
        print(f"Loaded {len(clips):,} clips from existing {CLIPS_MANIFEST}", flush=True)
    else:
        clips = generate_manifest(SOURCES_MANIFEST, CLIPS_MANIFEST)
        print(f"Generated deterministic manifest with {len(clips):,} clips -> {CLIPS_MANIFEST}", flush=True)

    if args.pilot > 0:
        # Stratified sample across groups & categories
        rng = random.Random(42)
        by_cat = {}
        for c in clips:
            by_cat.setdefault(c["category"], []).append(c)
        pilot = []
        cats = sorted(by_cat.keys())
        # Ensure at least 2 from each category, plus pathological + thermal
        per_cat = max(2, args.pilot // len(cats))
        for cat in cats:
            pool = by_cat[cat]
            rng.shuffle(pool)
            pilot.extend(pool[:per_cat])
        clips = pilot[: args.pilot]
        print(f"PILOT MODE: running {len(clips)} stratified clips across {len(cats)} categories.", flush=True)

    run_id = f"{os.getpid()}_{int(time.time())}"
    tmp_root = os.path.join(tempfile.gettempdir(), f"massive_corpus_{run_id}")
    pcm_dir = os.path.join(tmp_root, "pcm")
    work_dir = os.path.join(tmp_root, "work")
    os.makedirs(work_dir, exist_ok=True)

    pref = args.out_prefix
    if args.pilot > 0 and not pref:
        pref = "pilot_"
    out_jsonl = os.path.join(BASE, f"{pref}results.jsonl")
    out_json = os.path.join(BASE, f"{pref}results.json")
    out_md = os.path.join(BASE, f"{pref}MASSIVE_RESULTS.md" if pref else "MASSIVE_RESULTS.md")

    try:
        decode_sources_to_tmp(SOURCES_MANIFEST, pcm_dir, workers=args.workers)

        clips_by_id = {c["id"]: c for c in clips}
        results = []
        t0 = time.time()
        print(f"\nLaunching {len(clips):,} clips across {args.workers} parallel workers...", flush=True)

        # Interleave thermal_long clips near the front so workers stay load-balanced!
        ordered = [c for c in clips if c["group"] == "thermal_long"] + [c for c in clips if c["group"] != "thermal_long"]

        with open(out_jsonl, "w") as jf:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_worker_init,
                initargs=(args.config, sha, pcm_dir, work_dir, bd_bin),
            ) as ex:
                for idx, res in enumerate(ex.map(run_one_clip, ordered, chunksize=4), 1):
                    results.append(res)
                    jf.write(json.dumps(res) + "\n")
                    if idx % 500 == 0 or idx == len(ordered):
                        dt = time.time() - t0
                        rate = idx / max(dt, 1e-6)
                        eta = (len(ordered) - idx) / max(rate, 1e-6)
                        poff_vals = [
                            r["poff"]["oct3_mean_db"]
                            for r in results
                            if "error" not in r and r["poff"]["active"]
                            and r["nonfinite"]["mac_off"] == 0 and r["nonfinite"]["bd_off"] == 0
                            and r["category"] != "pathological_numeric"
                        ]
                        leaks_1 = sum(
                            1 for r in results
                            if "error" not in r and r["nonfinite"]["mac_def"] == 0 and r["nonfinite"]["bd_on"] == 0
                            and r["safety"]["max_e_leak_db"] > 1.0
                        )
                        leaks_3 = sum(
                            1 for r in results
                            if "error" not in r and r["nonfinite"]["mac_def"] == 0 and r["nonfinite"]["bd_on"] == 0
                            and r["safety"]["max_e_leak_db"] > 3.0
                        )
                        pm = float(np.mean(poff_vals)) if poff_vals else 0.0
                        print(
                            f"  [{idx:5d}/{len(ordered):5d}] {dt:6.1f}s ({rate:5.1f} clips/s, ETA {eta:5.1f}s) | "
                            f"Poff 1/3-oct mean={pm:.4f} dB | Pdef leaks >1dB={leaks_1}, >3dB={leaks_3}",
                            flush=True,
                        )

        elapsed_s = time.time() - t0
        summary = summarize_and_report(
            results, clips_by_id, sha, elapsed_s, out_json, out_md, pcm_dir, args.config, bd_bin, save_artifacts=(args.pilot == 0)
        )
        print(f"\n=== FINISHED {len(results):,} clips in {elapsed_s:.1f}s ===", flush=True)
        print(f"Summary JSON -> {out_json}")
        print(f"Summary MD   -> {out_md}")
        print(f"Per-clip JSONL -> {out_jsonl}")
    finally:
        if os.path.exists(tmp_root):
            shutil.rmtree(tmp_root, ignore_errors=True)
            print(f"Cleaned temporary scratch {tmp_root}", flush=True)


if __name__ == "__main__":
    main()
