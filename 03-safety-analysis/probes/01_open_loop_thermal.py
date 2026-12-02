#!/usr/bin/env python3
"""Experiment 1: Open-loop thermal protection characterization on AID37 (4ch) & AID44 (2ch)."""
import csv
import json
import math
import os
import subprocess
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/safety_analysis"
HOST = os.path.join(BASE, "safety_host")
CAP = os.path.join(BASE, "captures")
RES = os.path.join(BASE, "results")
SR = 48000


def run_lsm(aid, nch, sig, tag, extra_params=None, keep_out=False, log_stride=4):
    in_path = os.path.join(CAP, f"{tag}_in.f32")
    out_path = os.path.join(CAP, f"{tag}_out.f32")
    csv_path = os.path.join(CAP, f"{tag}.csv")
    sig.astype("<f4").tofile(in_path)

    # Isolate thermal protection: EnableMitigation=1, ControlTemperature=1, all other controls OFF,
    # EnableClosedLoopTemperature=0, CompensateResonators=0 (pure thermal test)
    base_params = [
        "1=0",          # EnableClosedLoopTemperature=0
        "1048579=1",    # EnableMitigation=1
        "1048580=0",    # ControlSamplePeak=0
        "1048581=0",    # ControlDisplacement=0
        "1048582=0",    # ControlVelocity=0
        "1048583=0",    # ControlPower=0
        "1048584=1",    # ControlTemperature=1
        "1048587=0",    # CompensateResonators=0
    ]
    if extra_params:
        base_params.extend(extra_params)

    cmd = [HOST, "-a", aid, "-c", str(nch), "-q", "off", "-K", str(log_stride), "-i", in_path, "-L", csv_path]
    if keep_out:
        cmd += ["-o", out_path]
    for p in base_params:
        cmd += ["-p", p]

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"safety_host failed ({tag}): {r.stderr}")

    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    out_arr = None
    if keep_out:
        out_arr = np.fromfile(out_path, dtype="<f4").reshape(-1, nch)
    # Remove large raw input file after capture (keep CSV + key outputs)
    os.remove(in_path)
    return rows, out_arr


def make_burst_signal(nch, active_chs, freq_hz, db_fs, dur_s, gaps_s=(1.0, 5.0, 20.0), burst2_s=10.0, probe_ch=None):
    amp = 10.0 ** (db_fs / 20.0)
    # Schedule: [dur_s ON] + for each gap: [gap OFF, burst2_s ON]
    segs = [(dur_s, True)]
    for g in gaps_s:
        segs.append((g, False))
        segs.append((burst2_s, True))
    total_n = sum(int(round(d * SR)) for d, _ in segs)
    sig = np.zeros((total_n, nch), dtype=np.float32)
    t = np.arange(total_n, dtype=np.float64) / SR
    tone = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    pos = 0
    for d, on in segs:
        n = int(round(d * SR))
        if on:
            for c in active_chs:
                sig[pos : pos + n, c] = tone[pos : pos + n]
        pos += n
    if probe_ch is not None:
        # Quiet -40 dBFS continuous probe on probe_ch
        sig[:, probe_ch] = (0.01 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    return sig, segs


def simulate_foster_2node(times, p_in_w, gain_lin_actual, r_vc, tau_vc, r_mag, tau_mag, t_amb):
    """Integrate 2-node Foster RC with actual post-attenuation power P(t) = P_in(t) * g(t)^2."""
    dt_vc = 0.0
    dt_mag = 0.0
    temps = np.zeros(len(times))
    for i in range(len(times)):
        dt = times[i] - times[i - 1] if i > 0 else (times[1] - times[0] if len(times) > 1 else 0.04)
        p = p_in_w[i] * (gain_lin_actual[i] ** 2)
        av = math.exp(-dt / tau_vc)
        am = math.exp(-dt / tau_mag)
        dt_vc = av * dt_vc + (1.0 - av) * r_vc * p
        dt_mag = am * dt_mag + (1.0 - am) * r_mag * p
        temps[i] = t_amb + dt_vc + dt_mag
    return temps


def analyze_curve(label, rows, ch, vfs, r_dc, r_par, foster_banks):
    times = np.array([r["time_s"] for r in rows])
    in_rms = np.array([r[f"in_rms_{ch}"] for r in rows])
    gdb = np.array([r[f"gain_db_{ch}"] for r in rows])
    mpwr = np.array([r["lsm_model_pwr"] for r in rows])
    # Mask valid active regions (avoid first 0.05s latency transient)
    active = (in_rms > 1e-4) & (times > 0.05)
    g_lin = np.where(active, 10.0 ** (gdb / 20.0), 1.0)

    # Onset time (first time gain drops below -0.1 dB)
    att_idx = np.where(active & (gdb < -0.1))[0]
    t_onset = float(times[att_idx[0]]) if len(att_idx) > 0 else None
    min_gdb = float(np.min(gdb[active])) if np.any(active) else 0.0
    end_first_burst_mask = active & (times < 29.8) & (times > 28.0)
    g_end_b1 = float(np.mean(gdb[end_first_burst_mask])) if np.any(end_first_burst_mask) else 0.0

    # Check modeled power on first steady seconds (before attenuation kicks in)
    early_mask = active & (times > 0.1) & (times < min(0.5, t_onset or 0.5))
    p_lsm_early = float(np.mean(mpwr[early_mask])) if np.any(early_mask) else 0.0
    v_rms_early = float(np.mean(in_rms[early_mask])) * vfs if np.any(early_mask) else 0.0
    p_v2_rdc = (v_rms_early ** 2) / r_dc
    p_v2_rtot = (v_rms_early ** 2) / (r_dc + r_par)

    info = {
        "label": label,
        "t_onset_s": round(t_onset, 4) if t_onset is not None else None,
        "min_gain_db": round(min_gdb, 3),
        "end_burst1_gain_db": round(g_end_b1, 3),
        "lsm_model_pwr_early_w": round(p_lsm_early, 4),
        "p_v2_over_rdc_w": round(p_v2_rdc, 4),
        "p_v2_over_rtot_w": round(p_v2_rtot, 4),
        "foster_fits": {},
    }

    # Test each candidate Foster parameter set
    for bname, (r_vc, tau_vc, r_mag, tau_mag, t_amb, r_eff) in foster_banks.items():
        p_in = ((in_rms * vfs) ** 2) / r_eff
        temps = simulate_foster_2node(times, p_in, g_lin, r_vc, tau_vc, r_mag, tau_mag, t_amb)
        t_at_onset = float(temps[att_idx[0]]) if len(att_idx) > 0 else None
        t_end_b1 = float(np.mean(temps[end_first_burst_mask])) if np.any(end_first_burst_mask) else float(np.max(temps))
        t_max = float(np.max(temps))
        # Also sample temp & gain at key times (t=1,2,5,10,20,29s, and start of post-gap bursts!)
        info["foster_fits"][bname] = {
            "T_at_onset_C": round(t_at_onset, 2) if t_at_onset is not None else None,
            "T_end_b1_C": round(t_end_b1, 2),
            "T_max_C": round(t_max, 2),
        }
    return info


def main():
    results = {}

    # 1. AID37 Woofer level sweep (-18, -12, -6, 0 dBFS), 1 kHz, 30s burst + 1s/5s/20s cooldowns
    print("=== 1A. AID37 Woofer (ch0+1, 1 kHz) Level Sweep & Cooldown ===")
    aid37_w_banks = {
        "bank18_Rdc": (32.1, 4.7, 20.0, 66.5, 50.0, 4.211228),
        "bank18_Rtot": (32.1, 4.7, 20.0, 66.5, 50.0, 4.211228 + 0.246),
        "bank20_Rdc_beatdropd_bug": (54.22, 2.79, 53.61, 33.64, 50.0, 4.211228),
    }
    results["aid37_woofer_sweep"] = []
    for db in [-18, -12, -6, 0]:
        sig, segs = make_burst_signal(4, [0, 1], 1000.0, db, dur_s=30.0, gaps_s=(1.0, 5.0, 20.0), burst2_s=8.0)
        rows, _ = run_lsm("AID37", 4, sig, f"01_aid37_w_{db}dB")
        info = analyze_curve(f"AID37_W_{db}dB", rows, 0, 11.9, 4.211228, 0.246, aid37_w_banks)
        # Extract cooldown recovery at start of each post-gap burst
        times = np.array([r["time_s"] for r in rows])
        gdb = np.array([r["gain_db_0"] for r in rows])
        # burst starts: 0, 31 (after 1s), 44 (after 5s), 72 (after 20s)
        restarts = {}
        for lbl, t0 in [("after_1s_gap", 31.15), ("after_5s_gap", 44.15), ("after_20s_gap", 72.15)]:
            idx = int(np.argmin(np.abs(times - t0)))
            restarts[lbl] = round(float(gdb[idx]), 3)
        info["cooldown_restarts_db"] = restarts
        results["aid37_woofer_sweep"].append(info)
        print(f"  {db:+3d} dBFS: onset={info['t_onset_s']}s, end_b1={info['end_burst1_gain_db']}dB, min={info['min_gain_db']}dB, "
              f"P_lsm={info['lsm_model_pwr_early_w']}W (2*V^2/Rdc={2*info['p_v2_over_rdc_w']:.3f}W), "
              f"bank18 T_onset={info['foster_fits']['bank18_Rdc']['T_at_onset_C']}C T_end={info['foster_fits']['bank18_Rdc']['T_end_b1_C']}C | "
              f"bank20 T_onset={info['foster_fits']['bank20_Rdc_beatdropd_bug']['T_at_onset_C']}C | restarts={restarts}")

    # 1B. AID37 Tweeter level sweep (-18, -12, -6, 0 dBFS), 4 kHz
    print("\n=== 1B. AID37 Tweeter (ch2+3, 4 kHz) Level Sweep & Cooldown ===")
    aid37_t_banks = {
        "bank19_Rdc": (140.0, 1.47, 200.0, 52.0, 50.0, 3.545947),
        "bank19_Rtot": (140.0, 1.47, 200.0, 52.0, 50.0, 3.545947 + 0.268),
    }
    results["aid37_tweeter_sweep"] = []
    for db in [-18, -12, -6, 0]:
        sig, segs = make_burst_signal(4, [2, 3], 4000.0, db, dur_s=30.0, gaps_s=(1.0, 5.0, 20.0), burst2_s=8.0)
        rows, _ = run_lsm("AID37", 4, sig, f"01_aid37_t_{db}dB")
        info = analyze_curve(f"AID37_T_{db}dB", rows, 2, 11.89, 3.545947, 0.268, aid37_t_banks)
        times = np.array([r["time_s"] for r in rows])
        gdb = np.array([r["gain_db_2"] for r in rows])
        restarts = {}
        for lbl, t0 in [("after_1s_gap", 31.15), ("after_5s_gap", 44.15), ("after_20s_gap", 72.15)]:
            idx = int(np.argmin(np.abs(times - t0)))
            restarts[lbl] = round(float(gdb[idx]), 3)
        info["cooldown_restarts_db"] = restarts
        results["aid37_tweeter_sweep"].append(info)
        print(f"  {db:+3d} dBFS: onset={info['t_onset_s']}s, end_b1={info['end_burst1_gain_db']}dB, min={info['min_gain_db']}dB, "
              f"bank19 T_onset={info['foster_fits']['bank19_Rdc']['T_at_onset_C']}C T_end={info['foster_fits']['bank19_Rdc']['T_end_b1_C']}C | restarts={restarts}")

    # 1C. AID44 Speaker level sweep (-18, -12, -6, 0 dBFS), 1 kHz
    print("\n=== 1C. AID44 Speaker (ch0+1, 1 kHz) Level Sweep & Cooldown ===")
    aid44_banks = {
        "bank18_Rdc": (38.0, 3.3, 26.0, 100.0, 50.0, 4.2),
        "bank18_Rtot": (38.0, 3.3, 26.0, 100.0, 50.0, 4.3),
    }
    results["aid44_sweep"] = []
    for db in [-18, -12, -6, 0]:
        sig, segs = make_burst_signal(2, [0, 1], 1000.0, db, dur_s=30.0, gaps_s=(1.0, 5.0, 20.0), burst2_s=8.0)
        rows, _ = run_lsm("AID44", 2, sig, f"01_aid44_{db}dB")
        info = analyze_curve(f"AID44_{db}dB", rows, 0, 7.30, 4.2, 0.1, aid44_banks)
        times = np.array([r["time_s"] for r in rows])
        gdb = np.array([r["gain_db_0"] for r in rows])
        restarts = {}
        for lbl, t0 in [("after_1s_gap", 31.15), ("after_5s_gap", 44.15), ("after_20s_gap", 72.15)]:
            idx = int(np.argmin(np.abs(times - t0)))
            restarts[lbl] = round(float(gdb[idx]), 3)
        info["cooldown_restarts_db"] = restarts
        results["aid44_sweep"].append(info)
        print(f"  {db:+3d} dBFS: onset={info['t_onset_s']}s, end_b1={info['end_burst1_gain_db']}dB, min={info['min_gain_db']}dB, "
              f"bank18 T_onset={info['foster_fits']['bank18_Rdc']['T_at_onset_C']}C T_end={info['foster_fits']['bank18_Rdc']['T_end_b1_C']}C | restarts={restarts}")

    # 1D. Frequency dependence of thermal heating (impedance Z(f) vs flat V^2/Rdc!)
    # Compare 100 Hz (near f0=521 Hz? No, f0 = sqrt(8109/0.000756)/(2pi) = 521 Hz!)
    # At f0 = 521 Hz, back-EMF impedance Z(f0) = Rdc + Bl^2/Rms = 4.21 + 0.6045/0.8043 = 4.96 ohms!
    # On AID44: f0 = sqrt(1720/0.00016)/(2pi) = 521.8 Hz, Bl^2/Rms = 0.5476/0.14 = 3.91 ohms -> Z(f0) = 8.11 ohms (2x Rdc!)
    print("\n=== 1D. Frequency Dependence (Does Thermal Model Use Z(f) Back-EMF or Flat V^2/Rdc?) ===")
    results["freq_dependence"] = {}
    for aid, nch, freqs, db in [("AID37", 4, [100.0, 521.0, 2000.0], -6), ("AID44", 2, [100.0, 522.0, 2000.0], 0)]:
        results["freq_dependence"][aid] = {}
        for fhz in freqs:
            sig, _ = make_burst_signal(nch, [0, 1], fhz, db, dur_s=20.0, gaps_s=(), burst2_s=0.0)
            rows, _ = run_lsm(aid, nch, sig, f"01_fdep_{aid}_{int(fhz)}Hz")
            times = np.array([r["time_s"] for r in rows])
            gdb = np.array([r["gain_db_0"] for r in rows])
            mpwr = np.array([r["lsm_model_pwr"] for r in rows])
            att_idx = np.where((times > 0.05) & (gdb < -0.1))[0]
            t_on = float(times[att_idx[0]]) if len(att_idx) > 0 else None
            g_end = float(np.mean(gdb[(times > 18.0) & (times < 19.8)]))
            p_early = float(np.mean(mpwr[(times > 0.1) & (times < 0.4)]))
            results["freq_dependence"][aid][f"{int(fhz)}Hz"] = {
                "t_onset_s": round(t_on, 4) if t_on else None,
                "g_end_db": round(g_end, 3),
                "p_early_w": round(p_early, 4),
            }
            print(f"  {aid} {fhz:6.1f} Hz @ {db} dBFS: onset={t_on}s, g_20s={g_end:.3f} dB, P_early={p_early:.4f} W")

    # 1E. Spectral shape of thermal attenuation (dual-tone: loud 500 Hz + quiet 2000 Hz & 8000 Hz)
    print("\n=== 1E. Spectral Shape of Thermal Attenuation (Broadband Scalar vs Frequency-Selective?) ===")
    dur = 20.0
    N = int(dur * SR)
    t = np.arange(N, dtype=np.float64) / SR
    sig = np.zeros((N, 4), dtype=np.float32)
    # Drive ch0 with -3 dBFS @ 500 Hz + -30 dBFS @ 2000 Hz + -30 dBFS @ 8000 Hz
    a500 = 10.0 ** (-3.0 / 20.0)
    a_prb = 10.0 ** (-30.0 / 20.0)
    sig[:, 0] = (a500 * np.sin(2 * np.pi * 500 * t) + a_prb * np.sin(2 * np.pi * 2000 * t) + a_prb * np.sin(2 * np.pi * 8000 * t)).astype(np.float32)
    sig[:, 1] = sig[:, 0]
    rows, out_arr = run_lsm("AID37", 4, sig, "01_spectral_thermal", keep_out=True, log_stride=16)
    # Compare FFT tone amplitudes at t=17..19s vs input
    sl = slice(int(17.0 * SR), int(19.0 * SR))
    win = np.hanning(sl.stop - sl.start)
    X_in = np.abs(np.fft.rfft(sig[sl, 0] * win))
    X_out = np.abs(np.fft.rfft(out_arr[sl, 0] * win))
    freqs_fft = np.fft.rfftfreq(sl.stop - sl.start, 1.0 / SR)
    spec_res = {}
    for fhz in [500, 2000, 8000]:
        k = int(np.argmin(np.abs(freqs_fft - fhz)))
        g_f = 20.0 * np.log10(X_out[k] / max(X_in[k], 1e-12))
        spec_res[f"{fhz}Hz"] = round(float(g_f), 4)
    results["spectral_shape_thermal"] = spec_res
    print(f"  AID37 ch0 thermal gain at t=17..19s: {spec_res}")
    os.remove(os.path.join(CAP, "01_spectral_thermal_out.f32"))

    # 1F. Channel Linking Test (drive ONLY ch0 @ -3 dBFS; quiet -40 dBFS probe on ch1, ch2, ch3)
    print("\n=== 1F. Channel Linking (LinkSlowGainsAcrossChannels & UnlinkTemperatureGains) ===")
    sig = np.zeros((int(20.0 * SR), 4), dtype=np.float32)
    t = np.arange(len(sig), dtype=np.float64) / SR
    sig[:, 0] = (0.707 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    for c in [1, 2, 3]:
        sig[:, c] = (0.01 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    results["linking"] = {}
    for mode, extra in [
        ("default_Link1_Unlink0", ["1048586=1", "1048595=0"]),
        ("Link0_Unlink0", ["1048586=0", "1048595=0"]),
        ("Link1_Unlink1", ["1048586=1", "1048595=1"]),
        ("Link0_Unlink1", ["1048586=0", "1048595=1"]),
    ]:
        rows, _ = run_lsm("AID37", 4, sig, f"01_link_{mode}", extra_params=extra)
        times = np.array([r["time_s"] for r in rows])
        m = (times > 18.0) & (times < 19.5)
        gains = {f"ch{c}": round(float(np.mean([r[f"gain_db_{c}"] for r, ok in zip(rows, m) if ok])), 3) for c in range(4)}
        results["linking"][mode] = gains
        print(f"  {mode:24s}: {gains}")

    # Also test driving ONLY tweeter ch2 @ -6 dBFS with probes on ch0, ch1, ch3
    sig2 = np.zeros((int(20.0 * SR), 4), dtype=np.float32)
    sig2[:, 2] = (0.5 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32)
    for c in [0, 1, 3]:
        sig2[:, c] = (0.01 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    rows, _ = run_lsm("AID37", 4, sig2, "01_link_tweeter_drive", extra_params=["1048586=1", "1048595=0"])
    times = np.array([r["time_s"] for r in rows])
    m = (times > 18.0) & (times < 19.5)
    gains_t = {f"ch{c}": round(float(np.mean([r[f"gain_db_{c}"] for r, ok in zip(rows, m) if ok])), 3) for c in range(4)}
    results["linking"]["default_tweeter_ch2_drive"] = gains_t
    print(f"  {'default_tweeter_ch2':24s}: {gains_t}")

    out_json = os.path.join(RES, "01_open_loop_thermal.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
