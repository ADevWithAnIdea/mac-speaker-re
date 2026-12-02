#!/usr/bin/env python3
"""Experiments 2 & 3: Isolate SamplePeak, Displacement, Velocity, and Power protection on AID37 & AID44."""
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


def run_lsm(aid, nch, sig, tag, params, keep_out=True, log_stride=1):
    in_path = os.path.join(CAP, f"{tag}_in.f32")
    out_path = os.path.join(CAP, f"{tag}_out.f32")
    csv_path = os.path.join(CAP, f"{tag}.csv")
    sig.astype("<f4").tofile(in_path)
    cmd = [HOST, "-a", aid, "-c", str(nch), "-q", "off", "-K", str(log_stride), "-i", in_path, "-L", csv_path]
    if keep_out:
        cmd += ["-o", out_path]
    for p in params:
        cmd += ["-p", p]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"safety_host failed ({tag}): {r.stderr}")
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    out_arr = np.fromfile(out_path, dtype="<f4").reshape(-1, nch) if keep_out else None
    os.remove(in_path)
    if keep_out:
        os.remove(out_path)
    return rows, out_arr


def ts_disp_vel_gains(freq_hz, vfs, rdc, rpar, bl, mms_g, rms, kms):
    """Exact linear Thiele-Small peak displacement (m) and peak velocity (m/s) per 1.0 FS sine peak."""
    w = 2.0 * math.pi * freq_hz
    mms = mms_g * 1e-3
    rtot = rdc + rpar
    # H_x(jw) = (Bl / Rtot) / (Kms - w^2 Mms + j w (Rms + Bl^2 / Rtot))
    denom = complex(kms - (w ** 2) * mms, w * (rms + (bl ** 2) / rtot))
    hx = (bl / rtot) / denom
    x_per_fs = abs(hx) * vfs
    v_per_fs = abs(1j * w * hx) * vfs
    return x_per_fs, v_per_fs


def measure_tones(x_in, x_out, sl_in, delay, freqs):
    """Measure per-tone gain (dB) between x_in[sl_in] and x_out[sl_in + delay]."""
    a = x_in[sl_in]
    b = x_out[sl_in.start + delay : sl_in.stop + delay]
    n = min(len(a), len(b))
    w = np.hanning(n)
    Xa = np.abs(np.fft.rfft(a[:n] * w))
    Xb = np.abs(np.fft.rfft(b[:n] * w))
    ff = np.fft.rfftfreq(n, 1.0 / SR)
    out = {}
    for fhz in freqs:
        k = int(np.argmin(np.abs(ff - fhz)))
        out[f"{fhz}Hz"] = round(float(20.0 * np.log10(max(Xb[k], 1e-12) / max(Xa[k], 1e-12))), 3)
    return out


def measure_attack_release(x_in, x_out, delay, burst_start, burst_end, probe_freq):
    """Measure 10%-90% attack time (ms) and release time (ms) from sample-level envelope ratio."""
    # Use analytic envelope or moving RMS over 1 ms (48 samples) for attack and 5 ms (240 samples) for release
    y = x_out[delay:]
    x = x_in[: len(y)]
    # Demodulate tone envelope via quadrature I/Q LP filter (window = 1 cycle or 1 ms)
    t = np.arange(len(x), dtype=np.float64) / SR
    c = np.exp(-2j * np.pi * probe_freq * t)
    win_n = max(int(round(SR / probe_freq)), 16)
    ker = np.ones(win_n) / win_n
    env_x = np.abs(np.convolve(x * c, ker, mode="same"))
    env_y = np.abs(np.convolve(y * c, ker, mode="same"))
    g_db = 20.0 * np.log10(np.maximum(env_y, 1e-9) / np.maximum(env_x, 1e-9))

    # Steady-state gain during burst (middle third)
    mid0 = burst_start + (burst_end - burst_start) // 3
    mid1 = burst_end - (burst_end - burst_start) // 6
    g_ss = float(np.median(g_db[mid0:mid1]))

    # Attack: time from burst_start until gain drops to 90% of g_ss (if g_ss < -0.5 dB)
    atk_ms = None
    if g_ss < -0.5:
        seg = g_db[max(0, burst_start - 200) : burst_start + int(0.1 * SR)]
        i10 = np.where(seg < 0.1 * g_ss)[0]
        i90 = np.where(seg < 0.9 * g_ss)[0]
        if len(i10) > 0 and len(i90) > 0:
            atk_ms = round(float((i90[0] - i10[0]) * 1000.0 / SR), 3)

    # Release: after burst_end (on a continuous quiet probe), time from 90% to 10% of g_ss (and 1/e time constant)
    rel_90_10_ms = None
    rel_tau_ms = None
    if g_ss < -0.5 and burst_end + int(0.8 * SR) < len(g_db):
        seg = g_db[burst_end : burst_end + int(1.5 * SR)]
        # Find where gain recovers from 90% of g_ss toward 10% of g_ss
        i90 = np.where(seg > 0.9 * g_ss)[0]
        i37 = np.where(seg > 0.368 * g_ss)[0]
        i10 = np.where(seg > 0.1 * g_ss)[0]
        if len(i90) > 0 and len(i10) > 0:
            rel_90_10_ms = round(float((i10[0] - i90[0]) * 1000.0 / SR), 3)
        if len(i37) > 0:
            rel_tau_ms = round(float(i37[0] * 1000.0 / SR), 3)
    return round(g_ss, 3), atk_ms, rel_tau_ms, rel_90_10_ms


def main():
    results = {}
    DELAY = 352

    # =========================================================================
    # 2A. ISOLATED SAMPLE PEAK CONTROL (1048580 = 1)
    # =========================================================================
    print("=== 2A. Isolated Sample Peak Control (ControlSamplePeak=1) ===")
    N = int(2.5 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    sig = np.zeros((N, 4), dtype=np.float32)
    # Continuous -24 dBFS 2 kHz probe on ch0 & ch1, plus a 0.5s loud 1 kHz burst of 2.0 FS (+6 dBFS) at t=0.5..1.0s on ch0
    sig[:, 0] = (0.063 * np.sin(2 * np.pi * 2000 * t)).astype(np.float32)
    sig[:, 1] = sig[:, 0]
    sig[:, 2] = sig[:, 0]
    sig[:, 3] = sig[:, 0]
    b0, b1 = int(0.5 * SR), int(1.0 * SR)
    sig[b0:b1, 0] += (2.0 * np.sin(2 * np.pi * 1000 * t[b0:b1])).astype(np.float32)

    base_off = ["1=0", "1048579=1", "1048580=1", "1048581=0", "1048582=0", "1048583=0", "1048584=0", "1048587=0"]
    results["sample_peak"] = {}
    for label, extra in [
        ("AID37_default_peak_UseFast0", []),
        ("AID37_UseFastPeak1_Rel1ms", ["1048590=1", "1048591=1"]),
        ("AID37_AmpLim0.5", ["1058832=0.5"]),
    ]:
        _, out = run_lsm("AID37", 4, sig, f"02_pk_{label}", base_off + extra)
        pk_out = float(np.max(np.abs(out[b0 + DELAY : b1 + DELAY, 0])))
        tones_ch0 = measure_tones(sig[:, 0], out[:, 0], slice(b0 + int(0.1 * SR), b1 - int(0.05 * SR)), DELAY, [1000, 2000])
        tones_ch1 = measure_tones(sig[:, 1], out[:, 1], slice(b0 + int(0.1 * SR), b1 - int(0.05 * SR)), DELAY, [2000])
        tones_ch2 = measure_tones(sig[:, 2], out[:, 2], slice(b0 + int(0.1 * SR), b1 - int(0.05 * SR)), DELAY, [2000])
        g_ss, atk_ms, rel_tau, rel_90_10 = measure_attack_release(sig[:, 0], out[:, 0], DELAY, b0, b1, 2000.0)
        results["sample_peak"][label] = {
            "peak_out_ch0": round(pk_out, 5),
            "tones_ch0": tones_ch0,
            "tones_ch1_link": tones_ch1,
            "tones_ch2_link": tones_ch2,
            "probe_g_ss_db": g_ss,
            "atk_ms": atk_ms,
            "rel_tau_ms": rel_tau,
            "rel_90_10_ms": rel_90_10,
        }
        print(f"  {label:30s}: pk_out={pk_out:.5f} | ch0={tones_ch0} | ch1={tones_ch1} | ch2={tones_ch2} | atk={atk_ms}ms rel_tau={rel_tau}ms rel90-10={rel_90_10}ms")

    # =========================================================================
    # 2B. ISOLATED DISPLACEMENT CONTROL (1048581 = 1) — AID37 (forced) & AID44 (default!)
    # =========================================================================
    print("\n=== 2B. Isolated Displacement Control (ControlDisplacement=1) ===")
    results["displacement"] = {}
    for aid, nch, vfs, rdc, rpar, bl, mms_g, rms, kms, xmax in [
        ("AID37", 4, 11.9, 4.211228, 0.246, 0.777516, 0.756, 0.804329, 8109.35, 0.000400),
        ("AID44", 2, 7.30, 4.200000, 0.100, 0.740000, 0.160, 0.140000, 1720.00, 0.000565),
    ]:
        print(f"\n  -- {aid} (Xmax={xmax*1e3:.3f} mm) --")
        disp_off = ["1=0", "1048579=1", "1048580=0", "1048581=1", "1048582=0", "1048583=0", "1048584=0", "1048587=0"]
        results["displacement"][aid] = {"freq_sweep": [], "dualtone": None}
        # Frequency sweep at 0 dBFS (0.95 FS) on ch0
        for fhz in [50, 80, 120, 200, 500, 1000]:
            N = int(1.5 * SR)
            t = np.arange(N, dtype=np.float64) / SR
            sig = np.zeros((N, nch), dtype=np.float32)
            sig[int(0.2 * SR) : int(1.2 * SR), 0] = (0.95 * np.sin(2 * np.pi * fhz * t[int(0.2 * SR) : int(1.2 * SR)])).astype(np.float32)
            _, out = run_lsm(aid, nch, sig, f"02_disp_{aid}_{fhz}Hz", disp_off)
            sl = slice(int(0.5 * SR), int(1.1 * SR))
            g = measure_tones(sig[:, 0], out[:, 0], sl, DELAY, [fhz])[f"{fhz}Hz"]
            x_per_fs, _ = ts_disp_vel_gains(fhz, vfs, rdc, rpar, bl, mms_g, rms, kms)
            x_pred_ratio = 0.95 * x_per_fs / xmax
            g_pred_db = -20.0 * math.log10(x_pred_ratio) if x_pred_ratio > 1.0 else 0.0
            row = {
                "freq_hz": fhz,
                "x_pred_mm": round(0.95 * x_per_fs * 1e3, 4),
                "x_ratio": round(x_pred_ratio, 3),
                "pred_gain_db": round(g_pred_db, 3),
                "lsm_gain_db": g,
            }
            results["displacement"][aid]["freq_sweep"].append(row)
            print(f"    {fhz:4d} Hz @ 0.95 FS: x_pred={row['x_pred_mm']:.3f}mm (ratio={row['x_ratio']:.2f}x) -> pred={row['pred_gain_db']:+6.2f} dB | LSM={g:+6.2f} dB")

        # Dual-tone spectral shape + attack/release + channel linking test!
        # Loud 80 Hz burst (0.95 FS) at t=0.5..1.3s + continuous -30 dBFS probes at 250, 500, 1000, 4000 Hz on ch0 & ch1
        N = int(2.6 * SR)
        t = np.arange(N, dtype=np.float64) / SR
        sig = np.zeros((N, nch), dtype=np.float32)
        probes = [250, 500, 1000, 4000]
        probe_sig = sum(0.02 * np.sin(2 * np.pi * pf * t) for pf in probes)
        for c in range(nch):
            sig[:, c] = probe_sig.astype(np.float32)
        b0, b1 = int(0.5 * SR), int(1.3 * SR)
        sig[b0:b1, 0] += (0.95 * np.sin(2 * np.pi * 80 * t[b0:b1])).astype(np.float32)
        _, out = run_lsm(aid, nch, sig, f"02_disp_dual_{aid}", disp_off)
        sl = slice(b0 + int(0.2 * SR), b1 - int(0.05 * SR))
        t_ch0 = measure_tones(sig[:, 0], out[:, 0], sl, DELAY, [80] + probes)
        t_ch1 = measure_tones(sig[:, 1], out[:, 1], sl, DELAY, probes)
        # Measure attack/release on 80 Hz (wait: for release, use a continuous 80 Hz -30 dBFS? Better: add -30 dBFS 80 Hz continuous!)
        sig_rel = sig.copy()
        sig_rel[:, 0] += (0.02 * np.sin(2 * np.pi * 80 * t)).astype(np.float32)
        _, out_rel = run_lsm(aid, nch, sig_rel, f"02_disp_rel_{aid}", disp_off)
        g80, atk80, rel_tau80, rel90_80 = measure_attack_release(sig_rel[:, 0], out_rel[:, 0], DELAY, b0, b1, 80.0)
        g1k, atk1k, rel_tau1k, rel90_1k = measure_attack_release(sig_rel[:, 0], out_rel[:, 0], DELAY, b0, b1, 1000.0)
        results["displacement"][aid]["dualtone"] = {
            "ch0_gains_db": t_ch0,
            "ch1_link_gains_db": t_ch1,
            "80Hz_atk_ms": atk80, "80Hz_rel_tau_ms": rel_tau80, "80Hz_rel_90_10_ms": rel90_80,
            "1kHz_g_ss_db": g1k, "1kHz_atk_ms": atk1k, "1kHz_rel_tau_ms": rel_tau1k,
        }
        print(f"    Dual-tone ch0: {t_ch0}")
        print(f"    Dual-tone ch1 (link?): {t_ch1}")
        print(f"    80Hz atk={atk80}ms rel_tau={rel_tau80}ms rel90-10={rel90_80}ms | 1kHz g_ss={g1k}dB")

    # =========================================================================
    # 2C. ISOLATED VELOCITY CONTROL (1048582 = 1) — AID37 & AID44 (default ON on both!)
    # =========================================================================
    print("\n=== 2C. Isolated Velocity Control (ControlVelocity=1) ===")
    results["velocity"] = {}
    for aid, nch, vfs, rdc, rpar, bl, mms_g, rms, kms in [
        ("AID37", 4, 11.9, 4.211228, 0.246, 0.777516, 0.756, 0.804329, 8109.35),
        ("AID44", 2, 7.30, 4.200000, 0.100, 0.740000, 0.160, 0.140000, 1720.00),
    ]:
        print(f"\n  -- {aid} --")
        vel_off = ["1=0", "1048579=1", "1048580=0", "1048581=0", "1048582=1", "1048583=0", "1048584=0", "1048587=0"]
        results["velocity"][aid] = {"freq_sweep": [], "dualtone_unmasked": None, "dualtone_masked": None}
        for fhz in [80, 150, 250, 400, 520, 750, 1200, 2500]:
            N = int(1.5 * SR)
            t = np.arange(N, dtype=np.float64) / SR
            sig = np.zeros((N, nch), dtype=np.float32)
            sig[int(0.2 * SR) : int(1.2 * SR), 0] = (0.5 * np.sin(2 * np.pi * fhz * t[int(0.2 * SR) : int(1.2 * SR)])).astype(np.float32)
            _, out = run_lsm(aid, nch, sig, f"02_vel_{aid}_{fhz}Hz", vel_off)
            sl = slice(int(0.5 * SR), int(1.1 * SR))
            g = measure_tones(sig[:, 0], out[:, 0], sl, DELAY, [fhz])[f"{fhz}Hz"]
            _, v_per_fs = ts_disp_vel_gains(fhz, vfs, rdc, rpar, bl, mms_g, rms, kms)
            v_pred = 0.5 * v_per_fs
            row = {"freq_hz": fhz, "v_pred_m_s": round(v_pred, 4), "lsm_gain_db": g}
            results["velocity"][aid]["freq_sweep"].append(row)
            print(f"    {fhz:4d} Hz @ -6 dBFS: v_pred={v_pred:.4f} m/s | LSM={g:+6.2f} dB")

        # Dual-tone spectral shape + HF masking test!
        # Loud 500 Hz burst (0.5 FS = -6 dBFS) at t=0.5..1.5s + quiet probes at 100, 250, 500, 900, 1500, 4000 Hz
        # Compare WITHOUT vs WITH 10 kHz masking tone (-20 dBFS and -6 dBFS)!
        N = int(3.0 * SR)
        t = np.arange(N, dtype=np.float64) / SR
        probes = [100, 250, 500, 900, 1500, 4000]
        b0, b1 = int(0.5 * SR), int(1.5 * SR)
        for mask_lbl, mask_amp in [("unmasked", 0.0), ("mask_10kHz_m20dB", 0.1), ("mask_10kHz_m6dB", 0.5)]:
            sig = np.zeros((N, nch), dtype=np.float32)
            p_sig = sum(0.01 * np.sin(2 * np.pi * pf * t) for pf in probes)
            for c in range(nch):
                sig[:, c] = p_sig.astype(np.float32)
            sig[b0:b1, 0] += (0.5 * np.sin(2 * np.pi * 500 * t[b0:b1])).astype(np.float32)
            if mask_amp > 0:
                sig[b0:b1, 0] += (mask_amp * np.sin(2 * np.pi * 10000 * t[b0:b1])).astype(np.float32)
            _, out = run_lsm(aid, nch, sig, f"02_vel_dual_{aid}_{mask_lbl}", vel_off)
            sl = slice(b0 + int(0.25 * SR), b1 - int(0.05 * SR))
            t_ch0 = measure_tones(sig[:, 0], out[:, 0], sl, DELAY, probes)
            t_ch1 = measure_tones(sig[:, 1], out[:, 1], sl, DELAY, [500, 1500])
            g500, atk500, rel_tau500, rel90_500 = measure_attack_release(sig[:, 0], out[:, 0], DELAY, b0, b1, 500.0)
            info = {"ch0_gains_db": t_ch0, "ch1_link": t_ch1, "atk_ms": atk500, "rel_tau_ms": rel_tau500, "rel_90_10_ms": rel90_500}
            results["velocity"][aid][f"dualtone_{mask_lbl}"] = info
            print(f"    {mask_lbl:18s}: ch0={t_ch0} | ch1={t_ch1} | atk={atk500}ms rel_tau={rel_tau500}ms rel90-10={rel90_500}ms")

    # =========================================================================
    # 3. ISOLATED POWER-RAIL / DROOP LIMITING (1048583 = 1) — AID44 (default ON!) & AID37 (forced)
    # =========================================================================
    print("\n=== 3. Isolated Power-Rail / Droop Limiting (ControlPower=1) ===")
    results["power"] = {}
    for aid, nch, dbs in [("AID44", 2, [-12, -6, -3, 0]), ("AID37", 4, [-12, -6, 0])]:
        print(f"\n  -- {aid} --")
        pwr_only = ["1=0", "1048579=1", "1048580=0", "1048581=0", "1048582=0", "1048583=1", "1048584=0", "1048587=0"]
        results["power"][aid] = []
        for db in dbs:
            dur = 70.0
            N = int(dur * SR)
            t = np.arange(N, dtype=np.float64) / SR
            sig = np.zeros((N, nch), dtype=np.float32)
            amp = 10.0 ** (db / 20.0)
            # Drive ch0+ch1 at 1 kHz (2 channels = stereo load on shared power rail)
            sig[:, 0] = (amp * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
            sig[:, 1] = sig[:, 0]
            rows, _ = run_lsm(aid, nch, sig, f"03_pwr_{aid}_{db}dB", pwr_only, keep_out=False, log_stride=16)
            times = np.array([r["time_s"] for r in rows])
            gdb = np.array([r["gain_db_0"] for r in rows])
            mpwr = np.array([r["lsm_model_pwr"] for r in rows])
            apwr = np.array([r["lsm_amp_in_pwr"] for r in rows])
            att = np.where((times > 0.05) & (gdb < -0.1))[0]
            t_on = float(times[att[0]]) if len(att) > 0 else None
            samples = {}
            for ts in [0.5, 1.0, 2.0, 5.0, 15.0, 30.0, 65.0]:
                idx = int(np.argmin(np.abs(times - ts)))
                samples[f"{ts}s"] = {"g_db": round(float(gdb[idx]), 3), "mpwr_w": round(float(mpwr[idx]), 3), "apwr_w": round(float(apwr[idx]), 3)}
            row = {"db_fs": db, "t_onset_s": round(t_on, 3) if t_on else None, "min_g_db": round(float(np.min(gdb[times > 0.05])), 3), "samples": samples}
            results["power"][aid].append(row)
            print(f"    {db:+3d} dBFS: onset={row['t_onset_s']}s min={row['min_g_db']}dB | "
                  f"1s:({samples['1.0s']['g_db']}dB, P={samples['1.0s']['mpwr_w']}W) | "
                  f"5s:({samples['5.0s']['g_db']}dB, P={samples['5.0s']['mpwr_w']}W) | "
                  f"65s:({samples['65.0s']['g_db']}dB, P={samples['65.0s']['mpwr_w']}W)")

    out_json = os.path.join(RES, "02_mechanical_and_power.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
