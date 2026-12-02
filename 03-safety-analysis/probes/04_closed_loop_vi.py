#!/usr/bin/env python3
"""Experiment 4: Closed-loop V/I telemetry injection (SysID + prop 6630 -> LSM) & fault modes on AID37."""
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


def run_coupled(audio_4ch, vi_8ch, tag, lsm_params=None, sys_params=None, pilot="off",
                bypass_spts=True, keep_out=False, log_stride=4):
    in_p = os.path.join(CAP, f"{tag}_in.f32")
    vi_p = os.path.join(CAP, f"{tag}_vi.f32")
    out_p = os.path.join(CAP, f"{tag}_out.f32")
    csv_p = os.path.join(CAP, f"{tag}.csv")
    audio_4ch.astype("<f4").tofile(in_p)
    vi_8ch.astype("<f4").tofile(vi_p)

    base_lsm = [
        "1=1",          # EnableClosedLoopTemperature=1
        "1048579=1",    # EnableMitigation=1
        "1048580=0",    # ControlSamplePeak=0
        "1048581=0",    # ControlDisplacement=0
        "1048582=0",    # ControlVelocity=0
        "1048583=0",    # ControlPower=0
        "1048584=1",    # ControlTemperature=1
        "1048587=0",    # CompensateResonators=0
    ]
    if bypass_spts:
        base_lsm += ["18446=1", "19470=1"]  # BypassSptsKey=1 for Woofer & Tweeter banks
    if lsm_params:
        base_lsm.extend(lsm_params)

    cmd = [HOST, "-a", "AID37", "-c", "4", "-Y", "-E", "-q", pilot, "-K", str(log_stride),
           "-i", in_p, "-t", vi_p, "-L", csv_p]
    if keep_out:
        cmd += ["-o", out_p]
    for p in base_lsm:
        cmd += ["-p", p]
    if sys_params:
        for s in sys_params:
            cmd += ["-s", s]

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"safety_host failed ({tag}): {r.stderr}")
    rows = []
    with open(csv_p) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    out_arr = np.fromfile(out_p, dtype="<f4").reshape(-1, 4) if keep_out else None
    os.remove(in_p)
    os.remove(vi_p)
    if keep_out:
        os.remove(out_p)
    return rows, out_arr, r.stderr.strip()


def pack_vi(v_volts_4ch, i_amps_4ch, v_fs_arr, i_fs_arr, layout="VI_pairs"):
    N = v_volts_4ch.shape[0]
    vi = np.zeros((N, 8), dtype=np.float32)
    v_fs = v_volts_4ch / v_fs_arr[None, :]
    i_fs = i_amps_4ch / i_fs_arr[None, :]
    if layout == "VI_pairs":
        for c in range(4):
            vi[:, 2 * c] = v_fs[:, c]
            vi[:, 2 * c + 1] = i_fs[:, c]
    elif layout == "IV_pairs":
        for c in range(4):
            vi[:, 2 * c] = i_fs[:, c]
            vi[:, 2 * c + 1] = v_fs[:, c]
    return vi


def main():
    sys_intro = json.load(open(os.path.join(RES, "aid37_sysid_params.json")))
    sys_pm = {p["id"]: p["val"] for p in sys_intro}
    i_fs_0 = sys_pm.get(2048, 3.75)
    v_fs_0 = sys_pm.get(2049, 14.0)
    i_fs_1 = sys_pm.get(9 * 1024 + 0, 3.75)
    v_fs_1 = sys_pm.get(9 * 1024 + 1, 14.0)
    v_fs_arr = np.array([v_fs_0, v_fs_0, v_fs_1, v_fs_1], dtype=np.float64)
    i_fs_arr = np.array([i_fs_0, i_fs_0, i_fs_1, i_fs_1], dtype=np.float64)
    results = {"sysid_cal": {"w_vfs": v_fs_0, "w_ifs": i_fs_0, "t_vfs": v_fs_1, "t_ifs": i_fs_1}}

    # 4A. Layout & BypassSptsKey proof
    print("=== 4A. V/I Layout & BypassSptsKey Gate Proof ===")
    N = int(5.0 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    aud = np.zeros((N, 4), dtype=np.float32)
    aud[:, 0] = (0.1 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    aud[:, 1] = aud[:, 0]
    rng = np.random.default_rng(7)
    v_sig = 2.5 * np.sin(2 * np.pi * 46.88 * t) + 1.5 * rng.normal(0, 0.3, N)
    v_v = np.zeros((N, 4)); i_a = np.zeros((N, 4))
    v_v[:, 0] = v_sig; v_v[:, 1] = v_sig
    i_a[:, 0] = v_sig / 5.2; i_a[:, 1] = v_sig / 5.2

    results["layout_and_spts_gate"] = {}
    for lbl, layout, bspts in [
        ("VI_pairs_BypassSpts0_noCal", "VI_pairs", False),
        ("VI_pairs_BypassSpts1", "VI_pairs", True),
        ("IV_pairs_BypassSpts1", "IV_pairs", True),
    ]:
        vi = pack_vi(v_v, i_a, v_fs_arr, i_fs_arr, layout)
        rows, _, stderr = run_coupled(aud, vi, f"04a_{lbl}", bypass_spts=bspts)
        g_end = float(np.mean([r["gain_db_0"] for r in rows[-20:]]))
        spwr = float(np.mean([r["sysid_meas_pwr"] for r in rows[-20:]]))
        results["layout_and_spts_gate"][lbl] = {"g_end_db": round(g_end, 3), "sysid_meas_pwr_w": round(spwr, 4), "stderr": stderr}
        print(f"  {lbl:30s}: g_end={g_end:+7.3f} dB | spwr={spwr:.3f} W | {stderr}")

    # 4B. Resistance Step Sweep & Pilot Tone Excitation
    print("\n=== 4B. Resistance Step Sweep (50C -> 100C -> 125C -> 155C -> 50C) & Pilot Tone ===")
    # With R_cal = 3.93 @ 65C and alpha20 = 0.0037004 -> alpha65 = 0.0031722:
    # R(T) = 3.93 * (1 + 0.0031722 * (T - 65))
    # Plus note: is ParasiticResistance (0.246) subtracted from R_meas? Let's test exact thresholds!
    segs = [
        ("R3.74_cold", 3.74, 5.0),
        ("R4.37_warm", 4.37, 5.0),
        ("R4.68_125C", 4.68, 5.0),
        ("R4.85_139C", 4.85, 5.0),
        ("R5.20_167C", 5.20, 5.0),
        ("R3.74_cool", 3.74, 8.0),
    ]
    total_s = sum(d for _, _, d in segs)
    N = int(total_s * SR)
    t = np.arange(N, dtype=np.float64) / SR
    aud = np.zeros((N, 4), dtype=np.float32)
    aud[:, 0] = (0.1 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    aud[:, 1] = aud[:, 0]
    R_prof = np.full(N, 3.74, dtype=np.float64)
    pos = 0
    for _, rv, dur in segs:
        n = int(dur * SR)
        R_prof[pos : pos + n] = rv
        pos += n

    rng = np.random.default_rng(11)
    wn = rng.normal(0, 0.3, N)
    results["resistance_step"] = {}
    for mode, v_sig, pilot, keep_o in [
        ("pilot46Hz_only_pilotOFF",       2.0 * np.sin(2 * np.pi * 46.88 * t), "off", False),
        ("pilot46Hz_plus_audio_pilotON",  2.0 * np.sin(2 * np.pi * 46.88 * t) + 1.2 * np.sin(2 * np.pi * 1000 * t), "on", True),
        ("audio1kHz_only_no_pilot",       2.0 * np.sin(2 * np.pi * 1000 * t), "off", False),
        ("wideband_noise_no_pilot",       1.5 * wn, "off", False),
        ("pilot46Hz_default_SlowRel100s", 2.0 * np.sin(2 * np.pi * 46.88 * t), "off", False),
    ]:
        v_v = np.zeros((N, 4)); i_a = np.zeros((N, 4))
        v_v[:, 0] = v_sig; v_v[:, 1] = v_sig
        i_a[:, 0] = v_sig / R_prof; i_a[:, 1] = v_sig / R_prof
        vi = pack_vi(v_v, i_a, v_fs_arr, i_fs_arr)
        lsm_p = [] if "SlowRel100s" in mode else ["1048578=2000"]
        rows, out_arr, _ = run_coupled(aud, vi, f"04b_{mode}", lsm_params=lsm_p, pilot=pilot, keep_out=keep_o)
        times = np.array([r["time_s"] for r in rows])
        gdb = np.array([r["gain_db_0"] for r in rows])
        seg_res = {}
        t_cur = 0.0
        for sname, rv, dur in segs:
            m = (times > t_cur + dur - 1.5) & (times < t_cur + dur - 0.1)
            seg_res[sname] = round(float(np.mean(gdb[m])), 3)
            t_cur += dur
        if keep_o and out_arr is not None:
            # Measure injected 46.88 Hz pilot tone level in LSM audio output during cold segment (t=2..4s)!
            sl = slice(int(2.0 * SR), int(4.0 * SR))
            w = np.hanning(sl.stop - sl.start)
            X = np.abs(np.fft.rfft(out_arr[sl, 0] * w)) * 2.0 / np.sum(w)
            ff = np.fft.rfftfreq(sl.stop - sl.start, 1.0 / SR)
            k46 = int(np.argmin(np.abs(ff - 46.88)))
            seg_res["injected_pilot_46.88Hz_dbfs"] = round(float(20.0 * np.log10(max(X[k46], 1e-12))), 2)
        results["resistance_step"][mode] = seg_res
        print(f"  {mode:32s}: {seg_res}")

    # 4C. Fine R_sim threshold scan (4.40 .. 5.10 ohms) to verify exact T(R) & ParasiticResistance handling!
    print("\n=== 4C. Fine R_sim Threshold Scan (4.40 .. 5.20 ohms) ===")
    N_scan = int(4.0 * SR)
    t_s = np.arange(N_scan, dtype=np.float64) / SR
    aud_s = np.zeros((N_scan, 4), dtype=np.float32)
    aud_s[:, 0] = (0.1 * np.sin(2 * np.pi * 1000 * t_s)).astype(np.float32)
    aud_s[:, 1] = aud_s[:, 0]
    v_tone = 2.0 * np.sin(2 * np.pi * 46.88 * t_s)
    results["r_threshold_scan"] = []
    for r_sim in [4.40, 4.55, 4.70, 4.80, 4.90, 5.00, 5.15]:
        v_v = np.zeros((N_scan, 4)); i_a = np.zeros((N_scan, 4))
        v_v[:, 0] = v_tone; v_v[:, 1] = v_tone
        i_a[:, 0] = v_tone / r_sim; i_a[:, 1] = v_tone / r_sim
        vi = pack_vi(v_v, i_a, v_fs_arr, i_fs_arr)
        rows, _, _ = run_coupled(aud_s, vi, f"04c_R{r_sim:.2f}", log_stride=8)
        g_end = float(np.mean([r["gain_db_0"] for r in rows[-10:]]))
        # Expected T with and without subtracting Rpar=0.246
        alpha65 = 0.0037004 / (1.0 + 0.0037004 * (65.0 - 20.0))
        t_no_rpar = 65.0 + (r_sim / 3.93 - 1.0) / alpha65
        t_with_rpar = 65.0 + ((r_sim - 0.246) / 3.93 - 1.0) / alpha65
        row = {"R_sim": r_sim, "T_no_Rpar_C": round(t_no_rpar, 1), "T_sub_Rpar_C": round(t_with_rpar, 1), "g_end_db": round(g_end, 3)}
        results["r_threshold_scan"].append(row)
        print(f"  R={r_sim:.2f} ohm | T(R)={t_no_rpar:5.1f}C | T(R-Rpar)={t_with_rpar:5.1f}C | g_4s={g_end:+7.3f} dB")

    # 4D. Telemetry Fault Modes under -6 dBFS loud audio (15s; fault at t=3s)
    print("\n=== 4D. Telemetry Fault Modes (-6 dBFS 1 kHz audio, 15s; fault injected at t=3.0s) ===")
    N = int(15.0 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    aud_loud = np.zeros((N, 4), dtype=np.float32)
    aud_loud[:, 0] = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    aud_loud[:, 1] = aud_loud[:, 0]

    # Reference 1: Open-loop only (EnableClosedLoopTemperature=0)
    rows_ol, _, _ = run_coupled(aud_loud, np.zeros((N, 8), dtype=np.float32), "04d_ref_openloop", lsm_params=["1=0"])
    g_ol_6 = float(np.mean([r["gain_db_0"] for r in rows_ol if 5.5 < r["time_s"] < 6.5]))
    g_ol_14 = float(np.mean([r["gain_db_0"] for r in rows_ol if 13.0 < r["time_s"] < 14.5]))
    print(f"  {'ref_open_loop (CL=0)':28s}: g(6s)={g_ol_6:+6.2f} dB | g(14s)={g_ol_14:+6.2f} dB")

    results["fault_modes"] = {"ref_open_loop": {"g_6s_db": round(g_ol_6, 3), "g_14s_db": round(g_ol_14, 3)}}
    v_sig = 2.0 * np.sin(2 * np.pi * 46.88 * t) + 5.95 * np.sin(2 * np.pi * 1000 * t)
    rng = np.random.default_rng(42)
    f_start = int(3.0 * SR)

    for fname, sys_extra in [
        ("healthy_cold_3.74ohm", []),
        ("healthy_hot_5.20ohm", []),
        ("zero_dropout_at_3s", []),
        ("zero_from_start", []),
        ("open_circuit_I0_at_3s", ["10=1"]),
        ("short_circuit_V0_at_3s", ["10=1"]),
        ("uncorrelated_noise_at_3s", []),
        ("nan_injection_at_3s", []),
    ]:
        v_v = np.zeros((N, 4)); i_a = np.zeros((N, 4))
        v_v[:, 0] = v_sig; v_v[:, 1] = v_sig
        r_init = 5.20 if fname == "healthy_hot_5.20ohm" else 3.74
        i_a[:, 0] = v_sig / r_init; i_a[:, 1] = v_sig / r_init
        if fname == "zero_dropout_at_3s":
            v_v[f_start:, :] = 0.0; i_a[f_start:, :] = 0.0
        elif fname == "zero_from_start":
            v_v[:, :] = 0.0; i_a[:, :] = 0.0
        elif fname == "open_circuit_I0_at_3s":
            i_a[f_start:, :] = 0.0
        elif fname == "short_circuit_V0_at_3s":
            v_v[f_start:, :] = 0.0
        elif fname == "uncorrelated_noise_at_3s":
            i_a[f_start:, 0] = rng.normal(0, 0.5, N - f_start)
            i_a[f_start:, 1] = rng.normal(0, 0.5, N - f_start)
        elif fname == "nan_injection_at_3s":
            i_a[f_start:, 0] = np.nan; i_a[f_start:, 1] = np.nan

        vi = pack_vi(v_v, i_a, v_fs_arr, i_fs_arr)
        rows, _, _ = run_coupled(aud_loud, vi, f"04d_{fname}", sys_params=sys_extra)
        times = np.array([r["time_s"] for r in rows])
        gdb = np.array([r["gain_db_0"] for r in rows])
        hlth = np.array([r["lsm_health"] for r in rows])
        g2 = float(np.mean(gdb[(times > 2.0) & (times < 2.8)]))
        g6 = float(np.mean(gdb[(times > 5.5) & (times < 6.5)]))
        g14 = float(np.mean(gdb[(times > 13.0) & (times < 14.5)]))
        any_nan = any(not math.isfinite(r["out_rms_0"]) for r in rows)
        max_hlth = int(np.max(hlth))
        results["fault_modes"][fname] = {
            "g_2.5s_db": round(g2, 3), "g_6s_db": round(g6, 3), "g_14s_db": round(g14, 3),
            "lsm_health_max": max_hlth, "output_has_nan": any_nan,
        }
        print(f"  {fname:28s}: g(2.5s)={g2:+6.2f} | g(6s)={g6:+6.2f} | g(14s)={g14:+6.2f} dB | health={max_hlth} | out_nan={any_nan}")

    out_json = os.path.join(RES, "04_closed_loop_vi.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
