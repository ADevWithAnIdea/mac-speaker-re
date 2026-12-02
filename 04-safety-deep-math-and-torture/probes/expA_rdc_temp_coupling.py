#!/usr/bin/env python3
"""Experiment A: High-Temperature Resistance R_dc(T) Coupling & Nonlinear TS Check."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expA_rdc_temp_coupling.json"
SR = 48000

PID_MODEL_UPDATES = 0
PID_ENABLE_CL = 1
PID_CTRL_PEAK = 1048580
PID_CTRL_DISP = 1048581
PID_CTRL_VEL = 1048582
PID_CTRL_PWR = 1048583
PID_CTRL_TEMP = 1048584
PID_COMP_RES = 1048587
PID_SLOW_REL = 1048578
PID_USE_GEN_RDC_B15 = 15360
PID_RDC_B15 = 15361
PID_BYPASS_SPTS_B18 = 18446
PID_BYPASS_SPTS_B19 = 19470
PID_ALPHA20_B18 = 18440
PID_ALPHA35_B18 = 18441
PID_ALPHA20_B19 = 19464
PID_ALPHA35_B19 = 19465

def ch_pid(ch, lo):
    return ((1034 + ch) << 10) + lo

LO_THARD = 3
LO_TSOFT = 4
LO_MAX_VEL_ATT = 22
LO_MAX_TEMP_ATT = 25


def run_lsm(aid, nch, x_in, lsm_params=None, sys_params=None, vi_in=None, relay_each=False, want_out=False):
    with tempfile.TemporaryDirectory(prefix="expA_") as td:
        in_p = os.path.join(td, "in.f32")
        csv_p = os.path.join(td, "log.csv")
        out_p = os.path.join(td, "out.f32") if want_out else None
        np.asarray(x_in, dtype=np.float32).tofile(in_p)
        cmd = [HOST, "-a", aid, "-c", str(nch), "-i", in_p, "-L", csv_p, "-q", "off"]
        if out_p:
            cmd += ["-o", out_p]
        if vi_in is not None:
            vi_p = os.path.join(td, "vi.f32")
            np.asarray(vi_in, dtype=np.float32).tofile(vi_p)
            cmd += ["-Y", "-t", vi_p]
            if relay_each:
                cmd += ["-E"]
        for k, v in (lsm_params or {}).items():
            cmd += ["-p", f"{k}={v}"]
        for k, v in (sys_params or {}).items():
            cmd += ["-s", f"{k}={v}"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rows = []
        with open(csv_p) as f:
            hdr = f.readline().strip().split(",")
            for line in f:
                vals = line.strip().split(",")
                if len(vals) != len(hdr):
                    continue
                rows.append({hdr[i]: float(vals[i]) for i in range(len(hdr))})
        y_out = None
        if out_p:
            y_out = np.fromfile(out_p, dtype=np.float32).reshape(-1, nch)
        return rows, y_out, proc.stderr.strip()


def tone_gain_and_thd(x_in, y_out, freq_hz, skip_s=0.35, dur_s=0.5):
    lat = 352
    n0 = int(skip_s * SR)
    N = int(dur_s * SR)
    xi = x_in[n0:n0 + N].astype(np.float64)
    yo = y_out[n0 + lat:n0 + lat + N].astype(np.float64)
    w = np.hanning(N)
    w_sum = np.sum(w) / 2.0
    t = np.arange(N) / SR
    def dft_amp(sig, f):
        c = np.sum(sig * w * np.exp(-2j * np.pi * f * t)) / w_sum
        return float(np.abs(c))
    a_in = dft_amp(xi, freq_hz)
    a_o1 = dft_amp(yo, freq_hz)
    a_o2 = dft_amp(yo, 2 * freq_hz) if 2 * freq_hz < SR / 2 else 0.0
    a_o3 = dft_amp(yo, 3 * freq_hz) if 3 * freq_hz < SR / 2 else 0.0
    gdb = 20.0 * math.log10(max(a_o1, 1e-12) / max(a_in, 1e-12))
    hd2 = 20.0 * math.log10(max(a_o2, 1e-12) / max(a_o1, 1e-12))
    hd3 = 20.0 * math.log10(max(a_o3, 1e-12) / max(a_o1, 1e-12))
    return {"in_amp": a_in, "out_amp": a_o1, "gain_db": gdb, "hd2_dbc": hd2, "hd3_dbc": hd3}


def make_vi_pilot(n_frames, nch, ch_active, r_ohms, v_peak_v=2.5, f_pilot=46.88):
    vi = np.zeros((n_frames, nch * 2), dtype=np.float32)
    t = np.arange(n_frames, dtype=np.float64) / SR
    v_fs = 14.0
    i_fs = 3.75
    v_wave = v_peak_v * np.sin(2 * np.pi * f_pilot * t)
    i_wave = v_wave / r_ohms
    for c in ch_active:
        vi[:, 2 * c] = (v_wave / v_fs).astype(np.float32)
        vi[:, 2 * c + 1] = (i_wave / i_fs).astype(np.float32)
    return vi


def base_isolate(ctrl_temp=0, ctrl_disp=0, ctrl_vel=0, ctrl_peak=0, ctrl_pwr=0, comp_res=0, enable_cl=0):
    return {
        PID_ENABLE_CL: enable_cl,
        PID_CTRL_PEAK: ctrl_peak,
        PID_CTRL_DISP: ctrl_disp,
        PID_CTRL_VEL: ctrl_vel,
        PID_CTRL_PWR: ctrl_pwr,
        PID_CTRL_TEMP: ctrl_temp,
        PID_COMP_RES: comp_res,
    }


def main():
    res = {"A1_thermal_power_feedback": {}, "A2_electromechanical_coupling": {}, "A3_nonlinear_ts": {}}

    # =========================================================================
    # A1.1: Open-loop self-heating power feedback (constant voltage, MaxTempAtt=0)
    # =========================================================================
    print("=== A1.1: Open-loop ModeledAmplifierPower & AmpInputPower vs heating (MaxTempAtten=0) ===")
    dur = 30.0
    N = int(dur * SR)
    t = np.arange(N) / SR

    for label, aid, nch, ch, amp_db, freq in [
        ("AID37_woofer_1kHz_m6dB", "AID37", 4, 0, -6.0, 1000.0),
        ("AID37_tweeter_4kHz_m12dB", "AID37", 4, 2, -12.0, 4000.0),
        ("AID44_spkr_1kHz_0dB", "AID44", 2, 0, 0.0, 1000.0),
        ("AID44_spkr_522Hz_0dB", "AID44", 2, 0, 0.0, 522.0),
    ]:
        x = np.zeros((N, nch), dtype=np.float32)
        amp = 10.0 ** (amp_db / 20.0)
        x[:, ch] = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        params = base_isolate(ctrl_temp=1)
        params[ch_pid(ch, LO_MAX_TEMP_ATT)] = 0.0
        rows, _, stderr = run_lsm(aid, nch, x, params)
        pts = {}
        for ts in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 29.5]:
            r = min(rows, key=lambda rr: abs(rr["time_s"] - ts))
            pts[f"t={ts}s"] = {
                "model_pwr_w": round(r["lsm_model_pwr"], 5),
                "amp_in_pwr_w": round(r["lsm_amp_in_pwr"], 5),
                "gain_db": round(r[f"gain_db_{ch}"], 4),
            }
        print(f"  {label:28s}: g(29.5s)={pts['t=29.5s']['gain_db']:+.4f}dB | P_mod: 0.5s={pts['t=0.5s']['model_pwr_w']:.4f} 2s={pts['t=2.0s']['model_pwr_w']:.4f} 10s={pts['t=10.0s']['model_pwr_w']:.4f} 29.5s={pts['t=29.5s']['model_pwr_w']:.4f} | P_amp: 0.5s={pts['t=0.5s']['amp_in_pwr_w']:.4f} 29.5s={pts['t=29.5s']['amp_in_pwr_w']:.4f}")
        res["A1_thermal_power_feedback"][f"open_loop_constV_{label}"] = pts

    # =========================================================================
    # A1.2: Open-loop alpha sweep (valid range [0.0001, 0.01]) under active thermal reg
    # =========================================================================
    print("\n=== A1.2: Open-loop alpha sweep [0.0001, default, 0.0099] under active thermal regulation ===")
    alpha_sweep = {}
    for label, aid, nch, ch, amp_db, freq, a20, a35 in [
        ("AID37_w_alpha_0p0001", "AID37", 4, 0, -6.0, 1000.0, 0.0001, 0.0001),
        ("AID37_w_alpha_def",    "AID37", 4, 0, -6.0, 1000.0, None,   None),
        ("AID37_w_alpha_0p0099", "AID37", 4, 0, -6.0, 1000.0, 0.0099, 0.0099),
        ("AID37_t_alpha_0p0001", "AID37", 4, 2, -12.0, 4000.0, 0.0001, 0.0001),
        ("AID37_t_alpha_def",    "AID37", 4, 2, -12.0, 4000.0, None,   None),
        ("AID37_t_alpha_0p0099", "AID37", 4, 2, -12.0, 4000.0, 0.0099, 0.0099),
        ("AID44_alpha_0p0001",   "AID44", 2, 0, 0.0,  1000.0, 0.0001, 0.0001),
        ("AID44_alpha_def",      "AID44", 2, 0, 0.0,  1000.0, None,   None),
        ("AID44_alpha_0p0099",   "AID44", 2, 0, 0.0,  1000.0, 0.0099, 0.0099),
    ]:
        x = np.zeros((N, nch), dtype=np.float32)
        x[:, ch] = ((10.0 ** (amp_db / 20.0)) * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        params = base_isolate(ctrl_temp=1)
        if a20 is not None:
            p20 = PID_ALPHA20_B18 if ch == 0 else PID_ALPHA20_B19
            p35 = PID_ALPHA35_B18 if ch == 0 else PID_ALPHA35_B19
            params[p20] = a20
            params[p35] = a35
        rows, _, stderr = run_lsm(aid, nch, x, params)
        # Skip initial 352-sample latency ramp (> 0.1s)
        onset_t = next((r["time_s"] for r in rows if r["time_s"] > 0.15 and r[f"gain_db_{ch}"] < -0.10), None)
        r_early = min(rows, key=lambda rr: abs(rr["time_s"] - 0.5))
        r_10 = min(rows, key=lambda rr: abs(rr["time_s"] - 10.0))
        r_end = min(rows, key=lambda rr: abs(rr["time_s"] - 29.5))
        print(f"  {label:22s}: onset={onset_t}  g(10s)={r_10[f'gain_db_{ch}']:+7.3f}dB  g(29.5s)={r_end[f'gain_db_{ch}']:+7.3f}dB  P_mod(29.5s)={r_end['lsm_model_pwr']:.4f}W")
        alpha_sweep[label] = {
            "onset_s": onset_t,
            "g_10s": round(r_10[f"gain_db_{ch}"], 4),
            "g_29p5s": round(r_end[f"gain_db_{ch}"], 4),
            "p_0p5s": round(r_early["lsm_model_pwr"], 5),
            "p_29p5s": round(r_end["lsm_model_pwr"], 5),
            "stderr": stderr,
        }
    res["A1_thermal_power_feedback"]["alpha_sweep"] = alpha_sweep

    # =========================================================================
    # A1.3: Closed-loop SysID R_meas = 3.93 vs 4.55 vs 5.10 ohm on AID37 (-E!)
    # =========================================================================
    print("\n=== A1.3: Closed-loop SysID R_meas=3.93 vs 4.55 vs 5.10 ohm -> ModeledAmplifierPower ===")
    dur_cl = 12.0
    N_cl = int(dur_cl * SR)
    t_cl = np.arange(N_cl) / SR
    x_cl = np.zeros((N_cl, 4), dtype=np.float32)
    x_cl[:, 0] = (0.25 * np.sin(2 * np.pi * 1000.0 * t_cl)).astype(np.float32)  # -12 dBFS constant
    cl_pwr = {}
    for use_gen in [1, 0]:
        for r_ohm in [3.93, 4.55, 5.10]:
            vi = make_vi_pilot(N_cl, 4, [0], r_ohm, v_peak_v=2.5)
            params = base_isolate(ctrl_temp=1, enable_cl=1)
            params[PID_MODEL_UPDATES] = 1
            params[PID_USE_GEN_RDC_B15] = use_gen
            params[PID_BYPASS_SPTS_B18] = 1
            params[PID_BYPASS_SPTS_B19] = 1
            params[ch_pid(0, LO_MAX_TEMP_ATT)] = 0.0  # hold gain at 0 dB while observing P_model!
            rows, _, stderr = run_lsm("AID37", 4, x_cl, params, vi_in=vi, relay_each=True)
            r1 = min(rows, key=lambda rr: abs(rr["time_s"] - 1.0))
            r10 = min(rows, key=lambda rr: abs(rr["time_s"] - 10.5))
            key = f"useGen={use_gen}_R={r_ohm:.2f}"
            print(f"  {key:24s}: P_lsm(1s)={r1['lsm_model_pwr']:.4f}W -> P_lsm(10.5s)={r10['lsm_model_pwr']:.4f}W  P_amp={r10['lsm_amp_in_pwr']:.4f}W  g={r10['gain_db_0']:+.3f}dB  {stderr}")
            cl_pwr[key] = {
                "p_1s": round(r1["lsm_model_pwr"], 5),
                "p_10p5s": round(r10["lsm_model_pwr"], 5),
                "amp_in_pwr_10p5s": round(r10["lsm_amp_in_pwr"], 5),
                "gain_10p5s": round(r10["gain_db_0"], 4),
                "sysid_meas_pwr": round(r10.get("sysid_meas_pwr", 0.0), 5),
                "stderr": stderr,
            }
    # Also check with MaxTempAtt=12 at R=3.93 vs 5.10 to prove SysID closed-loop IS working
    for r_ohm in [3.93, 5.10]:
        vi = make_vi_pilot(N_cl, 4, [0], r_ohm, v_peak_v=2.5)
        params = base_isolate(ctrl_temp=1, enable_cl=1)
        params[PID_BYPASS_SPTS_B18] = 1
        params[PID_BYPASS_SPTS_B19] = 1
        rows, _, stderr = run_lsm("AID37", 4, x_cl, params, vi_in=vi, relay_each=True)
        r10 = min(rows, key=lambda rr: abs(rr["time_s"] - 10.5))
        key = f"verify_CL_active_R={r_ohm:.2f}"
        print(f"  {key:24s}: g(10.5s)={r10['gain_db_0']:+7.3f}dB  P_lsm={r10['lsm_model_pwr']:.4f}W  {stderr}")
        cl_pwr[key] = {"gain_10p5s": round(r10["gain_db_0"], 4), "p_10p5s": round(r10["lsm_model_pwr"], 5), "stderr": stderr}
    res["A1_thermal_power_feedback"]["closed_loop_sysid_power"] = cl_pwr

    # =========================================================================
    # A2.1: Open-loop Cold vs Preheat-Hot (MaxTempAtt=0 so ZERO thermal gain cut!)
    # =========================================================================
    print("\n=== A2.1: Open-loop Cold vs Preheat-Hot (140 C+, MaxTempAtten=0) Mechanical Coupling ===")
    a2_ol = {}
    for mech_name, aid, nch, ch, freqs, probe_amp in [
        ("AID44_Disp", "AID44", 2, 0, [50.0, 200.0, 522.0], 0.95),
        ("AID44_Vel", "AID44", 2, 0, [250.0, 522.0, 1000.0], 0.50),
        ("AID37_Vel", "AID37", 4, 0, [250.0, 521.0, 1000.0], 0.50),
    ]:
        a2_ol[mech_name] = {}
        is_disp = "Disp" in mech_name
        for f in freqs:
            N_c = int(1.5 * SR)
            tc = np.arange(N_c) / SR
            xc = np.zeros((N_c, nch), dtype=np.float32)
            xc[:, ch] = (probe_amp * np.sin(2 * np.pi * f * tc)).astype(np.float32)
            params = base_isolate(ctrl_temp=1, ctrl_disp=1 if is_disp else 0, ctrl_vel=0 if is_disp else 1)
            params[ch_pid(ch, LO_MAX_TEMP_ATT)] = 0.0  # ZERO thermal gain, coil heats freely!
            params[ch_pid(ch, LO_MAX_VEL_ATT)] = 36.0
            _, yc, _ = run_lsm(aid, nch, xc, params, want_out=True)
            mc = tone_gain_and_thd(xc[:, ch], yc[:, ch], f, skip_s=0.5, dur_s=0.5)

            N_pre = int(25.0 * SR)
            tpre = np.arange(N_pre) / SR
            pre_amp = 0.95 if aid == "AID44" else 0.707
            xh = np.zeros((N_pre + N_c, nch), dtype=np.float32)
            xh[:N_pre, ch] = (pre_amp * np.sin(2 * np.pi * 2000.0 * tpre)).astype(np.float32)
            xh[N_pre:, ch] = xc[:, ch]
            _, yh, _ = run_lsm(aid, nch, xh, params, want_out=True)
            mh = tone_gain_and_thd(xh[N_pre:, ch], yh[N_pre:, ch], f, skip_s=0.5, dur_s=0.5)
            diff = mh["gain_db"] - mc["gain_db"]
            print(f"  {mech_name:12s} {f:6.1f}Hz: cold={mc['gain_db']:+7.3f}dB  hot={mh['gain_db']:+7.3f}dB  delta={diff:+7.4f}dB")
            a2_ol[mech_name][f"{int(f)}Hz"] = {"cold_db": round(mc["gain_db"], 4), "hot_db": round(mh["gain_db"], 4), "delta_db": round(diff, 4)}
    res["A2_electromechanical_coupling"]["open_loop_preheat"] = a2_ol

    # =========================================================================
    # A2.2: Closed-loop SysID Cold (3.93 ohm) vs Hot (5.10 ohm) on AID37 (-E!)
    # =========================================================================
    print("\n=== A2.2: Closed-loop SysID Cold (3.93 ohm) vs Hot (5.10 ohm) on AID37 (MaxTempAtten=0) ===")
    a2_cl = {}
    dur_m = 6.0
    Nm = int(dur_m * SR)
    tm = np.arange(Nm) / SR
    for use_gen in [1, 0]:
        for comp_res in [0, 1]:
            for mech, is_disp, freqs, amp in [
                ("Vel", False, [250.0, 521.0, 1000.0], 0.50),
                ("Disp", True, [100.0, 521.0], 0.95),
            ]:
                if comp_res == 1 and mech == "Disp":
                    continue
                for f in freqs:
                    xm = np.zeros((Nm, 4), dtype=np.float32)
                    n_on = int(3.5 * SR)
                    xm[n_on:, 0] = (amp * np.sin(2 * np.pi * f * tm[n_on:])).astype(np.float32)
                    outs = {}
                    for r_ohm in [3.93, 5.10]:
                        vi = make_vi_pilot(Nm, 4, [0], r_ohm, v_peak_v=2.5)
                        params = base_isolate(
                            ctrl_temp=1,
                            ctrl_disp=1 if is_disp else 0,
                            ctrl_vel=0 if is_disp else 1,
                            comp_res=comp_res,
                            enable_cl=1,
                        )
                        params[PID_MODEL_UPDATES] = 1
                        params[PID_USE_GEN_RDC_B15] = use_gen
                        params[PID_BYPASS_SPTS_B18] = 1
                        params[PID_BYPASS_SPTS_B19] = 1
                        params[ch_pid(0, LO_MAX_TEMP_ATT)] = 0.0
                        params[ch_pid(0, LO_MAX_VEL_ATT)] = 36.0
                        _, ym, _ = run_lsm("AID37", 4, xm, params, vi_in=vi, relay_each=True, want_out=True)
                        m = tone_gain_and_thd(xm[n_on:, 0], ym[n_on:, 0], f, skip_s=0.8, dur_s=1.0)
                        outs[r_ohm] = m["gain_db"]
                    delta = outs[5.10] - outs[3.93]
                    k = f"{mech}_gen{use_gen}_comp{comp_res}_{int(f)}Hz"
                    print(f"  {k:28s}: R=3.93 -> {outs[3.93]:+7.3f}dB  R=5.10 -> {outs[5.10]:+7.3f}dB  delta={delta:+7.4f}dB")
                    a2_cl[k] = {"R3p93_db": round(outs[3.93], 4), "R5p10_db": round(outs[5.10], 4), "delta_db": round(delta, 4)}
    res["A2_electromechanical_coupling"]["closed_loop_sysid"] = a2_cl

    # =========================================================================
    # A3: Nonlinear Thiele-Small Check (Amplitude Sweep -18..0 dBFS)
    # =========================================================================
    print("\n=== A3: Nonlinear Thiele-Small Check (Amplitude Sweep -18..0 dBFS) ===")
    amps_db = [-18, -15, -12, -9, -6, -3, -1, 0]
    Ns = int(1.2 * SR)
    ts = np.arange(Ns) / SR

    for label, aid, nch, ch, is_disp, freqs in [
        ("AID44_Disp", "AID44", 2, 0, True, [50.0, 80.0, 200.0, 522.0]),
        ("AID37_Vel", "AID37", 4, 0, False, [250.0, 521.0, 1000.0]),
        ("AID37_Disp_forced", "AID37", 4, 0, True, [100.0, 521.0]),
    ]:
        res["A3_nonlinear_ts"][label] = {}
        params = base_isolate(ctrl_disp=1 if is_disp else 0, ctrl_vel=0 if is_disp else 1)
        params[ch_pid(ch, LO_MAX_VEL_ATT)] = 36.0
        for f in freqs:
            sweep = []
            for adb in amps_db:
                a = 10.0 ** (adb / 20.0)
                if adb == 0:
                    a = 0.99
                xs = np.zeros((Ns, nch), dtype=np.float32)
                xs[:, ch] = (a * np.sin(2 * np.pi * f * ts)).astype(np.float32)
                _, ys, _ = run_lsm(aid, nch, xs, params, want_out=True)
                m = tone_gain_and_thd(xs[:, ch], ys[:, ch], f, skip_s=0.4, dur_s=0.5)
                out_db = 20.0 * math.log10(max(m["out_amp"], 1e-12))
                sweep.append({
                    "in_db": adb,
                    "out_db": round(out_db, 4),
                    "gain_db": round(m["gain_db"], 4),
                    "hd2_dbc": round(m["hd2_dbc"], 2),
                    "hd3_dbc": round(m["hd3_dbc"], 2),
                })
            lim_pts = [p for p in sweep if p["gain_db"] < -0.5]
            spread = (max(p["out_db"] for p in lim_pts) - min(p["out_db"] for p in lim_pts)) if len(lim_pts) >= 2 else 0.0
            max_hd3 = max((p["hd3_dbc"] for p in lim_pts), default=-120.0)
            print(f"  {label:18s} {f:6.1f}Hz: limiting_pts={len(lim_pts)}  out_db_spread={spread:.4f}dB  max_HD3={max_hd3:.1f}dBc  out_at_0dB={sweep[-1]['out_db']:.3f}dBFS (gain={sweep[-1]['gain_db']:.3f}dB)")
            res["A3_nonlinear_ts"][label][f"{int(f)}Hz"] = {
                "sweep": sweep,
                "limiting_out_spread_db": round(spread, 4),
                "max_hd3_dbc": round(max_hd3, 2),
            }

    with open(OUT_JSON, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
