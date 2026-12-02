#!/usr/bin/env python3
"""Experiment 1B: Nail the exact thermal power, R(T), and gain control law in LSM."""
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


def run_lsm(aid, nch, sig, tag, extra_params=None, log_stride=4):
    in_path = os.path.join(CAP, f"{tag}_in.f32")
    csv_path = os.path.join(CAP, f"{tag}.csv")
    sig.astype("<f4").tofile(in_path)
    base_params = [
        "1=0", "1048579=1", "1048580=0", "1048581=0",
        "1048582=0", "1048583=0", "1048584=1", "1048587=0",
    ]
    if extra_params:
        base_params.extend(extra_params)
    cmd = [HOST, "-a", aid, "-c", str(nch), "-q", "off", "-K", str(log_stride), "-i", in_path, "-L", csv_path]
    for p in base_params:
        cmd += ["-p", p]
    subprocess.run(cmd, check=True, capture_output=True)
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()})
    os.remove(in_path)
    return rows


def main():
    # Inspect the exact g(t) curve from 01_aid37_w_-6dB.csv and 01_aid37_w_0dB.csv and 01_aid44_0dB.csv
    print("=== Inspecting exact gain & temperature dynamics on AID37 (-6, 0 dBFS) & AID44 (0 dBFS) ===")
    for csv_name, ch, vfs, rdc, rpar, rvc, tvc, rmag, tmag, tamb, alpha20 in [
        ("01_aid37_w_-6dB.csv", 0, 11.9, 4.211228, 0.246, 32.1, 4.7, 20.0, 66.5, 50.0, 0.0037004),
        ("01_aid37_w_0dB.csv",  0, 11.9, 4.211228, 0.246, 32.1, 4.7, 20.0, 66.5, 50.0, 0.0037004),
        ("01_aid44_0dB.csv",    0, 7.30, 4.200000, 0.100, 38.0, 3.3, 26.0, 100.0, 50.0, 0.0034146),
    ]:
        rows = []
        with open(os.path.join(CAP, csv_name)) as f:
            for r in csv.DictReader(f):
                rows.append({k: float(v) for k, v in r.items()})
        times = np.array([r["time_s"] for r in rows])
        in_rms = np.array([r[f"in_rms_{ch}"] for r in rows])
        out_rms = np.array([r[f"out_rms_{ch}"] for r in rows])
        gdb = np.array([r[f"gain_db_{ch}"] for r in rows])
        mpwr = np.array([r["lsm_model_pwr"] for r in rows])
        apwr = np.array([r["lsm_amp_in_pwr"] for r in rows])

        # Simulate two physics variants:
        # Variant A: Constant R = Rdc + Rpar, P_vc = (V_out / (Rdc+Rpar))^2 * Rdc
        # Variant B: Self-heating R(T) = Rdc * (1 + alpha * (T - 20)), P_vc = (V_out / (R(T)+Rpar))^2 * R(T)
        # Variant C: Constant Rdc only, P_vc = V_out^2 / Rdc
        dt_vc_a = dt_mag_a = 0.0
        dt_vc_b = dt_mag_b = 0.0
        dt_vc_c = dt_mag_c = 0.0
        Ta, Tb, Tc = [], [], []
        for i in range(len(times)):
            dt = times[i] - times[i - 1] if i > 0 else 0.042667
            v_out = out_rms[i] * vfs if times[i] > 0.05 else 0.0
            av = math.exp(-dt / tvc)
            am = math.exp(-dt / tmag)
            # A: voltage divider with Rpar, constant Rdc
            pa = ((v_out / (rdc + rpar)) ** 2) * rdc
            dt_vc_a = av * dt_vc_a + (1 - av) * rvc * pa
            dt_mag_a = am * dt_mag_a + (1 - am) * rmag * pa
            Ta.append(tamb + dt_vc_a + dt_mag_a)
            # B: R(T) with Tref=20C (or 65C? RdcOhms is at ambient/25C)
            Tcur = tamb + dt_vc_b + dt_mag_b
            r_t = rdc * (1.0 + alpha20 * (Tcur - 25.0))
            pb = ((v_out / (r_t + rpar)) ** 2) * r_t
            dt_vc_b = av * dt_vc_b + (1 - av) * rvc * pb
            dt_mag_b = am * dt_mag_b + (1 - am) * rmag * pb
            Tb.append(tamb + dt_vc_b + dt_mag_b)
            # C: V^2 / Rdc
            pc = (v_out ** 2) / rdc
            dt_vc_c = av * dt_vc_c + (1 - av) * rvc * pc
            dt_mag_c = am * dt_mag_c + (1 - am) * rmag * pc
            Tc.append(tamb + dt_vc_c + dt_mag_c)

        print(f"\n--- {csv_name} ---")
        for ts in [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 29.0, 31.2, 44.2, 72.2]:
            idx = int(np.argmin(np.abs(times - ts)))
            print(f"  t={times[idx]:5.2f}s | g={gdb[idx]:+7.3f}dB | mpwr={mpwr[idx]:6.3f}W apwr={apwr[idx]:6.3f}W | "
                  f"T_A(Rdc+Rpar)={Ta[idx]:6.2f}C | T_B(R(T))={Tb[idx]:6.2f}C | T_C(V2/Rdc)={Tc[idx]:6.2f}C")

    # Now probe parameter sensitivity: TemperatureSoftLimit (1058820), TemperatureHardLimit (1058819),
    # TemperatureHeadroom (1058842), SlowReleaseTime (1048578) on AID37 ch0 @ -6 dBFS (20s burst + 10s silence + 5s burst)
    print("\n=== Parameter Sensitivity Sweep on AID37 ch0 (1 kHz, -6 dBFS, 20s ON + 5s OFF + 5s ON) ===")
    N = int(30.0 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    sig = np.zeros((N, 4), dtype=np.float32)
    tone = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    sig[: int(20 * SR), 0] = tone[: int(20 * SR)]
    sig[int(25 * SR) :, 0] = tone[int(25 * SR) :]
    sens = {}
    for label, extra in [
        ("baseline_S120_H135_HR5_Rel100s", ["1048586=0"]),
        ("Soft100_H135_HR5", ["1048586=0", "1058820=100"]),
        ("Soft120_H150_HR5", ["1048586=0", "1058819=150"]),
        ("Soft120_H135_HR20", ["1048586=0", "1058842=20"]),
        ("Soft120_H135_HR0", ["1048586=0", "1058842=0"]),
        ("SlowRel_5s", ["1048586=0", "1048578=5000"]),
        ("SlowRel_1s", ["1048586=0", "1048578=1000"]),
    ]:
        rows = run_lsm("AID37", 4, sig, f"01b_sens_{label}", extra_params=extra)
        times = np.array([r["time_s"] for r in rows])
        gdb = np.array([r["gain_db_0"] for r in rows])
        att = np.where((times > 0.05) & (times < 20.0) & (gdb < -0.1))[0]
        t_on = float(times[att[0]]) if len(att) > 0 else None
        g10 = float(gdb[int(np.argmin(np.abs(times - 10.0)))])
        g19 = float(gdb[int(np.argmin(np.abs(times - 19.5)))])
        g25 = float(gdb[int(np.argmin(np.abs(times - 25.15)))])
        sens[label] = {"t_onset_s": round(t_on, 4) if t_on else None, "g_10s": round(g10, 3), "g_19.5s": round(g19, 3), "g_after_5s_gap": round(g25, 3)}
        print(f"  {label:32s}: onset={t_on}s | g(10s)={g10:+6.3f} | g(19.5s)={g19:+6.3f} | g(after 5s gap)={g25:+6.3f}")

    with open(os.path.join(RES, "01b_thermal_law.json"), "w") as f:
        json.dump(sens, f, indent=2)


if __name__ == "__main__":
    main()
