#!/usr/bin/env python3
"""Experiment B (Part 4): Exact STFT/OLA Hop Size + Exact E_mask Formula (AID37 & AID44)."""
import json
import math
import os
import subprocess
import tempfile
import numpy as np

HOST = "/Users/user/gravity/audio_investigation/safety_deep/safety_host_deep"
OUT_JSON = "/Users/user/gravity/audio_investigation/safety_deep/results/expB4_stft_and_mask_exact.json"
SR = 48000

PID_ENABLE_CL = 1
PID_CTRL_PEAK = 1048580
PID_CTRL_DISP = 1048581
PID_CTRL_VEL = 1048582
PID_CTRL_PWR = 1048583
PID_CTRL_TEMP = 1048584
PID_COMP_RES = 1048587

def ch_pid(ch, lo):
    return ((1034 + ch) << 10) + lo

LO_VLIM0, LO_VLIM1, LO_VLIM2 = 9, 10, 11
LO_ME0, LO_ME1, LO_ME2, LO_ME3 = 12, 13, 14, 15
LO_MAX_VEL_ATT = 22
LO_BANDWIDTH = 29

TS = {
    "AID37": dict(vfs=11.9, rdc=4.211228, bl=0.777516, mms=0.756e-3, rms=0.804329, kms=8109.349),
    "AID44": dict(vfs=7.3,  rdc=4.200,    bl=0.740,    mms=0.160e-3, rms=0.140,    kms=1720.0),
}

def ts_hv(aid, freq_hz):
    p = TS[aid]
    s = 1j * 2.0 * math.pi * freq_hz
    z_m = s * p["mms"] + p["rms"] + p["kms"] / s
    return abs(p["bl"] * p["vfs"] / (p["rdc"] * z_m + p["bl"] ** 2))


def run_lsm(aid, nch, x_in, lsm_params=None):
    with tempfile.TemporaryDirectory(prefix="expB4_") as td:
        in_p = os.path.join(td, "in.f32")
        out_p = os.path.join(td, "out.f32")
        np.asarray(x_in, dtype=np.float32).tofile(in_p)
        cmd = [HOST, "-a", aid, "-c", str(nch), "-i", in_p, "-o", out_p, "-q", "off"]
        for k, v in (lsm_params or {}).items():
            cmd += ["-p", f"{k}={v}"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return np.fromfile(out_p, dtype=np.float32).reshape(-1, nch)


def base_vel(max_att=36.0, extra=None):
    p = {
        PID_ENABLE_CL: 0, PID_CTRL_PEAK: 0, PID_CTRL_DISP: 0, PID_CTRL_VEL: 1,
        PID_CTRL_PWR: 0, PID_CTRL_TEMP: 0, PID_COMP_RES: 0,
        ch_pid(0, LO_MAX_VEL_ATT): max_att,
    }
    if extra:
        p.update(extra)
    return p


def impulse_at(imp_idx):
    N = int(1.5 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    eps = 1e-4
    prm = base_vel(11.0)
    x0 = np.zeros((N, 4), dtype=np.float32)
    x0[:, 0] = (0.50 * np.sin(2 * np.pi * 911.0 * t)).astype(np.float32)
    y0 = run_lsm("AID37", 4, x0, prm)
    x1 = x0.copy()
    x1[imp_idx, 0] += eps
    y1 = run_lsm("AID37", 4, x1, prm)
    h = (y1[:, 0].astype(np.float64) - y0[:, 0].astype(np.float64)) / eps
    c = imp_idx + 352
    return h[c - 512:c + 512]


def meas_vout(aid, nch, params, f_probe, amp_probe, mask_ch=0, mask_f=10000.0, mask_amp=0.0):
    N = int(1.4 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    x = np.zeros((N, nch), dtype=np.float32)
    x[:, 0] = (amp_probe * np.sin(2 * np.pi * f_probe * t)).astype(np.float32)
    if mask_amp > 0.0:
        x[:, mask_ch] += (mask_amp * np.sin(2 * np.pi * mask_f * t)).astype(np.float32)
    y = run_lsm(aid, nch, x, params)
    n0, lat, W = int(0.5 * SR), 352, int(0.6 * SR)
    w = np.hanning(W); ws = np.sum(w) / 2.0; tw = np.arange(W) / SR
    ao = float(abs(np.sum(y[n0 + lat:n0 + lat + W, 0].astype(np.float64) * w * np.exp(-2j * np.pi * f_probe * tw)) / ws))
    return round(20.0 * math.log10(max(ao, 1e-12) / amp_probe), 4), round(ao * ts_hv(aid, f_probe), 5)


def main():
    res = {"hop_periodicity": {}, "mask_aid37_deep": {}, "mask_aid44_formula": {}}

    print("=== 1. STFT / Block Filterbank Periodicity Test (hop size) ===")
    h0 = impulse_at(48000)
    for delta in [16, 32, 64, 96, 128, 192, 256, 384, 512]:
        hd = impulse_at(48000 + delta)
        err = float(np.max(np.abs(hd - h0)) / np.max(np.abs(h0)))
        res["hop_periodicity"][str(delta)] = round(err, 6)
        print(f"  shift=+{delta:3d} samples: rel_diff = {err:.6f}")

    print("\n=== 2. AID37 Masking Deep Check (Bandwidth=0 vs 1, ch0 vs ch2, ME=[0,5,10,15]) ===")
    for bw in [1.0, 0.0]:
        for mch in [0, 2]:
            prm = base_vel(36.0, {
                ch_pid(0, LO_BANDWIDTH): bw,
                ch_pid(0, LO_VLIM0): 0.04, ch_pid(0, LO_VLIM1): 0.08, ch_pid(0, LO_VLIM2): 0.16,
                ch_pid(0, LO_ME0): 0.0, ch_pid(0, LO_ME1): 5.0, ch_pid(0, LO_ME2): 10.0, ch_pid(0, LO_ME3): 15.0,
            })
            row = {}
            for mdb in [-999, -30, -20, -10, -3]:
                ma = 0.0 if mdb < -100 else (10.0 ** (mdb / 20.0))
                gdb, v = meas_vout("AID37", 4, prm, 521.0, 0.50, mask_ch=mch, mask_f=10000.0, mask_amp=ma)
                v_sum = v + (ma * ts_hv("AID37", 10000.0) if mch == 0 else 0.0)
                row[f"{mdb}dB"] = {"v_probe": v, "v_sum": round(v_sum, 5)}
            k = f"bw{int(bw)}_maskCh{mch}"
            res["mask_aid37_deep"][k] = row
            print(f"  {k:16s}: " + "  ".join(f"{mdb}:{row[f'{mdb}dB']['v_sum']:.4f}" for mdb in [-999, -30, -20, -10, -3]))

    print("\n=== 3. AID37 Tweeter (ch2) with MaskBand=7..13kHz: what if ch2 has ME or ch0 reads ch2 via NumSystems? ===")
    # Check what happens when ch0 has MaskBandMin=2000, Max=4000 vs 7000..13000 with 10 kHz vs 3 kHz on ch0/ch2
    for mch, mf in [(0, 3000.0), (2, 10000.0), (0, 10000.0)]:
        prm = base_vel(36.0, {
            ch_pid(0, 5): 2000.0 if mf == 3000 else 7000.0,
            ch_pid(0, 6): 4000.0 if mf == 3000 else 13000.0,
            ch_pid(0, LO_VLIM0): 0.04, ch_pid(0, LO_VLIM1): 0.08, ch_pid(0, LO_VLIM2): 0.16,
            ch_pid(0, LO_ME0): 0.0, ch_pid(0, LO_ME1): 5.0, ch_pid(0, LO_ME2): 10.0, ch_pid(0, LO_ME3): 15.0,
        })
        _, v0 = meas_vout("AID37", 4, prm, 521.0, 0.50, mask_ch=mch, mask_f=mf, mask_amp=0.0)
        _, v1 = meas_vout("AID37", 4, prm, 521.0, 0.50, mask_ch=mch, mask_f=mf, mask_amp=0.50)
        print(f"  AID37 mch={mch} mf={mf:.0f}Hz: no_mask={v0:.5f}  mask_m6dB={v1:.5f}")

    print("\n=== 4. AID44 Exact E_mask Formula (Fine 1 dB Scan Around ME0..ME3) ===")
    # Test ME = [10, 20, 30, 40], Vlim = [0.20, 0.40, 0.80] at 1 dB steps from -25 to +0 dBFS
    prm44 = base_vel(36.0, {
        ch_pid(0, LO_VLIM0): 0.20, ch_pid(0, LO_VLIM1): 0.40, ch_pid(0, LO_VLIM2): 0.80,
        ch_pid(0, LO_ME0): 10.0, ch_pid(0, LO_ME1): 20.0, ch_pid(0, LO_ME2): 30.0, ch_pid(0, LO_ME3): 40.0,
    })
    fine = []
    for mdb in [-24, -22, -20, -19, -18, -16, -14, -12, -10, -8, -6, -4, -2, -1]:
        ma = 10.0 ** (mdb / 20.0)
        gdb, v = meas_vout("AID44", 2, prm44, 522.0, 0.50, mask_ch=0, mask_f=10000.0, mask_amp=ma)
        vs = v + ma * ts_hv("AID44", 10000.0)
        fine.append({"mask_db": mdb, "v_probe": v, "v_sum": round(vs, 5)})
        print(f"  AID44 mask={mdb:3d}dBFS: v_probe={v:.5f}  v_sum={vs:.5f}")
    res["mask_aid44_formula"] = fine

    with open(OUT_JSON, "w") as fp:
        json.dump(res, fp, indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
