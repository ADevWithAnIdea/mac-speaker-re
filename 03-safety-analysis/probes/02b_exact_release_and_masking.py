#!/usr/bin/env python3
"""Experiment 2B: Exact attack/release ballistics (step-down method), HF masking, and power spectral shape."""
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
DELAY = 352


def run_lsm_out(aid, nch, sig, tag, params):
    in_path = os.path.join(CAP, f"{tag}_in.f32")
    out_path = os.path.join(CAP, f"{tag}_out.f32")
    sig.astype("<f4").tofile(in_path)
    cmd = [HOST, "-a", aid, "-c", str(nch), "-q", "off", "-i", in_path, "-o", out_path]
    for p in params:
        cmd += ["-p", p]
    subprocess.run(cmd, check=True, capture_output=True)
    out = np.fromfile(out_path, dtype="<f4").reshape(-1, nch)
    os.remove(in_path)
    os.remove(out_path)
    return out


def measure_step_ballistics(x_in, x_out, fhz, t_up_s, t_dn_s):
    """Input steps low -> high at t_up_s, then high -> low at t_dn_s (SAME frequency!).
    Compute per-cycle RMS gain ratio g_db(t) around t_up_s and t_dn_s."""
    y = x_out[DELAY:]
    x = x_in[: len(y)]
    # Half-cycle RMS window (or 2 ms min)
    wlen = max(int(round(SR / (2.0 * fhz))), 24)
    ker = np.ones(wlen) / wlen
    rx = np.sqrt(np.maximum(np.convolve(x * x, ker, mode="same"), 1e-14))
    ry = np.sqrt(np.maximum(np.convolve(y * y, ker, mode="same"), 1e-14))
    gdb = 20.0 * np.log10(ry / rx)

    i_up = int(round(t_up_s * SR))
    i_dn = int(round(t_dn_s * SR))
    # Steady gain during high plateau (middle)
    g_ss = float(np.median(gdb[i_up + int(0.2 * SR) : i_dn - int(0.05 * SR)]))

    # Attack: sample-level around i_up (look from i_up - 10ms to i_up + 50ms)
    a0 = max(0, i_up - int(0.01 * SR))
    a1 = min(len(gdb), i_up + int(0.08 * SR))
    seg_a = gdb[a0:a1]
    i10 = np.where(seg_a < 0.1 * g_ss)[0]
    i90 = np.where(seg_a < 0.9 * g_ss)[0]
    atk_ms = float((i90[0] - i10[0]) * 1000.0 / SR) if (len(i10) and len(i90)) else None
    pre_atk_ms = float((a0 + i10[0] - i_up) * 1000.0 / SR) if len(i10) else None

    # Release: after i_dn + wlen (skip edge smear), measure time from 90% -> 10% and 1/e of g_ss
    r0 = i_dn + wlen
    r1 = min(len(gdb), i_dn + int(2.5 * SR))
    seg_r = gdb[r0:r1]
    # Note: g_ss is negative; recovery goes from g_ss toward 0 dB
    j90 = np.where(seg_r > 0.9 * g_ss)[0]
    j37 = np.where(seg_r > 0.368 * g_ss)[0]
    j10 = np.where(seg_r > 0.1 * g_ss)[0]
    rel_tau_ms = float((r0 + j37[0] - i_dn) * 1000.0 / SR) if len(j37) else None
    rel_90_10_ms = float((j10[0] - j90[0]) * 1000.0 / SR) if (len(j90) and len(j10)) else None
    # Check release slope in dB/s from 0.05s to 0.25s after i_dn (if still attenuating)
    rel_db_per_s = None
    k1 = i_dn + int(0.03 * SR)
    k2 = i_dn + int(0.15 * SR)
    if k2 < len(gdb) and gdb[k1] < -0.5:
        rel_db_per_s = round(float((gdb[k2] - gdb[k1]) / 0.12), 2)
    return {
        "g_ss_db": round(g_ss, 3),
        "pre_atk_ms": round(pre_atk_ms, 3) if pre_atk_ms is not None else None,
        "atk_10_90_ms": round(atk_ms, 3) if atk_ms is not None else None,
        "rel_tau_ms": round(rel_tau_ms, 2) if rel_tau_ms is not None else None,
        "rel_90_10_ms": round(rel_90_10_ms, 2) if rel_90_10_ms is not None else None,
        "rel_slope_db_s": rel_db_per_s,
    }


def main():
    res = {}
    N = int(3.5 * SR)
    t = np.arange(N, dtype=np.float64) / SR
    t_up, t_dn = 0.4, 1.2

    def make_step(nch, fhz, a_lo, a_hi):
        sig = np.zeros((N, nch), dtype=np.float32)
        env = np.full(N, a_lo, dtype=np.float64)
        env[int(t_up * SR) : int(t_dn * SR)] = a_hi
        sig[:, 0] = (env * np.sin(2 * np.pi * fhz * t)).astype(np.float32)
        return sig

    print("=== Exact Step-Up / Step-Down Ballistics ===")
    cases = [
        ("AID37_SamplePeak_UseFast0", "AID37", 4, 1000.0, 0.05, 2.0,
         ["1=0", "1048579=1", "1048580=1", "1048581=0", "1048582=0", "1048583=0", "1048584=0", "1048587=0"]),
        ("AID37_SamplePeak_UseFast1_1ms", "AID37", 4, 1000.0, 0.05, 2.0,
         ["1=0", "1048579=1", "1048580=1", "1048581=0", "1048582=0", "1048583=0", "1048584=0", "1048587=0", "1048590=1", "1048591=1"]),
        ("AID44_Disp_80Hz", "AID44", 2, 80.0, 0.05, 0.95,
         ["1=0", "1048579=1", "1048580=0", "1048581=1", "1048582=0", "1048583=0", "1048584=0", "1048587=0"]),
        ("AID44_Disp_200Hz", "AID44", 2, 200.0, 0.05, 0.95,
         ["1=0", "1048579=1", "1048580=0", "1048581=1", "1048582=0", "1048583=0", "1048584=0", "1048587=0"]),
        ("AID37_Disp_500Hz", "AID37", 4, 500.0, 0.05, 0.95,
         ["1=0", "1048579=1", "1048580=0", "1048581=1", "1048582=0", "1048583=0", "1048584=0", "1048587=0"]),
        ("AID37_Vel_500Hz", "AID37", 4, 500.0, 0.01, 0.5,
         ["1=0", "1048579=1", "1048580=0", "1048581=0", "1048582=1", "1048583=0", "1048584=0", "1048587=0"]),
        ("AID44_Vel_500Hz", "AID44", 2, 500.0, 0.01, 0.5,
         ["1=0", "1048579=1", "1048580=0", "1048581=0", "1048582=1", "1048583=0", "1048584=0", "1048587=0"]),
    ]
    res["ballistics"] = {}
    for label, aid, nch, fhz, alo, ahi, params in cases:
        sig = make_step(nch, fhz, alo, ahi)
        out = run_lsm_out(aid, nch, sig, f"02b_{label}", params)
        b = measure_step_ballistics(sig[:, 0], out[:, 0], fhz, t_up, t_dn)
        res["ballistics"][label] = b
        print(f"  {label:30s}: g_ss={b['g_ss_db']:+6.2f} dB | pre_atk={b['pre_atk_ms']}ms | atk={b['atk_10_90_ms']}ms | "
              f"rel_tau={b['rel_tau_ms']}ms | rel90-10={b['rel_90_10_ms']}ms | slope={b['rel_slope_db_s']} dB/s")

    # Test HF Masking on AID37 (put 10 kHz masker on ch2 tweeter — same SystemNumber=0 as ch0 woofer!)
    print("\n=== Velocity HF Masking (AID37 ch0 woofer + ch2 tweeter 10 kHz masker) ===")
    N2 = int(1.5 * SR)
    t2 = np.arange(N2, dtype=np.float64) / SR
    vel_p = ["1=0", "1048579=1", "1048580=0", "1048581=0", "1048582=1", "1048583=0", "1048584=0", "1048587=0"]
    res["velocity_masking_aid37"] = {}
    for mlbl, m_ch, m_db in [
        ("no_mask", None, -100),
        ("mask_ch0_m20dB", 0, -20),
        ("mask_ch0_0dB", 0, 0),
        ("mask_ch2_m40dB", 2, -40),
        ("mask_ch2_m20dB", 2, -20),
        ("mask_ch2_m6dB", 2, -6),
        ("mask_ch2_0dB", 2, 0),
        ("mask_ch3_0dB_other_sys", 3, 0),
    ]:
        sig = np.zeros((N2, 4), dtype=np.float32)
        sig[:, 0] = (0.3 * np.sin(2 * np.pi * 500 * t2)).astype(np.float32)
        if m_ch is not None:
            sig[:, m_ch] += (10.0 ** (m_db / 20.0) * np.sin(2 * np.pi * 10000 * t2)).astype(np.float32)
        out = run_lsm_out("AID37", 4, sig, f"02b_mask_{mlbl}", vel_p)
        sl = slice(int(0.6 * SR), int(1.2 * SR))
        w = np.hanning(sl.stop - sl.start)
        Xa = np.abs(np.fft.rfft(sig[sl, 0] * w))
        Xb = np.abs(np.fft.rfft(out[sl.start + DELAY : sl.stop + DELAY, 0] * w))
        ff = np.fft.rfftfreq(sl.stop - sl.start, 1.0 / SR)
        k = int(np.argmin(np.abs(ff - 500)))
        g500 = round(float(20.0 * np.log10(Xb[k] / Xa[k])), 3)
        res["velocity_masking_aid37"][mlbl] = g500
        print(f"  {mlbl:24s}: 500 Hz gain = {g500:+6.3f} dB")

    # Test Power Limiting spectral shape & channel linking on AID44 (-3 dBFS 500 Hz on ch0 + quiet 2k/8k probes on ch0 & ch1)
    print("\n=== Power Limiting Spectral Shape & Channel Linking (AID44, ControlPower=1) ===")
    N3 = int(5.0 * SR)
    t3 = np.arange(N3, dtype=np.float64) / SR
    sig = np.zeros((N3, 2), dtype=np.float32)
    sig[:, 0] = (0.9 * np.sin(2 * np.pi * 500 * t3) + 0.02 * np.sin(2 * np.pi * 2000 * t3) + 0.02 * np.sin(2 * np.pi * 8000 * t3)).astype(np.float32)
    sig[:, 1] = (0.02 * np.sin(2 * np.pi * 2000 * t3)).astype(np.float32)
    pwr_p = ["1=0", "1048579=1", "1048580=0", "1048581=0", "1048582=0", "1048583=1", "1048584=0", "1048587=0"]
    out = run_lsm_out("AID44", 2, sig, "02b_pwr_spec", pwr_p)
    sl = slice(int(3.5 * SR), int(4.5 * SR))
    w = np.hanning(sl.stop - sl.start)
    ff = np.fft.rfftfreq(sl.stop - sl.start, 1.0 / SR)
    pspec = {}
    for ch, flist in [(0, [500, 2000, 8000]), (1, [2000])]:
        Xa = np.abs(np.fft.rfft(sig[sl, ch] * w))
        Xb = np.abs(np.fft.rfft(out[sl.start + DELAY : sl.stop + DELAY, ch] * w))
        pspec[f"ch{ch}"] = {f"{f}Hz": round(float(20 * np.log10(Xb[int(np.argmin(np.abs(ff - f)))] / Xa[int(np.argmin(np.abs(ff - f)))])), 3) for f in flist}
    res["power_spectral_and_link"] = pspec
    print(f"  AID44 ControlPower=1 spectral & link: {pspec}")

    with open(os.path.join(RES, "02b_ballistics_and_masking.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
