import array
import ctypes
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos, run_t3, run_bqm
from explore33 import butt_lp_exact
from explore36 import butt_sos_bg

lib = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def sim_env(y_8k, a_att, a_rel, H=4000, init=0.001, rel_to_zero=False):
    s1 = init
    s2 = init
    hold = 0
    out = []
    for x in y_8k:
        ax = abs(x)
        if ax > s1:
            s1 = s1 + a_att * (ax - s1)
            c2 = a_att if hold > 0 else a_rel
            s2 = s2 + c2 * (s1 - s2)
            hold = H
        else:
            if hold > 0:
                hold -= 1
            else:
                tgt = 0.0 if rel_to_zero else ax
                s1 = s1 + a_rel * (tgt - s1)
            s2 = s2 + a_rel * (s1 - s2)
        out.append(s2)
    return out


def main():
    sr = 48000
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    lp4 = butt_lp_exact(230.0, 2) * 2
    hp1 = butt_sos_bg(230.0, 2, True, 8000.0)
    lp1 = butt_sos_bg(374.98126220703125, 2, False, 8000.0)

    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)

    # 1. Diagnose 1.0s tail (30..1000ms) -> why 74 dB instead of 109 dB?!
    N2 = sr; K2 = N2 // 6
    s_pr = array.array("f", [0.0] * (N2 * 2))
    xm_pr = array.array("f", [0.0] * N2)
    s_pr[0] = 0.3; s_pr[1] = 0.3; xm_pr[0] = 0.3
    for i in range(960, N2):
        v = 1e-5 * math.sin(2.0 * math.pi * 150.0 * i / sr)
        s_pr[2 * i] = v; s_pr[2 * i + 1] = v; xm_pr[i] = v
    m0_pr = np.array(run_mon3(s_pr, 0), dtype=np.float64)
    m1_pr = np.array(run_mon3(s_pr, 1), dtype=np.float64)
    y_lp_pr = run_bqm(lib, lp4, xm_pr, 512)
    y_8k_pr = [y_lp_pr[6 * k] for k in range(K2)]
    v_8k_pr = array.array("f", [abs(x) for x in y_8k_pr])
    s_pre_pr = run_t3(lib, hp1 + hp1 + lp1, v_8k_pr, 512)

    print("=== 1. Diagnose 1.0s hold+release tail: oracle vs sim_env ===")
    env_pr = sim_env(y_8k_pr, a_att, a_rel, H=4000)
    for t_ms in (50, 200, 480, 495, 500, 502, 505, 510, 520, 600, 800, 950):
        i0 = int(t_ms * 48)
        r = np.sum(m1_pr[i0:i0+240] * m0_pr[i0:i0+240]) / np.sum(m0_pr[i0:i0+240]**2)
        env_o = r / 400.0
        k_mid = (i0 + 120) // 6
        print(f"  t={t_ms:4d}ms (k={k_mid:4d}): oracle={env_o:.8f}  sim={env_pr[k_mid]:.8f}  diff={env_o - env_pr[k_mid]:+.2e}")

    # Test H and a_rel and rel_to_zero!
    print("\n=== 1b. Sweep H, a_rel formula, rel_to_zero on 1.0s tail (30..1000ms) ===")
    for H in (3998, 3999, 4000, 4001):
        for name_r, ar in (("1-exp(-1/4000)", 1.0 - math.exp(-1.0/4000.0)), ("1/4000", 1.0/4000.0), ("1-exp(-1/3999)", 1.0 - math.exp(-1.0/3999.0))):
            for rtz in (False, True):
                ev = sim_env(y_8k_pr, a_att, ar, H=H, rel_to_zero=rtz)
                sg = array.array("f", [f32(s_pre_pr[k] * 400.0 * ev[k]) for k in range(K2)])
                w = run_t3(lib, lp1, sg, 512)
                up = array.array("f", [0.0] * N2)
                for k in range(K2): up[6 * k] = f32(6.0 * w[k])
                pred = run_t3(lib, ell7, up, 512)
                snr = oracle.compare_f32(array.array("f", m1_pr[1440:]), pred[1440:])["snr_db"]
                if snr > 78.0:
                    print(f"  H={H} {name_r:15s} rel0={str(rtz):5s}: tail SNR = {snr:7.2f} dB")

    # 2. NOW TEST LOUD SIGNALS (env_out AND g_in BOTH ACTIVE!) on NLD=1 AND NLD=3!!
    print("\n=== 2. Test loud signals (amp=0.05, 0.2, 0.5, 1.0) on NLD=1 and NLD=3 (60 Hz) ===")
    N3 = 4800; K3 = N3 // 6
    for nld in (1.0, 3.0):
        for amp in (0.004, 0.05, 0.1, 0.2, 0.5, 1.0):
            s = array.array("f", [0.0] * (N3 * 2))
            xm = array.array("f", [0.0] * N3)
            for i in range(N3):
                v = amp * math.sin(2.0 * math.pi * 60.0 * i / sr)
                s[2 * i] = v; s[2 * i + 1] = v; xm[i] = v
            m1 = run_mon3(s, 1, nld=nld)
            y_lp = run_bqm(lib, lp4, xm, 512)
            y_8k = [y_lp[6 * k] for k in range(K3)]

            # Model A: peak_in is instant peak (or same s1?), g_in = min(20.0, 1.2 / peak_in)
            # Wait: test BOTH (i) peak_in = max(|y|, s1_in)? No! At k=0, g_in(0) = 1.2 / y0 (NOT 1.2 / (0.918*y0)!).
            # Let's test peak_in = instant peak with hold=4000, release=a_rel vs peak_in = s1_in / 0.9179 vs peak_in = env_in!
            for gin_mode in ("inst_peak_1.2", "s1_1.0", "s2_1.0", "inst_peak_1.0"):
                # Run sample-by-sample at 8 kHz!
                # Detector 1 (input):
                s1_in = 0.001; s2_in = 0.001; h_in = 0
                pk_in = 0.001; hp_in = 0
                # First generate u_8k (after g_in and NLD)
                u_8k = array.array("f", [0.0] * K3)
                env_in_arr = [0.0] * K3
                for k in range(K3):
                    x = y_8k[k]
                    ax = abs(x)
                    if ax > s1_in:
                        s1_in = s1_in + a_att * (ax - s1_in)
                        c2 = a_att if h_in > 0 else a_rel
                        s2_in = s2_in + c2 * (s1_in - s2_in)
                        h_in = 4000
                    else:
                        if h_in > 0: h_in -= 1
                        else: s1_in = s1_in + a_rel * (ax - s1_in)
                        s2_in = s2_in + a_rel * (s1_in - s2_in)
                    if ax > pk_in:
                        pk_in = ax; hp_in = 4000
                    elif hp_in > 0:
                        hp_in -= 1
                    else:
                        pk_in = pk_in + a_rel * (ax - pk_in)

                    if gin_mode == "inst_peak_1.2":
                        gin = 1.2 / max(pk_in, 0.06)
                    elif gin_mode == "inst_peak_1.0":
                        gin = 1.0 / max(pk_in, 0.05)
                    elif gin_mode == "s1_1.0":
                        gin = 1.0 / max(s1_in, 0.05)
                    elif gin_mode == "s2_1.0":
                        gin = 1.0 / max(s2_in, 0.05)

                    ux = f32(x * gin)
                    if nld == 1.0:
                        u_8k[k] = abs(ux)
                    else:
                        u_8k[k] = f32(3.8 * math.tanh(0.8 * ux))
                    env_in_arr[k] = s2_in

                # Now filter u_8k through HP0+HP1+LP0!
                s_pre = run_t3(lib, hp1 + hp1 + lp1, u_8k, 512)

                # Detector 2 (env_out on s_pre, init=0.05 or 0.001 with floor=0.05):
                s1_o = 0.05; s2_o = 0.05; h_o = 0
                s_g = array.array("f", [0.0] * K3)
                for k in range(K3):
                    ax = abs(s_pre[k])
                    if ax > s1_o:
                        s1_o = s1_o + a_att * (ax - s1_o)
                        c2 = a_att if h_o > 0 else a_rel
                        s2_o = s2_o + c2 * (s1_o - s2_o)
                        h_o = 4000
                    else:
                        if h_o > 0: h_o -= 1
                        else: s1_o = s1_o + a_rel * (ax - s1_o)
                        s2_o = s2_o + a_rel * (s1_o - s2_o)
                    gout = env_in_arr[k] / max(s2_o, 0.05)
                    s_g[k] = f32(s_pre[k] * gout)

                w = run_t3(lib, lp1, s_g, 512)
                up = array.array("f", [0.0] * N3)
                for k in range(K3): up[6 * k] = f32(6.0 * w[k])
                pred = run_t3(lib, ell7, up, 512)
                snr = oracle.compare_f32(m1, pred)["snr_db"]
                if gin_mode == "inst_peak_1.2":
                    snrs = f"{gin_mode}:{snr:6.2f}"
                else:
                    snrs += f" | {gin_mode}:{snr:6.2f}"
            print(f"  NLD={int(nld)} amp={amp:5.3f}: {snrs}")


if __name__ == "__main__":
    main()
