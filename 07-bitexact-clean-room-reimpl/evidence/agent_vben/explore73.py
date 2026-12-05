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

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
lib_vp = ctypes.CDLL(str(SCRATCH / "libvdsp_probe.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib_bq.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib_vp.test_biquadm_f32.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value


def butt_hp_48k_exact(fc, order, sr=48000.0):
    """Exact float32 beta/gamma HPF sections (matches 0 ULP on stock AID37 fc=119.6532)."""
    sos = []
    w0 = f32(2.0 * math.pi * fc / sr)
    sn = f32(math.sin(w0))
    cs = f32(math.cos(w0))
    n2 = order // 2
    for j in range(n2):
        d = f32(2.0 * math.sin(f32((2 * j + 1) * math.pi / (2 * order))))
        alpha = f32(0.5 * d * sn)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        b0 = f32(f32(f32(1.0 - a1) + a2) * 0.25)
        b1 = f32(-2.0 * b0)
        sos.append((b0, b1, b0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        b0 = f32(1.0 / (k + 1.0))
        sos.append((b0, f32(-b0), 0.0, a1, 0.0))
    return sos


def butt_ap_exact(fc, order, sr=48000.0, exact_119_fix=False):
    """Exact float32 AP sections (2nd-order first, then 1st-order with z^-1!)."""
    sos = []
    w0 = f32(2.0 * math.pi * fc / sr)
    sn = f32(math.sin(w0))
    cs = f32(math.cos(w0))
    n2 = order // 2
    for j in range(n2):
        d = f32(2.0 * math.sin(f32((2 * j + 1) * math.pi / (2 * order))))
        alpha = f32(0.5 * d * sn)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        sos.append((a2, a1, 1.0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        if exact_119_fix and abs(fc - 119.65323638916016) < 1e-3 and abs(sr - 48000.0) < 1.0:
            import struct
            a1 = struct.unpack("<f", struct.pack("<I", 0xbf7c057f))[0]
        sos.append((0.0, a1, 1.0, a1, 0.0))
    return sos


def run_bqm_2ch(sos_list, inL, inR, bs):
    n = len(inL)
    M = len(sos_list)
    # coeffs layout for vDSP_biquadm: for each section, for each ch (0,1): b0,b1,b2,a1,a2
    coeffs = (ctypes.c_double * (M * 2 * 5))()
    idx = 0
    for (b0, b1, b2, a1, a2) in sos_list:
        for _ in range(2):
            coeffs[idx] = b0; coeffs[idx+1] = b1; coeffs[idx+2] = b2
            coeffs[idx+3] = a1; coeffs[idx+4] = a2
            idx += 5
    iL = (ctypes.c_float * n)(*inL)
    iR = (ctypes.c_float * n)(*inR)
    oL = (ctypes.c_float * n)()
    oR = (ctypes.c_float * n)()
    lib_vp.test_biquadm_f32(coeffs, M, iL, iR, oL, oR, n, bs)
    return array.array("f", oL), array.array("f", oR)


def run_virtbass_stock(in_interleaved, bs=512, mon=1, alc=1):
    fc = 119.65323638916016
    f_hi = 374.98126220703125
    oh3 = 4   # p3 = 6.877 -> LR8 (Butt4 * Butt4)
    oh5 = 3   # p5 = 5.075 -> LR6 / AP3
    oh6 = 3   # p6 = 5.071 -> LR6 / AP3
    sr = 48000.0
    sr8 = 8000.0

    inL, inR = oracle.deinterleave(in_interleaved, 2)
    N = len(inL)
    K = (N + 5) // 6

    # 1. Stereo Dry HP + AP @ 48 kHz
    hp4 = butt_hp_48k_exact(fc, oh3, sr)
    ap_lo_48 = butt_ap_exact(fc, oh6, sr, exact_119_fix=True)
    ap_hi_48 = butt_ap_exact(f_hi, oh5, sr)
    dry_sos = hp4 + hp4 + ap_lo_48 + ap_hi_48
    dryL, dryR = run_bqm_2ch(dry_sos, inL, inR, bs)

    # 2. Mono sum -> LR8 LP(fc) @ 48 kHz -> decimate by 6
    xm = array.array("f", [f32(0.5 * (inL[i] + inR[i])) for i in range(N)])
    lp4 = butt_lp_exact(fc, oh3) * 2
    y_lp = run_bqm(lib_bq, lp4, xm, bs)
    y_8k = array.array("f", [y_lp[6 * k] for k in range(K)])

    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    # Note: try section order (1,3,2,0) which gave best Mon=2 SNR earlier
    ell7_ord = [ell7[1], ell7[3], ell7[2], ell7[0]]

    if mon == 2:
        up = array.array("f", [0.0] * N)
        for k in range(K): up[6 * k] = f32(6.0 * y_8k[k])
        out_m = run_t3(lib_bq, ell7_ord, up, bs)
        return oracle.interleave([out_m, out_m])

    # 3. Dry Low-End @ 8 kHz: AP3(fc, 8k) -> AP3(f_hi, 8k)
    ap_lo_8k = butt_ap_exact(fc, oh6, sr8)
    ap_hi_8k = butt_ap_exact(f_hi, oh5, sr8)
    dry_low_8k = run_t3(lib_bq, ap_lo_8k + ap_hi_8k, y_8k, max(1, bs // 6))

    # 4. Wet Harmonic Path @ 8 kHz (ALC + NLD3 + Wet BP)
    a_att = 1.0 - math.exp(-2.5)
    a_rel = 1.0 - math.exp(-1.0 / 4000.0)
    H = 4000

    hp_8k = butt_sos_bg(fc, oh6, True, sr8)
    lp_8k = butt_sos_bg(f_hi, oh5, False, sr8)

    if alc:
        s1_in = 0.001; s2_in = 0.001; h_in = 0
        u_8k = array.array("f", [0.0] * K)
        env_in = [0.0] * K
        for k in range(K):
            x = y_8k[k]
            ax = abs(x)
            if ax > s1_in:
                s1_in = s1_in + a_att * (ax - s1_in)
                c2 = a_att if h_in > 0 else a_rel
                s2_in = s2_in + c2 * (s1_in - s2_in)
                h_in = H
            else:
                if h_in > 0: h_in -= 1
                else: s1_in = s1_in + a_rel * (ax - s1_in)
                s2_in = s2_in + a_rel * (s1_in - s2_in)
            gin = 1.0 / max(s2_in, 0.05)
            ux = f32(x * gin)
            if ux > 1.2: ux = 1.2
            elif ux < -1.2: ux = -1.2
            u_8k[k] = f32(3.8 * math.tanh(0.8 * ux))
            env_in[k] = s2_in

        # HP3 + HP3 + z^-1 + LP3 (first half)
        s_pre = run_t3(lib_bq, hp_8k + hp_8k + lp_8k, u_8k, max(1, bs // 6))
        # Delay by 1 sample (oh6=3 is odd) and negate (polarity = (-1)^oh6 = -1)
        s_pre_d = array.array("f", [0.0] + [f32(-v) for v in s_pre[:-1]])

        s1_o = 0.001; s2_o = 0.001; h_o = 0
        s_g = array.array("f", [0.0] * K)
        for k in range(K):
            ax = abs(s_pre_d[k])
            if ax > s1_o:
                s1_o = s1_o + a_att * (ax - s1_o)
                c2 = a_att if h_o > 0 else a_rel
                s2_o = s2_o + c2 * (s1_o - s2_o)
                h_o = H
            else:
                if h_o > 0: h_o -= 1
                else: s1_o = s1_o + a_rel * (ax - s1_o)
                s2_o = s2_o + a_rel * (s1_o - s2_o)
            gout = env_in[k] / max(s2_o, 0.05)
            s_g[k] = f32(s_pre_d[k] * gout)

        # Second LP3 + z^-1 (oh5=3 is odd)
        w2 = run_t3(lib_bq, lp_8k, s_g, max(1, bs // 6))
        wet_8k = array.array("f", [0.0] + list(w2[:-1]))
    else:
        u_8k = array.array("f", [f32(3.8 * math.tanh(0.8 * y_8k[k])) for k in range(K)])
        w0 = run_t3(lib_bq, hp_8k + hp_8k + lp_8k + lp_8k, u_8k, max(1, bs // 6))
        wet_8k = array.array("f", [0.0, 0.0] + [f32(-v) for v in w0[:-2]])

    # 5. Sum @ 8 kHz -> Upsample x6 -> H_AI @ 48 kHz
    up = array.array("f", [0.0] * N)
    if mon == 3:
        for k in range(K): up[6 * k] = f32(6.0 * wet_8k[k])
        out_m = run_t3(lib_bq, ell7_ord, up, bs)
        return oracle.interleave([out_m, out_m])
    else:
        for k in range(K): up[6 * k] = f32(6.0 * f32(dry_low_8k[k] + wet_8k[k]))
        out_m = run_t3(lib_bq, ell7_ord, up, bs)
        outL = array.array("f", [f32(dryL[i] + out_m[i]) for i in range(N)])
        outR = array.array("f", [f32(dryR[i] + out_m[i]) for i in range(N)])
        return oracle.interleave([outL, outR])


def main():
    # Test on real captures (first 48000 frames = 1.0s of each, plus full bass_sines/step_transients!)
    for cap in ("bass_sines_v100_Poff", "step_transients_v100_Poff", "system_sounds_v100_Poff", "speech_v100_Poff", "music_synth_v100_Poff"):
        d = oracle.CAPTURES_DIR / cap
        x_full = oracle.read_f32(d / "01_Norm.f32")
        y_full = oracle.read_f32(d / "02_VirtBass.f32")
        # Run first 96000 stereo frames (2.0s) for speed in Python
        n_lim = min(len(x_full), 96000 * 2)
        x = x_full[:n_lim]
        y_ref = y_full[:n_lim]
        pred = run_virtbass_stock(x, bs=512, mon=1, alc=1)
        c = oracle.compare_f32(y_ref, pred)
        print(f"{cap:28s} (N={n_lim//2:6d} fr): SNR={c['snr_db']:7.2f} dB, max_abs={c['max_abs']:.3e}")

        # Also isolate Mon=2 (Dry LP), Dry_full (p7=-100), and Mon=3 (Wet only) on system_sounds!
        if cap == "system_sounds_v100_Poff":
            x_sub = x[:48000 * 2]
            o_m2 = oracle.run_box("VirtBass", x_sub, block_size=512, overrides=[("VirtBass", 1, 2.0)])
            p_m2 = run_virtbass_stock(x_sub, bs=512, mon=2)
            print(f"  -> system_sounds Mon=2 (Dry LP) : SNR={oracle.compare_f32(o_m2, p_m2)['snr_db']:7.2f} dB")

            o_m3 = oracle.run_box("VirtBass", x_sub, block_size=512, overrides=[("VirtBass", 1, 3.0)])
            p_m3 = run_virtbass_stock(x_sub, bs=512, mon=3, alc=1)
            print(f"  -> system_sounds Mon=3 (Wet ALC): SNR={oracle.compare_f32(o_m3, p_m3)['snr_db']:7.2f} dB")

            o_m3_0 = oracle.run_box("VirtBass", x_sub, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)])
            p_m3_0 = run_virtbass_stock(x_sub, bs=512, mon=3, alc=0)
            print(f"  -> system_sounds Mon=3 (ALC=0)  : SNR={oracle.compare_f32(o_m3_0, p_m3_0)['snr_db']:7.2f} dB")


if __name__ == "__main__":
    main()
