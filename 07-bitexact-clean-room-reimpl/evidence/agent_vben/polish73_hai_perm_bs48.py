import array
import ctypes
import itertools
import math
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip

lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def snr_db(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = np.sum((a - b) ** 2)
    return float("inf") if err == 0.0 else 10.0 * math.log10(np.sum(b ** 2) / err)


def run_m2_oracle(x_mono, fc=230.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        inter[2 * i] = x_mono[i]
        inter[2 * i + 1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def run_vdsp(sos, x_arr, bs):
    n = len(x_arr)
    flat = array.array("d")
    for s in sos:
        for v in s:
            flat.append(float(f32(v)))
    out = array.array("f", [0.0] * n)
    c_in = (ctypes.c_float * n).from_buffer(x_arr)
    c_out = (ctypes.c_float * n).from_buffer(out)
    c_c = (ctypes.c_double * len(flat)).from_buffer(flat)
    lib_v.run_vdsp_biquadm1(c_c, len(sos), c_in, c_out, n, bs)
    return np.array(out, dtype=np.float32)


def main():
    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(4096) * 0.25])
    o1 = run_m2_oracle(wn, 230.0, 4.0, 1)
    o4 = run_m2_oracle(wn, 230.0, 4.0, 4)
    o8 = run_m2_oracle(wn, 230.0, 4.0, 8)
    o512 = run_m2_oracle(wn, 230.0, 4.0, 512)

    lp4 = butt_lp_exact(230.0, 2) * 2
    ups = {}
    for bs in (1, 4, 8, 512):
        yl = run_vdsp(lp4, wn, bs)
        up = array.array("f", [0.0] * len(wn))
        for i in range(0, len(wn), 6):
            up[i] = f32(6.0 * float(yl[i]))
        ups[bs] = up

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    eq_g = g_tot ** 0.25
    unit_b = [(1.0, s[1]/s[0], 0.0 if i == 0 else 1.0, s[3], s[4]) for i, s in enumerate(sd)]

    # Pure H_AI bs delta reference
    sos_f64 = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sd], dtype=np.float64)
    dlp41 = sosfilt(sos_f64, np.array(ups[4], dtype=np.float64)) - sosfilt(sos_f64, np.array(ups[1], dtype=np.float64))
    dlp81 = sosfilt(sos_f64, np.array(ups[8], dtype=np.float64)) - sosfilt(sos_f64, np.array(ups[1], dtype=np.float64))
    ora_hai41 = (o4.astype(np.float64) - o1.astype(np.float64)) - dlp41
    ora_hai81 = (o8.astype(np.float64) - o1.astype(np.float64)) - dlp81

    # Sweep all 24 permutations x gain placements!
    results = []
    for perm in itertools.permutations([0, 1, 2, 3]):
        for gm in ["unity_dc", "eq_g", "on_pos0", "on_pos3", "on_s0"]:
            sos = []
            for pos, idx in enumerate(perm):
                u = unit_b[idx]
                if gm == "unity_dc":
                    g = sd[idx][0]
                elif gm == "eq_g":
                    g = eq_g
                elif gm == "on_pos0":
                    g = g_tot if pos == 0 else 1.0
                elif gm == "on_pos3":
                    g = g_tot if pos == 3 else 1.0
                elif gm == "on_s0":
                    g = g_tot if idx == 0 else 1.0
                sos.append((g * u[0], g * u[1], g * u[2], u[3], u[4]))
            y1 = run_vdsp(sos, ups[1], 1)
            y4 = run_vdsp(sos, ups[4], 4)
            y8 = run_vdsp(sos, ups[8], 8)
            # Pure H_AI delta (keep ups[1] fixed!)
            ai1 = y1.astype(np.float64)
            ai4 = run_vdsp(sos, ups[1], 4).astype(np.float64)
            ai8 = run_vdsp(sos, ups[1], 8).astype(np.float64)
            c4 = np.corrcoef(ora_hai41, ai4 - ai1)[0, 1]
            c8 = np.corrcoef(ora_hai81, ai8 - ai1)[0, 1]
            s1 = snr_db(y1, o1)
            s4 = snr_db(y4, o4)
            s8 = snr_db(y8, o8)
            results.append((s8, s4, s1, c4, c8, perm, gm))

    results.sort(reverse=True)
    print("=== Top 15 (perm, gain_mode) ranked by bs=8 SNR ===")
    for s8, s4, s1, c4, c8, perm, gm in results[:15]:
        print(f"  perm={perm} {gm:8s} | bs1={s1:7.2f} bs4={s4:7.2f} bs8={s8:7.2f} | c4_ai={c4:+.4f} c8_ai={c8:+.4f}")

    results.sort(key=lambda r: r[3] + r[4], reverse=True)
    print("\n=== Top 15 (perm, gain_mode) ranked by c4_ai + c8_ai ===")
    for s8, s4, s1, c4, c8, perm, gm in results[:15]:
        print(f"  perm={perm} {gm:8s} | bs1={s1:7.2f} bs4={s4:7.2f} bs8={s8:7.2f} | c4_ai={c4:+.4f} c8_ai={c8:+.4f}")


if __name__ == "__main__":
    main()
