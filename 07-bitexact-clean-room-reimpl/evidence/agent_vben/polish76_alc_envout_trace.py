import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm
from stages.stage02_virtbass import (
    Stage02VirtBass, design_butt_lp_f32, design_butt_hp_f32, design_elliptic_ai_f32
)

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]

# Accelerate vvtanhf
_acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
_acc.vvtanhf.argtypes = [_f32p, _f32p, ctypes.POINTER(ctypes.c_int)]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def ulp_diff(a, b):
    ia = struct.unpack("<i", struct.pack("<f", f32(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", f32(b)))[0]
    if ia < 0: ia = -0x80000000 - ia
    if ib < 0: ib = -0x80000000 - ib
    return ia - ib


def snr_db(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = np.sum((a - b) ** 2)
    return float("inf") if err == 0.0 else 10.0 * math.log10(np.sum(b ** 2) / err)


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
    return out


def env_run(y8, a_att, a_rel, hold_n=4001, thresh=0.9):
    s1 = f32(0.001)
    s2 = f32(0.001)
    hold = hold_n
    a_att = f32(a_att)
    a_rel = f32(a_rel)
    thresh = f32(thresh)
    s1_a = np.zeros(len(y8), dtype=np.float32)
    s2_a = np.zeros(len(y8), dtype=np.float32)
    for k, x in enumerate(y8):
        ax = f32(abs(x))
        s1_old = s1
        if ax > s1:
            s1 = f32(s1 + f32(a_att * f32(ax - s1)))
            c2 = a_att if s1_old > s2 else a_rel
            s2 = f32(s2 + f32(c2 * f32(s1 - s2)))
            hold = hold_n
        else:
            if hold > 0:
                if ax > f32(thresh * s1):
                    hold = hold_n
                else:
                    hold -= 1
            else:
                s1 = f32(s1 + f32(a_rel * f32(ax - s1)))
            s2 = f32(s2 + f32(a_rel * f32(s1 - s2)))
        s1_a[k] = s1
        s2_a[k] = s2
    return s1_a, s2_a


def main():
    sr = 48000.0
    sr8 = 8000.0
    N = 48000
    t = np.arange(N, dtype=np.float64) / sr
    fc = 119.65323638916016
    f_hi = 374.98126220703125
    a_att = f32(1.0 - libm.expf(ctypes.c_float(-2.5)))
    a_rel = f32(1.0 - libm.expf(ctypes.c_float(f32(-1.0 / f32(0.5 * sr8)))))

    lp8 = design_butt_lp_f32(fc, 4, sr) * 2
    # Pre-ALC BP: LR6 HP(fc) @ 8k -> pol=-1 -> z^-1 -> Butt3 LP(f_hi) @ 8k
    wet_pre = design_butt_hp_f32(fc, 3, sr8) * 2 + design_butt_lp_f32(f_hi, 3, sr8)

    for amp in [0.200, 0.201, 0.202, 0.299, 0.300, 0.301]:
        x = [f32(amp * math.sin(2.0 * math.pi * 60.0 * ti)) for ti in t]
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N):
            inter[2 * i] = x[i]
            inter[2 * i + 1] = x[i]

        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=512, overrides=[
            ("VirtBass", 1, 3.0),
        ]), 2)[0], dtype=np.float32)
        st = Stage02VirtBass(monitor=3)
        mod = np.array(oracle.deinterleave(st.process_interleaved(inter, block_size=512), 2)[0], dtype=np.float32)

        # Trace y8 -> env_in -> u -> nld -> s_pre -> env_out!
        yl = run_vdsp(lp8, array.array("f", x), 512)
        y8 = np.array([yl[i] for i in range(0, N, 6)], dtype=np.float32)
        s1_i, s2_i = env_run(y8, a_att, a_rel)

        # Compute u, nld
        n8 = len(y8)
        u_arr = array.array("f", [0.0] * n8)
        for k in range(n8):
            d = float(s2_i[k]) if float(s2_i[k]) > 0.05 else 0.05
            invd = f32(1.0 / f32(d))
            u = f32(float(y8[k]) * invd)
            if u > 1.2: u = 1.2
            if u < -1.2: u = -1.2
            u_arr[k] = f32(0.8 * u)
        th_arr = array.array("f", [0.0] * n8)
        cnt = ctypes.c_int(n8)
        _acc.vvtanhf((ctypes.c_float * n8).from_buffer(th_arr), (ctypes.c_float * n8).from_buffer(u_arr), ctypes.byref(cnt))
        nld = array.array("f", [f32(3.8 * th_arr[k]) for k in range(n8)])
        # Run LR6 HP -> pol -1 -> z^-1 -> Butt3 LP (note: Stage02 splits LR6 HP and Butt3 LP? Let's check!)
        hp6 = design_butt_hp_f32(fc, 3, sr8) * 2
        lp3 = design_butt_lp_f32(f_hi, 3, sr8)
        h_out = run_vdsp(hp6, nld, 86)  # approx chunk
        # Wait: exact chunk sizes for bs=512! 512/6 = 86, 85, 85...
        # Let's just trace with bs=512 exact chunking for s_pre!
        h_pol = array.array("f", [0.0] * n8)
        for k in range(1, n8):
            h_pol[k] = f32(-h_out[k - 1])
        s_pre = np.array(run_vdsp(lp3, h_pol, 86), dtype=np.float32)
        s1_o, s2_o = env_run(s_pre, a_att, a_rel)

        # Check where s2_o stops moving!
        nz = np.where(np.diff(s2_o) != 0)[0]
        last_move_o = int(nz[-1]) + 1 if len(nz) > 0 else 0
        nz_i = np.where(np.diff(s2_i) != 0)[0]
        last_move_i = int(nz_i[-1]) + 1 if len(nz_i) > 0 else 0

        # Check ratio mod/ora in steady state (last 0.5s)!
        # Compute gain ratio (ora / mod) by least squares on last 24000 samples!
        m_ss = mod[-24000:].astype(np.float64)
        o_ss = ora[-24000:].astype(np.float64)
        g_ratio = float(np.dot(o_ss, m_ss) / np.dot(m_ss, m_ss))
        resid_after_gain = snr_db(m_ss * g_ratio, o_ss)

        # Also check gain ratio in EVERY 0.1s window!
        w_ratios = []
        for w in range(10):
            ms = mod[w*4800:(w+1)*4800].astype(np.float64)
            os = ora[w*4800:(w+1)*4800].astype(np.float64)
            gr = float(np.dot(os, ms) / (np.dot(ms, ms) + 1e-30))
            w_ratios.append((gr - 1.0) * 1e6)
        wr_str = " ".join(f"{v:+6.1f}" for v in w_ratios)

        print(f"\n=== amp={amp:.3f} | full SNR={snr_db(mod, ora):6.2f} dB | ss gain_diff={(g_ratio-1)*1e6:+.2f} ppm | ss SNR after gain={resid_after_gain:6.2f} dB ===")
        print(f"  0.1s gain_diff (ppm): [{wr_str}]")
        print(f"  env_in : last_move={last_move_i:4d}, s1={f32hex(s1_i[-1])}, s2={f32hex(s2_i[-1])}, ulp(s2-s1)={ulp_diff(s2_i[-1], s1_i[-1]):+d}")
        print(f"  env_out: last_move={last_move_o:4d}, s1={f32hex(s1_o[-1])}, s2={f32hex(s2_o[-1])}, ulp(s2-s1)={ulp_diff(s2_o[-1], s1_o[-1]):+d}")
        # Print s2_o at k = 200, 400, 800, 1600, 2400, 3200, 4800, 7999
        for k in [200, 400, 800, 1600, 2400, 3200, 7999]:
            print(f"    k={k:4d}: s1_o={s1_o[k]:.7f} ({f32hex(s1_o[k])}) s2_o={s2_o[k]:.7f} ({f32hex(s2_o[k])}) ulp(s2-s1)={ulp_diff(s2_o[k], s1_o[k]):+d}")


if __name__ == "__main__":
    main()
