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


def env_trace(y8, a_att, a_rel, hold_n=4001, thresh=0.9):
    s1 = f32(0.001)
    s2 = f32(0.001)
    hold = hold_n
    a_att = f32(a_att)
    a_rel = f32(a_rel)
    thresh = f32(thresh)
    s1_arr = np.zeros(len(y8), dtype=np.float32)
    s2_arr = np.zeros(len(y8), dtype=np.float32)
    attacks = []
    for k, x in enumerate(y8):
        ax = f32(abs(x))
        s1_old = s1
        if ax > s1:
            s1 = f32(s1 + f32(a_att * f32(ax - s1)))
            c2 = a_att if s1_old > s2 else a_rel
            s2 = f32(s2 + f32(c2 * f32(s1 - s2)))
            hold = hold_n
            if k < 4800 or (k >= 4800 and len(attacks) < 30):
                attacks.append((k, ax, s1_old, s1, s2, c2 == a_att))
        else:
            if hold > 0:
                if ax > f32(thresh * s1):
                    hold = hold_n
                else:
                    hold -= 1
            else:
                s1 = f32(s1 + f32(a_rel * f32(ax - s1)))
            s2 = f32(s2 + f32(a_rel * f32(s1 - s2)))
        s1_arr[k] = s1
        s2_arr[k] = s2
    return s1_arr, s2_arr, attacks


def main():
    sr = 48000.0
    N = 48000  # 1.0 sec = 8000 samples @ 8 kHz
    t = np.arange(N, dtype=np.float64) / sr
    # Stock AID37 params:
    fc = 119.65323638916016
    a_att = f32(1.0 - libm.expf(ctypes.c_float(-2.5)))
    a_rel = f32(1.0 - libm.expf(ctypes.c_float(f32(-1.0 / f32(0.5 * 8000.0)))))
    print(f"a_att = {a_att:.10e} ({f32hex(a_att)}), a_rel = {a_rel:.10e} ({f32hex(a_rel)})")

    lp8 = design_butt_lp_f32(fc, 4, sr) * 2

    for amp in [0.200, 0.201, 0.202, 0.299, 0.300, 0.301]:
        x = [f32(amp * math.sin(2.0 * math.pi * 60.0 * ti)) for ti in t]
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N):
            inter[2 * i] = x[i]
            inter[2 * i + 1] = x[i]

        # Oracle Monitor=3 (ALC=1, NLD=3, stock params!)
        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=512, overrides=[
            ("VirtBass", 1, 3.0),
        ]), 2)[0], dtype=np.float32)

        # Stage02VirtBass Monitor=3
        st = Stage02VirtBass(monitor=3)
        mod = np.array(oracle.deinterleave(st.process_interleaved(inter, block_size=512), 2)[0], dtype=np.float32)

        # Trace y8 and env_in!
        yl = run_vdsp(lp8, array.array("f", x), 512)
        y8 = np.array([yl[i] for i in range(0, N, 6)], dtype=np.float32)
        s1, s2, attacks = env_trace(y8, a_att, a_rel)

        # Time-windowed SNR (every 0.1s = 4800 samples @ 48k = 800 samples @ 8k)
        win_snrs = []
        for w in range(10):
            i0, i1 = w * 4800, (w + 1) * 4800
            win_snrs.append(snr_db(mod[i0:i1], ora[i0:i1]))
        win_str = " ".join(f"{v:5.1f}" for v in win_snrs)
        max_y8 = float(np.max(np.abs(y8)))
        print(f"\n=== amp={amp:.3f} | full SNR={snr_db(mod, ora):6.2f} dB | 0.1s windows: [{win_str}] ===")
        print(f"  max|y8|={max_y8:.9f} ({f32hex(max_y8)}) | s1[-1]={s1[-1]:.9f} ({f32hex(s1[-1])}) | s2[-1]={s2[-1]:.9f} ({f32hex(s2[-1])}) | ulp(s2-s1)={ulp_diff(s2[-1], s1[-1]):+d}")
        # Print s1, s2 at k = 200, 400, 800, 1600, 3200, 4800, 7999
        for k in [200, 400, 800, 1600, 3200, 4800, 7999]:
            print(f"    k={k:4d}: s1={s1[k]:.9f} ({f32hex(s1[k])}) s2={s2[k]:.9f} ({f32hex(s2[k])}) ulp(s2-s1)={ulp_diff(s2[k], s1[k]):+d} ulp(s1-max)={ulp_diff(s1[k], max_y8):+d}")
        print(f"  Total attacks={len(attacks)}; last 6 attacks:")
        for k, ax, s1o, s1n, s2n, c2a in attacks[-6:]:
            print(f"    k={k:4d}: ax={ax:.9f} ({f32hex(ax)}) s1: {f32hex(s1o)}->{f32hex(s1n)} s2={f32hex(s2n)} c2_att={c2a}")


if __name__ == "__main__":
    main()
