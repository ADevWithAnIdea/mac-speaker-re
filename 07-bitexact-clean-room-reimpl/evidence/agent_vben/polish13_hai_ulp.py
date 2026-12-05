import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def bump_ulp(x, delta):
    u = struct.unpack("<I", struct.pack("<f", f32(x)))[0]
    # Handle sign-magnitude IEEE-754!
    if u & 0x80000000:
        u = u - delta
    else:
        u = u + delta
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def main():
    # 1. Measure EXACT DC gain of Monitor=2 (x[n] = 1.0f, p3=4, fc=230, bs=1)!
    N_dc = 4096
    s_dc = array.array("f", [1.0] * (N_dc * 2))
    m2_dc = oracle.deinterleave(oracle.run_box("VirtBass", s_dc, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    # Average over last 600 samples (exact multiple of 6, fully settled!)
    dc_meas = sum(m2_dc[3496:4096]) / 600.0
    print(f"=== 1. Measured DC gain of Monitor=2 (bs=1, p3=4, fc=230) = {dc_meas:.10f} (err = {dc_meas - 1.0:+.3e}) ===")
    # Check our LR4_LP(230) DC gain alone!
    lp4 = butt_lp_exact(230.0, 2) * 2
    yl_dc = run_t3(lib_bq, lp4, array.array("f", [1.0] * N_dc), 1)
    lp_dc = sum(yl_dc[3496:4096]) / 600.0
    print(f"       Our LR4_LP(230) DC gain alone                      = {lp_dc:.10f} (err = {lp_dc - 1.0:+.3e})")
    print(f"       Implied H_AI(z=1) DC gain                          = {dc_meas / lp_dc:.10f} (err = {dc_meas/lp_dc - 1.0:+.3e})")

    # Check theoretical f32(scipy) H_AI(z=1) DC gain!
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    g_sc_dc = 1.0
    for i, r in enumerate(sos_sc):
        b0, b1, b2, a1, a2 = f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])
        g_sc_dc *= (b0 + b1 + b2) / (1.0 + a1 + a2)
    print(f"       f32(scipy all_on_s0) H_AI(z=1)                     = {g_sc_dc:.10f} (err = {g_sc_dc - 1.0:+.3e})")

    # 2. Discrete ULP coordinate descent on ALL 11 float32 coeffs of H_AI (evaluated on clean white noise bs=1 AND bs=512)!
    rng = np.random.default_rng(777)
    N = 1024
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_5 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up5[k] = f32(6.0 * yl5[k])

    # Try coordinate descent on BOTH `all_on_s0` perm=(3,2,1,0) AND `unity_DC` perm=(2,3,1,0) AND `all_on_s0` perm=(2,3,1,0)!
    print("\n=== 2. Discrete ULP coordinate descent on H_AI (bs=1 + bs=512 jointly!) ===")
    m1_np = np.array(m2_1, dtype=np.float64)
    m5_np = np.array(m2_5, dtype=np.float64)

    for tag, perm in [("all_s0 (3,2,1,0)", (3, 2, 1, 0)), ("all_s0 (2,3,1,0)", (2, 3, 1, 0)), ("all_s0 (3,1,2,0)", (3, 1, 2, 0)), ("all_s0 (0,1,2,3)", (0, 1, 2, 3))]:
        # Params: [g0, a1_0, b1_1, a1_1, a2_1, b1_2, a1_2, a2_2, b1_3, a1_3, a2_3]
        p = [
            f32(sos_sc[0, 0]), f32(sos_sc[0, 4]),
            f32(sos_sc[1, 1]), f32(sos_sc[1, 4]), f32(sos_sc[1, 5]),
            f32(sos_sc[2, 1]), f32(sos_sc[2, 4]), f32(sos_sc[2, 5]),
            f32(sos_sc[3, 1]), f32(sos_sc[3, 4]), f32(sos_sc[3, 5]),
        ]
        # Start g0 at measured 0x37ace4e5
        p[0] = struct.unpack("<f", struct.pack("<I", 0x37ACE4E5))[0]

        def eval_p(pv):
            secs4 = [
                (pv[0], pv[0], 0.0, pv[1], 0.0),
                (1.0, pv[2], 1.0, pv[3], pv[4]),
                (1.0, pv[5], 1.0, pv[6], pv[7]),
                (1.0, pv[8], 1.0, pv[9], pv[10]),
            ]
            cand = [secs4[i] for i in perm]
            q1 = np.array(run_t3(lib_bq, cand, up1, 1), dtype=np.float64)
            q5 = np.array(run_t3(lib_bq, cand, up5, 512), dtype=np.float64)
            return float(np.sum((m1_np - q1)**2) + np.sum((m5_np - q5)**2))

        cur_loss = eval_p(p)
        for step in (16, 4, 1):
            for _ in range(15):
                improved = False
                for j in range(11):
                    for d in (-step, step):
                        cand_p = list(p)
                        cand_p[j] = bump_ulp(p[j], d)
                        l = eval_p(cand_p)
                        if l < cur_loss:
                            cur_loss = l; p = cand_p; improved = True
                if not improved:
                    break
        secs4 = [
            (p[0], p[0], 0.0, p[1], 0.0),
            (1.0, p[2], 1.0, p[3], p[4]),
            (1.0, p[5], 1.0, p[6], p[7]),
            (1.0, p[8], 1.0, p[9], p[10]),
        ]
        cand = [secs4[i] for i in perm]
        c1 = oracle.compare_f32(m2_1, run_t3(lib_bq, cand, up1, 1))
        c5 = oracle.compare_f32(m2_5, run_t3(lib_bq, cand, up5, 512))
        print(f"  {tag:18s}: bs=1 SNR={c1['snr_db']:7.2f}dB (diffs={c1['diffs']:4d}, ulp={c1['max_ulp']:4d}) | bs=512 SNR={c5['snr_db']:7.2f}dB (diffs={c5['diffs']:4d}, ulp={c5['max_ulp']:4d})")
        if c1["snr_db"] > 128.0:
            print("    params:", [(f32hex(v), f"{v:.9g}") for v in p])


if __name__ == "__main__":
    main()
