import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def step_ulp(x, delta):
    i = struct.unpack("<i", struct.pack("<f", f32(x)))[0]
    if i < 0:
        i = -0x80000000 - i
    i += delta
    if i < 0:
        i = -0x80000000 - i
    return struct.unpack("<f", struct.pack("<i", i))[0]


def main():
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    s_all0 = [(f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))] + [
        (f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in sd[1:]
    ]
    cand0 = [s_all0[i] for i in (3, 2, 1, 0)]

    # 1. Compare m2_imp at bs=1, 4, 8, 512!
    N_imp = 256
    s_imp = array.array("f", [0.0] * (N_imp * 2)); s_imp[0] = 1.0; s_imp[1] = 1.0
    xm_i = array.array("f", [0.0] * N_imp); xm_i[0] = 1.0
    lp4 = butt_lp_exact(230.0, 2) * 2

    print("=== 1. m2_imp (fc=230, p3=4) across bs = 1, 4, 8, 512 ===")
    for bs in [1, 4, 8, 512]:
        m2 = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=bs, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        yl = run_t3(lib_bq, lp4, xm_i, bs)
        up = array.array("f", [0.0] * N_imp)
        for k in range(0, N_imp, 6): up[k] = f32(6.0 * yl[k])
        q = run_t3(lib_bq, cand0, up, bs)
        st = oracle.compare_f32(m2, q)
        ulps = [ulp_diff(q[n], m2[n]) for n in range(16)]
        print(f"  bs={bs:3d}: snr={st['snr_db']:6.2f} dB, max_abs={st['max_abs']:.3e}, max_ulp={st['max_ulp']:5d} | ulp[0..15]={ulps}")

    # 2. Check across different (fc, p3) on impulse (bs=1 and bs=512)!
    print("\n=== 2. m2_imp across (fc, p3) at bs=1 & bs=512 ===")
    for fc in [60.0, 119.65323638916016, 230.0]:
        for p3 in [4, 8]:
            lp = butt_lp_exact(fc, p3 // 2) * 2
            for bs in [1, 512]:
                m2 = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=bs, overrides=[
                    ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, float(p3))
                ]), 2)[0]
                yl = run_t3(lib_bq, lp, xm_i, bs)
                up = array.array("f", [0.0] * N_imp)
                for k in range(0, N_imp, 6): up[k] = f32(6.0 * yl[k])
                q = run_t3(lib_bq, cand0, up, bs)
                st = oracle.compare_f32(m2, q)
                ulps = [ulp_diff(q[n], m2[n]) for n in range(12)]
                print(f"  fc={fc:6.2f} p3={p3} bs={bs:3d}: snr={st['snr_db']:6.2f} dB, max_ulp={st['max_ulp']:5d} | ulp[0..11]={ulps}")

    # 3. Check if ULP coordinate descent on ALL 4 sections (b0, b1, b2, a1, a2) starting from NAIVE-u on_s0 (3,2,1,0)
    #    AND from unity_DC (3,2,1,0) breaks through to >150 dB / 0 ULP!!
    #    Wait: optimize on BOTH bs=1 AND bs=512 white noise + impulse!
    N_wn = 2048
    rng = np.random.default_rng(777)
    s_wn = array.array("f", [0.0] * (N_wn * 2))
    xm_w = array.array("f", [0.0] * N_wn)
    for i in range(N_wn):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm_w[i] = v
    m2_w1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_w5 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    yl_w1 = run_t3(lib_bq, lp4, xm_w, 1)
    yl_w5 = run_t3(lib_bq, lp4, xm_w, 512)
    up_w1 = array.array("f", [0.0] * N_wn); up_w5 = array.array("f", [0.0] * N_wn)
    for k in range(0, N_wn, 6):
        up_w1[k] = f32(6.0 * yl_w1[k]); up_w5[k] = f32(6.0 * yl_w5[k])

    m2_i1 = oracle.deinterleave(oracle.run_box("VirtBass", s_imp, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    yl_i1 = run_t3(lib_bq, lp4, xm_i, 1)
    up_i1 = array.array("f", [0.0] * N_imp)
    for k in range(0, N_imp, 6): up_i1[k] = f32(6.0 * yl_i1[k])

    m2_w1_np = np.array(m2_w1, dtype=np.float64)
    m2_w5_np = np.array(m2_w5, dtype=np.float64)
    m2_i1_np = np.array(m2_i1, dtype=np.float64)

    def loss(secs):
        q1 = np.array(run_t3(lib_bq, secs, up_w1, 1), dtype=np.float64)
        q5 = np.array(run_t3(lib_bq, secs, up_w5, 512), dtype=np.float64)
        qi = np.array(run_t3(lib_bq, secs, up_i1, 1), dtype=np.float64)
        return np.sum((q1 - m2_w1_np)**2) + np.sum((q5 - m2_w5_np)**2) + 1e4 * np.sum((qi - m2_i1_np)**2)

    print("\n=== 3. Discrete ULP coordinate descent (coupled b0=b2 for 2nd-order, b0=b1 for 1st-order) ===")
    for name, init_secs in [
        ("NAIVE-u on_s0 (3,2,1,0)", cand0),
        ("NAIVE-u unity_DC (3,2,1,0)", [tuple(f32(v) for v in sd[i]) for i in (3, 2, 1, 0)]),
    ]:
        cur = [list(s) for s in init_secs]
        cur_loss = loss(cur)
        for rnd in range(8):
            improved = False
            for si in range(4):
                # params to perturb: for 1st-order (b2==0, a2==0): (b0=b1, a1); for 2nd-order: (b0=b2, b1, a1, a2)
                is_1st = (cur[si][2] == 0.0 and cur[si][4] == 0.0)
                if is_1st:
                    groups = [([0, 1], "b0=b1"), ([3], "a1")]
                else:
                    groups = [([0, 2], "b0=b2"), ([1], "b1"), ([3], "a1"), ([4], "a2")]
                for idxs, pname in groups:
                    for step in [-1, 1, -2, 2, -4, 4]:
                        cand = [list(s) for s in cur]
                        for k in idxs:
                            cand[si][k] = step_ulp(cur[si][k], step)
                        lv = loss(cand)
                        if lv < cur_loss * (1.0 - 1e-9):
                            cur = cand; cur_loss = lv; improved = True
                            break
            if not improved:
                break
        q1 = run_t3(lib_bq, cur, up_w1, 1)
        q5 = run_t3(lib_bq, cur, up_w5, 512)
        qi = run_t3(lib_bq, cur, up_i1, 1)
        st1 = oracle.compare_f32(m2_w1, q1)
        st5 = oracle.compare_f32(m2_w5, q5)
        sti = oracle.compare_f32(m2_i1, qi)
        print(f"  {name}:")
        print(f"    imp={sti['snr_db']:6.2f} (diffs={sti['diffs']}/{len(m2_i1)}, u={sti['max_ulp']}) | bs1={st1['snr_db']:6.2f} (diffs={st1['diffs']}/{len(m2_w1)}, u={st1['max_ulp']}) | bs512={st5['snr_db']:6.2f} (diffs={st5['diffs']}/{len(m2_w5)}, u={st5['max_ulp']})")
        for si in range(4):
            d = [ulp_diff(cur[si][k], init_secs[si][k]) for k in range(5)]
            print(f"    sec[{si}] delta_ulps = {d}")


if __name__ == "__main__":
    main()
