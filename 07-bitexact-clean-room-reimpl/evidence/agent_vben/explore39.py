import array
import cmath
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos
from explore35 import eval_sos_freq


def butt_sos(f0, order, hp, sr=8000.0):
    k = math.tan(math.pi * f0 / sr)
    sos = []
    for j in range(order // 2):
        d = 2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * order))
        k2 = k * k; norm = 1.0 / (1.0 + d * k + k2)
        a1 = 2.0 * (k2 - 1.0) * norm; a2 = (1.0 - d * k + k2) * norm
        if hp: sos.append((norm, -2.0 * norm, norm, a1, a2))
        else:  sos.append((k2 * norm, 2.0 * k2 * norm, k2 * norm, a1, a2))
    if order % 2 == 1:
        norm = 1.0 / (1.0 + k); a1 = (k - 1.0) * norm
        if hp: sos.append((norm, -norm, 0.0, a1, 0.0))
        else:  sos.append((k * norm, k * norm, 0.0, a1, 0.0))
    return sos


def tanh_harmonics(A, b=0.8):
    K = 512
    a1 = a3 = a5 = 0.0
    for i in range(K):
        th = 2.0 * math.pi * i / K
        y = 3.8 * math.tanh(b * A * math.sin(th))
        a1 += y * math.sin(th)
        a3 += y * math.sin(3 * th)
        a5 += y * math.sin(5 * th)
    return 2 * a1 / K, 2 * a3 / K, 2 * a5 / K


def solve_drive_from_ratio(target_raw_r31):
    lo, hi = 0.01, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        a1, a3, _ = tanh_harmonics(mid)
        if abs(a3 / a1) < target_raw_r31: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def main():
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    fhi = float(params[4]["val"])
    bp_sos = butt_sos(fc, 3, True, 8000.0) * 2 + butt_sos(fhi, 3, False, 8000.0) * 2

    print("=== 1. Exact pre-NLD drive A_drive at 40 Hz, 60 Hz, 80 Hz (from measured a3/a1) ===")
    measured_r31 = [(40.0, 16.071274), (60.0, 2.533913), (80.0, 0.491388)]
    for f0, r31_meas in measured_r31:
        H1 = abs(eval_sos_freq(bp_sos, f0, 8000.0) * eval_sos_freq(ell7, f0, 48000.0))
        H3 = abs(eval_sos_freq(bp_sos, 3 * f0, 8000.0) * eval_sos_freq(ell7, 3 * f0, 48000.0))
        raw_r31 = r31_meas / (H3 / H1)
        A_drv = solve_drive_from_ratio(raw_r31)
        print(f"  f0={f0:5.1f} Hz: H3/H1={H3/H1:9.4f} -> raw a3/a1={raw_r31:.7f} -> A_drive={A_drv:.7f} (RMS={A_drv/math.sqrt(2):.7f}, b*A={0.8*A_drv:.7f})")

    print("\n=== 2. Compare PEAK vs RMS vs MEAN(|x|) of m3 vs m2 at t = 4.8 s for ALL 4 NLDs (0,1,2,3) ===")
    sr = 48000
    L5 = 5 * sr
    s5 = array.array("f", [0.0] * (L5 * 2))
    for i in range(L5):
        v = 0.5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s5[2 * i] = v; s5[2 * i + 1] = v
    m2 = oracle.deinterleave(oracle.run_box("VirtBass", s5[:48000 * 2], block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    seg2 = m2[40000:48000]
    pk2 = max(abs(x) for x in seg2)
    rms2 = math.sqrt(sum(x * x for x in seg2) / len(seg2))
    abs2 = sum(abs(x) for x in seg2) / len(seg2)
    print(f"  m2 (60 Hz amp=0.5): peak={pk2:.6f} rms={rms2:.6f} mean|x|={abs2:.6f}")
    for nld in (0, 1, 2, 3):
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", s5, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, float(nld))
        ]), 2)[0]
        seg3 = m3[232000:240000]
        pk3 = max(abs(x) for x in seg3)
        rms3 = math.sqrt(sum(x * x for x in seg3) / len(seg3))
        abs3 = sum(abs(x) for x in seg3) / len(seg3)
        print(f"  NLD={nld}: peak={pk3:.6f} (rat={pk3/pk2:.5f}) | rms={rms3:.6f} (rat={rms3/rms2:.5f}) | mean|x|={abs3:.6f} (rat={abs3/abs2:.5f})")

    print("\n=== 3. Trace tiny 1e-5 60 Hz sine over 0..3.0s to measure EXACT hold & release of ALC! ===")
    L3 = 3 * sr
    s_tiny = array.array("f", [0.0] * (L3 * 2))
    for i in range(L3):
        v = 1e-5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_tiny[2 * i] = v; s_tiny[2 * i + 1] = v
    m3_0 = oracle.deinterleave(oracle.run_box("VirtBass", s_tiny, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)]), 2)[0]
    m3_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_tiny, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0)]), 2)[0]
    for t_ms in (100, 400, 480, 490, 500, 510, 520, 550, 600, 700, 800, 1000, 1500, 2000, 2500, 2900):
        idx = int(t_ms * 48)
        r0 = math.sqrt(sum(x * x for x in m3_0[idx:idx + 800]) / 800)
        r1 = math.sqrt(sum(x * x for x in m3_1[idx:idx + 800]) / 800)
        print(f"  tiny t={t_ms:4d} ms: g_tot = r1/r0 = {r1/r0:.7f}")

    # Find the EXACT sample where tiny m3_1 / m3_0 first deviates from 0.400000!
    print("\n=== 4. Exact sample where tiny 1e-5 m3_1/m3_0 deviates from 0.400000! ===")
    for i in range(23000, 26000, 6):
        if abs(m3_0[i]) > 1e-8:
            rat = m3_1[i] / m3_0[i]
            if abs(rat - 0.4) > 1e-4:
                print(f"  FIRST DEVIATION at n={i} (t={i/48.0:.3f} ms, k_8k={i//6}): rat={rat:.7f}")
                for j in range(max(0, i - 60), min(L3, i + 120), 12):
                    if abs(m3_0[j]) > 1e-8:
                        print(f"    n={j:5d} (k_8k={j//6:4d}, t={j/48.0:7.3f} ms): rat={m3_1[j]/m3_0[j]:.7f}")
                break

    print("\n=== 5. Check ALC=1 with NLD=3 at 60 Hz with a 1-second silence BEFORE the sine! ===")
    # WHOA! If we put 1.5 seconds of SILENCE before the 60 Hz sine, the initial 500ms hold will already have expired!
    L4 = 4 * sr
    s_del = array.array("f", [0.0] * (L4 * 2))
    for i in range(sr * 2, L4):  # sine starts at t = 2.0 s!
        v = 0.5 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_del[2 * i] = v; s_del[2 * i + 1] = v
    m3_del = oracle.deinterleave(oracle.run_box("VirtBass", s_del, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 3.0)
    ]), 2)[0]
    for dt_ms in (20, 50, 100, 200, 500, 700, 1000, 1500, 1900):
        idx = 2 * sr + int(dt_ms * 48)
        rms = math.sqrt(sum(x * x for x in m3_del[idx:idx + 800]) / 800)
        print(f"  after 2s silence, dt={dt_ms:4d} ms: rms={rms:.6f}")


if __name__ == "__main__":
    main()
