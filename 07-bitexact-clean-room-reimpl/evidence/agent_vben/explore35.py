import array
import cmath
import ctypes
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos, run_t3, run_bqm


def eval_sos_freq(sos, f, sr):
    z1 = cmath.exp(-1j * 2.0 * math.pi * f / sr)
    z2 = z1 * z1
    H = 1.0 + 0j
    for (b0, b1, b2, a1, a2) in sos:
        H *= (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
    return H


def dft_harmonics(sig, f0, sr=48000.0, n_harm=9):
    period = sr / f0
    n_per = int((len(sig) // 2) // period)
    start = len(sig) - int(round(n_per * period))
    L = len(sig) - start
    res = {}
    for k in range(1, n_harm + 1):
        w = -2.0 * math.pi * (k * f0) / sr
        re = im = 0.0
        for n in range(L):
            x = sig[start + n]
            ang = w * (start + n)
            re += x * math.cos(ang)
            im += x * math.sin(ang)
        res[k] = complex(2.0 * re / L, 2.0 * im / L)
    return res


def main():
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    fhi = float(params[4]["val"])

    # 1. Inspect ALL 8 NLD types (param 9 = 0..7) on a 60 Hz sine (amp=0.5, ALC=0)!
    print("=== 1. Survey all 8 NLD types (p9 = 0..7) at 60 Hz, amp=0.5, ALC=0 ===")
    M = 8000
    s60 = array.array("f", [0.0] * (M * 2))
    for i in range(M):
        v = 0.5 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0)
        s60[2 * i] = v; s60[2 * i + 1] = v
    m2 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    h2 = dft_harmonics(m2, 60.0, n_harm=1)
    a_in = abs(h2[1]) / abs(eval_sos_freq(ell7, 60.0, 48000.0))
    print(f"  Input 60 Hz at 8 kHz amplitude = {a_in:.8f}")

    # Build exact Wet BP at 8 kHz (LR6_HP(fc) * LR6_LP(fhi) * z_8k^-2)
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

    bp_sos = butt_sos(fc, 3, True, 8000.0) * 2 + butt_sos(fhi, 3, False, 8000.0) * 2

    for nld in range(8):
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", s60, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, float(nld))
        ]), 2)[0]
        h3 = dft_harmonics(m3, 60.0, n_harm=5)
        raw = []
        for k in range(1, 6):
            fk = k * 60.0
            H_tot = eval_sos_freq(bp_sos, fk, 8000.0) * eval_sos_freq(ell7, fk, 48000.0)
            raw.append(abs(h3[k]) / abs(H_tot))
        print(f"  NLD={nld}: 1f={raw[0]:.6f} 2f={raw[1]:.6f} 3f={raw[2]:.6f} 4f={raw[3]:.6f} 5f={raw[4]:.6f}")

    # 2. High-precision measurement of NLD=3 harmonics (WITH ell7 compensated!) across A = 0.05..10.0!
    print("\n=== 2. Exact NLD=3 Fourier harmonics (ell7 & BP compensated) for A = 0.1..10.0 ===")
    meas = []
    for amp in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        s = array.array("f", [0.0] * (M * 2))
        for i in range(M):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0)
            s[2 * i] = v; s[2 * i + 1] = v
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        h3 = dft_harmonics(m3, 60.0, n_harm=7)
        A_in = amp * (a_in / 0.5)
        raw = {}
        for k in (1, 3, 5, 7):
            fk = k * 60.0
            H_tot = eval_sos_freq(bp_sos, fk, 8000.0) * eval_sos_freq(ell7, fk, 48000.0)
            raw[k] = abs(h3[k]) / abs(H_tot)
        meas.append((A_in, raw))
        print(f"  A={A_in:7.4f}: a1={raw[1]:.7f} (a1/A={raw[1]/A_in:.6f}) | a3={raw[3]:.7f} (a3/a1={raw[3]/raw[1]:.6f}) | a5={raw[5]:.7f} (a5/a1={raw[5]/raw[1]:.6f}) | a7={raw[7]:.7f}")

    # 3. Test candidate analytical NLD=3 functions against ALL measured (a1, a3, a5, a7)!
    print("\n=== 3. Fit candidate analytical odd waveshapers to NLD=3 ===")
    def eval_nld_harmonics(fn, A):
        K = 256
        a1 = a3 = a5 = a7 = 0.0
        for i in range(K):
            th = 2.0 * math.pi * i / K
            y = fn(A * math.sin(th))
            a1 += y * math.sin(th)
            a3 += y * math.sin(3 * th)
            a5 += y * math.sin(5 * th)
            a7 += y * math.sin(7 * th)
        return abs(2 * a1 / K), abs(2 * a3 / K), abs(2 * a5 / K), abs(2 * a7 / K)

    # Fit scale M and drive b for each family:
    # Small signal slope c1 = 3.040000 -> M = 3.04 / b (for tanh, atan, erf, x/sqrt(1+x^2), x/(1+|x|), sin, etc.)
    c1 = 3.04
    families = [
        ("M * tanh(b*x)",            lambda b: (lambda x: (c1 / b) * math.tanh(b * x))),
        ("M * atan(b*x)",            lambda b: (lambda x: (c1 / b) * math.atan(b * x))),
        ("M * erf(b*x)",             lambda b: (lambda x: (c1 / (b * 2.0 / math.sqrt(math.pi))) * math.erf(b * x))),
        ("M * (b*x)/sqrt(1+(b*x)^2)",lambda b: (lambda x: (c1 / b) * (b * x) / math.sqrt(1.0 + (b * x) ** 2))),
        ("M * (b*x)/(1+|b*x|)",      lambda b: (lambda x: (c1 / b) * (b * x) / (1.0 + abs(b * x)))),
        ("M * (b*x)/(1+(b*x)^2)",    lambda b: (lambda x: (c1 / b) * (b * x) / (1.0 + (b * x) ** 2))),
        ("M * asinh(b*x)",           lambda b: (lambda x: (c1 / b) * math.asinh(b * x))),
        ("softclip x - (b*x)^3/3",   lambda b: (lambda x: (c1 / b) * (max(-1.0, min(1.0, b * x)) - (max(-1.0, min(1.0, b * x)) ** 3) / 3.0))),
        # Larsen & Aarts "Exponential 2" / "Clipper" / "Arc tangent square root" (ATSR):
        # ATSR: 2.5 * atan(0.9*x) + 2.5 * sqrt(1 - (0.9*x)^2) - 2.5  (wait that's mixed even+odd, not pure odd!)
        # Pure odd Larsen & Aarts: (1 - exp(-|b*x|))*sign(x) ? Check!
        ("M * sign(x)*(1-exp(-b|x|))", lambda b: (lambda x: (c1 / b) * math.copysign(1.0 - math.exp(-b * abs(x)), x))),
        # Hyperbolic / rational: x * (1 + k*x^2) / ... or x / (1 + (b*x)^4)^(1/4)
        ("M * bx / (1+(bx)^4)^(1/4)", lambda b: (lambda x: (c1 / b) * (b * x) / ((1.0 + (b * x) ** 4) ** 0.25))),
        ("M * bx / (1+(bx)^2)^(1/3)", lambda b: (lambda x: (c1 / b) * (b * x) / ((1.0 + (b * x) ** 2) ** (1.0 / 3.0)))),
    ]
    for name, mk in families:
        # 1D golden-section search on b in [0.1, 3.0]
        lo, hi = 0.05, 3.0
        for _ in range(40):
            m1 = lo + (hi - lo) * 0.382
            m2 = lo + (hi - lo) * 0.618
            def loss(b):
                fn = mk(b)
                err = 0.0
                for A_in, raw in meas:
                    p1, p3, p5, p7 = eval_nld_harmonics(fn, A_in)
                    err += (p1 - raw[1]) ** 2 + (p3 - raw[3]) ** 2 + (p5 - raw[5]) ** 2
                return math.sqrt(err / len(meas))
            if loss(m1) < loss(m2): hi = m2
            else: lo = m1
        b_opt = 0.5 * (lo + hi)
        fn = mk(b_opt)
        l_opt = math.sqrt(sum((eval_nld_harmonics(fn, A)[0] - r[1])**2 + (eval_nld_harmonics(fn, A)[1] - r[3])**2 + (eval_nld_harmonics(fn, A)[2] - r[5])**2 for A, r in meas) / len(meas))
        M_opt = c1 / b_opt
        print(f"  {name:30s}: b={b_opt:.6f}, M={M_opt:.6f}, rms_err={l_opt:.6e}")


if __name__ == "__main__":
    main()
