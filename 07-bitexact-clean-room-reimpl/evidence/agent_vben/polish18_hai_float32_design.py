import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import ellip, ellipap, lp2lp_zpk, bilinear_zpk, zpk2sos, sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact

lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def ulp_diff(a, b):
    ia = struct.unpack("<i", struct.pack("<f", f32(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", f32(b)))[0]
    if ia < 0: ia = -0x80000000 - ia
    if ib < 0: ib = -0x80000000 - ib
    return ia - ib


def main():
    # 0. Check tanf(pi/12) vs tan(pi/12) and prewarped frequency!
    pi_f = f32(math.pi)
    w_d = math.tan(math.pi * 2000.0 / 48000.0)
    w_f1 = libm.tanf(ctypes.c_float(f32(pi_f * f32(2000.0 / 48000.0))))
    w_f2 = libm.tanf(ctypes.c_float(f32(f32(pi_f * 2000.0) / 48000.0)))
    w_f3 = libm.tanf(ctypes.c_float(f32(math.pi / 12.0)))
    w_f4 = math.tan(f32(math.pi / 12.0))
    print("=== 0. Prewarp tan(pi/12) variants ===")
    for name, w in [("f64", w_d), ("tanf(pi_f*(2k/48k)_f)", w_f1), ("tanf((pi_f*2k)_f/48k)", w_f2), ("tanf(f32(pi/12))", w_f3), ("tan(f32(pi/12))", w_f4)]:
        fp_eq = math.atan(w) * 48000.0 / math.pi
        z, p, k = ellipap(7, 1.0, 100.0)
        zb, pb, kb = bilinear_zpk(*lp2lp_zpk(z, p, k, 2.0 * w), fs=1.0)
        print(f"  {name:24s}: w={w:.10f} (rel={(w-w_d)/w_d*1e6:+.4f} ppm) -> kb={kb:.10e} ({f32hex(kb)}, ulp_vs_oracle={ulp_diff(kb, 2.0610585e-5):+3d})")

    # Also check: what if analog prototype is transformed with float32 bilinear (each section separately in f32!)?
    z, p, k = ellipap(7, 1.0, 100.0)
    # Pair analog poles/zeros into 1st-order + 3 2nd-order sections
    p_real = [x.real for x in p if abs(x.imag) < 1e-12][0]
    p_conj = sorted([x for x in p if x.imag > 1e-12], key=lambda c: c.imag)
    z_conj = sorted([x for x in z if x.imag > 1e-12], key=lambda c: -c.imag)  # largest wz paired with lowest-Q pole
    # Actually match scipy's pairing:
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    # Analog normalized sections:
    # s0: H0(s) = -p_real / (s - p_real)
    # sj: Hj(s) = (|pj|^2 / |zj|^2) * (s^2 + |zj|^2) / (s^2 - 2 Re(pj) s + |pj|^2)
    # Verify DC gain of analog sections = 1.0 (for odd order N=7, H(0) = 1.0!)
    # Check pairing against scipy:
    print("\n=== 1. Analog prototype sections (normalized to DC=1 each) ===")
    # Match each analog (p, z) pair to scipy's digital sos
    pairs = []
    for si in range(1, 4):
        target_a2 = sos_sc[si, 5]
        target_b1 = sos_sc[si, 1]
        best_p = min(p_conj, key=lambda c: abs(abs((1 + w_d * c) / (1 - w_d * c))**2 - target_a2))
        best_z = min(z_conj, key=lambda c: abs(-2 * ((1 + w_d * c) / (1 - w_d * c)).real - target_b1))
        pairs.append((best_p, best_z))
        print(f"  s{si}: sp=({best_p.real:+.10f}, {best_p.imag:+.10f}), wz={best_z.imag:.10f}, Q={abs(best_p)/(-2*best_p.real):.6f}")
    print(f"  s0: sp_real={p_real:+.10f}")

    # Load white noise + impulse oracle targets (bs=1, 4, 512)
    rng = np.random.default_rng(777)
    N = 4096
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_4 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=4, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_5 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    lp4 = butt_lp_exact(230.0, 2) * 2
    yl1 = run_t3(lib_bq, lp4, xm, 1)
    yl4 = run_t3(lib_bq, lp4, xm, 4)
    yl5 = run_t3(lib_bq, lp4, xm, 512)
    up1 = array.array("f", [0.0] * N); up4 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
    for k in range(0, N, 6):
        up1[k] = f32(6.0 * yl1[k]); up4[k] = f32(6.0 * yl4[k]); up5[k] = f32(6.0 * yl5[k])

    # Build analog-to-digital BLT in BOTH f64 and f32, with multiple gain distributions!
    def build_blt_f32(w_val):
        w = f32(w_val)
        w2 = f32(w * w)
        secs = []
        # s0: H(s) = p0 / (s + p0), p0 = -p_real > 0
        p0 = f32(-p_real)
        wp0 = f32(w * p0)
        d0 = f32(1.0 + wp0)
        b0 = f32(wp0 / d0)
        a1 = f32(f32(wp0 - 1.0) / d0)
        secs.append((b0, b0, f32(0.0), a1, f32(0.0)))
        for sp, sz in pairs:
            # H(s) = (|sp|^2 / wz^2) * (s^2 + wz^2) / (s^2 + c1*s + c0)
            c1 = f32(-2.0 * sp.real)
            c0 = f32(sp.real * sp.real + sp.imag * sp.imag)
            wz2 = f32(sz.imag * sz.imag)
            g = f32(c0 / wz2)
            # s = (1 - z^-1)/(w*(1 + z^-1)) -> multiply num/den by w^2*(1+z^-1)^2:
            # num = g * [(1 - z^-1)^2 + w^2*wz^2*(1 + z^-1)^2]
            #     = g * [(1 + w^2*wz^2) + 2*(w^2*wz^2 - 1)*z^-1 + (1 + w^2*wz^2)*z^-2]
            # den = (1 - z^-1)^2 + w*c1*(1 - z^-2) + w^2*c0*(1 + z^-1)^2
            #     = (1 + w*c1 + w^2*c0) + 2*(w^2*c0 - 1)*z^-1 + (1 - w*c1 + w^2*c0)*z^-2
            wwz2 = f32(w2 * wz2)
            wc1 = f32(w * c1)
            wc0 = f32(w2 * c0)
            den0 = f32(f32(1.0 + wc1) + wc0)
            b0j = f32(f32(g * f32(1.0 + wwz2)) / den0)
            b1j = f32(f32(g * f32(2.0 * f32(wwz2 - 1.0))) / den0)
            b2j = b0j
            a1j = f32(f32(2.0 * f32(wc0 - 1.0)) / den0)
            a2j = f32(f32(f32(1.0 - wc1) + wc0) / den0)
            secs.append((b0j, b1j, b2j, a1j, a2j))
        return secs

    def build_blt_f64_unity_dc(w_val):
        w = w_val; w2 = w * w
        secs = []
        p0 = -p_real
        wp0 = w * p0; d0 = 1.0 + wp0
        secs.append((f32(wp0 / d0), f32(wp0 / d0), f32(0.0), f32((wp0 - 1.0) / d0), f32(0.0)))
        for sp, sz in pairs:
            c1 = -2.0 * sp.real; c0 = abs(sp) ** 2; wz2 = sz.imag ** 2
            g = c0 / wz2
            wwz2 = w2 * wz2; wc1 = w * c1; wc0 = w2 * c0
            den0 = 1.0 + wc1 + wc0
            b0j = g * (1.0 + wwz2) / den0
            b1j = g * 2.0 * (wwz2 - 1.0) / den0
            a1j = 2.0 * (wc0 - 1.0) / den0
            a2j = (1.0 - wc1 + wc0) / den0
            secs.append((f32(b0j), f32(b1j), f32(b0j), f32(a1j), f32(a2j)))
        return secs

    # Also test: what if 6.0 is folded into H_AI (into s0, or into each section as 6^(1/4), or into last section)?
    # And what if H_AI sections are scaled so max|H_k| = 1 or b0_i = f32(scipy) etc.?
    def eval_secs(name, secs, fold6=False):
        h0 = 1.0
        for s in secs:
            h0 *= s[0]
        if fold6:
            h0 /= 6.0
        u1 = array.array("f", [f32(v / 6.0) for v in up1]) if fold6 else up1
        u4 = array.array("f", [f32(v / 6.0) for v in up4]) if fold6 else up4
        u5 = array.array("f", [f32(v / 6.0) for v in up5]) if fold6 else up5
        best = None
        for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (0, 1, 2, 3), (1, 2, 3, 0), (3, 1, 2, 0), (0, 3, 2, 1)]:
            cand = [secs[i] for i in perm]
            q1 = run_t3(lib_bq, cand, u1, 1)
            q4 = run_t3(lib_bq, cand, u4, 4)
            q5 = run_t3(lib_bq, cand, u5, 512)
            s1 = oracle.compare_f32(m2_1, q1)["snr_db"]
            s4 = oracle.compare_f32(m2_4, q4)["snr_db"]
            s5 = oracle.compare_f32(m2_5, q5)["snr_db"]
            if best is None or s5 > best[0]:
                best = (s5, s1, s4, perm, oracle.compare_f32(m2_5, q5)["max_ulp"])
        print(f"  {name:34s} | h0={f32hex(h0)} (ulp={ulp_diff(h0, 2.0610585e-5):+3d}) | bs1={best[1]:6.2f} bs4={best[2]:6.2f} bs512={best[0]:6.2f} dB (max_ulp={best[4]:5d}) perm={best[3]}")

    print("\n=== 2. Compare BLT f32 vs f64 unity-DC vs scipy all_on_s0 ===")
    sc_all = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos_sc]
    eval_secs("scipy all_on_s0", sc_all)
    eval_secs("blt_f64 unity_DC (w_d)", build_blt_f64_unity_dc(w_d))
    eval_secs("blt_f32 unity_DC (w_d)", build_blt_f32(w_d))
    eval_secs("blt_f32 unity_DC (tanf pi/12)", build_blt_f32(w_f3))
    eval_secs("blt_f32 unity_DC (tanf pi*(2/48))", build_blt_f32(w_f1))

    # Also test: what if 6.0 is folded into s0 of unity_DC or all_on_s0?
    u_dc = build_blt_f64_unity_dc(w_d)
    u_dc_6s0 = [(f32(6.0 * u_dc[0][0]), f32(6.0 * u_dc[0][1]), f32(0.0), u_dc[0][3], f32(0.0))] + u_dc[1:]
    eval_secs("blt_f64 unity_DC + 6x in s0", u_dc_6s0, fold6=True)

    # Check corr(do_51, dq_51) for blt_f64 unity_DC vs scipy all_on_s0!!
    f64_1 = sosfilt(sos_sc, np.array(up1, dtype=np.float64))
    f64_4 = sosfilt(sos_sc, np.array(up4, dtype=np.float64))
    f64_5 = sosfilt(sos_sc, np.array(up5, dtype=np.float64))
    m1n = np.array(m2_1, dtype=np.float64); m4n = np.array(m2_4, dtype=np.float64); m5n = np.array(m2_5, dtype=np.float64)
    do51 = (m5n - m1n) - (f64_5 - f64_1)
    do41 = (m4n - m1n) - (f64_4 - f64_1)

    print("\n=== 3. Block-size quantization fingerprint corr(do_51, dq_51) & corr(do_41, dq_41) ===")
    for name, secs in [("scipy all_on_s0", sc_all), ("unity_DC f64", u_dc), ("unity_DC f32", build_blt_f32(w_d))]:
        for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (0, 1, 2, 3), (0, 3, 2, 1), (1, 2, 3, 0), (3, 1, 2, 0)]:
            cand = [secs[i] for i in perm]
            q1 = np.array(run_t3(lib_bq, cand, up1, 1), dtype=np.float64)
            q4 = np.array(run_t3(lib_bq, cand, up4, 4), dtype=np.float64)
            q5 = np.array(run_t3(lib_bq, cand, up5, 512), dtype=np.float64)
            dq51 = (q5 - q1) - (f64_5 - f64_1)
            dq41 = (q4 - q1) - (f64_4 - f64_1)
            c51 = np.dot(do51, dq51) / (np.linalg.norm(do51) * np.linalg.norm(dq51))
            c41 = np.dot(do41, dq41) / (np.linalg.norm(do41) * np.linalg.norm(dq41))
            r51 = np.linalg.norm(dq51) / np.linalg.norm(do51)
            print(f"  {name:16s} perm={perm}: c51={c51:+.5f} (r={r51:.3f}) | c41={c41:+.5f}")


if __name__ == "__main__":
    main()
