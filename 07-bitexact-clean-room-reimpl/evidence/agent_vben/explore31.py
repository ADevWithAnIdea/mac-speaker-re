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
lib = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]

# Import elliptic_lp_sos from explore30
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos, run_t3, run_bqm


def f32(x): return ctypes.c_float(x).value
def u32(x): return struct.unpack("I", struct.pack("f", float(x)))[0]


def butt_lp_f64(fc, order, sr=48000.0):
    k = math.tan(math.pi * fc / sr)
    sos = []
    for j in range(order // 2):
        d = 2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * order))
        k2 = k * k
        norm = 1.0 / (1.0 + d * k + k2)
        b0 = k2 * norm
        a1 = 2.0 * (k2 - 1.0) * norm
        a2 = (1.0 - d * k + k2) * norm
        sos.append((b0, 2.0 * b0, b0, a1, a2))
    if order % 2 == 1:
        norm = 1.0 / (1.0 + k)
        b0 = k * norm
        a1 = (k - 1.0) * norm
        sos.append((b0, b0, 0.0, a1, 0.0))
    return sos


def butt_lp_bg_exact(fc, order, sr=48000.0):
    """Exact beta/gamma LP: b0 = (1 - cs)*(1 + a2)/4 = (0.5 + beta - gamma)/2 (NO cancellation in 1+a1+a2? Wait: 1-cs has cancellation in f32, try tanf/f64!)"""
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    sos = []
    for j in range(order // 2):
        d = f32(2.0 * mp.libm.sinf(f32(f32(2 * j + 1) * f32(math.pi) / f32(2 * order))))
        alpha = f32(f32(sn * f32(0.5)) * d)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        b0 = f32(f32(1.0 - cs) * f32(1.0 + a2) * f32(0.25))
        sos.append((b0, f32(2.0 * b0), b0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        b0 = f32(k / (1.0 + k))
        sos.append((b0, b0, 0.0, a1, 0.0))
    return sos


def main():
    N = 1024
    imp_mid = array.array("f", [0.0] * (N * 2))
    imp_mid[0] = 1.0; imp_mid[1] = 1.0
    x_imp = array.array("f", [1.0] + [0.0] * (N - 1))

    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc_st = float(params[2]["val"])

    # 1. Compare our t3 vs bqm block-size signature on Monitor=2!
    print("=== 1. Check block-size signature of our t3 cascade on ell7 ===")
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    lp_st = butt_lp_f64(fc_st, 4) * 2
    y_lp = run_t3(lib, lp_st, x_imp, 512)
    up = array.array("f", [0.0]) * N
    for i in range(0, N, 6):
        up[i] = f32(6.0 * y_lp[i])

    p512 = run_t3(lib, ell7, up, 512)
    for bs in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
        pb = run_t3(lib, ell7, up, bs)
        c = oracle.compare_f32(p512, pb)
        print(f"  our t3 bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']:4d} first={c['first_diff']}")

    # 2. Check Monitor=2 with butt_lp_f64 vs butt_lp_bg_exact!
    print("\n=== 2. Check Monitor=2 (p3=4 fc=230 AND stock) with f64 LP vs bg LP ===")
    for label, fc, oh, ov in [
        ("p3=4 fc=230", 230.0, 2, [("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)]),
        ("STOCK p3=8",  fc_st, 4, [("VirtBass", 1, 2.0)]),
    ]:
        ref = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=ov), 2)[0]
        for lp_name, lp_fn in [("lp_f64", butt_lp_f64), ("lp_bg_1mcs", butt_lp_bg_exact)]:
            lp_sos = lp_fn(fc, oh) * 2
            for lp_eng in ("t3", "bqm"):
                yl = run_t3(lib, lp_sos, x_imp, 512) if lp_eng == "t3" else run_bqm(lib, lp_sos, x_imp, 512)
                up = array.array("f", [0.0]) * N
                for i in range(0, N, 6):
                    up[i] = f32(6.0 * yl[i])
                pred = run_t3(lib, ell7, up, 512)
                c = oracle.compare_f32(ref, pred)
                print(f"  {label:12s} {lp_name:10s} {lp_eng:3s}: max_abs={c['max_abs']:.3e} SNR={c['snr_db']:7.2f}dB | [0] ref={ref[0]:.8e} pred={pred[0]:.8e} rat={ref[0]/pred[0]:.8f}")

    # 3. WAIT A SECOND! Look at ref[0]/pred[0] for p3=4 fc=230 AND STOCK p3=8!
    # Also check ALL 6 combinations of fc={50, 100, 119.65, 200, 230} for p3=4!
    print("\n=== 3. Ratio ref[0] / (b0_LR4_f64 * ell7_h0 * 6) across fc = 20..230 ===")
    h_ell0 = 1.0
    for s in ell7:
        h_ell0 *= s[0]
    h_ell0 *= 6.0
    for fc in (20.0, 50.0, 100.0, 119.65323638916016, 150.0, 200.0, 230.0):
        ref = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid[:16 * 2], block_size=512, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        k = math.tan(math.pi * fc / 48000.0)
        b0_lp_f64 = (k * k / (1.0 + math.sqrt(2.0) * k + k * k)) ** 2
        pred0 = b0_lp_f64 * h_ell0
        print(f"  fc={fc:9.4f}: ref[0]={ref[0]:.8e} pred0={pred0:.8e} rat={ref[0]/pred0:.8f}")

    # 4. Also check if Monitor=2's 6x downsampling happens BEFORE or AFTER LR_LP!
    # Wait: we ALREADY proved LR_LP is at 48 kHz! Wait - DID WE?!
    # Check m2[0] for p3=4 fc=230 vs p3=4 fc=20:
    # (230/20)^4 = 17490.06! Let's check ref(230)[0] / ref(20)[0] = 6.088e-12 / 3.569e-16 = 17060 (EXACTLY (tan(230)/tan(20))^4 at 48 kHz!)
    # Wait: what is (b0_lp_8k(230)/b0_lp_8k(20))^2? At 8 kHz, b0_lp(230) is 36x bigger -> b0_lp^2 is 1296x bigger!
    # So LR_LP is 1000000% AT 48 kHz!!
    # AND WAIT: Could `H_AI` be **BOTH** AA (before decimation? NO, we checked h_pre[1]/h_pre[0] = 7.915 = LR4_LP alone!)
    # WAIT A SECOND! Check `m2_s[6]` for s = 1..5 in explore26 vs `y_LR4_LP[5,4,3,2,1]`!!
    print("\n=== 4. Verify NO anti-aliasing filter before decimation: compare shift=1..5 m2[6] vs LR4_LP[5..1] ===")
    lp230 = butt_lp_f64(230.0, 2) * 2
    y_lp230 = run_t3(lib, lp230, x_imp, 512)
    for s in range(7):
        im = array.array("f", [0.0] * (32 * 2))
        im[2 * s] = 1.0; im[2 * s + 1] = 1.0
        m2s = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0]
        val_ora = m2s[0] if s == 0 else m2s[6]
        val_pred = y_lp230[0 if s == 0 else (6 - s)] * h_ell0
        print(f"  shift={s}: ora={val_ora:.8e} pred={val_pred:.8e} rat={val_ora/val_pred:.8f}")


if __name__ == "__main__":
    main()
