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
from explore33 import butt_lp_exact

lib = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value


def butt_sos_bg(fc, order, hp, sr):
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    sos = []
    for j in range(order // 2):
        d = f32(2.0 * mp.libm.sinf(f32(f32(2 * j + 1) * f32(math.pi) / f32(2 * order))))
        alpha = f32(f32(sn * f32(0.5)) * d)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        if hp:
            b0 = f32(f32(f32(1.0 - a1) + a2) * f32(0.25))
            sos.append((b0, f32(-2.0 * b0), b0, a1, a2))
        else:
            b0 = f32(f32(f32(1.0 + a2) + a1) * f32(0.25))
            sos.append((b0, f32(2.0 * b0), b0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        b0 = f32(1.0 / (1.0 + k)) if hp else f32(k / (1.0 + k))
        if hp:
            sos.append((b0, -b0, 0.0, a1, 0.0))
        else:
            sos.append((b0, b0, 0.0, a1, 0.0))
    return sos


def main():
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    fhi = float(params[4]["val"])

    print("=== 1. Verify Monitor=3 (ALC=0, NLD=3) on 60 Hz loud sine (amp=1.0) + impulse! ===")
    M = 4800
    sig = array.array("f", [0.0] * (M * 2))
    x_mono = array.array("f", [0.0] * M)
    for i in range(M):
        v = 1.0 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0)
        sig[2 * i] = v; sig[2 * i + 1] = v
        x_mono[i] = v

    ref_m3 = oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=512, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 3.0)
    ]), 2)[0]

    # Predict: LR8_LP(fc, 48k) -> decim x6 -> NLD: -3.8*tanh(0.8*x) -> LR6_HP(fc, 8k) * LR6_LP(fhi, 8k) -> delay 2 at 8k -> interp x6 -> ell7!
    lp_48 = butt_lp_exact(fc, 4) * 2
    y_lp48 = run_bqm(lib, lp_48, x_mono, 512)
    y_8k = array.array("f", [y_lp48[i] for i in range(0, M, 6)])
    nld_8k = array.array("f", [f32(-3.8 * math.tanh(0.8 * x)) for x in y_8k])
    bp_8k = butt_sos_bg(fc, 3, True, 8000.0) * 2 + butt_sos_bg(fhi, 3, False, 8000.0) * 2
    for bp_eng in ("bqm", "t3"):
        w_8k = run_bqm(lib, bp_8k, nld_8k, 512) if bp_eng == "bqm" else run_t3(lib, bp_8k, nld_8k, 512)
        # delay 2 samples at 8k -> upsample x6
        up = array.array("f", [0.0]) * M
        for k in range(2, len(w_8k)):
            up[k * 6] = f32(6.0 * w_8k[k - 2])
        pred = run_t3(lib, ell7, up, 512)
        print(f"  60 Hz amp=1.0 (ALC=0) bp={bp_eng}:", oracle.fmt_cmp("", oracle.compare_f32(ref_m3, pred)))

    # Also test Monitor=3 (ALC=0) block-size dependence on 60 Hz sine!
    print("\n=== 2. Monitor=3 (ALC=0) block-size dependence ===")
    for bs in (1, 2, 3, 4, 6, 8, 12, 16, 24, 48):
        rb = oracle.deinterleave(oracle.run_box("VirtBass", sig[:1024 * 2], block_size=bs, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        c = oracle.compare_f32(ref_m3[:1024], rb)
        print(f"  Mon=3(ALC=0) bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']:4d} max_abs={c['max_abs']:.3e}")

    # 3. NOW PROBE ALC=1 IN DETAIL!
    print("\n=== 3. Probe ALC=1 steady-state (2.0 s sine at 60 Hz across -60..+6 dBFS!) ===")
    # Use 96000 samples (2.0 s) so ALC reaches full steady state!
    L2 = 48000  # 1.0 s first, check if steady-state by comparing [24000..36000] vs [36000..48000]!
    for db in (-60, -50, -40, -36, -32, -28, -24, -20, -16, -12, -6, 0, +6):
        amp = 10.0 ** (db / 20.0)
        s = array.array("f", [0.0] * (L2 * 2))
        for i in range(L2):
            v = amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0)
            s[2 * i] = v; s[2 * i + 1] = v
        m3 = oracle.deinterleave(oracle.run_box("VirtBass", s, block_size=512, overrides=[
            ("VirtBass", 1, 3.0), ("VirtBass", 0, 1.0), ("VirtBass", 9, 3.0)
        ]), 2)[0]
        # Measure RMS in 2nd half and 4th quarter to see if settled
        rms_a = math.sqrt(sum(x * x for x in m3[24000:36000]) / 12000)
        rms_b = math.sqrt(sum(x * x for x in m3[36000:48000]) / 12000)
        # Measure 1f and 3f in last 8000 samples (10 periods of 60 Hz)
        def dft_k(buf, k):
            w = -2.0 * math.pi * (k * 60.0) / 48000.0
            re = sum(buf[n] * math.cos(w * n) for n in range(len(buf)))
            im = sum(buf[n] * math.sin(w * n) for n in range(len(buf)))
            return 2.0 * math.hypot(re, im) / len(buf)
        tail = m3[40000:48000]
        a1 = dft_k(tail, 1)
        a3 = dft_k(tail, 3)
        print(f"  db={db:+3d} (amp={amp:8.5f}): rms_q3={rms_a:.6f} rms_q4={rms_b:.6f} | a1/amp={a1/amp:.6f} | a3/amp={a3/amp:.6f} | a3/a1={a3/max(1e-30,a1):.6f}")


if __name__ == "__main__":
    main()
