import array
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

lib = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
lib.run_biquadm_1ch.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value
def u32(x): return struct.unpack("I", struct.pack("f", float(x)))[0]


def butt_lp_exact(fc, order, sr=48000.0):
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    sos = []
    for j in range(order // 2):
        d = f32(2.0 * mp.libm.sinf(f32(f32(2 * j + 1) * f32(math.pi) / f32(2 * order))))
        alpha = f32(f32(sn * f32(0.5)) * d)
        a2 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1 = f32(-cs * f32(1.0 + a2))
        b0 = f32(f32(f32(1.0 + a2) + a1) * f32(0.25))
        sos.append((b0, f32(2.0 * b0), b0, a1, a2))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        b0 = f32(k / (1.0 + k))
        sos.append((b0, b0, 0.0, a1, 0.0))
    return sos


def main():
    ell7 = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    N = 2048
    imp_mid = array.array("f", [0.0] * (N * 2))
    imp_mid[0] = 1.0; imp_mid[1] = 1.0
    x_imp = array.array("f", [1.0] + [0.0] * (N - 1))

    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc_st = float(params[2]["val"])

    for label, fc, oh, ov in [
        ("p3=4 fc=230", 230.0, 2, [("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)]),
        ("STOCK p3=8",  fc_st, 4, [("VirtBass", 1, 2.0)]),
    ]:
        print(f"\n=== Monitor=2 ({label}) with EXACT b0_LP=(1+a2+a1)*0.25 ===")
        ref512 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=ov), 2)[0]
        ref1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=1, overrides=ov), 2)[0]
        lp_sos = butt_lp_exact(fc, oh) * 2

        # Try ALL 24 permutations of ell7 sections with both bqm and t3 for LP, and t3 for ell7!
        import itertools
        # First check LP=bqm vs LP=t3 with default ell7
        for lp_eng in ("bqm", "t3"):
            for ai_eng in ("t3", "bqm"):
                for bs, ref in [(512, ref512), (1, ref1)]:
                    yl = run_bqm(lib, lp_sos, x_imp, bs) if lp_eng == "bqm" else run_t3(lib, lp_sos, x_imp, bs)
                    up = array.array("f", [0.0]) * N
                    for i in range(0, N, 6):
                        up[i] = f32(6.0 * yl[i])
                    pred = run_t3(lib, ell7, up, bs) if ai_eng == "t3" else run_bqm(lib, ell7, up, bs)
                    c = oracle.compare_f32(ref, pred)
                    print(f"  bs={bs:3d} LP={lp_eng:3s} AI={ai_eng:3s}: max_abs={c['max_abs']:.3e} SNR={c['snr_db']:7.2f}dB first={c['first_diff']}")

        # Try all 24 permutations of ell7 with LP=bqm, AI=t3 at bs=512 AND bs=1!
        print("  Testing all 24 permutations of ell7 (LP=bqm, AI=t3)...")
        yl512 = run_bqm(lib, lp_sos, x_imp, 512)
        up512 = array.array("f", [0.0]) * N
        for i in range(0, N, 6):
            up512[i] = f32(6.0 * yl512[i])
        best = (1e9, None)
        for perm in itertools.permutations(range(4)):
            e_p = [ell7[idx] for idx in perm]
            pred = run_t3(lib, e_p, up512, 512)
            c = oracle.compare_f32(ref512, pred)
            if c["max_abs"] < best[0]:
                best = (c["max_abs"], (perm, c["snr_db"], c["first_diff"], c["diffs"]))
        print(f"  Best perm (LP=bqm): perm={best[1][0]} max_abs={best[0]:.3e} SNR={best[1][1]:.2f}dB diffs={best[1][3]} first={best[1][2]}")

        # Also try LP=t3!
        yl512_t3 = run_t3(lib, lp_sos, x_imp, 512)
        up512_t3 = array.array("f", [0.0]) * N
        for i in range(0, N, 6):
            up512_t3[i] = f32(6.0 * yl512_t3[i])
        best2 = (1e9, None)
        for perm in itertools.permutations(range(4)):
            e_p = [ell7[idx] for idx in perm]
            pred = run_t3(lib, e_p, up512_t3, 512)
            c = oracle.compare_f32(ref512, pred)
            if c["max_abs"] < best2[0]:
                best2 = (c["max_abs"], (perm, c["snr_db"], c["first_diff"], c["diffs"]))
        print(f"  Best perm (LP=t3 ): perm={best2[1][0]} max_abs={best2[0]:.3e} SNR={best2[1][1]:.2f}dB diffs={best2[1][3]} first={best2[1][2]}")

    # Check exact difference at [0..5] between ref512 and pred for p3=4 fc=230!
    print("\n=== Detailed check on m2[0..11] for p3=4 fc=230 ===")
    ref = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid[:64 * 2], block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    lp_sos = butt_lp_exact(230.0, 2) * 2
    yl = run_bqm(lib, lp_sos, x_imp[:64], 512)
    up = array.array("f", [0.0]) * 64
    for i in range(0, 64, 6):
        up[i] = f32(6.0 * yl[i])
    pred = run_t3(lib, ell7, up, 512)
    for i in range(12):
        print(f"  i={i:2d}: ref={ref[i]:.9e} pred={pred[i]:.9e} rat={ref[i]/pred[i]:.8f}")


if __name__ == "__main__":
    main()
