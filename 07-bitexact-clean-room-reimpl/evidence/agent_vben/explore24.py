import array
import ctypes
import math
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
lib = ctypes.CDLL(str(SCRATCH / "libvdsp_probe.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.test_biquadm_f32.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x): return ctypes.c_float(x).value
def u32(x): return struct.unpack("I", struct.pack("f", float(x)))[0]
def f32_add_ulp(x, du): return struct.unpack("f", struct.pack("I", (u32(x) + du) & 0xFFFFFFFF))[0]


def run_biquadm(sos_list, inL, inR, bs=512):
    M = len(sos_list)
    N = len(inL)
    c_m = (ctypes.c_double * (M * 2 * 5))()
    for i, (b, a) in enumerate(sos_list):
        for ch in (0, 1):
            base = (i * 2 + ch) * 5
            c_m[base + 0] = b[0]
            c_m[base + 1] = b[1]
            c_m[base + 2] = b[2]
            c_m[base + 3] = a[1]
            c_m[base + 4] = a[2]
    oL = array.array("f", [0.0]) * N
    oR = array.array("f", [0.0]) * N
    lib.test_biquadm_f32(c_m, M, mp.as_f32_ptr(inL), mp.as_f32_ptr(inR), mp.as_f32_ptr(oL), mp.as_f32_ptr(oR), N, bs)
    return oL, oR


def butt_bg(fc, order, hp, sr=48000.0):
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
            sos.append(((b0, f32(-2.0 * b0), b0), (1.0, a1, a2)))
        else:
            b0 = f32(f32(f32(1.0 + a1) + a2) * f32(0.25))
            sos.append(((b0, f32(2.0 * b0), b0), (1.0, a1, a2)))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = f32((k - 1.0) / (k + 1.0))
        b0 = f32(1.0 / (1.0 + k)) if hp else f32(k / (1.0 + k))
        if hp:
            sos.append(((b0, -b0, 0.0), (1.0, a1, 0.0)))
        else:
            sos.append(((b0, b0, 0.0), (1.0, a1, 0.0)))
    return sos


def ap_biquad(sos):
    return [((a[2], a[1], 1.0), (1.0, a[1], a[2])) for b, a in sos]


def main():
    N = 128
    imp_s = array.array("f", [0.0] * (N * 2))
    imp_s[0] = 1.0; imp_s[1] = -1.0
    iL = array.array("f", [1.0] + [0.0] * (N - 1))
    iR = array.array("f", [-1.0] + [0.0] * (N - 1))

    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    fhi = float(params[4]["val"])

    hp2_fc = butt_bg(fc, 2, True)
    ap2_fc = ap_biquad(hp2_fc)
    alo3 = ap_biquad(butt_bg(fc, 3, True))

    h_464 = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, fc), ("VirtBass", 5, 6.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]

    # Find exact 1-ULP tweak in alo3[0] (2nd-order) or alo3[1] (1st-order)!
    (_, a1_2, a2_2) = alo3[0][1]
    (_, a1_1, _) = alo3[1][1]
    print("=== 1. Find exact 0-ULP for alo3 @ 119.65323638916016 ===")
    hit_alo = None
    for d1 in range(-2, 3):
        for da1 in range(-2, 3):
            for da2 in range(-2, 3):
                s2 = ((f32_add_ulp(a2_2, da2), f32_add_ulp(a1_2, da1), 1.0), (1.0, f32_add_ulp(a1_2, da1), f32_add_ulp(a2_2, da2)))
                s1 = ((0.0, f32_add_ulp(a1_1, d1), 1.0), (1.0, f32_add_ulp(a1_1, d1), 0.0))
                oL, _ = run_biquadm(hp2_fc * 2 + ap2_fc + [s2, s1], iL, iR, 512)
                if oL.tobytes() == h_464.tobytes():
                    hit_alo = (d1, da1, da2, s2, s1)
                    print(f"  EXACT 0-ULP HIT: d1st={d1:+d}, da1_2nd={da1:+d}, da2_2nd={da2:+d} | a1_1={hex(u32(f32_add_ulp(a1_1, d1)))} a1_2={hex(u32(f32_add_ulp(a1_2, da1)))} a2_2={hex(u32(f32_add_ulp(a2_2, da2)))}")
                    break
            if hit_alo: break
        if hit_alo: break

    # Now check STOCK Pure Side on BOTH impulse AND 4096-sample random noise across bs=1,2,3,7,512!
    if hit_alo:
        _, _, _, s2_alo, s1_alo = hit_alo
        hp4 = butt_bg(fc, 4, True)
        ahi3 = ap_biquad(butt_bg(fhi, 3, True))
        alo3_exact = [s2_alo, s1_alo]

        print("\n=== 2. Check STOCK Pure Side on 4096-sample random noise across bs=1,2,3,7,512! ===")
        M = 4096
        rng = random.Random(99)
        nL = array.array("f", [rng.uniform(-0.5, 0.5) for _ in range(M)])
        nR = array.array("f", [-x for x in nL])
        sig = oracle.interleave([nL, nR])

        for ord_name, seq in [
            ("hp4*2 + alo3 + ahi3", hp4 + hp4 + alo3_exact + ahi3),
            ("hp4*2 + ahi3 + alo3", hp4 + hp4 + ahi3 + alo3_exact),
        ]:
            ref512 = oracle.run_box("VirtBass", sig, block_size=512)
            oL, oR = run_biquadm(seq, nL, nR, 512)
            c = oracle.compare_f32(ref512, oracle.interleave([oL, oR]))
            print(f"  {ord_name:24s} bs=512:", oracle.fmt_cmp("", c))
            if c["exact"]:
                for bs in (1, 2, 3, 7, 16, 512):
                    rb = oracle.run_box("VirtBass", sig, block_size=bs)
                    oL, oR = run_biquadm(seq, nL, nR, bs)
                    print(f"    -> bs={bs:3d}:", oracle.fmt_cmp("", oracle.compare_f32(rb, oracle.interleave([oL, oR]))))


if __name__ == "__main__":
    main()
