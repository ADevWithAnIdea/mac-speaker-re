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


def butt_beta_gamma(fc, order, hp, sr=48000.0):
    """Exact float32 beta/gamma Butterworth SOS!"""
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(sr))
    sn = mp.libm.sinf(w0)
    cs = mp.libm.cosf(w0)
    sos = []
    if order % 2 == 1:
        # 1st order! Check both tanf and (sinf/(1+cosf))
        k = mp.libm.tanf(f32(f32(math.pi) * f32(fc) / f32(sr)))
        a1 = f32(f32(k - 1.0) / f32(k + 1.0))
        if hp:
            b0 = f32(f32(1.0 - a1) * f32(0.5))
            sos.append(((b0, -b0, 0.0), (1.0, a1, 0.0)))
        else:
            b0 = f32(f32(1.0 + a1) * f32(0.5))
            sos.append(((b0, b0, 0.0), (1.0, a1, 0.0)))
    for j in range(order // 2):
        # Butterworth pole damping d = 2*sin((2j+1)*pi/(2*order))
        # alpha = sn * 0.5 * d = sn * sin((2j+1)*pi/(2*order))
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
    return sos


def ap_biquad(sos):
    return [((a[2], a[1], 1.0), (1.0, a[1], a[2])) for b, a in sos]


def main():
    # 1. Verify 0-ULP on 4096 samples of random noise for fc=200 (p3=4, p5=4, p6=4)!
    N = 4096
    rng = random.Random(123)
    inL = array.array("f", [rng.uniform(-0.5, 0.5) for _ in range(N)])
    inR = array.array("f", [-x for x in inL])
    sig = oracle.interleave([inL, inR])

    print("=== 1. Verify fc=200 (p3=4,p5=4,p6=4) exact coeffs on 4096-sample random noise ===")
    b0 = struct.unpack("f", struct.pack("I", 0x3f7b4df3))[0]
    a1 = struct.unpack("f", struct.pack("I", 0xbffb42ee))[0]
    a2 = struct.unpack("f", struct.pack("I", 0x3f76b1f6))[0]
    hp = ((b0, -2.0 * b0, b0), (1.0, a1, a2))
    ap = ((a2, a1, 1.0), (1.0, a1, a2))
    for bs in (1, 2, 3, 7, 512):
        ref = oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
            ("VirtBass", 2, 200.0), ("VirtBass", 3, 4.0),
            ("VirtBass", 4, 200.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ])
        oL, oR = run_biquadm([hp, hp, ap, ap], inL, inR, bs)
        pred = oracle.interleave([oL, oR])
        print(f"  noise bs={bs:3d}:", oracle.fmt_cmp("", oracle.compare_f32(ref, pred)))

    # 2. Test butt_beta_gamma on STOCK Pure Side (4096 random noise + impulse)!
    print("\n=== 2. Test butt_beta_gamma on STOCK Pure Side (p3=6.88->LR8, p5=5.07->AP3, p6=5.07->AP3) ===")
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    fhi = float(params[4]["val"])
    ref_st = oracle.run_box("VirtBass", sig, block_size=512)
    ref_st1 = oracle.run_box("VirtBass", sig, block_size=1)

    hp4 = butt_beta_gamma(fc, 4, True)
    alo3 = ap_biquad(butt_beta_gamma(fc, 3, True))
    ahi3 = ap_biquad(butt_beta_gamma(fhi, 3, True))

    for label, sos in [
        ("[hp4*2, alo3, ahi3]", hp4 + hp4 + alo3 + ahi3),
        ("[hp4_rev*2, alo3, ahi3]", list(reversed(hp4)) * 2 + alo3 + ahi3),
        ("[hp4*2, alo3_rev, ahi3_rev]", hp4 + hp4 + list(reversed(alo3)) + list(reversed(ahi3))),
        ("[hp4_rev*2, alo3_rev, ahi3_rev]", list(reversed(hp4)) * 2 + list(reversed(alo3)) + list(reversed(ahi3))),
        ("[pair(hp4), alo3, ahi3]", [hp4[0], hp4[0], hp4[1], hp4[1]] + alo3 + ahi3),
        ("[pair_rev(hp4), alo3, ahi3]", [hp4[1], hp4[1], hp4[0], hp4[0]] + alo3 + ahi3),
    ]:
        oL, oR = run_biquadm(sos, inL, inR, 512)
        c = oracle.compare_f32(ref_st, oracle.interleave([oL, oR]))
        print(f"  {label:34s}: exact={c['exact']} diffs={c['diffs']:4d} max_ulp={c['max_ulp']:6d} max_abs={c['max_abs']:.3e} SNR={c['snr_db']:.2f}dB")

    # 3. Check 1st-order allpass EXACT a1 across 8 frequencies (p3=4, p5=2, p6=4 with fc=100, varying fhi)!
    print("\n=== 3. Exact 0-ULP a1 for 1st-order AP (p5=2) across frequencies ===")
    N128 = 128
    imp_s = array.array("f", [0.0] * (N128 * 2))
    imp_s[0] = 1.0; imp_s[1] = -1.0
    iL = array.array("f", [1.0] + [0.0] * (N128 - 1))
    iR = array.array("f", [-1.0] + [0.0] * (N128 - 1))
    # Known exact fc=100 HP2/AP2:
    b0_100 = struct.unpack("f", struct.pack("I", 0x3f7da433))[0]
    a1_100 = struct.unpack("f", struct.pack("I", 0xbffda16a))[0]
    a2_100 = struct.unpack("f", struct.pack("I", 0x3f7b4df4))[0]
    hp100 = ((b0_100, -2.0 * b0_100, b0_100), (1.0, a1_100, a2_100))
    ap100 = ((a2_100, a1_100, 1.0), (1.0, a1_100, a2_100))

    for fhi_t in (20.0, 50.0, 100.0, 200.0, 300.0, 374.98126220703125, 500.0):
        href = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
            ("VirtBass", 2, 100.0), ("VirtBass", 3, 4.0),
            ("VirtBass", 4, fhi_t), ("VirtBass", 5, 2.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        k = math.tan(math.pi * fhi_t / 48000.0)
        a1_0 = (k - 1.0) / (k + 1.0)
        hit = None
        for da1 in range(-5, 6):
            a1_try = f32_add_ulp(a1_0, da1)
            ap1 = ((0.0, a1_try, 1.0), (1.0, a1_try, 0.0))
            oL, _ = run_biquadm([hp100, hp100, ap100, ap1], iL, iR, 512)
            if oL.tobytes() == href.tobytes():
                hit = (da1, a1_try)
                break
        if hit:
            # Compare against formulas for 1st-order a1!
            kf = mp.libm.tanf(f32(f32(math.pi) * f32(fhi_t) / f32(48000.0)))
            a1_tanf = f32(f32(kf - 1.0) / f32(kf + 1.0))
            w0 = f32(f32(2.0 * f32(math.pi)) * f32(fhi_t) / f32(48000.0))
            sn, cs = mp.libm.sinf(w0), mp.libm.cosf(w0)
            # Note: (k-1)/(k+1) = (sin(w0) - (1+cos(w0))) / (sin(w0) + (1+cos(w0))) = (cos(w0) - 1) / ... wait:
            # tan(w/2) = (1-cos(w))/sin(w) or sin(w)/(1+cos(w))
            # (sin(w)/(1+cos(w)) - 1)/(sin(w)/(1+cos(w)) + 1) = (sin(w) - 1 - cos(w))/(sin(w) + 1 + cos(w))
            # Or -exp(-w0)? No, exact bilinear is (k-1)/(k+1) = -cos(w0)/(1+sin(w0))? Let's check:
            # (1-cos^2) = sin^2 => (1 - sin(w0)) / cos(w0) = ... wait (tan(w/2)-1)/(tan(w/2)+1) = -cos(w)/(1+sin(w))?
            # Check w=0: -1/1 = -1. w=pi/2: 0/2 = 0. YES!! -(1-sin(w))/cos(w) = -cos(w)/(1+sin(w)) = (k-1)/(k+1)!!
            a1_trig1 = f32(-cs / f32(1.0 + sn))
            a1_trig2 = f32(f32(sn - 1.0) / cs)
            print(f"  fhi={fhi_t:9.4f}: HIT da1={hit[0]:+d} hex={hex(u32(hit[1]))} | tanf={u32(a1_tanf)-u32(hit[1]):+d} -cs/(1+sn)={u32(a1_trig1)-u32(hit[1]):+d} (sn-1)/cs={u32(a1_trig2)-u32(hit[1]):+d}")
        else:
            print(f"  fhi={fhi_t:9.4f}: NO HIT in [-5..5]")


if __name__ == "__main__":
    main()
