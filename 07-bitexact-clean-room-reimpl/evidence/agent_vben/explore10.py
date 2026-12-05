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
lib = ctypes.CDLL(str(SCRATCH / "libvdsp_probe.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib.test_biquadm_f32.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32(x):
    return ctypes.c_float(x).value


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


def run_biquadm_split(groups, inL, inR, bs=512):
    L, R = inL, inR
    for sos in groups:
        L, R = run_biquadm(sos, L, R, bs=bs)
    return L, R


def butt_tan(fc, order, hp, sr=48000.0, use_f32=False, quant_f32=False):
    if use_f32:
        k = mp.libm.tanf(f32(f32(math.pi) * f32(fc) / f32(sr)))
    else:
        k = math.tan(math.pi * fc / sr)
    sos = []
    if order % 2 == 1:
        norm = 1.0 / (1.0 + k)
        b = (norm, -norm, 0.0) if hp else (k * norm, k * norm, 0.0)
        a = (1.0, (k - 1.0) * norm, 0.0)
        sos.append((b, a))
    for j in range(order // 2):
        alpha = 2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * order))
        k2 = k * k
        norm = 1.0 / (1.0 + alpha * k + k2)
        b = (norm, -2.0 * norm, norm) if hp else (k2 * norm, 2.0 * k2 * norm, k2 * norm)
        a = (1.0, 2.0 * (k2 - 1.0) * norm, (1.0 - alpha * k + k2) * norm)
        sos.append((b, a))
    if quant_f32:
        sos = [(tuple(f32(x) for x in b), tuple(f32(x) for x in a)) for b, a in sos]
    return sos


def butt_rbj(fc, order, hp, sr=48000.0, use_f32=False, quant_f32=False):
    sos = []
    if use_f32:
        w0 = f32(f32(2.0 * math.pi) * f32(fc) / f32(sr))
        c = mp.libm.cosf(w0)
        s = mp.libm.sinf(w0)
        k = mp.libm.tanf(f32(w0 * f32(0.5)))
    else:
        w0 = 2.0 * math.pi * fc / sr
        c = math.cos(w0)
        s = math.sin(w0)
        k = math.tan(w0 * 0.5)
    if order % 2 == 1:
        norm = 1.0 / (1.0 + k)
        b = (norm, -norm, 0.0) if hp else (k * norm, k * norm, 0.0)
        a = (1.0, (k - 1.0) * norm, 0.0)
        sos.append((b, a))
    for j in range(order // 2):
        q = 1.0 / (2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * order)))
        alpha = s / (2.0 * q)
        a0 = 1.0 + alpha
        if hp:
            b = ((1.0 + c) * 0.5 / a0, -(1.0 + c) / a0, (1.0 + c) * 0.5 / a0)
        else:
            b = ((1.0 - c) * 0.5 / a0, (1.0 - c) / a0, (1.0 - c) * 0.5 / a0)
        a = (1.0, (-2.0 * c) / a0, (1.0 - alpha) / a0)
        sos.append((b, a))
    if quant_f32:
        sos = [(tuple(f32(x) for x in b), tuple(f32(x) for x in a)) for b, a in sos]
    return sos


def ap_biquad(sos):
    return [((a[2], a[1], 1.0), (1.0, a[1], a[2])) for b, a in sos]


def main():
    N = 1024
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0
    inL = array.array("f", [1.0] + [0.0] * (N - 1))
    inR = array.array("f", [-1.0] + [0.0] * (N - 1))

    # Test on p3=4, p5=4, p6=4 at fc=200, fhi=400!
    fc, fhi = 200.0, 400.0
    h_44 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, fhi), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    h_44_1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=1, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, fhi), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]

    print("=== 1. Test p3=4, p5=4, p6=4 (fc=200, fhi=400) with vDSP_biquadm ===")
    for name, fn, u32, q32 in [
        ("tan f64",       butt_tan, False, False),
        ("tan f64->f32",  butt_tan, False, True),
        ("tan f32",       butt_tan, True,  True),
        ("rbj f64",       butt_rbj, False, False),
        ("rbj f64->f32",  butt_rbj, False, True),
        ("rbj f32",       butt_rbj, True,  True),
    ]:
        hp = fn(fc, 2, True, use_f32=u32, quant_f32=q32) * 2
        alo = ap_biquad(fn(fc, 2, True, use_f32=u32, quant_f32=q32))
        ahi = ap_biquad(fn(fhi, 2, True, use_f32=u32, quant_f32=q32))
        # Combined vs split!
        for mode, outL in [
            ("comb [HP,AP]", run_biquadm(hp + alo + ahi, inL, inR, 512)[0]),
            ("comb [AP,HP]", run_biquadm(alo + ahi + hp, inL, inR, 512)[0]),
            ("split HP|AP",  run_biquadm_split([hp, alo + ahi], inL, inR, 512)[0]),
            ("split 3",      run_biquadm_split([hp, alo, ahi], inL, inR, 512)[0]),
        ]:
            c = oracle.compare_f32(h_44, outL)
            print(f"  {name:14s} {mode:13s}: max_abs={c['max_abs']:.3e} max_ulp={c['max_ulp']:8d} SNR={c['snr_db']:6.2f}dB first={c['first_diff']}")

    # 2. WAIT A SECOND! Test single biquad difference on h_44[0..10]!
    # Remember in explore07, h_44 had -0.89 dB diff at 100 Hz!!
    # WHY did h_44 have -0.89 dB diff at 100 Hz while h_22 had +0.0006 dB diff at 100 Hz?!
    # STOP AND CHECK THAT!!
    print("\n=== 2. Check why h_44 had -0.89 dB diff at 100 Hz in explore07! ===")
    hp = butt_tan(fc, 2, True) * 2
    alo = ap_biquad(butt_tan(fc, 2, True))
    ahi = ap_biquad(butt_tan(fhi, 2, True))
    o_44, _ = run_biquadm(hp + alo + ahi, inL, inR, 512)
    for i in range(12):
        print(f"  i={i:2d}: oracle={h_44[i]:+.10f} vdsp={o_44[i]:+.10f} diff={h_44[i]-o_44[i]:+.3e}")
    # Check 100 Hz sine steady-state amplitude on oracle vs vDSP_biquadm for h_44!
    M = 4096
    s100_side = array.array("f", [0.0] * (M * 2))
    s100L = array.array("f", [0.0] * M)
    s100R = array.array("f", [0.0] * M)
    for i in range(M):
        v = math.sin(2.0 * math.pi * 100.0 * i / 48000.0)
        s100_side[2 * i] = v
        s100_side[2 * i + 1] = -v
        s100L[i] = v
        s100R[i] = -v
    y_ora = oracle.deinterleave(oracle.run_box("VirtBass", s100_side, block_size=512, overrides=[
        ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
        ("VirtBass", 4, fhi), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    y_vdsp, _ = run_biquadm(hp + alo + ahi, s100L, s100R, 512)
    rms_ora = math.sqrt(sum(x * x for x in y_ora[2048:]) / 2048)
    rms_vdsp = math.sqrt(sum(x * x for x in y_vdsp[2048:]) / 2048)
    print(f"  100 Hz sine (p3=4,p5=4,p6=4): rms_ora={rms_ora:.8f}, rms_vdsp={rms_vdsp:.8f}, ratio_dB={20*math.log10(rms_ora/rms_vdsp):+.6f} dB")
    c100 = oracle.compare_f32(y_ora, y_vdsp)
    print("  100 Hz sine cmp:", oracle.fmt_cmp("", c100))

    # 3. Also test stock (p3=6.88, p5=5.07, p6=5.07) with ALL split/orderings of vDSP_biquadm!
    print("\n=== 3. Test STOCK Pure Side with split/combined vDSP_biquadm & section orderings ===")
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc_s = float(params[2]["val"])
    fhi_s = float(params[4]["val"])
    h_st = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512), 2)[0]
    h_st1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=1), 2)[0]

    for fn_name, fn, q32 in [("tan f64", butt_tan, False), ("tan q32", butt_tan, True), ("rbj f64", butt_rbj, False)]:
        hp4_a = fn(fc_s, 4, True, quant_f32=q32)  # 2 biquads (j=0, j=1)
        hp4_b = list(reversed(hp4_a))             # (j=1, j=0)
        alo3_a = ap_biquad(fn(fc_s, 3, True, quant_f32=q32))   # [1st, 2nd]
        alo3_b = list(reversed(alo3_a))                         # [2nd, 1st]
        ahi3_a = ap_biquad(fn(fhi_s, 3, True, quant_f32=q32))
        ahi3_b = list(reversed(ahi3_a))

        for label, groups in [
            ("comb [hp4a*2, alo_a, ahi_a]", [hp4_a + hp4_a + alo3_a + ahi3_a]),
            ("comb [hp4b*2, alo_b, ahi_b]", [hp4_b + hp4_b + alo3_b + ahi3_b]),
            ("comb [pair(j0,j0,j1,j1),alo,ahi]", [[hp4_a[0], hp4_a[0], hp4_a[1], hp4_a[1]] + alo3_a + ahi3_a]),
            ("split [hp4a*2] | [alo_a+ahi_a]", [hp4_a + hp4_a, alo3_a + ahi3_a]),
            ("split [hp4a*2] | [alo_a] | [ahi_a]", [hp4_a + hp4_a, alo3_a, ahi3_a]),
            ("split [alo_a+ahi_a] | [hp4a*2]", [alo3_a + ahi3_a, hp4_a + hp4_a]),
            ("split 4x [hp4a,hp4a,alo,ahi]", [hp4_a, hp4_a, alo3_a, ahi3_a]),
        ]:
            o512, _ = run_biquadm_split(groups, inL, inR, 512)
            o1, _ = run_biquadm_split(groups, inL, inR, 1)
            c512 = oracle.compare_f32(h_st, o512)
            c1 = oracle.compare_f32(h_st1, o1)
            print(f"  {fn_name:8s} {label:34s}: bs512={c512['max_abs']:.3e} (SNR={c512['snr_db']:6.2f}) | bs1={c1['max_abs']:.3e} (SNR={c1['snr_db']:6.2f})")


if __name__ == "__main__":
    main()
