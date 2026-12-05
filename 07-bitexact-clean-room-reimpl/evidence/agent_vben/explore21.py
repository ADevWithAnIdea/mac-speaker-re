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


def main():
    N = 128
    imp_s = array.array("f", [0.0] * (N * 2))
    imp_s[0] = 1.0; imp_s[1] = -1.0
    iL = array.array("f", [1.0] + [0.0] * (N - 1))
    iR = array.array("f", [-1.0] + [0.0] * (N - 1))

    # Known exact fc=100 HP2/AP2:
    b0_100 = struct.unpack("f", struct.pack("I", 0x3f7da433))[0]
    a1_100 = struct.unpack("f", struct.pack("I", 0xbffda16a))[0]
    a2_100 = struct.unpack("f", struct.pack("I", 0x3f7b4df4))[0]
    hp100 = ((b0_100, -2.0 * b0_100, b0_100), (1.0, a1_100, a2_100))
    ap100 = ((a2_100, a1_100, 1.0), (1.0, a1_100, a2_100))

    print("=== 1. Isolate AP3 (p5=6: Q=1.0 2nd-order + 1st-order) with p3=4, p6=4, fc=100 ===")
    for fhi_t in (50.0, 100.0, 200.0, 374.98126220703125, 500.0):
        href = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
            ("VirtBass", 2, 100.0), ("VirtBass", 3, 4.0),
            ("VirtBass", 4, fhi_t), ("VirtBass", 5, 6.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        k = math.tan(math.pi * fhi_t / 48000.0)
        a1_1st = f32((k - 1.0) / (k + 1.0))
        ap1 = ((0.0, a1_1st, 1.0), (1.0, a1_1st, 0.0))

        # 2nd order Q=1.0 (d=1.0)
        w0 = f32(f32(2.0 * f32(math.pi)) * f32(fhi_t) / f32(48000.0))
        sn, cs = mp.libm.sinf(w0), mp.libm.cosf(w0)
        alpha = f32(sn * f32(0.5))
        a2_bg = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
        a1_bg = f32(-cs * f32(1.0 + a2_bg))
        # f64 tan ref for Q=1:
        d64 = 1.0 + k + k * k
        a1_64 = f32(2.0 * (k * k - 1.0) / d64)
        a2_64 = f32((1.0 - k + k * k) / d64)

        hit = None
        for ord_name, make_list in [
            ("2nd_then_1st", lambda ap2: [hp100, hp100, ap100, ap2, ap1]),
            ("1st_then_2nd", lambda ap2: [hp100, hp100, ap100, ap1, ap2]),
        ]:
            for da2 in range(-4, 5):
                a2_t = f32_add_ulp(a2_64, da2)
                for da1 in range(-4, 5):
                    a1_t = f32_add_ulp(a1_64, da1)
                    ap2 = ((a2_t, a1_t, 1.0), (1.0, a1_t, a2_t))
                    oL, _ = run_biquadm(make_list(ap2), iL, iR, 512)
                    if oL.tobytes() == href.tobytes():
                        hit = (ord_name, a1_t, a2_t)
                        break
                if hit: break
            if hit: break
        if hit:
            ord_name, a1_t, a2_t = hit
            print(f"  fhi={fhi_t:9.4f}: HIT {ord_name:12s} | vs bg: da1={u32(a1_bg)-u32(a1_t):+d} da2={u32(a2_bg)-u32(a2_t):+d} | vs f64: da1={u32(a1_64)-u32(a1_t):+d} da2={u32(a2_64)-u32(a2_t):+d}")
        else:
            print(f"  fhi={fhi_t:9.4f}: NO HIT")

    print("\n=== 2. Isolate LR6 HP (p3=6: 2x (HP2(Q=1) + HP1)) with p5=4, p6=4, fc=fhi=100 ===")
    href6 = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
        ("VirtBass", 2, 100.0), ("VirtBass", 3, 6.0),
        ("VirtBass", 4, 100.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
    ]), 2)[0]
    print(f"  p3=6,p5=4,p6=4 href6[0..5] = {[round(x,7) for x in href6[:6]]}")
    # Notice if HP1 has b0=(1-a1)/2, b1=-b0, b2=0, a1=a1, a2=0, is latency STILL 0?!
    k = math.tan(math.pi * 100.0 / 48000.0)
    a1_1st = f32((k - 1.0) / (k + 1.0))
    b0_1st_0 = f32(1.0 / (1.0 + k))
    w0 = f32(f32(2.0 * f32(math.pi)) * f32(100.0) / f32(48000.0))
    sn, cs = mp.libm.sinf(w0), mp.libm.cosf(w0)
    alpha = f32(sn * f32(0.5))
    a2_q1 = f32(f32(1.0 - alpha) / f32(1.0 + alpha))
    a1_q1 = f32(-cs * f32(1.0 + a2_q1))
    b0_q1_0 = f32(f32(f32(1.0 - a1_q1) + a2_q1) * f32(0.25))

    # Try orderings: [hp2, hp1, hp2, hp1, ap, ap] vs [hp2, hp2, hp1, hp1, ap, ap] vs [hp1, hp2, ...]
    for ord_name, fn_ord in [
        ("hp2,hp1,hp2,hp1", lambda h1, h2: [h2, h1, h2, h1, ap100, ap100]),
        ("hp2,hp2,hp1,hp1", lambda h1, h2: [h2, h2, h1, h1, ap100, ap100]),
        ("hp1,hp2,hp1,hp2", lambda h1, h2: [h1, h2, h1, h2, ap100, ap100]),
        ("hp1,hp1,hp2,hp2", lambda h1, h2: [h1, h1, h2, h2, ap100, ap100]),
    ]:
        best = (1e9, None)
        for db1 in range(-3, 4):
            b0_1 = f32_add_ulp(b0_1st_0, db1)
            for db2 in range(-3, 4):
                b0_2 = f32_add_ulp(b0_q1_0, db2)
                h1 = ((b0_1, -b0_1, 0.0), (1.0, a1_1st, 0.0))
                h2 = ((b0_2, -2.0 * b0_2, b0_2), (1.0, a1_q1, a2_q1))
                oL, _ = run_biquadm(fn_ord(h1, h2), iL, iR, 512)
                c = oracle.compare_f32(href6, oL)
                if c["diffs"] == 0:
                    print(f"  EXACT 0-ULP HIT ({ord_name})! db1={db1:+d} db2={db2:+d} | b0_1={hex(u32(b0_1))} b0_2={hex(u32(b0_2))}")
                    best = (0, (db1, db2))
                    break
                elif c["max_abs"] < best[0]:
                    best = (c["max_abs"], (db1, db2, c["diffs"], c["snr_db"]))
            if best[0] == 0:
                break
        if best[0] > 0:
            print(f"  {ord_name:16s}: best max_abs={best[0]:.3e} info={best[1]}")


if __name__ == "__main__":
    main()
