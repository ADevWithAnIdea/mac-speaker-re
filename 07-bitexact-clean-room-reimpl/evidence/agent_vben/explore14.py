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


def f32_add_ulp(x: float, du: int) -> float:
    u = struct.unpack("I", struct.pack("f", float(x)))[0]
    return struct.unpack("f", struct.pack("I", (u + du) & 0xFFFFFFFF))[0]


def u32(x: float) -> int:
    return struct.unpack("I", struct.pack("f", float(x)))[0]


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
    return oL


def main():
    N = 128
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0
    inL = array.array("f", [1.0] + [0.0] * (N - 1))
    inR = array.array("f", [-1.0] + [0.0] * (N - 1))
    s2 = math.sqrt(2.0)

    print("=== Exact 0-ULP (b0, a1, a2) across 11 frequencies (p3=4, p5=4, p6=4, fc=fhi) ===")
    for fc in (20.0, 30.0, 40.0, 50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0, 230.0):
        h512 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[
            ("VirtBass", 2, fc), ("VirtBass", 3, 4.0),
            ("VirtBass", 4, fc), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0),
        ]), 2)[0]
        k = math.tan(math.pi * fc / 48000.0)
        d = 1.0 + s2 * k + k * k
        b0_0 = 1.0 / d
        a1_0 = 2.0 * (k * k - 1.0) / d
        a2_0 = (1.0 - s2 * k + k * k) / d
        found = None
        for db0 in range(-6, 7):
            b0 = f32_add_ulp(b0_0, db0)
            for da2 in range(-6, 7):
                a2 = f32_add_ulp(a2_0, da2)
                if abs(mp.f32(mp.f32(mp.f32(b0 * b0) * a2) * a2) - h512[0]) > 2e-7:
                    continue
                for da1 in range(-6, 7):
                    a1 = f32_add_ulp(a1_0, da1)
                    hp = ((b0, -2.0 * b0, b0), (1.0, a1, a2))
                    ap = ((a2, a1, 1.0), (1.0, a1, a2))
                    out = run_biquadm([hp, hp, ap, ap], inL, inR, 512)
                    if out.tobytes() == h512.tobytes():
                        found = (db0, da1, da2, b0, a1, a2)
                        break
                if found:
                    break
            if found:
                break
        if found:
            db0, da1, da2, b0, a1, a2 = found
            print(f"  fc={fc:5.1f}: db0={db0:+2d} ({b0-b0_0:+.3e}) da1={da1:+2d} ({a1-a1_0:+.3e}) da2={da2:+2d} ({a2-a2_0:+.3e}) | hex=({hex(u32(b0))},{hex(u32(a1))},{hex(u32(a2))})")
        else:
            print(f"  fc={fc:5.1f}: NO HIT in [-6..6]")


if __name__ == "__main__":
    main()
