import array
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def f32_hex(x: float) -> str:
    return hex(struct.unpack("I", struct.pack("f", x))[0])


def max_abs(a):
    return max((abs(x) for x in a), default=0.0)


def rms(a):
    return math.sqrt(sum(x * x for x in a) / max(1, len(a)))


def main():
    N = 1024
    # Impulse on L only at index 0
    imp_L = array.array("f", [0.0] * (N * 2))
    imp_L[0] = 1.0

    # 60 Hz sine on L only (amp 0.25)
    sin_L = array.array("f", [0.0] * (N * 4 * 2))
    for i in range(N * 4):
        sin_L[2 * i] = 0.25 * math.sin(2.0 * math.pi * 60.0 * i / 48000.0)

    print("=== 1. Monitor modes (param 1 = 0, 1, 2, 3) ===")
    for mon in (0, 1, 2, 3):
        out_imp = oracle.run_box("VirtBass", imp_L, overrides=[("VirtBass", 1, float(mon))])
        L, R = oracle.deinterleave(out_imp, 2)
        out_sin = oracle.run_box("VirtBass", sin_L, overrides=[("VirtBass", 1, float(mon))])
        sL, sR = oracle.deinterleave(out_sin, 2)
        nz_L = [i for i, v in enumerate(L) if v != 0.0][:8]
        nz_R = [i for i, v in enumerate(R) if v != 0.0][:8]
        print(f"Monitor={mon}: imp maxL={max_abs(L):.6g} maxR={max_abs(R):.6g} first_nz_L={nz_L[:5]} first_nz_R={nz_R[:5]}")
        print(f"   L[:8]={[round(x, 6) for x in L[:8]]}")
        print(f"   R[:8]={[round(x, 6) for x in R[:8]]}")
        print(f"   sin60 rmsL={rms(sL[2048:]):.6g} rmsR={rms(sR[2048:]):.6g} diff_rms={rms([a-b for a,b in zip(sL[2048:], sR[2048:])]):.6g}")

    print("\n=== 2. Bypass & mvsc check ===")
    out_byp = oracle.run_box("VirtBass", sin_L, overrides=[("VirtBass", 15, 1.0)])
    print(oracle.fmt_cmp("Bypass=1 vs input", oracle.compare_f32(sin_L, out_byp)))
    ref_v1 = oracle.run_box("VirtBass", sin_L, mvsc=1.0)
    for v in (0.25, 0.5, 0.75):
        rv = oracle.run_box("VirtBass", sin_L, mvsc=v)
        print(oracle.fmt_cmp(f"mvsc={v} vs 1.0", oracle.compare_f32(ref_v1, rv)))

    print("\n=== 3. Dry isolation: HarmGain=-100 (p7=-100), BlendIn=-100 (p8=-100) ===")
    for p7, p8, label in [(-100.0, -100.0, "HP_only"), (-100.0, 0.0, "Dry_full"), (0.0, -100.0, "HP+Wet")]:
        out = oracle.run_box("VirtBass", imp_L, overrides=[("VirtBass", 7, p7), ("VirtBass", 8, p8)])
        L, R = oracle.deinterleave(out, 2)
        nz_L = [i for i, v in enumerate(L) if abs(v) > 0][:6]
        nz_R = [i for i, v in enumerate(R) if abs(v) > 0][:6]
        print(f"{label} (p7={p7}, p8={p8}): maxL={max_abs(L):.6g} maxR={max_abs(R):.6g} nzL={nz_L} nzR={nz_R}")
        print(f"   L[:8]={[round(x, 6) for x in L[:8]]}")
        print(f"   R[:10]={[round(x, 6) for x in R[:10]]}")

    print("\n=== 4. Shift invariance of Dry_full (p7=-100, p8=0) & HP_only (p7=-100, p8=-100) ===")
    for p8, label in [(-100.0, "HP_only"), (0.0, "Dry_full")]:
        ref0 = oracle.run_box("VirtBass", imp_L, overrides=[("VirtBass", 7, -100.0), ("VirtBass", 8, p8)])
        L0, R0 = oracle.deinterleave(ref0, 2)
        for sh in (1, 2, 3, 4, 7, 8, 16, 32):
            imp_s = array.array("f", [0.0] * (N * 2))
            imp_s[2 * sh] = 1.0
            out_s = oracle.run_box("VirtBass", imp_s, overrides=[("VirtBass", 7, -100.0), ("VirtBass", 8, p8)])
            Ls, Rs = oracle.deinterleave(out_s, 2)
            cmpL = oracle.compare_f32(L0[:N - sh], Ls[sh:])
            cmpR = oracle.compare_f32(R0[:N - sh], Rs[sh:])
            print(f"  {label} shift={sh:2d}: L exact={cmpL['exact']} max_abs={cmpL['max_abs']:.3e} | R exact={cmpR['exact']} max_abs={cmpR['max_abs']:.3e}")

    print("\n=== 5. Block size dependence (bs=1,2,3,4,7,8,16,512) ===")
    for overrides, label in [
        ([("VirtBass", 7, -100.0), ("VirtBass", 8, -100.0)], "HP_only"),
        ([("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0)], "Dry_full"),
        ([], "Stock"),
    ]:
        ref512 = oracle.run_box("VirtBass", sin_L[:1024 * 2], block_size=512, overrides=overrides)
        for bs in (1, 2, 3, 4, 7, 8, 16, 64):
            rb = oracle.run_box("VirtBass", sin_L[:1024 * 2], block_size=bs, overrides=overrides)
            c = oracle.compare_f32(ref512, rb)
            print(f"  {label:8s} bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e}")


if __name__ == "__main__":
    main()
