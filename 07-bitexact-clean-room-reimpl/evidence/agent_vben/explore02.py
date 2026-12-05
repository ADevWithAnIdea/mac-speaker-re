import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def main():
    N = 512
    imp_L = array.array("f", [0.0] * (N * 2))
    imp_L[0] = 1.0
    imp_LR = array.array("f", [0.0] * (N * 2))
    imp_LR[0] = 1.0
    imp_LR[1] = -1.0  # pure side (L-R)! Mono sum = 0!

    print("=== 1. Pure Side impulse (L=+1, R=-1) => Mono sum == 0! ===")
    for bs in (1, 2, 3, 4, 7, 8, 16, 64, 512):
        out = oracle.run_box("VirtBass", imp_LR, block_size=bs)
        L, R = oracle.deinterleave(out, 2)
        if bs == 1:
            refL, refR = L, R
            print(f"  bs=1: L[:10]={[round(x, 7) for x in L[:10]]}")
            print(f"  bs=1: max(L+R)={max(abs(a+b) for a,b in zip(L,R)):.3e}")
        else:
            cL = oracle.compare_f32(refL, L)
            print(f"  bs={bs:3d} vs bs=1: L exact={cL['exact']} diffs={cL['diffs']} max_ulp={cL['max_ulp']} max_abs={cL['max_abs']:.3e} first={cL['first_diff']}")

    print("\n=== 2. Pure Side impulse shift invariance (bs=512 and bs=1) ===")
    for bs in (1, 512):
        out0 = oracle.run_box("VirtBass", imp_LR, block_size=bs)
        L0, _ = oracle.deinterleave(out0, 2)
        for sh in (1, 2, 4, 8, 16):
            imp_s = array.array("f", [0.0] * (N * 2))
            imp_s[2 * sh] = 1.0
            imp_s[2 * sh + 1] = -1.0
            outs = oracle.run_box("VirtBass", imp_s, block_size=bs)
            Ls, _ = oracle.deinterleave(outs, 2)
            c = oracle.compare_f32(L0[:N - sh], Ls[sh:])
            print(f"  bs={bs:3d} shift={sh:2d}: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} first={c['first_diff']}")

    print("\n=== 3. Pure Side impulse with stock vs p7=-100, p8=-100 ===")
    out_stock = oracle.run_box("VirtBass", imp_LR, block_size=512)
    out_hp = oracle.run_box("VirtBass", imp_LR, block_size=512, overrides=[("VirtBass", 7, -100.0), ("VirtBass", 8, -100.0)])
    print("  Side stock vs p7=-100,p8=-100:", oracle.fmt_cmp("", oracle.compare_f32(out_stock, out_hp)))

    print("\n=== 4. Monitor=2 and Monitor=3 detailed inspection ===")
    # Pure Mid impulse (L=1, R=1)
    imp_mid = array.array("f", [0.0] * (N * 2))
    imp_mid[0] = 1.0
    imp_mid[1] = 1.0
    for mon in (1, 2, 3):
        out = oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 1, float(mon))])
        L, R = oracle.deinterleave(out, 2)
        print(f"  Monitor={mon} (mid imp, stock): L==R? {oracle.compare_f32(L,R)['exact']}")
        print(f"    L[0:20]={[round(x, 8) for x in L[0:20]]}")
        print(f"    L[20:40]={[round(x, 8) for x in L[20:40]]}")

    print("\n=== 5. Check Monitor=2 vs p7, p8, p0 (ALC) ===")
    m2_base = oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 1, 2.0)])
    for pid, val, name in [(7, -100.0, "p7=-100"), (8, -100.0, "p8=-100"), (0, 0.0, "ALC=0")]:
        m2_o = oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 1, 2.0), ("VirtBass", pid, val)])
        print(f"  Monitor=2 {name} vs base:", oracle.fmt_cmp("", oracle.compare_f32(m2_base, m2_o)))

    print("\n=== 6. Check Monitor=3 vs p7, p8, p0 (ALC) ===")
    m3_base = oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 1, 3.0)])
    for pid, val, name in [(7, -100.0, "p7=-100"), (8, -100.0, "p8=-100"), (0, 0.0, "ALC=0")]:
        m3_o = oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", pid, val)])
        print(f"  Monitor=3 {name} vs base:", oracle.fmt_cmp("", oracle.compare_f32(m3_base, m3_o)))

    print("\n=== 7. Check Monitor=2 shift invariance (imp_mid shifted by 0..16) ===")
    m2_0 = oracle.deinterleave(m2_base, 2)[0]
    for sh in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
        im = array.array("f", [0.0] * (N * 2))
        im[2 * sh] = 1.0
        im[2 * sh + 1] = 1.0
        m2_s = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
        c = oracle.compare_f32(m2_0[:N - sh], m2_s[sh:])
        print(f"  Mon=2 shift={sh:2d}: exact={c['exact']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e}")

    print("\n=== 8. Check Monitor=2 linearity (amp=1.0 vs 0.01) ===")
    im_q = array.array("f", [0.0] * (N * 2))
    im_q[0] = 0.01
    im_q[1] = 0.01
    m2_q = oracle.deinterleave(oracle.run_box("VirtBass", im_q, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    m2_q_scaled = array.array("f", [x * 100.0 for x in m2_q])
    print("  Mon=2 amp=0.01*100 vs 1.0:", oracle.fmt_cmp("", oracle.compare_f32(m2_0, m2_q_scaled)))

    print("\n=== 9. Check Dry_full (p7=-100, p8=0) minus HP_side on mid imp, vs Monitor=2 ===")
    # On imp_mid: HP + BlendIn*LP + HarmGain*Wet
    dry_mid = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0)]), 2)[0]
    hp_only_side = oracle.deinterleave(oracle.run_box("VirtBass", imp_LR, block_size=512), 2)[0]  # pure HP(imp)!
    lp_only = array.array("f", [a - b for a, b in zip(dry_mid, hp_only_side)])
    print(f"  lp_only[0:20]={[round(x, 8) for x in lp_only[0:20]]}")
    print(f"  lp_only[20:40]={[round(x, 8) for x in lp_only[20:40]]}")
    # Compare lp_only vs m2_0 with delays!
    for lag in range(0, 40):
        # compare lp_only[lag:] vs m2_0[:N-lag]
        diffs = [abs(lp_only[i + lag] - m2_0[i]) for i in range(N - lag)]
        diffs_neg = [abs(lp_only[i + lag] + m2_0[i]) for i in range(N - lag)]
        mx = max(diffs)
        mxn = max(diffs_neg)
        if mx < 1e-4 or mxn < 1e-4:
            print(f"  MATCH lp_only[i+{lag}] vs +/- m2_0[i]: max(+)={mx:.3e}, max(-)={mxn:.3e}")


if __name__ == "__main__":
    main()
