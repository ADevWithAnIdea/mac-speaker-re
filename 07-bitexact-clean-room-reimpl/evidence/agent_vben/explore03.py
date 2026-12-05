import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def main():
    N = 1024
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0

    imp_mid = array.array("f", [0.0] * (N * 2))
    imp_mid[0] = 1.0
    imp_mid[1] = 1.0

    print("=== 1. Pure Side bs=2,3,4,5,7,8,16,64 vs bs=512 ===")
    ref512 = oracle.run_box("VirtBass", imp_side, block_size=512)
    for bs in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 64):
        out = oracle.run_box("VirtBass", imp_side, block_size=bs)
        c = oracle.compare_f32(ref512, out)
        print(f"  bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} first={c['first_diff']}")

    print("\n=== 2. Pure Side dependence on params 2,3,4,5,6 ===")
    ref_L = oracle.deinterleave(ref512, 2)[0]
    for pid, vals, name in [
        (3, [4.0, 5.0, 6.0, 6.49, 6.51, 6.877170562744141, 7.0, 8.0], "HP_Order"),
        (4, [200.0, 374.98126220703125, 500.0], "BP_Upper_Freq"),
        (5, [2.0, 4.0, 5.0, 5.075303077697754, 6.0], "BP_Upper_Order"),
        (6, [2.0, 4.0, 5.0, 5.070553779602051, 6.0], "BP_Lower_Order"),
    ]:
        print(f"  --- Param {pid} ({name}) ---")
        prev = None
        for v in vals:
            out = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512, overrides=[("VirtBass", pid, v)]), 2)[0]
            c_ref = oracle.compare_f32(ref_L, out)
            c_prev = oracle.compare_f32(prev, out) if prev is not None else None
            pstr = f"vs_prev exact={c_prev['exact']} max_abs={c_prev['max_abs']:.3e}" if c_prev else ""
            print(f"    val={v:10.5f}: L[2]={out[2]:.8f} L[3]={out[3]:.8f} vs_stock_exact={c_ref['exact']} max_abs={c_ref['max_abs']:.3e} | {pstr}")
            prev = out

    print("\n=== 3. Monitor=2 power-of-2 linearity & peak inspection ===")
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    pk_i = max(range(N), key=lambda i: abs(m2_1[i]))
    print(f"  Mon=2 peak at i={pk_i}, val={m2_1[pk_i]:.8f}")
    print(f"  Mon=2 [0..15]={[f'{x:.3e}' for x in m2_1[:16]]}")
    for scale in (0.5, 0.25, 0.125, 0.0625, 0.01):
        im = array.array("f", [0.0] * (N * 2))
        im[0] = scale
        im[1] = scale
        m2_s = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
        m2_sc = array.array("f", [x / scale for x in m2_s])
        c = oracle.compare_f32(m2_1, m2_sc)
        print(f"  Mon=2 scale={scale:6.4f}: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} SNR={c['snr_db']:.2f}dB first={c['first_diff']}")

    print("\n=== 4. Exact decomposition of Monitor=1 (stock) vs HP_side, lp_only, Monitor=2, Monitor=3 ===")
    # Use a 60 Hz + 500 Hz stereo test signal (L != R)
    M = 2048
    sig = array.array("f", [0.0] * (M * 2))
    for i in range(M):
        sig[2 * i] = 0.2 * math.sin(2 * math.pi * 60.0 * i / 48000.0) + 0.1 * math.sin(2 * math.pi * 500.0 * i / 48000.0)
        sig[2 * i + 1] = 0.15 * math.sin(2 * math.pi * 80.0 * i / 48000.0) - 0.1 * math.sin(2 * math.pi * 700.0 * i / 48000.0)

    out_stock = oracle.run_box("VirtBass", sig, block_size=512)
    out_m2 = oracle.run_box("VirtBass", sig, block_size=512, overrides=[("VirtBass", 1, 2.0)])
    out_m3 = oracle.run_box("VirtBass", sig, block_size=512, overrides=[("VirtBass", 1, 3.0)])
    out_dry = oracle.run_box("VirtBass", sig, block_size=512, overrides=[("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0)])
    out_hp = oracle.run_box("VirtBass", sig, block_size=512, overrides=[("VirtBass", 7, -100.0), ("VirtBass", 8, -100.0)])
    out_hp_wet = oracle.run_box("VirtBass", sig, block_size=512, overrides=[("VirtBass", 7, 0.0), ("VirtBass", 8, -100.0)])

    # Check if stock == dry + m3? (since dry has 1e-5 * m3 leakage)
    sL, sR = oracle.deinterleave(out_stock, 2)
    dL, dR = oracle.deinterleave(out_dry, 2)
    hL, hR = oracle.deinterleave(out_hp, 2)
    hwL, hwR = oracle.deinterleave(out_hp_wet, 2)
    m2L, m2R = oracle.deinterleave(out_m2, 2)
    m3L, m3R = oracle.deinterleave(out_m3, 2)

    # stock - m3 vs dry
    diff_wet = array.array("f", [s - m3 for s, m3 in zip(sL, m3L)])
    print("  (stock - m3) vs dry(p7=-100):", oracle.fmt_cmp("", oracle.compare_f32(dL, diff_wet)))
    # Check dry_low = dry - hp_true; since p8=-100 gives 1e-5*low, compare stock - hp_wet vs dry - hp
    low_from_stock = array.array("f", [s - hw for s, hw in zip(sL, hwL)])
    low_from_dry = array.array("f", [d - h for d, h in zip(dL, hL)])
    print("  (stock - hp_wet) vs (dry - hp):", oracle.fmt_cmp("", oracle.compare_f32(low_from_dry, low_from_stock)))

    # Check Monitor=2 vs low_from_dry at various lags!
    best = (1e9, 0, 1)
    for lag in range(-10, 60):
        for sgn in (1, -1):
            errs = []
            for i in range(100, M - 100):
                j = i - lag
                if 0 <= j < M:
                    errs.append(abs(low_from_dry[i] - sgn * m2L[j]))
            mx = max(errs)
            if mx < best[0]:
                best = (mx, lag, sgn)
    print(f"  Best match low_from_dry[i] vs sgn*m2L[i-lag]: max_abs={best[0]:.3e}, lag={best[1]}, sgn={best[2]}")

    # Check Monitor=2 vs dry_low with imp_mid
    dry_m = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0)]), 2)[0]
    hp_m = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512), 2)[0]
    lp_m = array.array("f", [d - h for d, h in zip(dry_m, hp_m)])
    pk_lp = max(range(N), key=lambda i: abs(lp_m[i]))
    print(f"  lp_m peak at i={pk_lp}, val={lp_m[pk_lp]:.8f} (vs m2 peak at i={pk_i}, val={m2_1[pk_i]:.8f})")
    # Check lp_m vs m2_1 at lag = pk_lp - pk_i
    for lag in range(pk_lp - pk_i - 5, pk_lp - pk_i + 6):
        if lag < 0:
            continue
        mx_p = max(abs(lp_m[i] - m2_1[i - lag]) for i in range(lag, N))
        mx_n = max(abs(lp_m[i] + m2_1[i - lag]) for i in range(lag, N))
        print(f"    imp lag={lag:3d}: max(+)={mx_p:.3e}, max(-)={mx_n:.3e}")

    print("\n=== 5. Check Monitor=2 shift invariance by 6 on clean signal (or peak region) ===")
    for sh in (0, 1, 2, 3, 4, 5, 6, 12, 18, 24):
        im = array.array("f", [0.0] * (N * 2))
        im[2 * sh] = 1.0
        im[2 * sh + 1] = 1.0
        m2_s = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
        c = oracle.compare_f32(m2_1[:N - sh], m2_s[sh:])
        print(f"  Mon=2 shift={sh:2d}: exact={c['exact']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} SNR={c['snr_db']:.2f}dB")

    print("\n=== 6. Check lp_m (Dry_full - HP_side) shift invariance by 1..12 ===")
    for sh in (1, 2, 3, 4, 5, 6, 7, 8, 12):
        im = array.array("f", [0.0] * (N * 2))
        im[2 * sh] = 1.0
        im[2 * sh + 1] = 1.0
        dm = oracle.deinterleave(oracle.run_box("VirtBass", im, block_size=512, overrides=[("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0)]), 2)[0]
        # HP_side is exact shift invariant, so hp_m_shifted[i] = hp_m[i-sh]
        lpm_s = array.array("f", [dm[i] - (hp_m[i - sh] if i >= sh else 0.0) for i in range(N)])
        c = oracle.compare_f32(lp_m[:N - sh], lpm_s[sh:])
        print(f"  lp_m shift={sh:2d}: exact={c['exact']} max_ulp={c['max_ulp']} max_abs={c['max_abs']:.3e} SNR={c['snr_db']:.2f}dB")


if __name__ == "__main__":
    main()
