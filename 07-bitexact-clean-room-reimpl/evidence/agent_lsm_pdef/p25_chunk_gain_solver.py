import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    rdc = pval(12289); bl = pval(12292); mms = pval(12293); rms = pval(12294); kms = pval(12295)
    vfs = pval(1058816); vlim0 = pval(1058825)
    fs = 48000.0
    Ni = 4096

    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ]

    print("=== 1. What parameter changes the 0.979008 ratio on VelOnly single impulse? ===")
    # Reference unit impulse vmax = 0.05879100 -> a_pred = 0.77525557
    a_pred = 0.77525557
    for name, extra in [
        ("default (t0=2048)", []),
        ("Lat=10.0 ms", [("LSM", 1048576, 10.0)]),
        ("Att=2.0 ms", [("LSM", 1048593, 2.0)]),
        ("Att=4.0 ms", [("LSM", 1048593, 4.0)]),
        ("LA=0.0 ms", [("LSM", 1048592, 0.0)]),
        ("LA=1.333 ms", [("LSM", 1048592, 1.3333333)]),
        ("FB=1.0 ms", [("LSM", 1048597, 1.0)]),
        ("FB=4.0 ms", [("LSM", 1048597, 4.0)]),
        ("AlgVer=1", [("LSM", 1048598, 1.0)]),
        ("Bandwidth=0", [("LSM", 1058845, 0.0)]),
        ("Pilot=-60 dB", [("LSM", 1026, -60.0)]),
        ("MaskAttack=0", [("LSM", 1058823, 0.001)]),
    ]:
        lo, hi = 0.7 * a_pred, 1.2 * a_pred
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            xi = array.array("f", [0.0] * (Ni * 4)); xi[2048 * 4] = mid
            r = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel + extra)
            r0 = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)] + [e for e in extra if e[1]==1048576])
            if oracle.compare_f32(r0, r)["exact"]:
                lo = mid
            else:
                hi = mid
        print(f"  {name:24s}: A_onset={hi:.7f}, ratio={hi/a_pred:.6f}")

    print("\n=== 2. VelOnly single impulse at amp=2.0 (~2.6x over onset) -> 320-pt DFT & exact band gains! ===")
    xi = array.array("f", [0.0] * (Ni * 4)); xi[2048 * 4] = 2.0
    rv = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
    pk_idx = 2048 + 352
    h_vi = [rv[(pk_idx + lag)*4] / 2.0 for lag in range(-160, 161)]
    print("  320-pt DFT of VelOnly impulse (amp=2.0, IgnoreLow=0, IgnoreHigh=0):")
    for k in (0, 1, 2, 3, 4, 5, 6, 7, 10, 13, 20, 80, 160):
        s = h_vi[160]
        for lag in range(1, 160):
            s += (h_vi[160+lag] + h_vi[160-lag]) * math.cos(2*math.pi*k*lag/320.0)
        s += 0.5*(h_vi[320] + h_vi[0]) * math.cos(math.pi*k)
        print(f"    k={k:3d} ({k*150:5d} Hz): G={s:+.7f} ({20*math.log10(max(abs(s),1e-9)):+7.3f} dB)")

    print("\n=== 3. PeakOnly chunk boundary check: impulse amp=2.0 at t0 = 2048, 2200, 2303, 2304 ===")
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]
    for t0 in (2048, 2100, 2200, 2303, 2304):
        x_nyq = array.array("f", [0.0] * (Ni * 4))
        x_imp = array.array("f", [0.0] * (Ni * 4))
        for i in range(Ni):
            x_nyq[i*4] = 0.001 * (1.0 if (i % 2 == 0) else -1.0)
        x_nyq[t0 * 4] += 2.0
        x_imp[t0 * 4] = 2.0
        r_pk = oracle.run_box("LSM", x_nyq, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
        r_imp = oracle.run_box("LSM", x_imp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
        # Find exact first output frame where g4 < 0.99999 and exact first output frame where g4 reaches flat min!
        g4s = [(r_pk[i*4] - r_imp[i*4]) / (0.001 * (1.0 if ((i-352)%2==0) else -1.0)) for i in range(Ni)]
        t_start = next(i for i in range(1500, Ni) if g4s[i] < 0.99999)
        g_min = min(g4s[t_start:t_start+400])
        t_flat = next(i for i in range(t_start, Ni) if abs(g4s[i] - g_min) < 1e-4)
        t_rel = next(i for i in range(t_flat+10, Ni) if g4s[i] > g_min + 1e-4)
        print(f"  t0={t0:4d} (chunk {t0//256}, off {t0%256:3d}): out_start={t_start:4d} (t0-out={t0-t_start:+4d}), out_flat={t_flat:4d} (ramp={t_flat-t_start:3d}), out_rel={t_rel:4d} (hold={t_rel-t_flat:3d}), g_min={g_min:.6f}")

if __name__ == "__main__":
    main()
