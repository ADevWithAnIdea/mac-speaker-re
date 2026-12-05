import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    print("=== 1. Does Velocity Masking fire on system_sounds / speech / music_synth (v100 & v050)? ===")
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    vlim0_c0 = pval(1058825); vlim0_c1 = pval(1059849)
    # Disable masking by setting Vlim1=Vlim2=Vlim0 and MaskEnergy0..3=200 on ch0 & ch1!
    ov_nomask = [
        ("LSM", 1058826, vlim0_c0), ("LSM", 1058827, vlim0_c0),
        ("LSM", 1058828, 200.0), ("LSM", 1058829, 200.0), ("LSM", 1058830, 200.0), ("LSM", 1058831, 200.0),
        ("LSM", 1059850, vlim0_c1), ("LSM", 1059851, vlim0_c1),
        ("LSM", 1059852, 200.0), ("LSM", 1059853, 200.0), ("LSM", 1059854, 200.0), ("LSM", 1059855, 200.0),
    ]
    for cap in ("system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"):
        in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
        ref = oracle.read_f32(oracle.CAPTURES_DIR / cap / "10_LSM.f32")
        r_nm = oracle.run_box("LSM", in_cf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_nomask)
        print(" ", oracle.fmt_cmp(f"{cap} NoMask vs Pdef", oracle.compare_f32(ref, r_nm)))

    print("\n=== 2. Check PeakOnly impulse (amp=2.0) m & b/m vs FastReleaseTime & BandCenter4 ===")
    Ni = 4096
    pk_idx = 2048 + 352
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]
    for name, extra in [
        ("default (FastRel=200ms)", []),
        ("FastRel=10ms", [("LSM", 1048577, 10.0)]),
        ("FastRel=2000ms", [("LSM", 1048577, 2000.0)]),
        ("BC4=3000Hz (k4=20)", [("LSM", 1058837, 3000.0)]),
        ("BC4=6000Hz (k4=40)", [("LSM", 1058837, 6000.0)]),
    ]:
        outs = []
        for amp in (1.0, 2.0, 4.0):
            xi = array.array("f", [0.0] * (Ni * 4)); xi[2048 * 4] = amp
            r = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk + extra)
            outs.append(r[pk_idx * 4])
        # Compute slope and intercept of out[pk](amp)!
        slope = (outs[2] - outs[1]) / 2.0
        icpt = outs[1] - 2.0 * slope
        print(f"  {name:26s}: out(1,2,4)=[{outs[0]:.7f}, {outs[1]:.7f}, {outs[2]:.7f}] | slope={slope:+.7f}, icpt={icpt:.7f} (icpt/0.984151={icpt/0.98415107:.7f})")

    print("\n=== 3. Check 320-pt IDFT h_4[0] vs h_4[+-160] ===")
    for k4 in (13, 20, 40):
        W4 = [0.0] * 161
        for k in range(6, k4):
            W4[k] = 0.5 * (1.0 - math.cos(math.pi * (k - 6) / (k4 - 6)))
        for k in range(k4, 161):
            W4[k] = 1.0
        h4_0 = (W4[0] + W4[160] + 2.0 * sum(W4[1:160])) / 320.0
        h4_160 = (W4[0] + W4[160]*math.cos(math.pi*160) + 2.0 * sum(W4[k]*math.cos(math.pi*k) for k in range(1, 160))) / 320.0
        print(f"  k4={k4:2d}: h4[0]={h4_0:.8f}, h4[160]={h4_160:+.8f}, 1-h4[0]/(h4[0]+h4[160])={1-h4_0/(h4_0+h4_160):+.7f}")

    print("\n=== 4. Inspect PeakOnly release & hold on impulse amp=2.0 with FastRel=10ms ===")
    ov_pk10 = ov_pk + [("LSM", 1048577, 10.0)]
    for t0 in (2048, 2100, 2143, 2144, 2200, 2303):
        x_nyq = array.array("f", [0.0] * (Ni * 4))
        x_imp = array.array("f", [0.0] * (Ni * 4))
        for i in range(Ni):
            x_nyq[i*4] = 0.001 * (1.0 if (i % 2 == 0) else -1.0)
        x_nyq[t0 * 4] += 2.0
        x_imp[t0 * 4] = 2.0
        r_pk = oracle.run_box("LSM", x_nyq, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk10)
        r_imp = oracle.run_box("LSM", x_imp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk10)
        g4s = [(r_pk[i*4] - r_imp[i*4]) / (0.001 * (1.0 if ((i-352)%2==0) else -1.0)) for i in range(Ni)]
        t_drop = next(i for i in range(1500, Ni) if g4s[i] < 0.999999)
        g_bot = g4s[t_drop + 165]
        # Find where g4 rises past g_bot + 0.01 (fast release makes this super sharp!)
        t_rel = next(i for i in range(t_drop + 165, Ni) if g4s[i] > g_bot + 0.01)
        # Back-calculate exact release start from g4(t_rel) using tau = 10ms / ln(100) = 104.23 samples!
        tau = 480.0 / math.log(100.0)
        dt_back = -tau * math.log((1.0 - g4s[t_rel]) / (1.0 - g_bot))
        t_rel_exact = t_rel - dt_back
        print(f"  t0={t0} (pk={t0+352}): t_drop={t_drop}, t_rel_exact={t_rel_exact:.1f} (t_rel - pk = {t_rel_exact - (t0+352):+.1f}, t_rel % 256 = {t_rel_exact % 256:.1f})")

if __name__ == "__main__":
    main()
