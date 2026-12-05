import array
import math
import random
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    fs = 48000.0
    Ns = 16384
    ov_vdef = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0), ("LSM", 1058838, 36.0)]

    print("=== 1. Exact white-noise E_mask calibration (sweep white noise RMS from -65 to -25 dBFS on ch2) ===")
    # Use clean ME=[10, 30, 50, 70], Vlim=[0.05, 0.15, 0.25] (slope 0.005 m/s per dB across 10..50 dB!)
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    rdc0 = pval(12289); bl0 = pval(12292); mms0 = pval(12293)*1e-3; rms0 = pval(12294); kms0 = pval(12295)
    vfs0 = pval(1058816)
    # exact |Hv(521)|
    g0 = bl0/(rdc0*mms0); d1 = (rms0+bl0*bl0/rdc0)/mms0; w0_sq = kms0/mms0
    K = 2*fs; a0 = K*K + d1*K + w0_sq; b0 = g0*K/a0; a1 = 2*(w0_sq-K*K)/a0; a2 = (K*K-d1*K+w0_sq)/a0
    w = 2*math.pi*521.0/fs
    hv521 = abs(complex(b0-b0*math.cos(2*w), b0*math.sin(2*w))/complex(1+a1*math.cos(w)+a2*math.cos(2*w), -a1*math.sin(w)-a2*math.sin(2*w)))

    ov_cal = ov_vdef + [
        ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.15), ("LSM", 1058827, 0.25),
        ("LSM", 1058828, 10.0), ("LSM", 1058829, 30.0), ("LSM", 1058830, 50.0), ("LSM", 1058831, 70.0),
    ]
    rng = random.Random(123)
    wn = [rng.gauss(0.0, 1.0) for _ in range(Ns)]
    wn_rms = math.sqrt(sum(v*v for v in wn) / Ns)
    wn = [v / wn_rms for v in wn]  # unit RMS (0 dBFS) white noise!

    for db in (-65, -60, -55, -50, -45, -40, -35, -30, -25):
        sc = 10.0 ** (db / 20.0)
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + 2] = sc * wn[i]
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_cal)
        re = sum(r[i*4]*math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000))*2/4000
        im = sum(r[i*4]*math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000))*2/4000
        v_eff = math.hypot(re, im) * vfs0 * hv521
        e_db = 10.0 + (v_eff - 0.05) / 0.005 if 0.051 < v_eff < 0.248 else float('nan')
        print(f"  WN ch2={db:+3d} dBFS: v_eff={v_eff:.6f} m/s -> E_mask={e_db:+6.2f} dB (E_mask - db = {e_db - db:+6.2f})")

    print("\n=== 2. Band-limited noise on ch2 (unit RMS in sub-band [f_lo..f_hi] @ -45 dBFS) -> find EXACT masking band! ===")
    # Use multi-sine (200 random-phase tones in [f_lo..f_hi]) at -45 dBFS total RMS!
    for flo, fhi in [(1000,2500), (2500,3000), (3000,4000), (4000,5000), (5000,7000), (7000,10000), (10000,14000), (3000,10000)]:
        nt = 40
        sc = 10.0 ** (-45.0 / 20.0) * math.sqrt(2.0 / nt)
        x = array.array("f", [0.0] * (Ns * 4))
        freqs = [flo + (k + 0.5) * (fhi - flo) / nt for k in range(nt)]
        phases = [k * k * 1.37 for k in range(nt)]
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            s2 = 0.0
            for f, ph in zip(freqs, phases):
                s2 += math.sin(2*math.pi*f*i/fs + ph)
            x[i*4 + 2] = sc * s2
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_cal)
        re = sum(r[i*4]*math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000))*2/4000
        im = sum(r[i*4]*math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000))*2/4000
        v_eff = math.hypot(re, im) * vfs0 * hv521
        e_db = 10.0 + (v_eff - 0.05) / 0.005 if 0.051 < v_eff < 0.248 else float('nan')
        print(f"  Band [{flo:5d}..{fhi:5d}] Hz @ -45 dBFS: v_eff={v_eff:.6f} -> E_mask={e_db:+6.2f} dB")

    print("\n=== 3. Check system_sounds blk 22 with IgnoreLow=0, MaxAtt=11 dB: WHY was gain -13.22 dB (< -11 dB)?! ===")
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")[:8192*4]
    poff_sys = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    r_ig0 = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                           overrides=[("LSM", 1058839, 0.0)])
    r_def = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
    # Check if Peak limiter was ALSO on in system_sounds? Wait: test with Peak=0, Temp=0!
    r_ig0_vonly = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                                 overrides=[("LSM", 1048580, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1058839, 0.0)])
    print("  r_ig0 vs r_ig0_vonly:", oracle.fmt_cmp("", oracle.compare_f32(r_ig0, r_ig0_vonly)))
    # Check 375 Hz gain in blk 22 for r_def vs r_ig0!
    s, e = 22*256, 23*256
    for f in (187.5, 375.0, 421.9, 562.5):
        def amp(buf):
            re = sum(buf[i*4]*math.cos(2*math.pi*f*i/fs) for i in range(s, e))
            im = sum(buf[i*4]*math.sin(2*math.pi*f*i/fs) for i in range(s, e))
            return math.hypot(re, im) * 2 / 256
        a0 = amp(poff_sys); ad = amp(r_def); a_ig0 = amp(r_ig0)
        print(f"  blk22 f={f:5.1f} Hz: in={a0:.5f} | def={20*math.log10(ad/a0):+6.2f} dB | ig0={20*math.log10(a_ig0/a0):+6.2f} dB")

if __name__ == "__main__":
    main()
