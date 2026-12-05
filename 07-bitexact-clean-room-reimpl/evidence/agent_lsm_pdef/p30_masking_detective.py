import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    in_sp = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Pdef" / "09_ControlFreak.f32")
    ref_sp = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Pdef" / "10_LSM.f32")

    # Take first 65536 frames of speech_v100
    N = 65536
    seg = in_sp[:N*4]
    r_def = oracle.run_box("LSM", seg, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")

    print("=== 1. Zero out ch2 & ch3 in speech_v100: does ch0/ch1 output change?! ===")
    seg_notw = array.array("f", seg)
    for i in range(N):
        seg_notw[i*4 + 2] = 0.0
        seg_notw[i*4 + 3] = 0.0
    r_notw = oracle.run_box("LSM", seg_notw, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
    for ch in range(4):
        a = array.array("f", r_def[ch::4])
        b = array.array("f", r_notw[ch::4])
        print(f"  ch{ch} (zero tweeters vs def):", oracle.fmt_cmp("", oracle.compare_f32(a, b)))

    print("\n=== 2. Isolate WHICH override in ov_nomask changed speech_v100! ===")
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    vlim0 = pval(1058825)
    for name, ov in [
        ("ch0 Vlim1=Vlim0", [("LSM", 1058826, vlim0)]),
        ("ch0 Vlim2=Vlim0", [("LSM", 1058827, vlim0)]),
        ("ch0 ME0=200",     [("LSM", 1058828, 200.0)]),
        ("ch0 ME1=200",     [("LSM", 1058829, 200.0)]),
        ("ch0 ME2=200",     [("LSM", 1058830, 200.0)]),
        ("ch0 ME3=200",     [("LSM", 1058831, 200.0)]),
        ("ch0 ME0..3=100,110,120,130", [("LSM", 1058828, 100.0), ("LSM", 1058829, 110.0), ("LSM", 1058830, 120.0), ("LSM", 1058831, 130.0)]),
        ("ch2 ME0..3=100,110,120,130", [("LSM", 1060876, 100.0), ("LSM", 1060877, 110.0), ("LSM", 1060878, 120.0), ("LSM", 1060879, 130.0)]),
        ("ch0 Vlim1=Vlim0+1e-4, Vlim2=Vlim0+2e-4", [("LSM", 1058826, vlim0+1e-4), ("LSM", 1058827, vlim0+2e-4)]),
    ]:
        r = oracle.run_box("LSM", seg, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        c0 = oracle.compare_f32(array.array("f", r_def[0::4]), array.array("f", r[0::4]))
        print(f"  {name:40s} -> ch0: diffs={c0['diffs']:5d}, SNR={c0['snr_db']:6.2f} dB, max={c0['max_abs']:.2e}")

    print("\n=== 3. Check 9 kHz masker on ch2 with HIGHER level (0 dBFS, +6 dBFS) & DIFFERENT freqs (2, 4, 8, 9, 10 kHz) on ch0 (with ch2 SystemNumber=0)! ===")
    # Also check what happens when ch0 has 521 Hz @ 0.5 and ch2 has 4..10 kHz @ 1.0 (0 dBFS) WITH CompRes=1 vs 0 AND default MaskBand!
    fs = 48000.0
    Ns = 24576
    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0),
        ("LSM", 1058823, 0.005), ("LSM", 1058824, 0.005), # fast mask attack/rel
    ]
    for m_ch, fm, amp in [(2, 4000, 1.0), (2, 8000, 1.0), (2, 9000, 2.0), (0, 9000, 0.2), (0, 9000, 0.5), (0, 9000, 1.0)]:
        # Wait: for m_ch=0, check with ch0 MaskEnergy0=0,10,20,30!
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + m_ch] += amp * math.sin(2*math.pi*fm*i/fs)
        r_m = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        r_m_lo = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                                overrides=ov_vel + [("LSM", 1058828, 0.0), ("LSM", 1058829, 10.0), ("LSM", 1058830, 20.0), ("LSM", 1058831, 30.0)])
        def amp521(r):
            re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(16000, 20000)) * 2 / 4000
            im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(16000, 20000)) * 2 / 4000
            return math.hypot(re, im)
        print(f"  ch{m_ch} {fm:5d}Hz @{amp:3.1f}: def ME -> amp521={amp521(r_m):.6f} | low ME=[0..30] -> amp521={amp521(r_m_lo):.6f}")

if __name__ == "__main__":
    main()
