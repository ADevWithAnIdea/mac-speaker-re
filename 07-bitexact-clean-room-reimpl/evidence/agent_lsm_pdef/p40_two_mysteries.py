import array
import math
import random
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    fs = 48000.0
    params = oracle.get_box_params("AID37_general", "LSM")

    print("=== 1. Mystery A: WHY did ch2 at -35 dBFS in speech_v100 unmask ch0 past ME3=64 dB?! ===")
    # Test white noise vs 4kHz sine vs actual ch2 from speech_v100!
    in_sp = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Pdef" / "09_ControlFreak.f32")[:16384*4]
    # Put 521 Hz @ 0.5 on ch0, and speech_v100's ch2 on ch2!
    ov_vdef = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0), ("LSM", 1058838, 36.0)]
    Ns = 16384

    def test_ch2_mask(label, ch2_sig):
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + 2] = ch2_sig[i]
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vdef)
        re = sum(r[i*4]*math.cos(2*math.pi*521*i/fs) for i in range(8192, 14000))*2/5808
        im = sum(r[i*4]*math.sin(2*math.pi*521*i/fs) for i in range(8192, 14000))*2/5808
        rms2 = math.sqrt(sum(v*v for v in ch2_sig[4096:14000])/9904)
        print(f"  {label:38s} (ch2_rms={20*math.log10(rms2+1e-12):+5.1f}dBFS): ch0_521_out={math.hypot(re,im):.6f} (unmasked=0.0195)")

    test_ch2_mask("zero", [0.0]*Ns)
    test_ch2_mask("speech_v100 actual ch2", [in_sp[i*4+2] for i in range(Ns)])
    test_ch2_mask("speech_v100 ch2 * 0.1 (-20dB)", [in_sp[i*4+2]*0.1 for i in range(Ns)])
    rng = random.Random(42)
    wn = [rng.uniform(-1.0, 1.0) for _ in range(Ns)]
    for scale in (0.01, 0.05, 0.1, 0.3, 1.0):
        test_ch2_mask(f"white noise * {scale}", [v*scale for v in wn])
    # Also test 2-tone, 1kHz, 4kHz, 8kHz at 0.1 and 1.0!
    for f_tw in (3500, 4000, 5000, 8000):
        test_ch2_mask(f"sine {f_tw} Hz @ 0.5", [0.5*math.sin(2*math.pi*f_tw*i/fs) for i in range(Ns)])
    # Also test speech_v100's ch2 spectrum!
    print("\n  speech_v100 ch2 power spectrum (frames 0..16384):")
    ch2_sp = [in_sp[i*4+2] for i in range(Ns)]
    for f_lo, f_hi in [(0,1000), (1000,3000), (3000,5000), (5000,8000), (8000,12000), (12000,24000)]:
        # rough DFT band energy on 1024-sample window [2048..3072]
        seg = ch2_sp[2048:3072]
        e = 0.0
        for k in range(1, 512):
            f = k * fs / 1024.0
            if f_lo <= f < f_hi:
                re = sum(seg[n]*math.cos(2*math.pi*k*n/1024) for n in range(1024)) / 1024
                im = sum(seg[n]*math.sin(2*math.pi*k*n/1024) for n in range(1024)) / 1024
                e += 2*(re*re + im*im)
        print(f"    {f_lo:5d}..{f_hi:5d} Hz: {10*math.log10(e+1e-18):+6.1f} dBFS")

    print("\n=== 2. Mystery B: WHY did system_sounds blk 21 jump from -10.5 dB to -8.5 dB?! ===")
    # Check ALL parameters on system_sounds[0..8192] by toggling one param at a time!
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")[:8192*4]
    ref_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "10_LSM.f32")[:8192*4]
    poff_sys = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    def blk22_db(r):
        s, e = 22*256, 23*256
        return 20*math.log10(math.sqrt(sum(r[i*4]**2 for i in range(s,e))/256) / math.sqrt(sum(poff_sys[i*4]**2 for i in range(s,e))/256))
    print(f"  default blk 22 gain: {blk22_db(ref_sys):+.3f} dB")
    for name, ov in [
        ("IgnoreLow=0", [("LSM", 1058839, 0.0)]),
        ("IgnoreHigh=0", [("LSM", 1058840, 0.0)]),
        ("MaxVelAtt=36", [("LSM", 1058838, 36.0)]),
        ("Zero ch2/ch3", None),
        ("ME0..3=100..130", [("LSM", 1058828, 100.0), ("LSM", 1058829, 110.0), ("LSM", 1058830, 120.0), ("LSM", 1058831, 130.0)]),
        ("FastRel=50ms", [("LSM", 1048577, 50.0)]),
        ("FastRel=2000ms", [("LSM", 1048577, 2000.0)]),
        ("LowBandRel=2000ms", [("LSM", 1048594, 2000.0)]),
        ("VelRel=50ms", [("LSM", 1048600, 50.0)]),
        ("BC0=50Hz", [("LSM", 1058833, 50.0)]),
        ("BC1=250Hz", [("LSM", 1058834, 250.0)]),
    ]:
        if ov is None:
            x0 = array.array("f", in_sys)
            for i in range(8192): x0[i*4+2] = 0.0; x0[i*4+3] = 0.0
            r = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
        else:
            r = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        print(f"  {name:20s}: blk 22 gain = {blk22_db(r):+.3f} dB (blk 17 = {20*math.log10(math.sqrt(sum(r[i*4]**2 for i in range(17*256,18*256))/256)/math.sqrt(sum(poff_sys[i*4]**2 for i in range(17*256,18*256))/256)):+.3f} dB)")

if __name__ == "__main__":
    main()
