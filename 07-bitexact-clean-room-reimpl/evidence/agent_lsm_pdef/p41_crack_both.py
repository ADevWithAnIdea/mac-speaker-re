import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    fs = 48000.0
    print("=== 1. Multi-tone masking test on ch2 (same total RMS = -30 dBFS, N_tones = 1, 2, 4, 8, 16, 32 across 3200..9500 Hz) ===")
    Ns = 16384
    ov_vdef = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0), ("LSM", 1058838, 36.0)]
    rms_tgt = 10.0 ** (-30.0 / 20.0)  # -30 dBFS total RMS!
    for nt in (1, 2, 4, 8, 16, 32, 64):
        freqs = [3200.0 + (k + 0.5) * (6300.0 / nt) for k in range(nt)]
        amp_each = rms_tgt * math.sqrt(2.0 / nt)
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            s2 = 0.0
            for idx, f in enumerate(freqs):
                # deterministic spread phases so crest factor stays ~3
                s2 += amp_each * math.sin(2*math.pi*f*i/fs + idx * idx * 0.7)
            x[i*4 + 2] = s2
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vdef)
        re = sum(r[i*4]*math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000))*2/4000
        im = sum(r[i*4]*math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000))*2/4000
        print(f"  N_tones={nt:2d} (total RMS=-30dBFS): ch0_521_out={math.hypot(re,im):.6f}")

    print("\n=== 2. Check 4 kHz AM-modulated sine (envelope modulation / crest factor!) vs unmodulated 4 kHz sine @ -20 dBFS ===")
    for label, fn in [
        ("pure 4kHz @ -20dBFS", lambda i: 0.1*math.sqrt(2)*math.sin(2*math.pi*4000*i/fs)),
        ("4kHz + 6kHz @ -20dBFS", lambda i: 0.1*(math.sin(2*math.pi*4000*i/fs)+math.sin(2*math.pi*6000*i/fs))),
        ("4kHz AM 20Hz @ -20dBFS", lambda i: 0.1*math.sqrt(2)*(0.5+0.5*math.sin(2*math.pi*20*i/fs))*math.sin(2*math.pi*4000*i/fs)),
        ("4kHz 50% duty burst @ -20dBFS", lambda i: (0.2*math.sin(2*math.pi*4000*i/fs)) if ((i//512)%2==0) else 0.0),
        ("4kHz + 4.1kHz @ -20dBFS", lambda i: 0.1*(math.sin(2*math.pi*4000*i/fs)+math.sin(2*math.pi*4100*i/fs))),
        ("4kHz + 4.5kHz @ -20dBFS", lambda i: 0.1*(math.sin(2*math.pi*4000*i/fs)+math.sin(2*math.pi*4500*i/fs))),
        ("4kHz + 5kHz + 7kHz @ -20dBFS", lambda i: 0.0816*(math.sin(2*math.pi*4000*i/fs)+math.sin(2*math.pi*5000*i/fs)+math.sin(2*math.pi*7000*i/fs))),
        ("3.5..9.5kHz 10 tones @ -40dBFS", lambda i: 0.01*math.sqrt(0.2)*sum(math.sin(2*math.pi*(3500+600*k)*i/fs + k*k) for k in range(10))),
    ]:
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + 2] = fn(i)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vdef)
        re = sum(r[i*4]*math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000))*2/4000
        im = sum(r[i*4]*math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000))*2/4000
        print(f"  {label:34s}: ch0_521_out={math.hypot(re,im):.6f}")

    print("\n=== 3. Mystery B: system_sounds blk 22 with MaxVelAtt = 6, 11, 20, 36 dB (Default vs IgnoreLow=0) ===")
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")[:8192*4]
    poff_sys = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    for ig_lo in (1.0, 0.0):
        print(f"  --- IgnoreLow = {int(ig_lo)} ---")
        for att in (6.0, 11.0, 20.0, 36.0):
            ov = [("LSM", 1058839, ig_lo), ("LSM", 1058838, att)]
            r = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
            g17 = 20*math.log10(math.sqrt(sum(r[i*4]**2 for i in range(17*256,18*256))/256)/math.sqrt(sum(poff_sys[i*4]**2 for i in range(17*256,18*256))/256))
            g22 = 20*math.log10(math.sqrt(sum(r[i*4]**2 for i in range(22*256,23*256))/256)/math.sqrt(sum(poff_sys[i*4]**2 for i in range(22*256,23*256))/256))
            print(f"    MaxAtt={att:4.1f} dB: blk 17 = {g17:+6.2f} dB, blk 22 = {g22:+6.2f} dB")

if __name__ == "__main__":
    main()
