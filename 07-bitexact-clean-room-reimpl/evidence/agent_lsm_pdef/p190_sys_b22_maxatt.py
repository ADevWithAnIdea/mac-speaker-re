import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
cap_path = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
x = oracle.read_f32(cap_path)
chs = oracle.deinterleave(x, 4)
N = 32 * 256
z = array.array("f", [0.0] * N)
x_sub = oracle.interleave([chs[0][:N], z, z, z])  # ONLY ch0!
ovs_base = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)]
unlim = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off"), 4)[0]

print("=== Sweep MaxVelAtten on system_sounds_v100 ch0 ONLY (b18..b26) ===")
for mva in (6.0, 8.0, 10.0, 11.0, 12.0, 14.0, 16.0, 20.0, 30.0):
    r = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                                           overrides=ovs_base + [("LSM", 1034*1024+22, mva)]), 4)[0]
    row = []
    for b in range(18, 26):
        s0 = b * 256
        ru = math.sqrt(sum(unlim[i]**2 for i in range(s0, s0+256))/256)
        rr = math.sqrt(sum(r[i]**2 for i in range(s0, s0+256))/256)
        row.append(f"b{b}:{rr/ru:.4f}")
    print(f"MaxAtt={mva:4.1f} (gmin={10**(-mva/20):.4f}): " + " ".join(row))

print("\n=== Check sample-by-sample waveform ratio r[n]/u[n] in b19..b23 for MaxAtt=11 dB! ===")
r11 = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                                         overrides=ovs_base + [("LSM", 1034*1024+22, 11.0)]), 4)[0]
for b in range(19, 24):
    s0 = b * 256
    # Check 375 Hz and 562.5 Hz and 750 Hz and 187.5 Hz magnitudes
    mags = []
    for k in (1, 2, 3, 4, 5):
        def mag(sig):
            re = sum(sig[s0+n]*math.cos(2*math.pi*k*n/256) for n in range(256))
            im = sum(sig[s0+n]*math.sin(2*math.pi*k*n/256) for n in range(256))
            return math.hypot(re, im) * 2 / 256
        mu = mag(unlim); mr = mag(r11)
        mags.append(f"{int(k*187.5)}Hz:u={mu:.3f},g={mr/(mu+1e-9):.3f}")
    print(f"  b{b}: " + "  ".join(mags))
