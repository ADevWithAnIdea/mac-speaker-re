import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def get_ir(base_sig, t0, eps, ov, bs=512, ch=0):
    N = len(base_sig) // 4
    r0 = oracle.run_box("LSM", base_sig, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov)
    sig1 = array.array("f", base_sig)
    sig1[t0 * 4 + ch] += eps
    r1 = oracle.run_box("LSM", sig1, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov)
    h = [(r1[i*4 + ch] - r0[i*4 + ch]) / eps for i in range(N)]
    return h, r0

def main():
    N = 8192
    # 3-tone chord at 400, 600, 900 Hz, 0.25 each, with VelocityLimit0=0.0001 -> >60 dB into hard saturation!
    chord = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        chord[i*4] = 0.25 * (
            math.sin(2*math.pi*400*i/48000) +
            math.sin(2*math.pi*600*i/48000) +
            math.sin(2*math.pi*900*i/48000)
        )

    ov_sat = [
        ("LSM", 1048580, 0.0), # Peak=0
        ("LSM", 1048581, 0.0), # Disp=0
        ("LSM", 1048582, 1.0), # Vel=1
        ("LSM", 1048583, 0.0), # Pwr=0
        ("LSM", 1048584, 0.0), # Temp=0
        ("LSM", 1048587, 0.0), # CompRes=0
        ("LSM", 1058825, 0.0001),    # ch0 VelocityLimit0 = 0.0001 m/s
        ("LSM", 1058838, 6.0205999), # ch0 MaxVelocityAttenuation = 6.0206 dB (g=0.5 exact!)
        ("LSM", 1058839, 1.0), # IgnoreLow=1 (g0=1.0)
        ("LSM", 1058840, 1.0), # IgnoreHigh=1 (g4=1.0)
    ]

    print("=== 1. Linearity check of hard-saturated 3-band IR (eps=0.05 vs 0.025) ===")
    ha, _ = get_ir(chord, 4096, 0.05, ov_sat, bs=512)
    hb, _ = get_ir(chord, 4096, 0.025, ov_sat, bs=512)
    print(f"  max|h(0.05) - h(0.025)| = {max(abs(a-b) for a,b in zip(ha,hb)):.3e}")

    print("\n=== 2. Exact shift scan p in [0..256] for bs=512 and bs=128 ===")
    for bs in (512, 128):
        print(f"--- bs = {bs} ---")
        h0 = None
        for p in (0, 1, 15, 16, 17, 32, 64, 96, 127, 128, 129, 192, 255, 256):
            t0 = 4096 + p
            h, _ = get_ir(chord, t0, 0.05, ov_sat, bs=bs)
            if h0 is None:
                h0 = h
            nz = [i for i in range(N) if abs(h[i]) > 1e-6]
            # shift-invariance vs p=0
            diff = max(abs(h[t0+352+k] - h0[4096+352+k]) for k in range(-256, 257))
            print(f"  p={p:3d} (t0={t0}, pk={t0+352}): abs=[{nz[0]}..{nz[-1]}] (len={nz[-1]-nz[0]+1:3d}), rel=[{nz[0]-t0-352:+4d}..{nz[-1]-t0-352:+4d}], diff_vs_p0={diff:.3e}")

    print("\n=== 3. Exact symmetry & nonzero tap count of ha (t0=4096, peak=4448) ===")
    nz_exact = [i - 4448 for i in range(N) if abs(ha[i]) > 1e-7]
    print(f"  Exact nonzero lags (>1e-7): [{nz_exact[0]:+d} .. {nz_exact[-1]:+d}], count={len(nz_exact)}")
    sym_err = max(abs(ha[4448+k] - ha[4448-k]) for k in range(1, 200))
    print(f"  Exact symmetry max|h[+k]-h[-k]| for k=1..199: {sym_err:.3e}")
    for lag in (-161, -160, -159, -129, -128, -127, -97, -96, -95, -94, -10, -2, -1, 0, 1, 2, 10, 94, 95, 96, 97, 127, 128, 129, 159, 160, 161):
        print(f"    lag={lag:+4d}: {ha[4448+lag]:+.9f}")

    print("\n=== 4. Check exact IR of TempOnly (saturated at -6.02 dB) ===")
    # Drive ch2 tweeter 4kHz @ 1.0 for 20000 samples (saturates MaxTemperatureAttenuation=6.0206 dB quickly!)
    Nt = 24576
    t4k = array.array("f", [0.0] * (Nt * 4))
    for i in range(Nt):
        t4k[i*4 + 2] = 1.0 * math.sin(2*math.pi*4000*i/48000)
    ov_tmp = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 1.0), # Temp=1
        ("LSM", 1048587, 0.0),
        ("LSM", 1060889, 6.0205999), # ch2 MaxTemperatureAttenuation = 6.0206 dB
        ("LSM", 1060868, 55.0),      # ch2 TemperatureSoftLimit = 55 C
        ("LSM", 1060867, 60.0),      # ch2 TemperatureHardLimit = 60 C
    ]
    ht, rt = get_ir(t4k, 16384, 0.05, ov_tmp, bs=512, ch=2)
    nz_t = [(i - 16384 - 352, ht[i]) for i in range(Nt) if abs(ht[i]) > 1e-5]
    print(f"  TempOnly saturated amp at 16000..16200: {max(abs(rt[i*4+2]) for i in range(16000, 16200)):.6f}")
    print(f"  TempOnly IR (>1e-5) count={len(nz_t)}, first 5={nz_t[:5]}, last 5={nz_t[-5:]}")

    print("\n=== 5. Check exact IR of PeakOnly (saturated? Wait: PeakOnly has NO MaxAtten, test with 5-band VelOnly ALL bands saturated!) ===")
    ov_all5 = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0),
        ("LSM", 1058825, 0.00005),   # VelocityLimit0 = 0.00005 m/s
        ("LSM", 1058838, 6.0205999), # MaxVelocityAttenuation = 6.0206 dB
        ("LSM", 1058839, 0.0), # IgnoreLow=0
        ("LSM", 1058840, 0.0), # IgnoreHigh=0
    ]
    chord5 = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        chord5[i*4] = 0.2 * (
            math.sin(2*math.pi*120*i/48000) +
            math.sin(2*math.pi*400*i/48000) +
            math.sin(2*math.pi*600*i/48000) +
            math.sin(2*math.pi*900*i/48000) +
            math.sin(2*math.pi*3000*i/48000)
        )
    h5, _ = get_ir(chord5, 4096, 0.05, ov_all5, bs=512)
    nz5 = [(i - 4448, h5[i]) for i in range(N) if abs(h5[i]) > 1e-5]
    print(f"  ALL 5 bands saturated IR (>1e-5) count={len(nz5)}, entries={nz5[:10]}")

if __name__ == "__main__":
    main()
