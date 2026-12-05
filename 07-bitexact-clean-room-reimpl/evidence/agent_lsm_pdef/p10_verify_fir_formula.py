import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    N = 8192
    chord = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        chord[i*4] = 0.25 * (
            math.sin(2*math.pi*400*i/48000) +
            math.sin(2*math.pi*600*i/48000) +
            math.sin(2*math.pi*900*i/48000)
        )
    ov_sat = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0), # CompRes=0
        ("LSM", 1058825, 0.0001),
        ("LSM", 1058838, 6.0205999), # MaxVelAtt = 6.0206 dB
        ("LSM", 1058839, 1.0),
        ("LSM", 1058840, 1.0),
    ]
    r0 = oracle.run_box("LSM", chord, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_sat)
    sig1 = array.array("f", chord)
    sig1[4096 * 4] += 0.05
    r1 = oracle.run_box("LSM", sig1, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_sat)
    h = [(r1[i*4] - r0[i*4]) / 0.05 for i in range(N)]
    ker = [((1.0 if lag == 0 else 0.0) - 0.5*(h[4448+lag] + h[4448-lag])) / 0.5 for lag in range(161)]

    # Measure exact actual attenuation g_actual from the 600 Hz steady-state tone!
    # Or from DC/600Hz DTFT of ker:
    scale = sum(ker[lag] * (1.0 if lag == 0 else 2.0 * math.cos(2*math.pi*600*lag/48000)) for lag in range(161))
    print(f"Measured scale = (1 - g_actual)/0.5 = {scale:.8f} -> g_actual = {1.0 - 0.5*scale:.8f} ({20*math.log10(1.0-0.5*scale):.6f} dB)")

    # Construct exact 320-pt spectrum W = W1 + W2 + W3
    # k0=1, k1=3, k2=4, k3=6, k4=13
    Nfb = 320
    G = [0.0] * (Nfb // 2 + 1)
    G[2] = 0.5 * (1.0 - math.cos(math.pi * 1 / 2))
    for k in range(3, 7):
        G[k] = 1.0
    for m in range(1, 7):
        G[6 + m] = 0.5 * (1.0 + math.cos(math.pi * m / 7))

    # Pure unwindowed 320-pt IDFT:
    h_unwin = []
    for lag in range(161):
        s = G[0] + G[160] * math.cos(math.pi * lag)
        for k in range(1, 160):
            s += 2.0 * G[k] * math.cos(2.0 * math.pi * k * lag / Nfb)
        h_unwin.append(s / Nfb)

    # Compare ker[lag] / scale vs h_unwin[lag] and vs h_unwin[lag] * window!
    print("\nlag    ker/scale        h_unwin          diff_unwin       ratio(ker/scale / h_unwin)   hann(320)")
    max_err_unwin = 0.0
    max_err_hann = 0.0
    for lag in range(161):
        ks = ker[lag] / scale
        hu = h_unwin[lag]
        w_hann = 0.5 * (1.0 + math.cos(math.pi * lag / 160.0))
        max_err_unwin = max(max_err_unwin, abs(ks - hu))
        max_err_hann = max(max_err_hann, abs(ks - hu * w_hann))
        if lag in (0, 1, 2, 5, 10, 20, 40, 60, 80, 100, 120, 140, 150, 155, 158, 159, 160):
            r = ks / hu if abs(hu) > 1e-6 else float('nan')
            print(f"{lag:3d}  {ks:+.10f}  {hu:+.10f}  {ks-hu:+.3e}  {r:+12.6f}                 {w_hann:.6f}")
    print(f"\nMAX ERROR (pure unwindowed 320-pt IDFT): {max_err_unwin:.3e}")
    print(f"MAX ERROR (Hann-windowed 320-pt IDFT)  : {max_err_hann:.3e}")

    # Check if there is a 256-pt or 512-pt IDFT or Hann window on a DIFFERENT length!
    # Wait: what is ratio at lag=100, 120, 140, 150, 155, 158, 159?!
    # Let's also check 321-pt IDFT!
    h_321 = []
    for lag in range(161):
        s = G[0]
        for k in range(1, 161):
            s += 2.0 * G[k] * math.cos(2.0 * math.pi * k * lag / 321.0)
        h_321.append(s / 321.0)
    print(f"MAX ERROR (pure unwindowed 321-pt IDFT): {max(abs(ker[l]/scale - h_321[l]) for l in range(161)):.3e}")

if __name__ == "__main__":
    main()
