import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    N = 16384
    fs = 48000.0
    # Saturated chord + small broadband perturbation in [6000..12000] (still deeply saturated!)
    chord = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        s = 0.25 * (
            math.sin(2*math.pi*400*i/fs) +
            math.sin(2*math.pi*600*i/fs) +
            math.sin(2*math.pi*900*i/fs)
        )
        # Add small deterministic broadband signal (multisine across 50..10000 Hz)
        if 4096 <= i < 12288:
            s += 0.002 * (math.sin(2*math.pi*123*i/fs) + math.sin(2*math.pi*317*i/fs) +
                          math.sin(2*math.pi*1337*i/fs) + math.sin(2*math.pi*3456*i/fs))
        chord[i*4] = s

    # FastReleaseTime = 1 ms so initial overshoot settles completely before frame 4096!
    ov_sat = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048577, 1.0), # FastReleaseTime = 1 ms
        ("LSM", 1058825, 0.0001),
        ("LSM", 1058838, 6.0205999), # g = 0.50000000 exact!
        ("LSM", 1058839, 1.0),
        ("LSM", 1058840, 1.0),
    ]
    ref512 = oracle.run_box("LSM", chord, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_sat)
    ref128 = oracle.run_box("LSM", chord, in_ch=4, mvsc=1.0, block_size=128, protection="default", pilot="off", overrides=ov_sat)
    ref32  = oracle.run_box("LSM", chord, in_ch=4, mvsc=1.0, block_size=32,  protection="default", pilot="off", overrides=ov_sat)

    print("=== 1. Compare bs=32, 128, 512 in settled region [6000..12000] ===")
    for name, r in [("bs=128 vs 512", ref128), ("bs=32 vs 512", ref32)]:
        a = array.array("f", [ref512[i*4] for i in range(6000, 12000)])
        b = array.array("f", [r[i*4] for i in range(6000, 12000)])
        print(" ", oracle.fmt_cmp(name, oracle.compare_f32(a, b)))

    print("\n=== 2. Compare DIRECT 320-tap unwindowed IDFT FIR against oracle (bs=512) in [6000..12000] ===")
    # Build exact 320-pt spectrum G[k] for g = [1.0, g_sat, g_sat, g_sat, 1.0]
    g_sat = 10.0 ** (-6.0205999 / 20.0)
    Nfb = 320
    G = [1.0] * (Nfb // 2 + 1)
    # k0=1, k1=3, k2=4, k3=6, k4=13
    G[2] = 1.0 - (1.0 - g_sat) * 0.5 * (1.0 - math.cos(math.pi * 1 / 2))
    for k in range(3, 7):
        G[k] = g_sat
    for m in range(1, 7):
        G[6 + m] = 1.0 - (1.0 - g_sat) * 0.5 * (1.0 + math.cos(math.pi * m / 7))

    # 320-pt symmetric IDFT: h_sym[lag] for lag = -160 .. +159 (or -159 .. +160)
    h_tap = []
    for lag in range(-160, 161):
        s = G[0] + G[160] * math.cos(math.pi * lag)
        for k in range(1, 160):
            s += 2.0 * G[k] * math.cos(2.0 * math.pi * k * lag / Nfb)
        h_tap.append(s / Nfb)

    # Check both 319-tap [-159..+159], 320-tap [-160..+159], 321-tap [-160..+160] (with h[-160]=h[+160]=half!)
    x0 = [chord[i*4] for i in range(N)]
    ref_seg = array.array("f", [ref512[i*4] for i in range(6000, 12000)])

    for label, lo, hi, half_end in [
        ("319-tap [-159..+159]", -159, 159, False),
        ("320-tap [-160..+159]", -160, 159, False),
        ("320-tap [-159..+160]", -159, 160, False),
        ("321-tap [-160..+160] (half ends)", -160, 160, True),
    ]:
        pred = array.array("f", [0.0] * 6000)
        for idx, n in enumerate(range(6000, 12000)):
            t_in = n - 352
            acc = 0.0
            for lag in range(lo, hi + 1):
                c = h_tap[lag + 160]
                if half_end and (lag == -160 or lag == 160):
                    c *= 0.5
                acc += c * x0[t_in - lag]
            pred[idx] = acc
        print(" ", oracle.fmt_cmp(label, oracle.compare_f32(ref_seg, pred)))

    print("\n=== 3. Check residual (oracle - direct_319tap) spectrum & time structure ===")
    pred319 = [0.0] * 6000
    for idx, n in enumerate(range(6000, 12000)):
        t_in = n - 352
        acc = 0.0
        for lag in range(-159, 160):
            acc += h_tap[lag + 160] * x0[t_in - lag]
        pred319[idx] = acc
    res = [ref_seg[i] - pred319[i] for i in range(6000)]
    print(f"  max|res| = {max(abs(v) for v in res):.3e}, rms(res) = {math.sqrt(sum(v*v for v in res)/len(res)):.3e}")
    # Check if residual has any specific frequency!
    for f in (123, 317, 400, 600, 900, 1337, 3456):
        re = sum(res[i] * math.cos(2*math.pi*f*i/fs) for i in range(6000)) * 2 / 6000
        im = sum(res[i] * math.sin(2*math.pi*f*i/fs) for i in range(6000)) * 2 / 6000
        print(f"  res @ {f:4d} Hz: amp={math.hypot(re, im):.3e}")

if __name__ == "__main__":
    main()
