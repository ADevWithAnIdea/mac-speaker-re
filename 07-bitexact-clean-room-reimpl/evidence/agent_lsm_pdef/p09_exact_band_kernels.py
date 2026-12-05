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

def dtft(ker, M, f, fs=48000.0):
    s = ker[0]
    for lag in range(1, M + 1):
        s += 2.0 * ker[lag] * math.cos(2.0 * math.pi * f * lag / fs)
    return s

def main():
    N = 8192
    chord = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        chord[i*4] = 0.25 * (
            math.sin(2*math.pi*400*i/48000) +
            math.sin(2*math.pi*600*i/48000) +
            math.sin(2*math.pi*900*i/48000)
        )
    base_ov = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0), # CompRes=0
        ("LSM", 1058825, 0.0001),
        ("LSM", 1058838, 6.0205999), # g = 0.5
        ("LSM", 1058839, 1.0), # IgnoreLow=1
        ("LSM", 1058840, 1.0), # IgnoreHigh=1
    ]

    print("=== 1. Check 150 Hz grid (320-pt DFT) and 187.5 Hz grid (256-pt DFT) and 93.75 Hz grid (512-pt DFT) ===")
    h, _ = get_ir(chord, 4096, 0.05, base_ov, bs=512)
    ker = [((1.0 if lag == 0 else 0.0) - 0.5*(h[4448+lag] + h[4448-lag])) / 0.5 for lag in range(165)]

    for Nfft in (256, 320, 512):
        print(f"\n  --- DFT at N={Nfft} (df={48000/Nfft:.2f} Hz) ---")
        for k in range(20):
            f = k * 48000.0 / Nfft
            val = dtft(ker, 160, f)
            print(f"    k={k:2d} ({f:7.2f} Hz): H={val:+.7f}")

    print("\n=== 2. Sweep BandCenter0 (keeping BandCenter1=400) to see if H changes continuously or snaps to bins! ===")
    for bc0 in (80.0, 120.0, 160.0, 200.0, 240.0, 280.0, 320.0):
        ov = base_ov + [("LSM", 1058833, bc0)]
        hi, _ = get_ir(chord, 4096, 0.05, ov, bs=512)
        ki = [((1.0 if lag == 0 else 0.0) - 0.5*(hi[4448+lag] + hi[4448-lag])) / 0.5 for lag in range(165)]
        vals = [dtft(ki, 160, f) for f in (100, 150, 200, 250, 300, 350, 400)]
        print(f"  BC0={bc0:5.1f} (mid={(bc0+400)/2:5.1f}): k[0]={ki[0]:.6f} | H(100..400)=[" + ", ".join(f"{v:+.4f}" for v in vals) + "]")

    print("\n=== 3. Sweep BandCenter1 (keeping BandCenter0=160) ===")
    for bc1 in (300.0, 350.0, 400.0, 450.0, 500.0):
        ov = base_ov + [("LSM", 1058834, bc1)]
        hi, _ = get_ir(chord, 4096, 0.05, ov, bs=512)
        ki = [((1.0 if lag == 0 else 0.0) - 0.5*(hi[4448+lag] + hi[4448-lag])) / 0.5 for lag in range(165)]
        vals = [dtft(ki, 160, f) for f in (150, 200, 250, 300, 350, 400, 450, 500)]
        print(f"  BC1={bc1:5.1f} (mid={(160+bc1)/2:5.1f}): k[0]={ki[0]:.6f} | H(150..500)=[" + ", ".join(f"{v:+.4f}" for v in vals) + "]")

    print("\n=== 4. Check FIR length M vs Latency, AttackTime, SpeakerResponseLookAhead, FilterbankLatency ===")
    for name, ov_extra in [
        ("default (Lat=7.333, Att=3.333, LA=0.667, FB=2.0)", []),
        ("Lat=10.0 ms (480)", [("LSM", 1048576, 10.0)]),
        ("Att=1.0 ms (48)", [("LSM", 1048593, 1.0)]),
        ("Att=2.0 ms (96)", [("LSM", 1048593, 2.0)]),
        ("Att=4.0 ms (192)", [("LSM", 1048593, 4.0)]),
        ("LA=0.0 ms (0)", [("LSM", 1048592, 0.0)]),
        ("LA=1.3333 ms (64)", [("LSM", 1048592, 1.3333333)]),
        ("FB=1.0 ms (48)", [("LSM", 1048597, 1.0)]),
        ("FB=4.0 ms (192)", [("LSM", 1048597, 4.0)]),
    ]:
        ov = base_ov + ov_extra
        hi, _ = get_ir(chord, 4096, 0.05, ov, bs=512)
        # Find peak index!
        pk = max(range(4096, 5000), key=lambda i: abs(hi[i]))
        ki = [((1.0 if lag == 0 else 0.0) - 0.5*(hi[pk+lag] + hi[pk-lag])) / 0.5 for lag in range(320)]
        nz_k = [lag for lag in range(320) if abs(ki[lag]) > 1e-5]
        print(f"  {name:50s}: pk_delay={pk-4096:3d}, max_lag={max(nz_k):3d}, k[0]={ki[0]:.6f}")

if __name__ == "__main__":
    main()
