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
    # 1) Hard-saturated bands 1,2,3 (g=[1, 0.5, 0.5, 0.5, 1]) -> d[lag] = (delta[lag] - h[lag]) / 0.5 = H1 + H2 + H3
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
        ("LSM", 1058838, 6.0205999), # g = 0.5
        ("LSM", 1058839, 1.0), # IgnoreLow=1
        ("LSM", 1058840, 1.0), # IgnoreHigh=1
    ]
    h, _ = get_ir(chord, 4096, 0.05, ov_sat, bs=512)
    # Extract symmetric kernel k[lag] = ((1 if lag==0 else 0) - h[4448+lag]) / 0.5 for lag = 0..160
    # Average +lag and -lag for even cleaner precision
    ker = [((1.0 if lag == 0 else 0.0) - 0.5*(h[4448+lag] + h[4448-lag])) / 0.5 for lag in range(165)]
    print("=== 1. Extracted (H1+H2+H3) symmetric kernel k[lag] for lag=0..164 ===")
    # Check ratio of k[lag] to ideal bandpass sinc!
    # Band 0->1 crossover = (160+400)/2 = 280 Hz; Band 3->4 crossover = (900+2000)/2 = 1450 Hz!
    f1, f2 = 280.0, 1450.0
    fs = 48000.0
    print("  lag     k[lag]          ideal_bp(280..1450)   ratio=w[lag]   hann(320)    hamming(320)  blackman(320)")
    for lag in (0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 145, 150, 155, 158, 159, 160, 161):
        if lag == 0:
            bp = 2.0 * (f2 - f1) / fs
        else:
            bp = (math.sin(2*math.pi*f2*lag/fs) - math.sin(2*math.pi*f1*lag/fs)) / (math.pi * lag)
        ratio = ker[lag] / bp if abs(bp) > 1e-4 else float('nan')
        # Standard windows of half-length M=160 (total N=321, n = lag+160)
        x = lag / 160.0
        w_hann = 0.5 * (1.0 + math.cos(math.pi * x)) if lag <= 160 else 0.0
        w_hamm = 0.54 + 0.46 * math.cos(math.pi * x) if lag <= 160 else 0.0
        w_blkm = 0.42 + 0.5 * math.cos(math.pi * x) + 0.08 * math.cos(2*math.pi * x) if lag <= 160 else 0.0
        print(f"  {lag:3d}  {ker[lag]:+.10f}  {bp:+.10f}  {ratio:+10.6f}  {w_hann:10.6f}  {w_hamm:10.6f}  {w_blkm:10.6f}")

    # 2) Compute dense frequency response of ker[0..160] to find EXACT crossover frequencies & transition width!
    print("\n=== 2. Dense DTFT of ker[-160..+160] around 280 Hz and 1450 Hz ===")
    def dtft(f):
        s = ker[0]
        for lag in range(1, 161):
            s += 2.0 * ker[lag] * math.cos(2.0 * math.pi * f * lag / fs)
        return s
    for f in [0, 50, 100, 160, 200, 240, 260, 280, 300, 320, 360, 400, 600, 900, 1200, 1350, 1400, 1450, 1500, 1550, 1700, 2000, 3000, 5000]:
        print(f"  f={f:5d} Hz: H={dtft(f):+.7f}")

    # 3) Test changing BandCenter0..4 to see how ker changes!
    # E.g. set BandCenter0=100, BandCenter1=500 -> midpoint=300; BandCenter3=1000, BandCenter4=3000 -> midpoint=2000!
    print("\n=== 3. Perturb BandCenter0,1,3,4 -> (100, 500, 750, 1000, 3000) (midpoints 300 & 2000 Hz) ===")
    ov_bc = ov_sat + [
        ("LSM", 1058833, 100.0),
        ("LSM", 1058834, 500.0),
        ("LSM", 1058835, 750.0),
        ("LSM", 1058836, 1000.0),
        ("LSM", 1058837, 3000.0),
    ]
    h_bc, _ = get_ir(chord, 4096, 0.05, ov_bc, bs=512)
    ker_bc = [((1.0 if lag == 0 else 0.0) - 0.5*(h_bc[4448+lag] + h_bc[4448-lag])) / 0.5 for lag in range(165)]
    def dtft_bc(f):
        return ker_bc[0] + sum(2.0 * ker_bc[lag] * math.cos(2.0 * math.pi * f * lag / fs) for lag in range(1, 161))
    print(f"  k_bc[0]={ker_bc[0]:+.8f} (2*(2000-300)/48000 = {2*(2000-300)/48000:+.8f})")
    for f in [0, 100, 200, 250, 300, 350, 500, 1000, 1500, 1900, 2000, 2100, 2500, 3000]:
        print(f"  f={f:5d} Hz: H_bc={dtft_bc(f):+.7f}")

    # 4) Also check if AttackTime (pid 1048593, default=3.333333 ms = 160 samp) changes the FIR half-length 160!!
    print("\n=== 4. Test AttackTime (default 3.3333 ms = 160) & Latency (default 7.3333 ms = 352) ===")
    for att_ms in (2.0, 3.3333333, 5.0):
        ov_a = ov_sat + [("LSM", 1048593, att_ms)]
        ha, _ = get_ir(chord, 4096, 0.05, ov_a, bs=512)
        ka = [((1.0 if lag == 0 else 0.0) - 0.5*(ha[4448+lag] + ha[4448-lag])) / 0.5 for lag in range(256)]
        nz_k = [lag for lag in range(256) if abs(ka[lag]) > 1e-5]
        print(f"  AttackTime={att_ms:.4f} ms: max nonzero lag={max(nz_k)}, k[0]={ka[0]:.6f}, k[100]={ka[100]:+.6f}, k[150]={ka[150]:+.6f}")

if __name__ == "__main__":
    main()
