import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def get_ir(base_sig, t0, eps, ov, bs=512):
    N = len(base_sig) // 4
    r0 = oracle.run_box("LSM", base_sig, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov)
    sig1 = array.array("f", base_sig)
    sig1[t0 * 4] += eps
    r1 = oracle.run_box("LSM", sig1, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov)
    h = [(r1[i*4] - r0[i*4]) / eps for i in range(N)]
    return h, r0

def main():
    N = 8192
    tone = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        tone[i*4] = 0.8 * math.sin(2*math.pi*521*i/48000)

    ov_vel = [
        ("LSM", 1048580, 0.0), # Peak=0
        ("LSM", 1048581, 0.0), # Disp=0
        ("LSM", 1048582, 1.0), # Vel=1
        ("LSM", 1048583, 0.0), # Pwr=0
        ("LSM", 1048584, 0.0), # Temp=0
        ("LSM", 1048587, 0.0), # CompRes=0
        ("LSM", 1058838, 6.0205999), # ch0 MaxVelocityAttenuation = 6.0206 dB (g=0.5)
    ]

    print("=== 1. Exact block overlap & window scan p in [-160 .. +256] (eps=0.01) ===")
    # Also check with tiny eps vs 0.01 to confirm linearity (no gain change)
    h_a, _ = get_ir(tone, 4096, 0.01, ov_vel)
    h_b, _ = get_ir(tone, 4096, 0.005, ov_vel)
    lin_err = max(abs(a - b) for a, b in zip(h_a, h_b))
    print(f"  Linearity check (eps=0.01 vs 0.005): max_diff={lin_err:.3e}")

    # Now scan p around -160 .. +256
    for p in (-160, -129, -128, -127, -64, -1, 0, 1, 64, 127, 128, 129, 192, 255, 256):
        t0 = 4096 + p
        h, _ = get_ir(tone, t0, 0.01, ov_vel)
        nz = [i for i in range(N) if abs(h[i]) > 1e-6]
        # Measure energy in [4032..4287] (block 15 only), [4288..4543] (block 15+16), [4544..4799] (block 16+17), [4800..5055] (block 17 only)
        e_pre = max(abs(h[i]) for i in range(4032, 4288))
        e_mid1 = max(abs(h[i]) for i in range(4288, 4544))
        e_mid2 = max(abs(h[i]) for i in range(4544, 4800))
        e_post = max(abs(h[i]) for i in range(4800, 5056))
        print(f"  p={p:+4d} (t0={t0}, pk={t0+352}): span=[{nz[0]}..{nz[-1]}] (len={nz[-1]-nz[0]+1:3d}) | max in [4032..4287]={e_pre:.4f} [4288..4543]={e_mid1:.4f} [4544..4799]={e_mid2:.4f} [4800..5055]={e_post:.4f}")

    print("\n=== 2. Check exact symmetry and length of h(t0=4096) with eps=0.01 ===")
    # Peak is at 4448. Check h[4448 + k] for k = -160..+351
    print(f"  h[4448] = {h_a[4448]:.8f}")
    # Check symmetry around 4448 for k=1..160!
    sym_max = max(abs(h_a[4448+k] - h_a[4448-k]) for k in range(1, 161))
    print(f"  Symmetry max|h[+k]-h[-k]| for k=1..160: {sym_max:.3e}")
    # Check magnitude of h for lag > 160!
    tail_max = max(abs(h_a[4448+k]) for k in range(161, 352))
    print(f"  Tail max|h[+k]| for k=161..351: {tail_max:.3e}")
    # Print where |h| drops below 1e-4, 1e-5, 1e-6 on both sides of 4448
    for thresh in (1e-3, 1e-4, 1e-5, 1e-6):
        lo = min(k for k in range(-160, 352) if abs(h_a[4448+k]) > thresh)
        hi = max(k for k in range(-160, 352) if abs(h_a[4448+k]) > thresh)
        print(f"  |h| > {thresh:.0e}: lags [{lo:+4d} .. {hi:+4d}]")

    print("\n=== 3. Check FFT of h_a[4288:4799+1] (512 pts, circularly shifted by 160) ===")
    seg = h_a[4288:4288+512]
    seg_z = seg[160:] + seg[:160]
    for k in range(25):
        re = sum(seg_z[n] * math.cos(2*math.pi*k*n/512) for n in range(512))
        im = -sum(seg_z[n] * math.sin(2*math.pi*k*n/512) for n in range(512))
        print(f"  k={k:2d} ({k*48000/512:7.2f} Hz): Re={re:+.8f}  Im={im:+.8f}")

    # Check circular shift of p=0 vs p=16 vs p=64 vs p=127 INSIDE [4288..4799]!
    print("\n=== 4. Is p=0..127 an EXACT circular convolution inside [4288..4799]?! ===")
    for p in (1, 16, 64, 127):
        hp, _ = get_ir(tone, 4096 + p, 0.01, ov_vel)
        segp = hp[4288:4288+512]
        # Circularly shift segp back by p!
        segp_unshifted = segp[p:] + segp[:p]
        circ_err = max(abs(a - b) for a, b in zip(seg, segp_unshifted))
        # Also linear shift error (zero-padded)
        lin_shift_err = max(abs(hp[4096+p+352+k] - h_a[4096+352+k]) for k in range(-160, 161))
        print(f"  p={p:3d}: circular_shift_err(mod 512)={circ_err:.3e}, linear_shift_err([-160..160])={lin_shift_err:.3e}")

if __name__ == "__main__":
    main()
