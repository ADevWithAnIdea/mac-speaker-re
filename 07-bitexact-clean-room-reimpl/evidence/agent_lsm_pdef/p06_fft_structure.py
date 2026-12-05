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
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0), # CompRes=0
        ("LSM", 1058838, 6.0205999), # MaxVelAtt = 6.0206 dB
    ]

    print("=== 1. Check exact IR support for bs=128 vs bs=256 ===")
    for bs in (128, 256):
        print(f"--- bs = {bs} ---")
        for p in (0, 64, 127, 128, 192, 255, 256):
            t0 = 4096 + p
            h, _ = get_ir(tone, t0, 0.01, ov_vel, bs=bs)
            nz = [i for i in range(N) if abs(h[i]) > 1e-6]
            print(f"  p={p:3d} (t0={t0}, pk={t0+352}): abs_span=[{nz[0]}..{nz[-1]}] (len={nz[-1]-nz[0]+1:3d})")

    print("\n=== 2. Check exact values of h(t0=4224, p=128) in [4800..5055] ===")
    h128, _ = get_ir(tone, 4096+128, 0.01, ov_vel, bs=512)
    h127, _ = get_ir(tone, 4096+127, 0.01, ov_vel, bs=512)
    nz_post_128 = [(i, h128[i]) for i in range(4800, 5056) if abs(h128[i]) > 1e-6]
    nz_post_127 = [(i, h127[i]) for i in range(4800, 5056) if abs(h127[i]) > 1e-6]
    print(f"  p=127 non-zero in [4800..5055]: count={len(nz_post_127)}")
    print(f"  p=128 non-zero in [4800..5055]: count={len(nz_post_128)}, first 5={nz_post_128[:5]}, last 5={nz_post_128[-5:]}")

    print("\n=== 3. Check exact FFT size by isolating 1 band and inspecting h[4448+lag] ===")
    # Force ONLY band 4 (2000 Hz) to cut by 6.0206 dB! (IgnoreHighBand=0, 4000 Hz tone!)
    tone4k = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        tone4k[i*4] = 0.8 * math.sin(2*math.pi*4000*i/48000)
    ov_b4 = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 6.0205999), # MaxVelAtt = 6.0206 dB
        ("LSM", 1058839, 0.0), # IgnoreLow=0
        ("LSM", 1058840, 0.0), # IgnoreHigh=0
        ("LSM", 1058825, 0.005), # VelocityLimit0 = 0.005 m/s so 4kHz saturates easily!
    ]
    hb4, rb4 = get_ir(tone4k, 4096, 0.01, ov_b4, bs=512)
    print(f"  4kHz steady amp out (in=0.8): {max(abs(rb4[i*4]) for i in range(4000, 4100)):.6f} (expected 0.400)")
    # Print h_b4[4448 + lag] for lag = -160 .. +160 (every 10 samples + exact around 0, +-96, +-128, +-160)
    print("  h_b4(t0=4096) around peak 4448:")
    for lag in (-160, -159, -150, -129, -128, -127, -97, -96, -95, -64, -32, -16, -2, -1, 0, 1, 2, 16, 32, 64, 95, 96, 97, 127, 128, 129, 150, 159, 160, 161, 200, 256, 350, 351):
        print(f"    lag={lag:+4d}: {hb4[4448+lag]:+.8f}")

    # Compute exact DFT of h_b4[4288:4288+512] shifted by 160 -> gives 1 - 0.5 * H_4(f)!!
    seg = hb4[4288:4288+512]
    seg_z = seg[160:] + seg[:160]
    print("\n  Spectrum of (1 - h_b4) / 0.5 = H_4(f) at 512-pt bins:")
    for k in range(0, 35):
        re = sum(seg_z[n] * math.cos(2*math.pi*k*n/512) for n in range(512))
        im = -sum(seg_z[n] * math.sin(2*math.pi*k*n/512) for n in range(512))
        h4_re = (1.0 - re) / 0.5
        print(f"    k={k:2d} ({k*48000/512:7.2f} Hz): H4_Re={h4_re:+.7f}  Im={im:+.7f}")

    # Check if there is a 0-tap beyond lag = +-96 or +-128 or +-160!
    print("\n=== 4. Check tail of h_b4 vs lag ===")
    for r in (64, 96, 128, 144, 152, 156, 160, 192, 256):
        m_neg = max((abs(hb4[4448-k]) for k in range(r, 161)), default=0.0)
        m_pos = max((abs(hb4[4448+k]) for k in range(r, 352)), default=0.0)
        print(f"  max |h_b4| for |lag| >= {r:3d}: neg={m_neg:.3e}, pos={m_pos:.3e}")

if __name__ == "__main__":
    main()
