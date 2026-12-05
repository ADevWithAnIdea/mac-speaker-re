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
    # Deeply saturated 521 Hz tone at 0.8 -> v_peak ~ 0.8*11.9*... >> 0.0456 m/s (by >20 dB!)
    # With MaxVelocityAttenuation = 6.0205999 dB, gain is HARD-CLAMPED at 0.50000000 in active bands!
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
        ("LSM", 1058838, 6.0205999), # ch0 MaxVelocityAttenuation = 6.0206 dB
        ("LSM", 1058839, 0.0), # VelocityIgnoreLowBand = 0 (all bands active!)
        ("LSM", 1058840, 0.0), # VelocityIgnoreHighBand = 0
    ]
    # Also test with IgnoreLow=1, IgnoreHigh=1 (default)
    ov_vel_def = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 6.0205999),
    ]

    print("=== 1. Fine shift scan p in 0..256 (eps=1e-4, IgnoreLow/High=default) ===")
    h_ref = None
    for p in (0, 1, 16, 63, 64, 65, 95, 96, 97, 127, 128, 129, 159, 160, 161, 191, 192, 193, 224, 255, 256):
        t0 = 4096 + p
        h, _ = get_ir(tone, t0, 1e-4, ov_vel_def)
        if h_ref is None:
            h_ref = h
        nz = [i for i in range(N) if abs(h[i]) > 1e-5]
        # compare shifted IR with h_ref
        max_d = max(abs(h[t0+352+k] - h_ref[4096+352+k]) for k in range(-300, 300))
        print(f"  p={p:3d} (t0={t0}): abs_span=[{nz[0]}..{nz[-1]}] (len={nz[-1]-nz[0]+1:3d}), rel_span=[{nz[0]-t0-352:+4d}..{nz[-1]-t0-352:+4d}], max_diff_vs_p0={max_d:.2e}")

    print("\n=== 2. Check exact values of h_ref around peak (t0=4096, peak at 4448) ===")
    # Also check with IgnoreLow=0, IgnoreHigh=0: what bands get cut by 521 Hz?
    h_all, _ = get_ir(tone, 4096, 1e-4, ov_vel)
    for k in range(-10, 11):
        print(f"  lag={k:+4d}: def={h_ref[4448+k]:+.8f}  all={h_all[4448+k]:+.8f}")

    # Compute DFT of h_ref (length 512 starting at 4288, or centered at 4448!)
    print("\n=== 3. Exact spectrum of h_ref (from 4288..4799, 512 samples) ===")
    seg = h_ref[4288:4288+512]
    # Shift by 160 so lag 0 (sample 4448 = 4288+160) is at index 0!
    seg_z = seg[160:] + seg[:160]
    # Compute DFT at bins 0..32 (48000/512 = 93.75 Hz per bin)
    print("  bin   freq_Hz     Re(H)        Im(H)        |H|       dB")
    for k in range(32):
        re = sum(seg_z[n] * math.cos(2*math.pi*k*n/512) for n in range(512))
        im = -sum(seg_z[n] * math.sin(2*math.pi*k*n/512) for n in range(512))
        mag = math.hypot(re, im)
        db = 20*math.log10(max(mag, 1e-12))
        print(f"  {k:3d}  {k*48000/512:8.2f}  {re:+.7f}  {im:+.7f}  {mag:.7f}  {db:+7.3f}")

    # Also check with 1024-pt DFT centered at 4448 to see if frequency grid is 256, 512, or 1024!
    print("\n=== 4. Check fine frequencies around 400..2000 Hz (1024-pt half-bins) ===")
    for k2 in range(0, 48):
        f = k2 * 48000.0 / 1024.0
        re = sum(h_ref[4448 + lag] * math.cos(2*math.pi*f*lag/48000.0) for lag in range(-160, 352))
        im = -sum(h_ref[4448 + lag] * math.sin(2*math.pi*f*lag/48000.0) for lag in range(-160, 352))
        print(f"  k2={k2:2d} ({f:7.2f} Hz): Re={re:+.7f} Im={im:+.7f}")

    # 5) Check exact boundary of h_ref around 4288 and 4799!
    print("\n=== 5. Boundary samples of h_ref around 4288 and 4799 ===")
    for idx in list(range(4284, 4296)) + list(range(4794, 4804)):
        print(f"  idx={idx} (lag={idx-4448:+4d}): {h_ref[idx]:+.10e}")

if __name__ == "__main__":
    main()
