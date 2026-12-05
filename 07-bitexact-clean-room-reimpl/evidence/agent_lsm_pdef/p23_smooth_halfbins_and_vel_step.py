import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def ts_hv_mag(f, rdc, bl, mms_g, rms, kms, fs=48000.0):
    mms = mms_g * 1e-3
    g0 = bl / (rdc * mms)
    d1 = (rms + bl * bl / rdc) / mms
    w0_sq = kms / mms
    K = 2.0 * fs; K2 = K * K
    a0 = K2 + d1 * K + w0_sq
    b0 = (g0 * K) / a0; b2 = -b0
    a1 = (2.0 * (w0_sq - K2)) / a0
    a2 = (K2 - d1 * K + w0_sq) / a0
    w = 2.0 * math.pi * f / fs
    num = complex(b0 + b2 * math.cos(2*w), -b2 * math.sin(2*w))
    den = complex(1.0 + a1 * math.cos(w) + a2 * math.cos(2*w), -a1 * math.sin(w) - a2 * math.sin(2*w))
    return abs(num / den)

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    rdc = pval(12289); bl = pval(12292); mms = pval(12293); rms = pval(12294); kms = pval(12295)
    vfs = pval(1058816); vlim0 = pval(1058825)
    fs = 48000.0

    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ]

    print("=== 1. Smooth 4096-sample ramp onset at integer AND half-integer multiples of 150 Hz ===")
    N = 8192
    for f in (225.0, 300.0, 375.0, 450.0, 487.5, 521.0, 525.0, 562.5, 600.0, 675.0, 750.0, 825.0, 900.0, 1050.0, 1500.0, 2250.0, 4000.0, 6000.0):
        hv = ts_hv_mag(f, rdc, bl, mms, rms, kms, fs)
        a_pk = vlim0 / (vfs * hv)
        lo, hi = 0.8 * a_pk, 1.15 * a_pk
        for _ in range(15):
            mid = 0.5 * (lo + hi)
            x = array.array("f", [0.0] * (N * 4))
            for i in range(N):
                env = 0.5 * (1.0 - math.cos(math.pi * i / 4096.0)) if i < 4096 else 1.0
                x[i*4] = mid * env * math.sin(2*math.pi*f*i/fs)
            r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
            r0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
            if oracle.compare_f32(r0, r)["exact"]:
                lo = mid
            else:
                hi = mid
        print(f"  f={f:6.1f} Hz (f/150={f/150:5.2f}): A_onset/A_pk = {hi/a_pk:.6f}")

    print("\n=== 2. Check smooth ramp with Rms*5 at 521 Hz AND 600 Hz ===")
    for f in (521.0, 600.0):
        hv = ts_hv_mag(f, rdc, bl, mms, rms*5, kms, fs)
        a_pk = vlim0 / (vfs * hv)
        lo, hi = 0.8 * a_pk, 1.15 * a_pk
        for _ in range(15):
            mid = 0.5 * (lo + hi)
            x = array.array("f", [0.0] * (N * 4))
            for i in range(N):
                env = 0.5 * (1.0 - math.cos(math.pi * i / 4096.0)) if i < 4096 else 1.0
                x[i*4] = mid * env * math.sin(2*math.pi*f*i/fs)
            r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel + [("LSM", 12294, rms*5)])
            r0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
            if oracle.compare_f32(r0, r)["exact"]:
                lo = mid
            else:
                hi = mid
        print(f"  Rms*5 f={f:6.1f} Hz: A_onset/A_pk = {hi/a_pk:.6f}")

    print("\n=== 3. Check exact PeakOnly attack shape (sample-by-sample dt=-352..-180) on impulse amp=2.0 ===")
    Ni = 4096
    x_nyq = array.array("f", [0.0] * (Ni * 4))
    x_imp = array.array("f", [0.0] * (Ni * 4))
    for i in range(Ni):
        x_nyq[i*4] = 0.001 * (1.0 if (i % 2 == 0) else -1.0)
    x_nyq[2048 * 4] += 2.0
    x_imp[2048 * 4] = 2.0
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]
    r_pk = oracle.run_box("LSM", x_nyq, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    r_imp = oracle.run_box("LSM", x_imp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    gmin = (r_pk[(1856+352)*4] - r_imp[(1856+352)*4]) / 0.001
    print(f"  g_min = {gmin:.8f}")
    # Check normalized attack shape u(dt) = (1 - g4(dt)) / (1 - g_min) from dt=-360 to -184!
    for dt in range(-360, -183, 8):
        t = 2048 + dt
        sgn = 1.0 if (t % 2 == 0) else -1.0
        g4 = (r_pk[(t+352)*4] - r_imp[(t+352)*4]) / (0.001 * sgn)
        u = (1.0 - g4) / (1.0 - gmin)
        # Compare raised cosine (Hann integral / half-cosine) over 160 samples [-352..-192]
        s = (dt + 352) / 160.0
        rc = 0.0 if s <= 0 else (1.0 if s >= 1 else 0.5 * (1.0 - math.cos(math.pi * s)))
        # Also compare integral of Hann window (s - sin(2*pi*s)/(2*pi))!
        ih = 0.0 if s <= 0 else (1.0 if s >= 1 else s - math.sin(2*math.pi*s)/(2*math.pi))
        print(f"    dt={dt:+4d} (s={s:+.3f}): g4={g4:.7f}  u={u:.6f}  rc={rc:.6f} (err={u-rc:+.5f})  int_hann={ih:.6f} (err={u-ih:+.5f})")

if __name__ == "__main__":
    main()
