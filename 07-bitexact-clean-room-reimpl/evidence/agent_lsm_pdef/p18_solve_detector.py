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
    rdc = pval(15361); bl = pval(15364); mms = pval(15365); rms = pval(15366); kms = pval(15367)
    vfs = pval(1058816); vlim0 = pval(1058825)
    fs = 48000.0

    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ]

    print("=== 1. Fine frequency sweep 400..750 Hz for A_onset / A_pk ===")
    N = 6144
    for f in range(400, 751, 25):
        hv = ts_hv_mag(f, rdc, bl, mms, rms, kms, fs)
        a_pk = vlim0 / (vfs * hv)
        lo, hi = 0.5 * a_pk, 1.2 * a_pk
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            x = array.array("f", [0.0] * (N * 4))
            for i in range(N):
                env = min(1.0, i / 1024.0)
                x[i*4] = mid * env * math.sin(2*math.pi*f*i/fs)
            r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
            r0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
            if oracle.compare_f32(r0, r)["exact"]:
                lo = mid
            else:
                hi = mid
        print(f"  f={f:4d} Hz: A_onset/A_pk = {hi/a_pk:.6f}  (1/ratio = {a_pk/hi:.6f})")

    print("\n=== 2. PeakOnly (UseFastPeak=0) single impulse amp=2.0 -> 320-pt DFT ===")
    Ni = 4096
    ximp = array.array("f", [0.0] * (Ni * 4))
    ximp[2048 * 4] = 2.0
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]
    r_pk = oracle.run_box("LSM", ximp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    pk_idx = 2048 + 352
    h_imp = [r_pk[(pk_idx + lag)*4] / 2.0 for lag in range(-160, 161)]
    print("  320-pt DFT of PeakOnly impulse response (h_imp / 2.0):")
    for k in (0, 1, 2, 3, 4, 5, 6, 7, 10, 13, 14, 20, 40, 80, 160):
        s = h_imp[160]
        for lag in range(1, 160):
            s += (h_imp[160+lag] + h_imp[160-lag]) * math.cos(2*math.pi*k*lag/320.0)
        s += 0.5*(h_imp[320] + h_imp[0]) * math.cos(math.pi*k)
        print(f"    k={k:3d} ({k*150:5d} Hz): G={s:+.7f} ({20*math.log10(max(abs(s),1e-9)):+7.3f} dB)")

    print("\n=== 3. PeakOnly & FastPeakOnly exact onset threshold on single impulse & 600 Hz sine ===")
    for name, fast_pk in [("PeakOnly (fast=0)", 0.0), ("FastPeak (fast=1)", 1.0)]:
        ov = [
            ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", 1048590, fast_pk),
        ]
        # Binary search impulse onset
        lo, hi = 0.5, 1.2
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            xi = array.array("f", [0.0] * (Ni * 4)); xi[2048*4] = mid
            r = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
            r0 = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
            if oracle.compare_f32(r0, r)["exact"]:
                lo = mid
            else:
                hi = mid
        print(f"  {name} impulse onset = {hi:.8f}")
        # Also test amplitudes 0.96, 1.0, 1.5, 2.0, 4.0
        for amp in (0.96, 1.0, 1.5, 2.0, 4.0):
            xi = array.array("f", [0.0] * (Ni * 4)); xi[2048*4] = amp
            r = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
            print(f"    amp={amp:4.2f} -> out[pk]={r[pk_idx*4]:.8f} (g={r[pk_idx*4]/amp:.8f})")

    print("\n=== 4. PeakOnly onset on 150, 600, 3000 Hz smooth-ramped sines ===")
    for f in (150.0, 600.0, 3000.0):
        lo, hi = 0.5, 1.2
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            x = array.array("f", [0.0] * (N * 4))
            for i in range(N):
                x[i*4] = mid * min(1.0, i / 1024.0) * math.sin(2*math.pi*f*i/fs)
            r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
            r0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
            if oracle.compare_f32(r0, r)["exact"]:
                lo = mid
            else:
                hi = mid
        print(f"  PeakOnly {f:6.1f} Hz sine onset = {hi:.8f}")

if __name__ == "__main__":
    main()
