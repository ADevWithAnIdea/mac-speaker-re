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

    print("=== 1. Smooth 4096-sample raised-cosine ramp onset A_onset/A_pk (ZERO transient!) ===")
    N = 8192
    for f in (150.0, 300.0, 450.0, 521.0, 600.0, 750.0, 900.0, 1200.0, 1950.0, 3000.0):
        hv = ts_hv_mag(f, rdc, bl, mms, rms, kms, fs)
        a_pk = vlim0 / (vfs * hv)
        lo, hi = 0.8 * a_pk, 1.15 * a_pk
        for _ in range(16):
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
        print(f"  f={f:6.1f} Hz: A_onset/A_pk = {hi/a_pk:.8f} (diff from 1.0: {(hi/a_pk - 1.0)*100:+.4f}%)")

    print("\n=== 2. Check PeakOnly (fast=0) & FastPeak (fast=1) on DC=0.1 + single impulse amp=2.0 at t=2048 ===")
    # A tiny 0.01 DC baseline lets us read g_0[t] directly; a 0.01 10kHz sine lets us read g_4[t] directly!
    # Wait: test FastPeak (fast=1) FIRST because it's broadband scalar!
    # Put x[t] = 0.01 everywhere, and x[2048] = 2.0 -> read EXACT g[t] = y[t+352] / x[t] sample by sample!
    Ni = 4096
    x_fp = array.array("f", [0.0] * (Ni * 4))
    for i in range(Ni):
        x_fp[i*4] = 0.01
    x_fp[2048 * 4] = 2.0
    ov_fp = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 1.0), # FastPeak = 1
    ]
    r_fp = oracle.run_box("LSM", x_fp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_fp)
    print("  FastPeak (UseFastPeak=1, FastPeakRelease=1ms) around t=2048 (delay=352 -> 2400):")
    for t in list(range(1880, 2056, 8)) + list(range(2056, 2120, 8)) + [2160, 2200, 2300]:
        g = r_fp[(t+352)*4] / x_fp[t*4]
        print(f"    t={t:4d} (dt={t-2048:+4d}): g={g:.8f}")

    print("\n=== 3. Exact gain envelope of PeakOnly (UseFastPeak=0) on 0.01 baseline + 2.0 impulse at t=2048 ===")
    # Use a 0.001 * (-1)^t (Nyquist, 100% in Band 4!) baseline so we read g_4[t] DIRECTLY with zero leakage!
    x_nyq = array.array("f", [0.0] * (Ni * 4))
    for i in range(Ni):
        x_nyq[i*4] = 0.001 * (1.0 if (i % 2 == 0) else -1.0)
    x_nyq[2048 * 4] += 2.0
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]
    r_pk = oracle.run_box("LSM", x_nyq, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    # Subtract the impulse response of x_imp (without baseline) so we see PURE g_4[t] * baseline!!
    x_imp = array.array("f", [0.0] * (Ni * 4))
    x_imp[2048 * 4] = 2.0
    r_imp = oracle.run_box("LSM", x_imp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    print("  PeakOnly (UseFastPeak=0) Band 4 gain g_4[t] around impulse at t=2048:")
    for t in list(range(1760, 2120, 16)) + list(range(2120, 2600, 64)):
        sgn = 1.0 if (t % 2 == 0) else -1.0
        g4 = (r_pk[(t+352)*4] - r_imp[(t+352)*4]) / (0.001 * sgn)
        print(f"    t={t:4d} (dt={t-2048:+4d}): g4={g4:+.7f}")

if __name__ == "__main__":
    main()
