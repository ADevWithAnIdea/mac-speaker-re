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

    print("=== 1. Binary search exact onset amplitude A_onset(f) where Pdef first differs from Poff ===")
    # Use a 2048-sample Hanning-windowed burst? Better: smooth ramp-in (512 samples) + 4096 steady tone so no startup transient!
    N = 6144
    print("  freq_Hz    A_onset     A_pk(TS)    A_onset/A_pk   v_onset(m/s)")
    for f in (150.0, 300.0, 450.0, 521.0, 600.0, 750.0, 900.0, 1200.0, 1950.0, 3000.0):
        hv = ts_hv_mag(f, rdc, bl, mms, rms, kms, fs)
        a_pk = vlim0 / (vfs * hv)
        lo, hi = 0.05 * a_pk, 1.5 * a_pk
        for _ in range(18):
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
        print(f"  {f:7.1f}  {hi:.8f}  {a_pk:.8f}     {hi/a_pk:.6f}      {hi*vfs*hv:.8f}")

    print("\n=== 2. Static gain curve at 600 Hz (smooth ramp-in, steady measurement at [3000..5400]) ===")
    hv600 = ts_hv_mag(600.0, rdc, bl, mms, rms, kms, fs)
    a_pk = vlim0 / (vfs * hv600)
    for mult in (0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.10, 1.25, 1.50, 2.00):
        A = a_pk * mult
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            env = min(1.0, i / 1024.0)
            x[i*4] = A * env * math.sin(2*math.pi*600.0*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        r0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
        in_rms = math.sqrt(sum(x[i*4]**2 for i in range(3000, 5400)))
        out_rms = math.sqrt(sum(r[(i+352)*4]**2 for i in range(3000, 5400)))
        g = out_rms / in_rms
        c = oracle.compare_f32(r0, r)
        print(f"  mult={mult:5.2f}: diffs={c['diffs']:5d}, g={g:.6f} ({20*math.log10(g):+7.4f} dB), out_ratio=mult*g={mult*g:.6f}")

    print("\n=== 3. Single impulse response to PeakOnly (amplitude 2.0 at t=2048) vs FastPeakOnly ===")
    # A single impulse of amplitude 2.0 at t=2048 on top of a tiny 0.01 DC baseline (or 0.01 1kHz sine)!
    #Wait: test PURE single impulse of amplitude 2.0 at t=2048 (zeros everywhere else!)
    Ni = 4096
    ximp = array.array("f", [0.0] * (Ni * 4))
    ximp[2048 * 4] = 2.0
    for name, fast_pk in [("PeakOnly (UseFastPeak=0)", 0.0), ("FastPeakOnly (UseFastPeak=1)", 1.0)]:
        ov = [
            ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", 1048590, fast_pk),
        ]
        r = oracle.run_box("LSM", ximp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        nz = [(i - 2048 - 352, r[i*4]) for i in range(Ni) if abs(r[i*4]) > 1e-6]
        print(f"  {name}: peak at lag=0 is {r[(2048+352)*4]:.8f}, nonzero count={len(nz)}, span=[{nz[0][0]}..{nz[-1][0]}]")
        if len(nz) <= 5:
            print("   ", nz)
        else:
            print("    around lag 0:", [(lag, round(r[(2048+352+lag)*4], 6)) for lag in (-3, -2, -1, 0, 1, 2, 3)])

if __name__ == "__main__":
    main()
