import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def ts_hv_filter(x, rdc, bl, mms_g, rms, kms, vfs, fs=48000.0):
    mms = mms_g * 1e-3
    g0 = bl / (rdc * mms)
    d1 = (rms + bl * bl / rdc) / mms
    w0_sq = kms / mms
    K = 2.0 * fs; K2 = K * K
    a0 = K2 + d1 * K + w0_sq
    b0 = (g0 * K) / a0; b2 = -b0
    a1 = (2.0 * (w0_sq - K2)) / a0
    a2 = (K2 - d1 * K + w0_sq) / a0
    z1 = z2 = 0.0
    out = []
    for s in x:
        v = s * vfs
        y = b0 * v + z1
        z1 = -a1 * y + z2
        z2 = b2 * v - a2 * y
        out.append(y)
    return out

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

    print("=== 1. Single impulse into VelOnly: find EXACT onset amplitude & compare with max|v_imp(t)|! ===")
    Ni = 4096
    # Compute unit-impulse velocity response from bilinear TS biquad
    u = [0.0] * Ni; u[2048] = 1.0
    v_unit = ts_hv_filter(u, rdc, bl, mms, rms, kms, vfs, fs)
    vmax_unit = max(abs(val) for val in v_unit)
    tmax_unit = max(range(Ni), key=lambda i: abs(v_unit[i])) - 2048
    print(f"  Unit impulse max|v_ts| = {vmax_unit:.8f} m/s at lag={tmax_unit} (v[0]={v_unit[2048]:.6f}, v[1]={v_unit[2049]:.6f}, v[2]={v_unit[2050]:.6f})")
    a_imp_pred = vlim0 / vmax_unit
    print(f"  Predicted impulse onset A = Vlim0 / vmax_unit = {a_imp_pred:.8f}")

    # Binary search actual VelOnly impulse onset!
    lo, hi = 0.2 * a_imp_pred, 3.0 * a_imp_pred
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        xi = array.array("f", [0.0] * (Ni * 4)); xi[2048 * 4] = mid
        r = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        r0 = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
        if oracle.compare_f32(r0, r)["exact"]:
            lo = mid
        else:
            hi = mid
    print(f"  Actual VelOnly impulse onset A_onset = {hi:.8f} (ratio A_onset / A_pred = {hi / a_imp_pred:.6f})")

    # Now check VelOnly impulse onset with Rms*5!
    v_unit5 = ts_hv_filter(u, rdc, bl, mms, rms*5, kms, vfs, fs)
    a_imp_pred5 = vlim0 / max(abs(val) for val in v_unit5)
    lo, hi = 0.2 * a_imp_pred5, 3.0 * a_imp_pred5
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        xi = array.array("f", [0.0] * (Ni * 4)); xi[2048 * 4] = mid
        r = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel + [("LSM", 12294, rms*5)])
        r0 = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
        if oracle.compare_f32(r0, r)["exact"]:
            lo = mid
        else:
            hi = mid
    print(f"  Actual VelOnly (Rms*5) impulse onset = {hi:.8f} (ratio vs pred {a_imp_pred5:.8f} = {hi / a_imp_pred5:.6f})")

    print("\n=== 2. Check PeakOnly TWO impulses 80 samples apart (FIR smoother vs state machine!) ===")
    # Single impulse at 2048 (amp=2.0) vs TWO impulses at 2048 (amp=2.0) and 2128 (amp=2.0) on Nyquist baseline!
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]
    # Test amp=1.5 at t=2048 and amp=3.0 at t=2128 (second impulse is deeper, 80 samples later!)
    x_2imp = array.array("f", [0.0] * (Ni * 4))
    x_2nyq = array.array("f", [0.0] * (Ni * 4))
    for i in range(Ni):
        x_2nyq[i*4] = 0.001 * (1.0 if (i % 2 == 0) else -1.0)
    x_2imp[2048*4] = 1.5; x_2nyq[2048*4] += 1.5
    x_2imp[2128*4] = 3.0; x_2nyq[2128*4] += 3.0
    r_2i = oracle.run_box("LSM", x_2imp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    r_2n = oracle.run_box("LSM", x_2nyq, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    print("  Two impulses (1.5 @ 2048, 3.0 @ 2128) Band-4 gain g4[t] from t=1696 to 1984:")
    for t in range(1696, 1985, 16):
        sgn = 1.0 if (t % 2 == 0) else -1.0
        g4 = (r_2n[(t+352)*4] - r_2i[(t+352)*4]) / (0.001 * sgn)
        print(f"    t={t:4d} (dt1={t-2048:+4d}, dt2={t-2128:+4d}): g4={g4:.7f}")

    print("\n=== 3. Check VelOnly impulse (amp=0.10 at t=2048) -> WHICH bands cut and what is the gain curve? ===")
    xi = array.array("f", [0.0] * (Ni * 4)); xi[2048*4] = 0.10
    rv = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
    pk_idx = 2048 + 352
    h_vi = [rv[(pk_idx + lag)*4] / 0.10 for lag in range(-160, 161)]
    print("  320-pt DFT of VelOnly impulse response (amp=0.10):")
    for k in (0, 1, 2, 3, 4, 5, 6, 7, 10, 13, 20, 80, 160):
        s = h_vi[160]
        for lag in range(1, 160):
            s += (h_vi[160+lag] + h_vi[160-lag]) * math.cos(2*math.pi*k*lag/320.0)
        s += 0.5*(h_vi[320] + h_vi[0]) * math.cos(math.pi*k)
        print(f"    k={k:3d} ({k*150:5d} Hz): G={s:+.7f}")

    print("\n=== 4. Check VelOnly onset at 521 Hz vs 600 Hz WITH VelocityLimit0 = 0.0456, checking peak vs RMS of v(t) ===")
    # Compare 600 Hz sine vs 600 Hz + 1800 Hz (same peak vs different RMS)
    # Wait: test a 2-tone at 450 Hz + 900 Hz!
    for f in (521.0, 600.0):
        # Print exact v(t) peak for A_onset at 521 Hz (0.01925) and 600 Hz (0.02324)
        N = 8192
        hv_x = [math.sin(2*math.pi*f*i/fs) * (0.5*(1-math.cos(math.pi*i/4096)) if i<4096 else 1.0) for i in range(N)]
        v = ts_hv_filter(hv_x, rdc, bl, mms, rms, kms, vfs, fs)
        # Also compute 5-band filtered v_b(t) using our exact 320-tap band kernels!
        print(f"  f={f} Hz: max|v_unit|={max(abs(val) for val in v[4096:]):.8f}, rms(v_unit)={math.sqrt(sum(val*val for val in v[4096:])/4096):.8f}")

if __name__ == "__main__":
    main()
