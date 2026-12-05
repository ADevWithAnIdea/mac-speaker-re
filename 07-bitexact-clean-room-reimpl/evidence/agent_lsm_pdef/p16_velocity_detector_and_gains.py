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
    # Unwarped bilinear H_v(z)
    K = 2.0 * fs
    K2 = K * K
    a0 = K2 + d1 * K + w0_sq
    b0 = (g0 * K) / a0
    b2 = -b0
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
    print(f"AID37 ch0 TS: Rdc={rdc:.6f}, Bl={bl:.6f}, Mms={mms:.6f}g, Rms={rms:.6f}, Kms={kms:.4f}, Vfs={vfs:.4f}, Vlim0={vlim0:.8f}")

    fs = 48000.0
    N = 16384
    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0), # CompRes=0
        ("LSM", 1058838, 36.0), # MaxVelAtt = 36 dB (unsaturated!)
        ("LSM", 1058839, 0.0),  # IgnoreLow = 0
        ("LSM", 1058840, 0.0),  # IgnoreHigh = 0
    ]

    print("\n=== 1. Steady-state velocity limiting vs exact bilinear |H_v(f)| ===")
    print("  freq_Hz    peak_out     v_peak_pred(m/s)  ratio(v_peak/vlim0)   v_rms/vlim0")
    for f in (150.0, 300.0, 450.0, 521.0, 600.0, 750.0, 900.0, 1200.0, 1950.0, 3000.0):
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            x[i*4] = 0.5 * math.sin(2*math.pi*f*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        seg = [r[i*4] for i in range(10000, 15000)]
        pk = max(abs(v) for v in seg)
        rmsv = math.sqrt(sum(v*v for v in seg) / len(seg))
        hv = ts_hv_mag(f, rdc, bl, mms, rms, kms, fs)
        v_pk = pk * vfs * hv
        v_rms = rmsv * vfs * hv
        print(f"  {f:7.1f}  {pk:10.6f}     {v_pk:.8f}          {v_pk/vlim0:.6f}         {v_rms/vlim0:.6f}")

    print("\n=== 2. Peak vs RMS detector test: 600 Hz sine vs 600 Hz + 1800 Hz (same velocity peak vs RMS) ===")
    # Test crest factor: pulse train vs sine at 600 Hz!
    # Also test exact threshold where Pdef first differs from Poff on 600 Hz!
    hv600 = ts_hv_mag(600.0, rdc, bl, mms, rms, kms, fs)
    a_vlim_pk = vlim0 / (vfs * hv600)
    print(f"  Analytical 600Hz amplitude for v_peak == Vlim0: A_pk = {a_vlim_pk:.8f}")
    for mult in (0.95, 0.99, 0.999, 1.000, 1.001, 1.01, 1.05, 1.10, 1.40, 1.42, 1.50, 2.00):
        A = a_vlim_pk * mult
        x = array.array("f", [0.0] * (8192 * 4))
        for i in range(8192):
            x[i*4] = A * math.sin(2*math.pi*600.0*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        r0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
        c = oracle.compare_f32(r0, r)
        pk = max(abs(r[i*4]) for i in range(4096, 7000))
        print(f"  A/A_pk={mult:6.3f} (A={A:.6f}): diffs={c['diffs']:5d}, pk_out/A={pk/A:.6f}, pk_out/A_pk={pk/a_vlim_pk:.6f}")

    print("\n=== 3. Which bands get cut by a SINGLE 600 Hz tone (2x over threshold, unsaturated)? ===")
    # Measure gain at 5 band centers (150, 450, 600, 900, 1950 Hz) using tiny -60 dB probe tones!
    x = array.array("f", [0.0] * (N * 4))
    probes = [150.0, 300.0, 450.0, 600.0, 750.0, 900.0, 1350.0, 1950.0, 3000.0]
    for i in range(N):
        s = (a_vlim_pk * 2.0) * math.sin(2*math.pi*600.0*i/fs)
        for fp in probes:
            if fp != 600.0:
                s += 1e-4 * math.sin(2*math.pi*fp*i/fs)
        x[i*4] = s
    r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
    # 3200 samples = exact integer cycles for ALL 150 Hz multiples!
    st = 10000
    L = 3200
    print("  freq_Hz    gain_lin    gain_dB")
    for fp in probes:
        # Project input and delayed output onto sin/cos at fp
        in_re = sum(x[i*4] * math.cos(2*math.pi*fp*i/fs) for i in range(st, st+L))
        in_im = sum(x[i*4] * math.sin(2*math.pi*fp*i/fs) for i in range(st, st+L))
        ou_re = sum(r[(i+352)*4] * math.cos(2*math.pi*fp*i/fs) for i in range(st, st+L))
        ou_im = sum(r[(i+352)*4] * math.sin(2*math.pi*fp*i/fs) for i in range(st, st+L))
        g = math.hypot(ou_re, ou_im) / math.hypot(in_re, in_im)
        print(f"  {fp:7.1f}    {g:.6f}    {20*math.log10(max(g,1e-9)):+7.3f}")

    print("\n=== 4. Same test for a SINGLE 450 Hz tone and SINGLE 900 Hz tone (2x over threshold) ===")
    for f_drv in (450.0, 900.0):
        hv_d = ts_hv_mag(f_drv, rdc, bl, mms, rms, kms, fs)
        a_d = vlim0 / (vfs * hv_d)
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            s = (a_d * 2.0) * math.sin(2*math.pi*f_drv*i/fs)
            for fp in probes:
                if fp != f_drv:
                    s += 1e-4 * math.sin(2*math.pi*fp*i/fs)
            x[i*4] = s
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        print(f"  --- Driven at {f_drv} Hz (2x) ---")
        for fp in (150.0, 450.0, 600.0, 900.0, 1950.0):
            in_re = sum(x[i*4] * math.cos(2*math.pi*fp*i/fs) for i in range(st, st+L))
            in_im = sum(x[i*4] * math.sin(2*math.pi*fp*i/fs) for i in range(st, st+L))
            ou_re = sum(r[(i+352)*4] * math.cos(2*math.pi*fp*i/fs) for i in range(st, st+L))
            ou_im = sum(r[(i+352)*4] * math.sin(2*math.pi*fp*i/fs) for i in range(st, st+L))
            g = math.hypot(ou_re, ou_im) / math.hypot(in_re, in_im)
            print(f"    {fp:7.1f} Hz: g={g:.6f} ({20*math.log10(max(g,1e-9)):+7.3f} dB)")

if __name__ == "__main__":
    main()
