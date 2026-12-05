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
    vfs0 = pval(1058816); vlim0 = pval(1058825); vlim1 = pval(1058826); vlim2 = pval(1058827)
    me = [pval(1058828+i) for i in range(4)]
    fs = 48000.0
    hv521 = ts_hv_mag(521.0, rdc, bl, mms, rms, kms, fs)
    print(f"ch0 Vlim={[vlim0, vlim1, vlim2]}, ME={me}, MaskBand=[{pval(1058821):.1f}, {pval(1058822):.1f}] Hz")

    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0),
    ]

    print("\n=== 1. Which channel masks ch0 (521 Hz @ 0.5 on ch0; 9 kHz masker @ 0.5 on ch0 vs ch1 vs ch2 vs ch3)? ===")
    N = 48000  # 1.0 second so MaskAttack=0.3s settles!
    for m_ch in (None, 0, 1, 2, 3):
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            if m_ch is not None:
                x[i*4 + m_ch] += 0.5 * math.sin(2*math.pi*9000*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        # Measure 521 Hz amplitude on ch0 in [36000..44000]
        re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(36000, 44000)) * 2 / 8000
        im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(36000, 44000)) * 2 / 8000
        amp521 = math.hypot(re, im)
        v_eff = amp521 * vfs0 * hv521
        print(f"  Masker on ch={str(m_ch):4s}: ch0 521Hz amp_out={amp521:.6f} -> v_eff={v_eff:.6f} m/s")

    print("\n=== 2. Sweep 9 kHz masker level on active masking channel (ch0 and ch2) ===")
    # Check both ch0 and ch2 (whichever is active, plus let's sweep -40..0 dBFS on ch2 AND ch0!)
    # First check on ch0 AND ch2 with MaskAttack=0.01s so it settles in 0.2s!
    Ns = 16384
    ov_fast_m = ov_vel + [("LSM", 1058823, 0.005), ("LSM", 1058824, 0.005)]
    for m_ch in (0, 2):
        print(f"  --- 9 kHz masker on ch{m_ch} ---")
        for db in (-36, -30, -24, -20, -16, -12, -8, -4, 0):
            m_amp = 10.0 ** (db / 20.0)
            x = array.array("f", [0.0] * (Ns * 4))
            for i in range(Ns):
                x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
                x[i*4 + m_ch] += m_amp * math.sin(2*math.pi*9000*i/fs)
            r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_fast_m)
            re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
            im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
            amp521 = math.hypot(re, im)
            v_eff = amp521 * vfs0 * hv521
            print(f"    mask={db:+3d} dBFS (V_rms={m_amp/math.sqrt(2)*vfs0:6.3f} V): v_eff={v_eff:.6f} m/s")

    print("\n=== 3. Check frequency response of masking bandpass filter (ch2 masker @ -12 dBFS across 1..20 kHz) ===")
    for fm in (2000, 4000, 5000, 6000, 7000, 8000, 10000, 12000, 13000, 15000, 18000):
        m_amp = 10.0 ** (-12.0 / 20.0)
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + 2] = m_amp * math.sin(2*math.pi*fm*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_fast_m)
        re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        v_eff = math.hypot(re, im) * vfs0 * hv521
        print(f"    f_mask={fm:5d} Hz: v_eff={v_eff:.6f} m/s")

if __name__ == "__main__":
    main()
