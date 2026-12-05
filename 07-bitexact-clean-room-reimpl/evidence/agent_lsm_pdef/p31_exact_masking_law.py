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
    rdc0 = pval(12289); bl0 = pval(12292); mms0 = pval(12293); rms0 = pval(12294); kms0 = pval(12295)
    rdc2 = pval(13313); bl2 = pval(13316); mms2 = pval(13317); rms2 = pval(13318); kms2 = pval(13319)
    vfs0 = pval(1058816); vfs2 = pval(1060864)
    vlim0 = pval(1058825); vlim1 = pval(1058826); vlim2 = pval(1058827)
    me = [pval(1058828+i) for i in range(4)]
    fs = 48000.0
    hv521 = ts_hv_mag(521.0, rdc0, bl0, mms0, rms0, kms0, fs)

    # Use ch2 masker with fast MaskAttack/Release (ch0 pid 1058823/1058824 AND ch2 pid 1060871/1060872)
    Ns = 16384
    ov_base = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0),
        ("LSM", 1058823, 0.005), ("LSM", 1058824, 0.005),
        ("LSM", 1060871, 0.005), ("LSM", 1060872, 0.005),
    ]

    print("=== 1. Sweep ch2 4000 Hz masker level from -30 to +6 dBFS -> map exact v_lim(E_mask) ===")
    # Also set clean ME = [10, 20, 30, 40], Vlim = [0.05, 0.10, 0.20] to read off exact E_mask(4000 Hz, 0 dBFS)!
    ov_clean = ov_base + [
        ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.10), ("LSM", 1058827, 0.20),
        ("LSM", 1058828, 10.0), ("LSM", 1058829, 20.0), ("LSM", 1058830, 30.0), ("LSM", 1058831, 40.0),
    ]
    for db in range(-30, 13, 3):
        m_amp = 10.0 ** (db / 20.0)
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + 2] = m_amp * math.sin(2*math.pi*4000*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_clean)
        re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        v_eff = math.hypot(re, im) * vfs0 * hv521
        print(f"  ch2 4kHz @ {db:+3d} dBFS: v_eff = {v_eff:.6f} m/s")

    print("\n=== 2. Sweep ch2 masker FREQUENCY (500 Hz .. 16000 Hz @ 0 dBFS) with clean ME=[10,20,30,40], Vlim=[0.05,0.10,0.20] ===")
    # Invert v_eff in [0.05..0.20] -> E_mask_dB!
    print("  freq_Hz    v_eff(m/s)   E_mask_inferred(dB)   20*log10(|Hv_tw(f)|*Vfs2)")
    for fm in (500, 1000, 1500, 2000, 2314, 2500, 3000, 3500, 4000, 5000, 6000, 7000, 8000, 10000, 12000, 14000, 16000):
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + 2] = 1.0 * math.sin(2*math.pi*fm*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_clean)
        re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        v_eff = math.hypot(re, im) * vfs0 * hv521
        if v_eff <= 0.0505: e_str = "<=10.0"
        elif v_eff <= 0.10: e_str = f"{10.0 + 10.0*(v_eff-0.05)/0.05:6.2f}"
        elif v_eff <= 0.20: e_str = f"{20.0 + 10.0*(v_eff-0.10)/0.10:6.2f}"
        else: e_str = ">30.0"
        hv2 = ts_hv_mag(fm, rdc2, bl2, mms2, rms2, kms2, fs)
        print(f"  {fm:6d}     {v_eff:.6f}      {e_str:>8s}            {20*math.log10(hv2*vfs2):+7.2f} dB")

    print("\n=== 3. Check WHICH channel's MaskBandMin..Max (ch0 vs ch2) & MaskAttack controls ch2->ch0 masking! ===")
    for name, extra in [
        ("default MaskBand (ch0=7..13k, ch2=3..10k)", []),
        ("ch0 MaskBand = 1000..2000 Hz", [("LSM", 1058821, 1000.0), ("LSM", 1058822, 2000.0)]),
        ("ch2 MaskBand = 1000..2000 Hz", [("LSM", 1060869, 1000.0), ("LSM", 1060870, 2000.0)]),
        ("ch2 SystemNumber = 1 (unlink from ch0!)", [("LSM", 1060894, 1.0)]),
        ("ch0 Vfs2 = 23.78 (double ch2 Vfs)", [("LSM", 1060864, vfs2 * 2.0)]),
    ]:
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + 2] = 1.0 * math.sin(2*math.pi*4000*i/fs)
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_clean + extra)
        re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        v_eff = math.hypot(re, im) * vfs0 * hv521
        print(f"  {name:44s}: v_eff = {v_eff:.6f} m/s")

if __name__ == "__main__":
    main()
