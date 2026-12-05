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
    fs = 48000.0
    hv521 = ts_hv_mag(521.0, rdc0, bl0, mms0, rms0, kms0, fs)

    Ns = 16384
    ov_clean = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0),
        ("LSM", 1058823, 0.005), ("LSM", 1058824, 0.005),
        ("LSM", 1060871, 0.005), ("LSM", 1060872, 0.005),
        ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.15), ("LSM", 1058827, 0.25),
        ("LSM", 1058828, -20.0), ("LSM", 1058829, 0.0), ("LSM", 1058830, 20.0), ("LSM", 1058831, 40.0),
    ]

    print("=== 1. Full E_mask(f) curve for ch2 @ 0 dBFS (ME=[-20, 0, 20, 40], Vlim=[0.05, 0.15, 0.25]) ===")
    # Note: slope is 0.005 m/s per dB across [-20..+20 dB] -> E_mask = -20 + (v_eff - 0.05) / 0.005!
    print("  freq_Hz    v_eff(m/s)   E_mask(dB)   20log(|Hv2|*Vfs2)   diff(E - Hv2)   20log(|Hv2|*f*Vfs2)")
    for fm in (1000, 1500, 2000, 2314, 2500, 2800, 3000, 3200, 3500, 4000, 4500, 5000, 5500, 6000, 7000, 8000, 9000, 10000, 12000, 15000):
        x = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            x[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            x[i*4 + 2] = 0.1 * math.sin(2*math.pi*fm*i/fs)  # -20 dBFS so we stay inside [-20..+20 dB] linear region!
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_clean)
        re = sum(r[i*4] * math.cos(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        im = sum(r[i*4] * math.sin(2*math.pi*521*i/fs) for i in range(10000, 14000)) * 2 / 4000
        v_eff = math.hypot(re, im) * vfs0 * hv521
        e_db = -20.0 + (v_eff - 0.05) / 0.005 + 20.0  # +20 dB back to 0 dBFS reference!
        hv2 = ts_hv_mag(fm, rdc2, bl2, mms2, rms2, kms2, fs)
        hv_db = 20 * math.log10(hv2 * vfs2)
        acc_db = 20 * math.log10(hv2 * fm * vfs2)
        e_str = f"{e_db:+7.2f}" if 0.051 < v_eff < 0.248 else ("  <=0.0" if v_eff <= 0.051 else " >=40.0")
        d_str = f"{e_db - hv_db:+7.2f}" if 0.051 < v_eff < 0.248 else "    ---"
        print(f"  {fm:6d}     {v_eff:.6f}    {e_str}        {hv_db:+7.2f}           {d_str}        {acc_db:+7.2f}")

    print("\n=== 2. Check ch2 MaskAttack & MaskRelease step response (default ch0=0.3s/0.3s, ch2=0.075s/0.3s) ===")
    # Drive ch0 with 521 Hz @ 0.5 constantly; turn ch2 4000 Hz @ 0.5 ON at t=16384 and OFF at t=65536!
    Nm = 114688
    xm = array.array("f", [0.0] * (Nm * 4))
    for i in range(Nm):
        xm[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
        if 16384 <= i < 65536:
            xm[i*4 + 2] = 0.5 * math.sin(2*math.pi*4000*i/fs)
    ov_mt = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0),
        ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.15), ("LSM", 1058827, 0.25),
        ("LSM", 1058828, 0.0), ("LSM", 1058829, 20.0), ("LSM", 1058830, 40.0), ("LSM", 1058831, 60.0),
    ]
    rm = oracle.run_box("LSM", xm, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_mt)
    print("  Attack (ch2 ON at t=16384, default ch0 MaskAtk=0.3s, ch2 MaskAtk=0.075s):")
    for dt_ms in (0, 5, 10, 20, 40, 75, 150, 300, 600):
        t0 = 16384 + int(dt_ms * 48)
        re = sum(rm[(t0+k+352)*4] * math.cos(2*math.pi*521*(t0+k)/fs) for k in range(512)) * 2 / 512
        im = sum(rm[(t0+k+352)*4] * math.sin(2*math.pi*521*(t0+k)/fs) for k in range(512)) * 2 / 512
        v_eff = math.hypot(re, im) * vfs0 * hv521
        print(f"    +{dt_ms:3d} ms: v_eff={v_eff:.6f} m/s")
    print("  Release (ch2 OFF at t=65536, default MaskRel=0.3s):")
    for dt_ms in (0, 20, 50, 100, 150, 200, 300, 500, 800):
        t0 = 65536 + int(dt_ms * 48)
        re = sum(rm[(t0+k+352)*4] * math.cos(2*math.pi*521*(t0+k)/fs) for k in range(512)) * 2 / 512
        im = sum(rm[(t0+k+352)*4] * math.sin(2*math.pi*521*(t0+k)/fs) for k in range(512)) * 2 / 512
        v_eff = math.hypot(re, im) * vfs0 * hv521
        print(f"    +{dt_ms:3d} ms: v_eff={v_eff:.6f} m/s")

    print("\n=== 3. Check if ch0 or ch2 MaskAttack/MaskRelease/MaskAttackFast controls attack/release ===")
    for name, extra in [
        ("default", []),
        ("ch0 MaskAtk=0.01", [("LSM", 1058823, 0.01)]),
        ("ch2 MaskAtk=0.01", [("LSM", 1060871, 0.01)]),
        ("ch0 MaskRel=0.05", [("LSM", 1058824, 0.05)]),
        ("ch2 MaskRel=0.05", [("LSM", 1060872, 0.05)]),
        ("ch2 MaskAtkFast=1", [("LSM", 1060891, 1.0)]),
    ]:
        r = oracle.run_box("LSM", xm, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_mt + extra)
        def ve(t0):
            re = sum(r[(t0+k+352)*4] * math.cos(2*math.pi*521*(t0+k)/fs) for k in range(512)) * 2 / 512
            im = sum(r[(t0+k+352)*4] * math.sin(2*math.pi*521*(t0+k)/fs) for k in range(512)) * 2 / 512
            return math.hypot(re, im) * vfs0 * hv521
        print(f"  {name:20s}: atk(+20ms)={ve(16384+960):.5f}, atk(+75ms)={ve(16384+3600):.5f}, rel(+100ms)={ve(65536+4800):.5f}")

if __name__ == "__main__":
    main()
