import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    fs = 48000.0

    print("=== 1. FastPeak residual inspection ===")
    xfp = array.array("f", [0.0] * (4096 * 4))
    for i in range(4096):
        xfp[i*4 + 0] = 0.01 + (1.99 if i == 2048 else 0.0)
        xfp[i*4 + 1] = 1.5 * math.sin(2*math.pi*100*i/fs)
    ov_fp = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 1.0),
    ]
    ref = oracle.run_box("LSM", xfp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_fp)
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_fp)
    pred = st.process_interleaved(xfp, in_ch=4, block_size=512)
    # Check ch0 (impulse) vs ch1 (100Hz sine) separately!
    for ch in (0, 1):
        print(f"  FastPeak ch{ch}:", oracle.fmt_cmp("", oracle.compare_f32(array.array("f", ref[ch::4]), array.array("f", pred[ch::4]))))
    # Print where ch1 differs most!
    diffs1 = [(i, ref[i*4+1], pred[i*4+1], ref[i*4+1]-pred[i*4+1]) for i in range(4096) if abs(ref[i*4+1]-pred[i*4+1]) > 1e-6]
    print(f"  FastPeak ch1 first 8 big diffs (out of {len(diffs1)}):")
    for row in diffs1[:8]:
        t = row[0] - 352
        xin = xfp[t*4+1] if t >= 0 else 0.0
        print(f"    out={row[0]} (in={xin:+.6f}): ref={row[1]:+.7f} (g={row[1]/xin if abs(xin)>1e-6 else 0:.7f}), pred={row[2]:+.7f} (g={row[2]/xin if abs(xin)>1e-6 else 0:.7f}), diff={row[3]:+.2e}")

    print("\n=== 2. VelOnly (CompRes=0 vs CompRes=1) residual inspection ===")
    xv = array.array("f", [0.0] * (8192 * 4))
    for i in range(8192):
        xv[i*4 + 0] = 0.2 * math.sin(2*math.pi*521*i/fs)
        xv[i*4 + 1] = 0.1 * math.sin(2*math.pi*600*i/fs)
    for cr in (0.0, 1.0):
        ov = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, cr)]
        ref = oracle.run_box("LSM", xv, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov)
        pred = st.process_interleaved(xv, in_ch=4, block_size=512)
        for ch in (0, 1):
            # Compare full & steady [4096..7600]
            a = array.array("f", ref[ch::4]); b = array.array("f", pred[ch::4])
            c_all = oracle.compare_f32(a, b)
            c_ss  = oracle.compare_f32(a[4096:7600], b[4096:7600])
            rms_r = math.sqrt(sum(v*v for v in a[4096:7600]) / 3504)
            rms_p = math.sqrt(sum(v*v for v in b[4096:7600]) / 3504)
            print(f"  CR={int(cr)} ch{ch}: full SNR={c_all['snr_db']:5.2f}dB, ss SNR={c_ss['snr_db']:5.2f}dB | rms ref={rms_r:.6f} vs pred={rms_p:.6f} (ratio={20*math.log10(rms_p/rms_r):+.3f} dB)")

    print("\n=== 3. system_sounds_v100_Pdef block-by-block RMS ratio (ref vs pred vs poff) on ch0 ===")
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")[:16384*4]
    ref_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "10_LSM.f32")[:16384*4]
    poff_sys = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    st = Stage10bLSMPdef.from_lsm_params(params)
    pred_sys = st.process_interleaved(in_sys, in_ch=4, block_size=512)
    for blk in range(9, 32):
        s = blk * 256; e = s + 256
        r0 = math.sqrt(sum(poff_sys[i*4]**2 for i in range(s, e)) / 256)
        rr = math.sqrt(sum(ref_sys[i*4]**2 for i in range(s, e)) / 256)
        rp = math.sqrt(sum(pred_sys[i*4]**2 for i in range(s, e)) / 256)
        rd = math.sqrt(sum((ref_sys[i*4]-pred_sys[i*4])**2 for i in range(s, e)) / 256)
        if r0 > 1e-4:
            print(f"  blk {blk:2d}: g_ref={rr/r0:.4f} ({20*math.log10(rr/r0):+6.2f}dB) | g_pred={rp/r0:.4f} ({20*math.log10(rp/r0):+6.2f}dB) | err_dB={20*math.log10(rp/rr):+6.2f} | segSNR={20*math.log10(rr/(rd+1e-12)):5.1f}dB")

    print("\n=== 4. TempOnly residual inspection (gain every 0.5s: ref vs pred) ===")
    Nt = int(6.0 * fs)
    xt = array.array("f", [0.0] * (Nt * 4))
    for i in range(Nt):
        xt[i*4 + 0] = 0.01 * math.sin(2*math.pi*1000*i/fs)
        xt[i*4 + 2] = (0.25 if i < int(3.0 * fs) else 0.01) * math.sin(2*math.pi*4000*i/fs)
    ov_tmp = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
    ]
    ref_t = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_tmp)
    st_t = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_tmp)
    pred_t = st_t.process_interleaved(xt, in_ch=4, block_size=512)
    for ms in (600, 700, 800, 900, 1000, 1200, 1500, 2000, 2200, 2500, 3000, 4000, 5000, 5800):
        t0 = int(ms * 48)
        in2 = math.sqrt(sum(xt[i*4+2]**2 for i in range(t0, t0+480)))
        gr = math.sqrt(sum(ref_t[(i+352)*4+2]**2 for i in range(t0, t0+480))) / in2
        gp = math.sqrt(sum(pred_t[(i+352)*4+2]**2 for i in range(t0, t0+480))) / in2
        print(f"  t={ms/1000:4.2f}s: g_ref={20*math.log10(gr):+7.3f} dB, g_pred={20*math.log10(gp):+7.3f} dB (diff={20*math.log10(gp/gr):+6.3f} dB)")

if __name__ == "__main__":
    main()
