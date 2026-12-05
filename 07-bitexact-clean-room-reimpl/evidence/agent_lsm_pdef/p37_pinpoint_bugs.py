import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    fs = 48000.0

    print("=== 1. Why did CR=1 ch1 (600 Hz @ 0.1) give pred=0.0123 vs ref=0.0162? ===")
    xv = array.array("f", [0.0] * (8192 * 4))
    for i in range(8192):
        xv[i*4 + 1] = 0.1 * math.sin(2*math.pi*600*i/fs)
    ov = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 1.0)]
    ref = oracle.run_box("LSM", xv, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
    poff = oracle.run_box("LSM", xv, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 1.0)])
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov)
    pred = st.process_interleaved(xv, in_ch=4, block_size=512)
    print(f"  ch1 comp coeffs: {st.cfg_c.ch[1].comp_b0:.6f}, {st.cfg_c.ch[1].comp_b1:.6f}, {st.cfg_c.ch[1].comp_b2:.6f}, {st.cfg_c.ch[1].comp_a1:.6f}, {st.cfg_c.ch[1].comp_a2:.6f}")
    print(f"  ch1 rdc={st.cfg_c.ch[1].rdc_ohms:.4f}, bl={st.cfg_c.ch[1].bl_tm:.4f}, mms={st.cfg_c.ch[1].mms_grams:.4f}, vfs={st.cfg_c.ch[1].volts_full_scale:.4f}, vlim0={st.cfg_c.ch[1].velocity_limit[0]:.6f}")
    for blk in range(0, 24, 2):
        s = blk * 256; e = s + 256
        r0 = math.sqrt(sum(poff[i*4+1]**2 for i in range(s, e)) / 256)
        rr = math.sqrt(sum(ref[i*4+1]**2 for i in range(s, e)) / 256)
        rp = math.sqrt(sum(pred[i*4+1]**2 for i in range(s, e)) / 256)
        if r0 > 1e-5:
            print(f"  blk {blk:2d}: poff={r0:.5f}, g_ref={rr/r0:.5f} ({20*math.log10(rr/r0):+6.2f}dB), g_pred={rp/r0:.5f} ({20*math.log10(rp/r0):+6.2f}dB)")

    print("\n=== 2. Check spectrum of system_sounds_v100_Pdef at blk 12 (2560..3328) and blk 22 (5632..6144) ===")
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")[:16384*4]
    ref_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "10_LSM.f32")[:16384*4]
    poff_sys = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    st2 = Stage10bLSMPdef.from_lsm_params(params)
    pred_sys = st2.process_interleaved(in_sys, in_ch=4, block_size=512)
    for name, s, e in [("blk 12-13 [3072..3584]", 3072, 3584), ("blk 21-24 [5376..6400]", 5376, 6400)]:
        print(f"  --- {name} ---")
        # Compute energy in 5 frequency bins (150, 450, 600, 900, 1950 Hz) via DFT!
        L = e - s
        for f in (150, 300, 450, 600, 750, 900, 1200, 1950):
            def amp(buf):
                re = sum(buf[i*4]*math.cos(2*math.pi*f*i/fs) for i in range(s, e))
                im = sum(buf[i*4]*math.sin(2*math.pi*f*i/fs) for i in range(s, e))
                return math.hypot(re, im) * 2 / L
            a0, ar, ap = amp(poff_sys), amp(ref_sys), amp(pred_sys)
            if a0 > 1e-4:
                print(f"    f={f:4d} Hz: in={a0:.5f} | g_ref={ar/a0:.4f} ({20*math.log10(ar/a0):+6.2f}dB) | g_pred={ap/a0:.4f} ({20*math.log10(ap/a0):+6.2f}dB)")

    print("\n=== 3. Check FastPeak ch0 exact snap-to-1.0 threshold! ===")
    xfp = array.array("f", [0.0] * (4096 * 4))
    for i in range(4096):
        xfp[i*4 + 0] = 0.01 + (1.99 if i == 2048 else 0.0)
    ov_fp = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 1.0),
    ]
    ref_fp = oracle.run_box("LSM", xfp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_fp)
    # Find last sample where ref_fp != 0.01!
    for i in range(2400, 3200):
        g = ref_fp[i*4] / 0.01
        if abs(g - 1.0) < 1e-6:
            print(f"  FastPeak snapped to 1.0 at out={i} (dt={i-2400}): prev g={ref_fp[(i-1)*4]/0.01:.8f} (1-g={1.0 - ref_fp[(i-1)*4]/0.01:.3e})")
            for k in range(i - 5, i + 3):
                print(f"    out={k} (dt={k-2400}): g={ref_fp[k*4]/0.01:.8f}")
            break

if __name__ == "__main__":
    main()
