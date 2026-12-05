import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    fs = 48000.0

    print("=== 1. Check Stage10b impulse response when Band 0 is fixed at 1.0 and Bands 1..3 are -11 dB! ===")
    # Drive 400+600+900 Hz chord with IgnoreLow=1, IgnoreHigh=1, MaxAtt=11 dB -> measure 150, 300, 450, 600, 900, 1950 Hz!
    N = 8192
    x = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x[i*4] = 0.2 * (math.sin(2*math.pi*400*i/fs) + math.sin(2*math.pi*600*i/fs) + math.sin(2*math.pi*900*i/fs)) + \
                 0.01 * (math.sin(2*math.pi*150*i/fs) + math.sin(2*math.pi*300*i/fs) + math.sin(2*math.pi*1950*i/fs))
    ov = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
    ref = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov)
    pred = st.process_interleaved(x, in_ch=4, block_size=512)
    print("  Chord + probes:", oracle.fmt_cmp("", oracle.compare_f32(ref, pred)))
    for f in (150, 300, 400, 600, 900, 1950):
        def amp(buf, off=0):
            re = sum(buf[(i+off)*4]*math.cos(2*math.pi*f*i/fs) for i in range(4096, 7296))
            im = sum(buf[(i+off)*4]*math.sin(2*math.pi*f*i/fs) for i in range(4096, 7296))
            return math.hypot(re, im) * 2 / 3200
        a0, ar, ap = amp(x, 0), amp(ref, 352), amp(pred, 352)
        print(f"    f={f:4d} Hz: g_ref={ar/a0:.5f} ({20*math.log10(ar/a0):+6.2f}dB) | g_pred={ap/a0:.5f} ({20*math.log10(ap/a0):+6.2f}dB)")

    print("\n=== 2. What IS inside system_sounds_v100_Pdef at blk 20..25 (t=5120..6400)? ===")
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")[:8192*4]
    ref_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "10_LSM.f32")[:8192*4]
    poff_sys = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    # Check spectrum of poff_sys in blk 16..20 vs blk 21..25 (dominant frequency!)
    for name, s, e in [("blk 16-20 [4096..5120]", 4096, 5120), ("blk 21-25 [5376..6400]", 5376, 6400)]:
        L = e - s
        bins = []
        for k in range(1, 40):
            f = k * fs / L
            re = sum(poff_sys[i*4]*math.cos(2*math.pi*k*i/L) for i in range(s, e))
            im = sum(poff_sys[i*4]*math.sin(2*math.pi*k*i/L) for i in range(s, e))
            a0 = math.hypot(re, im) * 2 / L
            re_r = sum(ref_sys[i*4]*math.cos(2*math.pi*k*i/L) for i in range(s, e))
            im_r = sum(ref_sys[i*4]*math.sin(2*math.pi*k*i/L) for i in range(s, e))
            ar = math.hypot(re_r, im_r) * 2 / L
            if a0 > 0.01:
                bins.append((f, a0, ar/a0))
        print(f"  {name} dominant freqs (>0.01):")
        for f, a0, gr in sorted(bins, key=lambda t: -t[1])[:8]:
            print(f"    f={f:6.1f} Hz: amp={a0:.5f}, g_ref={gr:.5f} ({20*math.log10(gr):+6.2f} dB)")

    print("\n=== 3. Check speech_v100_Pdef ch2 level & spectrum where masking fires (frames 1024..8192) ===")
    in_sp = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Pdef" / "09_ControlFreak.f32")[:16384*4]
    ref_sp = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Pdef" / "10_LSM.f32")[:16384*4]
    poff_sp = oracle.run_box("LSM", in_sp, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    ov_nm = [("LSM", 1058828, 100.0), ("LSM", 1058829, 110.0), ("LSM", 1058830, 120.0), ("LSM", 1058831, 130.0)]
    ref_sp_nm = oracle.run_box("LSM", in_sp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_nm)
    for blk in range(4, 32):
        s = blk * 256; e = s + 256
        r0 = math.sqrt(sum(poff_sp[i*4]**2 for i in range(s, e))/256)
        rd = math.sqrt(sum(ref_sp[i*4]**2 for i in range(s, e))/256)
        rn = math.sqrt(sum(ref_sp_nm[i*4]**2 for i in range(s, e))/256)
        tw2 = math.sqrt(sum(in_sp[i*4+2]**2 for i in range(s, e))/256)
        if r0 > 0.01 and abs(rd - rn) > 1e-3:
            print(f"  sp blk {blk:2d}: ch0 g_def={20*math.log10(rd/r0):+6.2f}dB vs g_nomask={20*math.log10(rn/r0):+6.2f}dB | ch2_rms={tw2:.4f} ({20*math.log10(tw2+1e-9):+5.1f} dBFS)")

    print("\n=== 4. Test ch2 masker on speech_v100: what frequency band on ch2 triggers ME3=64.28 dB?! ===")
    # Test ch2 4kHz @ 0.1 (-20 dBFS) with DEFAULT MaskAttack/MaskRelease (NO overrides on MaskAtk/Rel!)
    ov_vdef = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0), ("LSM", 1058838, 36.0)]
    Ns = 48000
    for f_tw in (1000, 2000, 3000, 4000, 6000, 8000, 10000):
        xt = array.array("f", [0.0] * (Ns * 4))
        for i in range(Ns):
            xt[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/fs)
            xt[i*4 + 2] = 0.1 * math.sin(2*math.pi*f_tw*i/fs)
        rt = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vdef)
        re = sum(rt[i*4]*math.cos(2*math.pi*521*i/fs) for i in range(36000, 44000))*2/8000
        im = sum(rt[i*4]*math.sin(2*math.pi*521*i/fs) for i in range(36000, 44000))*2/8000
        print(f"  DEFAULT params: ch2 {f_tw:5d} Hz @ -20 dBFS -> ch0 521Hz amp_out={math.hypot(re,im):.6f} (unmasked=0.0195)")

if __name__ == "__main__":
    main()
