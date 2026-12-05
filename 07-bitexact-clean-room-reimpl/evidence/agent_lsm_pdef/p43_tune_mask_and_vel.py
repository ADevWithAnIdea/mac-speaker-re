import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    fs = 48000.0

    print("=== 1. Check ch2 spectrum & masking in system_sounds_v100_Pdef (frames 0..16384) ===")
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32")[:16384*4]
    ref_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "10_LSM.f32")[:16384*4]
    poff_sys = oracle.run_box("LSM", in_sys, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    st_def = Stage10bLSMPdef.from_lsm_params(params)
    pred_def = st_def.process_interleaved(in_sys, 4, 512)
    ov_nm = [("LSM", 1058828, 100.0), ("LSM", 1058829, 110.0), ("LSM", 1058830, 120.0), ("LSM", 1058831, 130.0),
             ("LSM", 1059852, 100.0), ("LSM", 1059853, 110.0), ("LSM", 1059854, 120.0), ("LSM", 1059855, 130.0)]
    pred_nm = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_nm).process_interleaved(in_sys, 4, 512)

    print("  blk | g_ref(dB) | pred_def(dB) | pred_nm(dB) | ch2_rms(dBFS)")
    for blk in range(8, 32):
        s, e = blk*256, (blk+1)*256
        r0 = math.sqrt(sum(poff_sys[i*4]**2 for i in range(s, e))/256)
        rr = math.sqrt(sum(ref_sys[i*4]**2 for i in range(s, e))/256)
        pd = math.sqrt(sum(pred_def[i*4]**2 for i in range(s, e))/256)
        pn = math.sqrt(sum(pred_nm[i*4]**2 for i in range(s, e))/256)
        tw = math.sqrt(sum(in_sys[i*4+2]**2 for i in range(s, e))/256)
        if r0 > 1e-4:
            print(f"  {blk:3d} |  {20*math.log10(rr/r0):+6.2f}   |    {20*math.log10(pd/r0):+6.2f}    |   {20*math.log10(pn/r0):+6.2f}    |  {20*math.log10(tw+1e-12):+6.1f}")

    print("\n=== 2. Check ch2 FFT bin powers in system_sounds blk 10..15 vs speech blk 5..8! ===")
    in_sp = oracle.read_f32(oracle.CAPTURES_DIR / "speech_v100_Pdef" / "09_ControlFreak.f32")[:8192*4]
    def inspect_ch2_fft(label, buf, blk):
        s = blk * 256
        w = [0.5*(1 - math.cos(2*math.pi*i/256)) for i in range(256)]
        seg = [buf[(s+i)*4+2] * w[i] for i in range(256)]
        # DFT bins 16..53 (3000..10000 Hz)
        vfs = 11.89
        scale = (vfs * vfs) / (96.0 * 128.0)
        dbs = []
        for k in range(16, 54):
            re = sum(seg[n]*math.cos(2*math.pi*k*n/256) for n in range(256))
            im = -sum(seg[n]*math.sin(2*math.pi*k*n/256) for n in range(256))
            pk = (re*re + im*im) * scale
            dbs.append(10*math.log10(max(pk, 1e-18)) + 92.49)
        print(f"  {label:22s}: mean={sum(dbs)/len(dbs):+6.1f}, min={min(dbs):+6.1f}, p10={sorted(dbs)[3]:+6.1f}, p25={sorted(dbs)[9]:+6.1f}, med={sorted(dbs)[19]:+6.1f}, max={max(dbs):+6.1f}")
        print(f"    bins 16..35 (3..6.5k): {[round(v) for v in dbs[:20]]}")
        print(f"    bins 36..53 (6.7..10k): {[round(v) for v in dbs[20:]]}")

    for blk in (10, 14, 18):
        inspect_ch2_fft(f"sys blk {blk}", in_sys, blk)
    for blk in (5, 16, 20):
        inspect_ch2_fft(f"speech blk {blk}", in_sp, blk)

if __name__ == "__main__":
    main()
