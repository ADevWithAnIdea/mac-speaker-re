import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage02_virtbass import Stage02VirtBass, design_butt_hp_f32, design_butt_lp_f32


def main():
    params = oracle.get_box_params("AID37_general", "VirtBass")
    N = 48000
    s30 = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.5 * math.sin(2.0 * math.pi * 30.0 * i / 48000.0)
        s30[2*i] = v; s30[2*i+1] = v

    # 1. Compare ORACLE(bs=1) vs ORACLE(bs=48) vs ORACLE(bs=512) on f=30 Hz ALC=0!
    print("=== 1. Oracle self-comparison across block sizes on f=30 Hz, amp=0.5, Mon=3, ALC=0 ===")
    o1 = oracle.run_box("VirtBass", s30, block_size=1, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)])
    o24 = oracle.run_box("VirtBass", s30, block_size=24, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)])
    o48 = oracle.run_box("VirtBass", s30, block_size=48, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)])
    o512 = oracle.run_box("VirtBass", s30, block_size=512, overrides=[("VirtBass", 1, 3.0), ("VirtBass", 0, 0.0)])
    print("  Oracle bs=1  vs bs=24 :", oracle.compare_f32(o1, o24)["snr_db"], "dB, max_abs=", oracle.compare_f32(o1, o24)["max_abs"])
    print("  Oracle bs=1  vs bs=48 :", oracle.compare_f32(o1, o48)["snr_db"], "dB, max_abs=", oracle.compare_f32(o1, o48)["max_abs"])
    print("  Oracle bs=48 vs bs=512:", oracle.compare_f32(o48, o512)["snr_db"], "dB, max_abs=", oracle.compare_f32(o48, o512)["max_abs"])

    # Compare OUR Stage02VirtBass bs=1 vs bs=48!
    st1 = Stage02VirtBass.from_virtbass_params(params, overrides={1: 3.0, 0: 0.0})
    p1 = st1.process_interleaved(s30, block_size=1)
    st48 = Stage02VirtBass.from_virtbass_params(params, overrides={1: 3.0, 0: 0.0})
    p48 = st48.process_interleaved(s30, block_size=48)
    print("\n  Our    bs=1  vs bs=48 :", oracle.compare_f32(p1, p48)["snr_db"], "dB, max_abs=", oracle.compare_f32(p1, p48)["max_abs"])
    print("  Oracle vs Our  (bs=1) :", oracle.compare_f32(o1, p1)["snr_db"], "dB, max_abs=", oracle.compare_f32(o1, p1)["max_abs"])
    print("  Oracle vs Our  (bs=48):", oracle.compare_f32(o48, p48)["snr_db"], "dB, max_abs=", oracle.compare_f32(o48, p48)["max_abs"])

    # 2. Check spectrum of (o1 - p1) and (o48 - p48) on f=30 Hz!
    #    Is the error at 30 Hz (fundamental), 90 Hz (3rd harm), 150 Hz (5th harm), or broadband float32 noise?!
    print("\n=== 2. Harmonic analysis of residual (oracle - pred) on f=30 Hz (second half) ===")
    for tag, ref, pr in [("bs=1", o1, p1), ("bs=48", o48, p48)]:
        rL = oracle.deinterleave(ref, 2)[0][24000:]
        pL = oracle.deinterleave(pr, 2)[0][24000:]
        err = [rL[i] - pL[i] for i in range(len(rL))]
        print(f"  [{tag}]")
        for f_h in (30, 60, 90, 150, 210, 270, 330):
            # DFT bin at f_h (exact integer cycles in 24000 samples = 0.5s!)
            re_r = sum(rL[i] * math.cos(2*math.pi*f_h*i/48000) for i in range(len(rL))) * 2 / len(rL)
            im_r = sum(rL[i] * math.sin(2*math.pi*f_h*i/48000) for i in range(len(rL))) * 2 / len(rL)
            re_e = sum(err[i] * math.cos(2*math.pi*f_h*i/48000) for i in range(len(err))) * 2 / len(err)
            im_e = sum(err[i] * math.sin(2*math.pi*f_h*i/48000) for i in range(len(err))) * 2 / len(err)
            mr = math.hypot(re_r, im_r)
            me = math.hypot(re_e, im_e)
            print(f"    f={f_h:3d} Hz: |ref|={mr:.4e}  |err|={me:.4e}  rel={me/max(mr,1e-30):.3e}")


if __name__ == "__main__":
    main()
