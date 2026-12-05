import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10a_lsm_poff import Stage10aLSMPoff

def test_quiet_and_captures():
    print("=== 1. Quiet signal: Pdef vs Poff (4ch input & 2ch input) ===")
    # 4ch quiet impulse + sine
    N = 4096
    x4 = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x4[i*4 + 0] = 1e-4 * math.sin(2*math.pi*200*i/48000)
        x4[i*4 + 1] = 1e-4 * math.sin(2*math.pi*500*i/48000)
        x4[i*4 + 2] = 1e-4 * math.sin(2*math.pi*2000*i/48000)
        x4[i*4 + 3] = 1e-4 * math.sin(2*math.pi*5000*i/48000)
    x4[0] = 1e-4
    x4[1] = -0.5e-4
    x4[2] = 0.7e-4
    x4[3] = -0.3e-4

    ref_poff = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    ref_pdef = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
    print(oracle.fmt_cmp("quiet 4ch Pdef vs Poff (bs=512)", oracle.compare_f32(ref_poff, ref_pdef)))

    # Also test quiet 4ch Pdef across block sizes
    for bs in (1, 2, 3, 4, 8, 15, 16, 17, 32, 64, 128, 256, 512):
        r = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off")
        c_pdef = oracle.compare_f32(ref_pdef, r)
        c_poff = oracle.compare_f32(oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=bs, protection="off", pilot="off"), r)
        print(f"  quiet bs={bs:3d}: vs Pdef(512)={c_pdef['diffs']} diffs (max_ulp={c_pdef['max_ulp']}), vs Poff(bs)={c_poff['diffs']} diffs (max_ulp={c_poff['max_ulp']})")

    print("\n=== 2. Loud active-limiting signal: block-size invariance ===")
    # 521 Hz at 0.5 FS on ch0 (triggers velocity limiter!) + 100 Hz at 1.2 FS on ch1 (triggers peak limiter!)
    N_loud = 4096
    xl4 = array.array("f", [0.0] * (N_loud * 4))
    for i in range(N_loud):
        xl4[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/48000)
        xl4[i*4 + 1] = 1.2 * math.sin(2*math.pi*100*i/48000)
        xl4[i*4 + 2] = 1.3 * math.sin(2*math.pi*4000*i/48000)
        xl4[i*4 + 3] = 0.3 * math.sin(2*math.pi*3000*i/48000)
    ref_loud_512 = oracle.run_box("LSM", xl4, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
    ref_loud_poff = oracle.run_box("LSM", xl4, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
    print(oracle.fmt_cmp("loud 4ch Pdef vs Poff (confirm limiting)", oracle.compare_f32(ref_loud_poff, ref_loud_512)))
    for bs in (1, 2, 3, 4, 8, 15, 16, 17, 32, 64, 128, 256):
        r = oracle.run_box("LSM", xl4, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off")
        c = oracle.compare_f32(ref_loud_512, r)
        print(oracle.fmt_cmp(f"  loud bs={bs:3d} vs 512", c))

    print("\n=== 3. Real captures (09_ControlFreak -> 10_LSM, Pdef vs Poff, and sub-block ablations) ===")
    for cap in ("system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef",
                "system_sounds_v050_Pdef", "speech_v050_Pdef", "music_synth_v050_Pdef"):
        cdir = oracle.CAPTURES_DIR / cap
        in_cf = oracle.read_f32(cdir / "09_ControlFreak.f32")
        out_lsm = oracle.read_f32(cdir / "10_LSM.f32")
        r_pdef = oracle.run_box("LSM", in_cf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
        r_poff = oracle.run_box("LSM", in_cf, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off")
        print(f"\n[{cap}] frames={len(in_cf)//4}")
        print(" ", oracle.fmt_cmp("oracle(Pdef) vs captured 10_LSM", oracle.compare_f32(out_lsm, r_pdef)))
        print(" ", oracle.fmt_cmp("oracle(Pdef) vs oracle(Poff)   ", oracle.compare_f32(r_poff, r_pdef)))
        # Ablate each protection mechanism individually to see which ones fire!
        for name, ov in [
            ("Peak=0", [("LSM", 1048580, 0.0)]),
            ("Vel=0 ", [("LSM", 1048582, 0.0)]),
            ("Temp=0", [("LSM", 1048584, 0.0)]),
            ("All3=0", [("LSM", 1048580, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]),
        ]:
            r_ov = oracle.run_box("LSM", in_cf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
            c_vs_pdef = oracle.compare_f32(r_pdef, r_ov)
            c_vs_poff = oracle.compare_f32(r_poff, r_ov)
            print(f"    {name}: vs Pdef={c_vs_pdef['diffs']} diffs (SNR={c_vs_pdef['snr_db']:.1f}dB, max={c_vs_pdef['max_abs']:.2e}) | vs Poff={c_vs_poff['diffs']} diffs (max_ulp={c_vs_poff['max_ulp']})")

if __name__ == "__main__":
    test_quiet_and_captures()
