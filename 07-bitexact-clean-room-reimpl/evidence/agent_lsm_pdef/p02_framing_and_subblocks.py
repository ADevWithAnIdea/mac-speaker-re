import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    print("=== 1. Block-size sweep around 256 on loud signal (CompRes=0, VelOnly) ===")
    N = 4096
    xl4 = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        xl4[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*i/48000)

    ov_vel = [
        ("LSM", 1048580, 0.0), # ControlSamplePeak = 0
        ("LSM", 1048581, 0.0), # ControlDisplacement = 0
        ("LSM", 1048582, 1.0), # ControlVelocity = 1
        ("LSM", 1048583, 0.0), # ControlPower = 0
        ("LSM", 1048584, 0.0), # ControlTemperature = 0
        ("LSM", 1048587, 0.0), # CompensateResonators = 0
    ]
    ref512 = oracle.run_box("LSM", xl4, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
    for bs in (16, 64, 128, 192, 240, 255, 256, 257, 300, 384, 512, 768, 1024):
        r = oracle.run_box("LSM", xl4, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov_vel)
        c = oracle.compare_f32(ref512, r)
        print(oracle.fmt_cmp(f"  VelOnly bs={bs:4d} vs 512", c))

    print("\n=== 2. Check PeakOnly and TempOnly block-size sensitivity ===")
    # PeakOnly: 1.5 * sin(100 Hz) on ch0
    xp4 = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        xp4[i*4 + 0] = 1.5 * math.sin(2*math.pi*100*i/48000)
    ov_pk = [
        ("LSM", 1048580, 1.0), # Peak=1
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0), # CompRes=0
    ]
    ref_pk = oracle.run_box("LSM", xp4, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    for bs in (16, 64, 128, 256, 512):
        r = oracle.run_box("LSM", xp4, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov_pk)
        print(oracle.fmt_cmp(f"  PeakOnly bs={bs:4d} vs 512", oracle.compare_f32(ref_pk, r)))

    # Also PeakOnly with UseFastPeakSampleControl=1
    ov_fpk = ov_pk + [("LSM", 1048590, 1.0)]
    ref_fpk = oracle.run_box("LSM", xp4, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_fpk)
    for bs in (16, 64, 128, 256, 512):
        r = oracle.run_box("LSM", xp4, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov_fpk)
        print(oracle.fmt_cmp(f"  FastPeakOnly bs={bs:4d} vs 512", oracle.compare_f32(ref_fpk, r)))

    # TempOnly: 2 seconds of 4kHz @ 0.8 on ch2 (tweeter heats up in < 0.3s)
    Nt = 48000
    xt4 = array.array("f", [0.0] * (Nt * 4))
    for i in range(Nt):
        xt4[i*4 + 2] = 0.8 * math.sin(2*math.pi*4000*i/48000)
    ov_tmp = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 1.0), # Temp=1
        ("LSM", 1048587, 0.0),
    ]
    ref_tmp = oracle.run_box("LSM", xt4, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_tmp)
    ref_tmp_off = oracle.run_box("LSM", xt4, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
    print(oracle.fmt_cmp("  TempOnly vs Off (confirm active)", oracle.compare_f32(ref_tmp_off, ref_tmp)))
    for bs in (16, 64, 128, 256, 512):
        r = oracle.run_box("LSM", xt4, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov_tmp)
        print(oracle.fmt_cmp(f"  TempOnly bs={bs:4d} vs 512", oracle.compare_f32(ref_tmp, r)))

    print("\n=== 3. Check where VelOnly starts differing from identity on quiet->loud ramp ===")
    # Quiet for 2000 samples, then 521 Hz at 0.5 starting at sample 2000
    xr4 = array.array("f", [0.0] * (4096 * 4))
    for i in range(2000, 4096):
        xr4[i*4 + 0] = 0.5 * math.sin(2*math.pi*521*(i-2000)/48000)
    r_v = oracle.run_box("LSM", xr4, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
    r_0 = oracle.run_box("LSM", xr4, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
    for i in range(4096):
        if r_v[i*4] != r_0[i*4]:
            print(f"  First diff on delayed-onset 521Hz (onset=2000, delay=352->2352): frame={i}, Poff={r_0[i*4]:.6e}, Pdef={r_v[i*4]:.6e}")
            break
    # Check if channels 1,2,3 are affected when only ch0 is driven!
    for ch in range(4):
        diffs = sum(1 for i in range(4096) if r_v[i*4+ch] != r_0[i*4+ch])
        print(f"  ch{ch} diffs when only ch0 driven (VelOnly): {diffs}")

if __name__ == "__main__":
    main()
