import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

def eval_case(label, x, in_ch, params, overrides=None, block_size=512, ref_override=None):
    if ref_override is not None:
        ref = ref_override
    else:
        ref = oracle.run_box("LSM", x, in_ch=in_ch, mvsc=1.0, block_size=block_size,
                             protection="default", pilot="off", overrides=overrides)
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=overrides)
    pred = st.process_interleaved(x, in_ch=in_ch, block_size=block_size)
    res = oracle.compare_f32(ref, pred)
    print(oracle.fmt_cmp(label, res))
    return res, ref, pred

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    fs = 48000.0

    print("=== 1. QUIET REGIME (must be 0 ULP BYTE-EXACT across block sizes!) ===")
    N = 4096
    xq = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        xq[i*4 + 0] = 1e-4 * math.sin(2*math.pi*200*i/fs)
        xq[i*4 + 1] = 1e-4 * math.sin(2*math.pi*500*i/fs)
        xq[i*4 + 2] = 1e-4 * math.sin(2*math.pi*2000*i/fs)
        xq[i*4 + 3] = 1e-4 * math.sin(2*math.pi*5000*i/fs)
    xq[0] = 1e-4; xq[1] = -0.5e-4; xq[2] = 0.7e-4; xq[3] = -0.3e-4
    for bs in (1, 7, 16, 256, 512):
        eval_case(f"quiet 4ch bs={bs:3d}", xq, 4, params, block_size=bs)

    print("\n=== 2. ISOLATED FastPeak (UseFastPeak=1) ===")
    xfp = array.array("f", [0.0] * (4096 * 4))
    for i in range(4096):
        xfp[i*4 + 0] = 0.01 + (1.99 if i == 2048 else 0.0)
        xfp[i*4 + 1] = 1.5 * math.sin(2*math.pi*100*i/fs)
    ov_fp = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 1.0),
    ]
    eval_case("FastPeak (impulse + 100Hz@1.5)", xfp, 4, params, overrides=ov_fp)

    print("\n=== 3. ISOLATED PeakOnly (UseFastPeak=0) ===")
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]
    # Single impulse
    xi = array.array("f", [0.0] * (4096 * 4)); xi[2048 * 4] = 2.0
    eval_case("PeakOnly single impulse (2.0)", xi, 4, params, overrides=ov_pk)
    # 2-tone (450 + 900 Hz @ 0.9, 0.5)
    x2t = array.array("f", [0.0] * (8192 * 4))
    for i in range(8192):
        x2t[i*4] = 0.9 * math.cos(2*math.pi*450*i/fs) + 0.5 * math.cos(2*math.pi*900*i/fs)
    eval_case("PeakOnly 2-tone (450+900Hz)", x2t, 4, params, overrides=ov_pk)

    print("\n=== 4. ISOLATED VelOnly (saturated chord & unsaturated 521Hz) ===")
    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ]
    xv = array.array("f", [0.0] * (8192 * 4))
    for i in range(8192):
        xv[i*4 + 0] = 0.2 * math.sin(2*math.pi*521*i/fs)
        xv[i*4 + 1] = 0.1 * math.sin(2*math.pi*600*i/fs)
    eval_case("VelOnly 521Hz@0.2 + 600Hz@0.1 (CompRes=0)", xv, 4, params, overrides=ov_vel)
    eval_case("VelOnly 521Hz@0.2 + 600Hz@0.1 (CompRes=1)", xv, 4, params,
              overrides=[("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)])

    print("\n=== 5. ISOLATED TempOnly (tweeter 4kHz @ 0.25 for 6s + cooldown) ===")
    Nt = int(6.0 * fs)
    xt = array.array("f", [0.0] * (Nt * 4))
    for i in range(Nt):
        xt[i*4 + 0] = 0.01 * math.sin(2*math.pi*1000*i/fs)
        xt[i*4 + 2] = (0.25 if i < int(3.0 * fs) else 0.01) * math.sin(2*math.pi*4000*i/fs)
    ov_tmp = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
    ]
    eval_case("TempOnly tweeter 4kHz@0.25 (6s)", xt, 4, params, overrides=ov_tmp)

    print("\n=== 6. FULL REAL CAPTURES (09_ControlFreak -> 10_LSM, Pdef) ===")
    for cap in ("system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef",
                "system_sounds_v050_Pdef", "speech_v050_Pdef", "music_synth_v050_Pdef"):
        in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
        ref = oracle.read_f32(oracle.CAPTURES_DIR / cap / "10_LSM.f32")
        res, _, pred = eval_case(cap, in_cf, 4, params, ref_override=ref)
        # Also print per-channel SNR!
        ch_snrs = []
        for ch in range(4):
            rc = oracle.compare_f32(array.array("f", ref[ch::4]), array.array("f", pred[ch::4]))
            ch_snrs.append(f"ch{ch}={rc['snr_db']:.1f}dB")
        print("   per-ch:", ", ".join(ch_snrs))

if __name__ == "__main__":
    main()
