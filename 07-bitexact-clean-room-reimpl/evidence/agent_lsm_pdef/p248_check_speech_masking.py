import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")

def snr_db(ref, got):
    return 10*math.log10(sum(r*r for r in ref)/max(sum((r-g)**2 for r,g in zip(ref,got)), 1e-30))

# First check if speech_v100 has ANY masking at all in Oracle (compare ref vs Oracle(ch2=ch3=0))!
for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "speech_v050_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    ref = oracle.read_f32(oracle.CAPTURES_DIR / cap / "10_LSM.f32")
    chs = oracle.deinterleave(in_cf, 4)
    N = len(chs[0]); z = array.array("f", [0.0]*N)
    inp0 = oracle.interleave([chs[0], chs[1], z, z])
    ref0 = oracle.run_box("LSM", inp0, 4, block_size=256, protection="default")
    st0 = Stage10bLSMPdef.from_lsm_params(ps)
    got0 = st0.process_interleaved(inp0, 4, block_size=256)
    r_chs = oracle.deinterleave(ref, 4); r0_chs = oracle.deinterleave(ref0, 4); g0_chs = oracle.deinterleave(got0, 4)
    print(f"  {cap:25s}: Oracle(orig vs ch2=0) ch0={snr_db(r_chs[0], r0_chs[0]):6.2f} dB | Stage10b(ch2=0) ch0={snr_db(r0_chs[0], g0_chs[0]):6.2f} dB")
