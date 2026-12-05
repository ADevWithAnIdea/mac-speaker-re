import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")

def snr_db(ref, got):
    return 10*math.log10(sum(r*r for r in ref)/max(sum((r-g)**2 for r,g in zip(ref,got)), 1e-30))

# 1. Check n_clamped_all == 1 on speech_v100, speech_v050, bass_sines, music_synth(ch2=0), system_sounds!
print("=== 1. CHECK n_clamped_all == 1 ===")
for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "speech_v050_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    ref = oracle.read_f32(oracle.CAPTURES_DIR / cap / "10_LSM.f32")
    st = Stage10bLSMPdef.from_lsm_params(ps)
    got = st.process_interleaved(in_cf, 4, block_size=256)
    print(f"  {cap:26s}: {snr_db(ref, got):6.2f} dB")

in_bs = oracle.read_f32(oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "09_ControlFreak.f32")
ref_bs = oracle.run_box("LSM", in_bs, 4, block_size=256, protection="default")
st_bs = Stage10bLSMPdef.from_lsm_params(ps)
got_bs = st_bs.process_interleaved(in_bs, 4, block_size=256)
print(f"  {'bass_sines':26s}: {snr_db(ref_bs, got_bs):6.2f} dB")

# 2. Diagnose probe11 VelOnly + ch2 WN@-42dBFS (seed=7, amp0=0.25) block-by-block!
print("\n=== 2. DIAGNOSE probe11 VelOnly + ch2 WN@-42dBFS (seed=7, amp0=0.25) ===")
rng = random.Random(7)
xvm = array.array("f", [0.0] * (24000 * 4))
wn_amp = 10.0 ** (-42.0 / 20.0)
for i in range(24000):
    xvm[i * 4 + 0] = 0.25 * math.sin(2.0 * math.pi * 521.0 * i / SR)
    xvm[i * 4 + 2] = wn_amp * rng.gauss(0.0, 1.0)
ov = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
yo = oracle.deinterleave(oracle.run_box("LSM", xvm, 4, block_size=256, protection="default", overrides=ov), 4)[0]
st2 = Stage10bLSMPdef.from_lsm_params(ps, overrides=ov)
yg = oracle.deinterleave(st2.process_interleaved(xvm, 4, block_size=256), 4)[0]
print(f"  Full SNR = {snr_db(yo, yg):.2f} dB")
for b in [2, 5, 10, 15, 20, 30, 40, 60, 80, 90]:
    i0, i1 = b*256, (b+1)*256
    ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(yg[k]**2 for k in range(i0,i1))/256)
    print(f"  b={b:2d}: or={ro:.5f}, got={rg:.5f} (ratio={rg/ro:.4f})")

# 3. Diagnose sweep_m6_v100 ch2!
print("\n=== 3. DIAGNOSE sweep_m6_v100 ch2 ===")
in_sw = oracle.read_f32(oracle.CAPTURES_DIR / "sweep_m6_v100_Pdef" / "09_ControlFreak.f32")
ref_sw = oracle.deinterleave(oracle.read_f32(oracle.CAPTURES_DIR / "sweep_m6_v100_Pdef" / "10_LSM.f32"), 4)
st_sw = Stage10bLSMPdef.from_lsm_params(ps)
got_sw = oracle.deinterleave(st_sw.process_interleaved(in_sw, 4, block_size=256), 4)
print(f"  sweep_m6 ch2 SNR = {snr_db(ref_sw[2], got_sw[2]):.2f} dB")
for b in range(0, len(ref_sw[2])//256, 60):
    i0, i1 = b*256, (b+1)*256
    ro = math.sqrt(sum(ref_sw[2][k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(got_sw[2][k]**2 for k in range(i0,i1))/256)
    if ro > 0.005:
        print(f"  b={b:4d}: ch2 or={ro:.5f}, got={rg:.5f} (ratio={rg/ro:.4f})")
