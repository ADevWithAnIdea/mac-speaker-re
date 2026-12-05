import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
st = Stage10bLSMPdef.from_lsm_params(ps)

# 1. Inspect exact error blocks of sweep_m6_v100 ch2
in_sw = oracle.read_f32(oracle.CAPTURES_DIR / "sweep_m6_v100_Pdef" / "09_ControlFreak.f32")
ref_sw = oracle.deinterleave(oracle.read_f32(oracle.CAPTURES_DIR / "sweep_m6_v100_Pdef" / "10_LSM.f32"), 4)
got_sw = oracle.deinterleave(st.process_interleaved(in_sw, 4, block_size=256), 4)
nb = len(ref_sw[2]) // 256
errs = sorted([(sum((ref_sw[2][k]-got_sw[2][k])**2 for k in range(b*256,(b+1)*256)), b) for b in range(nb)], reverse=True)
tot = sum(e for e,_ in errs)
print(f"=== sweep_m6 ch2 top-8 worst blocks (tot_e={tot:.5f}) ===")
for e, b in errs[:8]:
    i0, i1 = b*256, (b+1)*256
    ro = math.sqrt(sum(ref_sw[2][k]**2 for k in range(i0,i1))/256)
    rg = math.sqrt(sum(got_sw[2][k]**2 for k in range(i0,i1))/256)
    print(f"  b={b:4d} ({100*e/tot:4.1f}%): or={ro:.5f}, got={rg:.5f} (ratio={rg/max(ro,1e-9):.4f})")

# 2. Inspect exact error blocks of TempOnly woofer 1kHz@0.85 (6s heat + 2s cool)
ov_tmp = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]
Nt_wf = int(8.0 * SR)
xtw = array.array("f", [0.0] * (Nt_wf * 4))
for i in range(Nt_wf):
    xtw[i * 4 + 0] = (0.85 if i < int(6.0 * SR) else 0.05) * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    xtw[i * 4 + 2] = 0.01 * math.sin(2.0 * math.pi * 4000.0 * i / SR)
ref_w = oracle.deinterleave(oracle.run_box("LSM", xtw, 4, block_size=256, protection="default", overrides=ov_tmp), 4)[0]
st_w = Stage10bLSMPdef.from_lsm_params(ps, overrides=ov_tmp)
got_w = oracle.deinterleave(st_w.process_interleaved(xtw, 4, block_size=256), 4)[0]
print("\n=== TempOnly woofer 1kHz@0.85 gain trace ===")
for b in [155, 159, 165, 200, 212, 213, 214, 215, 216, 220, 250, 400, 580, 590, 595, 600, 620, 800, 1100, 1300]:
    i0, i1 = b*256, (b+1)*256
    amp = 0.85 if b*256 < int(6*SR) else 0.05
    ro = math.sqrt(sum(ref_w[k]**2 for k in range(i0,i1))/256) / (amp/math.sqrt(2))
    rg = math.sqrt(sum(got_w[k]**2 for k in range(i0,i1))/256) / (amp/math.sqrt(2))
    print(f"  b={b:4d}: g_or={ro:.4f}, g_got={rg:.4f}")
