import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]

# Check exact error breakdown by time window for TempOnly woofer!
Nt_wf = int(8.0 * SR); xtw = array.array("f", [0.0]*(Nt_wf*4))
for i in range(Nt_wf):
    xtw[i*4+0] = (0.85 if i < int(6*SR) else 0.05)*math.sin(2*math.pi*1000*i/SR)
    xtw[i*4+2] = 0.01*math.sin(2*math.pi*4000*i/SR)
ref_wf = oracle.deinterleave(oracle.run_box("LSM", xtw, 4, block_size=256, protection="default", overrides=ov_tmp), 4)[0]
got_wf = oracle.deinterleave(Stage10bLSMPdef.from_lsm_params(ps, overrides=ov_tmp).process_interleaved(xtw, 4, block_size=256), 4)[0]

tot = sum((r-g)**2 for r, g in zip(ref_wf, got_wf))
print(f"TempOnly woofer total err = {tot:.5f}, SNR = {10*math.log10(sum(r*r for r in ref_wf)/tot):.2f} dB")
for lbl, b0, b1 in [("soft 155..213", 155, 213), ("h1 213..225", 213, 225), ("plat1 225..575", 225, 575),
                    ("h2 575..615", 575, 615), ("plat2 615..1125", 615, 1125), ("cool 1125..1500", 1125, 1500)]:
    e = sum((ref_wf[k]-got_wf[k])**2 for k in range(b0*256, b1*256))
    print(f"  {lbl:16s}: {100*e/tot:5.1f}%  (err={e:.5f})")
for b in [575, 580, 585, 588, 590, 592, 595, 600, 605, 610]:
    i0, i1 = b*256, (b+1)*256
    ro = math.sqrt(sum(ref_wf[k]**2 for k in range(i0,i1))/256)/(0.85/math.sqrt(2))
    rg = math.sqrt(sum(got_wf[k]**2 for k in range(i0,i1))/256)/(0.85/math.sqrt(2))
    print(f"  WF b={b:3d}: or={ro:.4f}, got={rg:.4f}")
