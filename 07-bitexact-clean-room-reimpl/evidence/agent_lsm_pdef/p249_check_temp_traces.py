import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
ov_tmp = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]

# 1. Tweeter 4kHz@0.25
Nt_tw = int(6.0 * SR); xtt = array.array("f", [0.0]*(Nt_tw*4))
for i in range(Nt_tw):
    xtt[i*4+0] = 0.01*math.sin(2*math.pi*1000*i/SR)
    xtt[i*4+2] = (0.25 if i < int(3*SR) else 0.01)*math.sin(2*math.pi*4000*i/SR)
ref_tw = oracle.deinterleave(oracle.run_box("LSM", xtt, 4, block_size=256, protection="default", overrides=ov_tmp), 4)[2]
got_tw = oracle.deinterleave(Stage10bLSMPdef.from_lsm_params(ps, overrides=ov_tmp).process_interleaved(xtt, 4, block_size=256), 4)[2]
print("=== Tweeter 4kHz@0.25 ===")
for b in [183, 184, 185, 186, 187, 190, 250, 375, 380, 385, 390, 395, 396, 398, 400, 410, 500]:
    i0, i1 = b*256, (b+1)*256
    ro = math.sqrt(sum(ref_tw[k]**2 for k in range(i0,i1))/256)/(0.25/math.sqrt(2))
    rg = math.sqrt(sum(got_tw[k]**2 for k in range(i0,i1))/256)/(0.25/math.sqrt(2))
    print(f"  b={b:3d}: or={ro:.4f}, got={rg:.4f}")

# 2. Woofer 1kHz@0.85
Nt_wf = int(8.0 * SR); xtw = array.array("f", [0.0]*(Nt_wf*4))
for i in range(Nt_wf):
    xtw[i*4+0] = (0.85 if i < int(6*SR) else 0.05)*math.sin(2*math.pi*1000*i/SR)
    xtw[i*4+2] = 0.01*math.sin(2*math.pi*4000*i/SR)
ref_wf = oracle.deinterleave(oracle.run_box("LSM", xtw, 4, block_size=256, protection="default", overrides=ov_tmp), 4)[0]
got_wf = oracle.deinterleave(Stage10bLSMPdef.from_lsm_params(ps, overrides=ov_tmp).process_interleaved(xtw, 4, block_size=256), 4)[0]
print("\n=== Woofer 1kHz@0.85 ===")
for b in [212, 213, 214, 215, 216, 220, 250, 560, 570, 575, 580, 585, 590, 595, 600, 620, 800]:
    i0, i1 = b*256, (b+1)*256
    ro = math.sqrt(sum(ref_wf[k]**2 for k in range(i0,i1))/256)/(0.85/math.sqrt(2))
    rg = math.sqrt(sum(got_wf[k]**2 for k in range(i0,i1))/256)/(0.85/math.sqrt(2))
    print(f"  b={b:3d}: or={ro:.4f}, got={rg:.4f}")
