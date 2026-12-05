"""Probe 163: Isolate real-capture zero-masking residual, VelocityReleaseTime/DisplacementReleaseTime,
VelOnly b0 cut, DispOnly 16.5dB bug, and Peak+Vel+Disp sequential cascade!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; BS = 256

print("=== 1. Which sub-limiters are active & causing error on system_sounds / music_synth / speech (ch2/3=0)? ===")
for cap in ["system_sounds_v100_Pdef", "music_synth_v100_Pdef", "speech_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    in_m = array.array("f", in_cf)
    for i in range(0, len(in_m), 4):
        in_m[i+2] = 0.0; in_m[i+3] = 0.0
    print(f"  --- {cap} (ch2/3=0) ---")
    ref_off = oracle.run_box("LSM", in_m, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
        overrides=[("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0)])
    for sub, pk, dp, vl, tp in [
        ("PeakOnly", 1,0,0,0), ("DispOnly", 0,1,0,0), ("VelOnly", 0,0,1,0), ("TempOnly", 0,0,0,1), ("All", 1,1,1,1)
    ]:
        ov = [("LSM",1048580,float(pk)),("LSM",1048581,float(dp)),("LSM",1048582,float(vl)),
              ("LSM",1048583,0.0),("LSM",1048584,float(tp))]
        ref = oracle.run_box("LSM", in_m, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)
        pred = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(in_m, in_ch=4, block_size=256)
        r_pr = oracle.compare_f32(ref, pred)
        r_act = oracle.compare_f32(ref, ref_off)
        sp = r_pr["snr_db"]; ma = r_pr["max_abs"]; sa = r_act["snr_db"]
        print(f"    {sub:10s}: Pred vs Ref={sp:6.2f}dB (max={ma:.5f}) | Activity (Ref vs Poff)={sa:6.2f}dB")

print("\n=== 2. Check VelocityReleaseTime (1048600) & DisplacementReleaseTime (1048599) vs FastReleaseTime (1048577)! ===")
# Short 521Hz burst (0.05s on, 0.25s quiet probe) -> measure exact release tau on VelOnly & DispOnly!
N = int(0.35 * fs)
for mode, freq, amp, ov_base in [
    ("VelOnly 521Hz",  521.0, 0.40, [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]),
    ("DispOnly 80Hz",   80.0, 0.80, [("LSM",1048580,0.0),("LSM",1048581,1.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),("LSM",1058818,0.00015)]),
]:
    x = array.array("f", [0.0]*(4*N))
    for i in range(N):
        a = amp if i < 1536 else 0.01
        x[4*i+0] = a * math.sin(2*math.pi*freq*i/fs)
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
        overrides=[("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)])[0::4]
    print(f"  --- {mode} ---")
    for label, ex in [
        ("default (FR=200,VR=500,DR=50,LB=100)", []),
        ("FastRel=50 (1048577=50)",   [("LSM",1048577,50.0)]),
        ("LowBandRel=500(1048594=500)",[("LSM",1048594,500.0)]),
        ("VelRel=50  (1048600=50)",   [("LSM",1048600,50.0)]),
        ("DispRel=500(1048599=500)",  [("LSM",1048599,500.0)]),
    ]:
        y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_base+ex)[0::4]
        gs = []
        for b in [6, 10, 15, 25, 40]:
            num=den=0.0; base=b*BS
            for k in range(180,256): u=y0[base+k]; num+=y[base+k]*u; den+=u*u
            gs.append(f"b{b}:{num/den:.4f}" if den>1e-12 else f"b{b}:?")
        print(f"    {label:38s}: " + "  ".join(gs))

print("\n=== 3. Check Stress DispOnly CR=1 (16.53dB) & Peak+Disp+Vel (18.11dB) block-by-block! ===")
N2 = 4096
xs = array.array("f", [0.0]*(4*N2))
for i in range(N2):
    xs[4*i+0] = 1.15*math.sin(2*math.pi*100*i/fs) + 0.35*math.sin(2*math.pi*521*i/fs)
ov_d = [("LSM",1048580,0.0),("LSM",1048581,1.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)]
yr = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_d)[0::4]
yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_d).process_interleaved(xs, in_ch=4, block_size=256)[0::4]
y0 = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
    overrides=[("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)])[0::4]
print("  Stress ch0 DispOnly CR=1 (RMS per block, ref vs pred vs unlim):")
for b in range(1, 14):
    s = slice(b*BS, (b+1)*BS)
    rr = math.sqrt(sum(v*v for v in yr[s])/BS)
    rp = math.sqrt(sum(v*v for v in yp[s])/BS)
    r0 = math.sqrt(sum(v*v for v in y0[s])/BS)
    # Also project onto 100Hz and 521Hz in ref vs pred!
    def proj(arr, freq):
        sc = ss = 0.0; w = 2*math.pi*freq/fs
        for k in range(BS):
            v = arr[b*BS+k]; sc += v*math.cos(w*(b*BS+k)); ss += v*math.sin(w*(b*BS+k))
        return 2.0*math.hypot(sc, ss)/BS
    g100_r = proj(yr, 100)/max(proj(y0, 100), 1e-6); g100_p = proj(yp, 100)/max(proj(y0, 100), 1e-6)
    g521_r = proj(yr, 521)/max(proj(y0, 521), 1e-6); g521_p = proj(yp, 521)/max(proj(y0, 521), 1e-6)
    print(f"    b={b:2d}: rms ref={rr:.4f} pred={rp:.4f} (u={r0:.4f}) | g100 ref={g100_r:.4f} pred={g100_p:.4f} | g521 ref={g521_r:.4f} pred={g521_p:.4f}")

print("\n=== 4. Check Stress ch0 Peak+Vel CR=1 (sequential vs parallel!) ===")
ov_pv = [("LSM",1048580,1.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)]
yr2 = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pv)[0::4]
yp2 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pv).process_interleaved(xs, in_ch=4, block_size=256)[0::4]
for b in [6, 10, 14]:
    def proj(arr, freq):
        sc = ss = 0.0; w = 2*math.pi*freq/fs
        for k in range(BS):
            v = arr[b*BS+k]; sc += v*math.cos(w*(b*BS+k)); ss += v*math.sin(w*(b*BS+k))
        return 2.0*math.hypot(sc, ss)/BS
    g100_r = proj(yr2, 100)/max(proj(y0, 100), 1e-6); g100_p = proj(yp2, 100)/max(proj(y0, 100), 1e-6)
    g521_r = proj(yr2, 521)/max(proj(y0, 521), 1e-6); g521_p = proj(yp2, 521)/max(proj(y0, 521), 1e-6)
    print(f"    Peak+Vel b={b:2d}: g100 ref={g100_r:.4f} pred={g100_p:.4f} | g521 ref={g521_r:.4f} pred={g521_p:.4f}")
