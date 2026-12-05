"""Probe 164: Crack VelOnly root cause on 521Hz onset, frequency sweep, and real captures (ch2/3=0)!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; BS = 256
ov_v0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_v1 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)]
ov_off0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_off1 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)]

print("=== 1. VelOnly single-tone frequency sweep (amp adjusted so vel > v_lim, start=512 vs start=0, CR=0 & CR=1) ===")
for freq, amp in [(150.0, 0.90), (250.0, 0.70), (350.0, 0.50), (450.0, 0.40), (521.0, 0.45), (600.0, 0.40), (800.0, 0.50), (1200.0, 0.60), (1950.0, 0.80), (4000.0, 0.80)]:
    for st_off in [0, 512]:
        N = 4096
        x = array.array("f", [0.0]*(4*N))
        for i in range(st_off, N): x[4*i+0] = amp * math.sin(2*math.pi*freq*(i-st_off)/fs)
        ref = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v1)
        pred = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v1).process_interleaved(x, in_ch=4, block_size=256)
        r = oracle.compare_f32(ref, pred)
        # Steady state [2560..3840]
        rs = oracle.compare_f32(array.array("f", ref[2560*4:3840*4]), array.array("f", pred[2560*4:3840*4]))
        if st_off == 0:
            s0 = r["snr_db"]; ss0 = rs["snr_db"]; m0 = r["max_abs"]
        else:
            s5 = r["snr_db"]; ss5 = rs["snr_db"]; m5 = r["max_abs"]
    print(f"  f={freq:6.1f}Hz amp={amp:.2f}: start=0 full={s0:6.2f}dB steady={ss0:6.2f}dB (max={m0:.5f}) | start=512 full={s5:6.2f}dB steady={ss5:6.2f}dB (max={m5:.5f})")

print("\n=== 2. Inspect 521Hz@0.45 (start=512, CR=0 & CR=1) block-by-block gain ref vs pred! ===")
for label, ov_v, ov_0 in [("521Hz@0.45 CR=0 start=512", ov_v0, ov_off0), ("521Hz@0.45 CR=1 start=512", ov_v1, ov_off1)]:
    N = 4096
    x = array.array("f", [0.0]*(4*N))
    for i in range(512, N): x[4*i+0] = 0.45 * math.sin(2*math.pi*521.0*(i-512)/fs)
    yr = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_0)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v).process_interleaved(x, in_ch=4, block_size=256)[0::4]
    print(f"  --- {label} ---")
    for b in range(2, 15):
        numr=nump=den=0.0; base=b*BS
        for k in range(180,256): u=y0[base+k]; numr+=yr[base+k]*u; nump+=yp[base+k]*u; den+=u*u
        if den > 1e-10:
            print(f"    b={b:2d}: g_ref={numr/den:.6f}  g_pred={nump/den:.6f}  diff={nump/den - numr/den:+.6f}")

print("\n=== 3. Inspect WORST-ERROR blocks on system_sounds_v100 & music_synth_v100 (VelOnly, ch2/3=0)! ===")
for cap in ["system_sounds_v100_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    in_m = array.array("f", in_cf)
    for i in range(0, len(in_m), 4): in_m[i+2] = 0.0; in_m[i+3] = 0.0
    yr = oracle.run_box("LSM", in_m, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v1)[0::4]
    y0 = oracle.run_box("LSM", in_m, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off1)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v1).process_interleaved(in_m, in_ch=4, block_size=256)[0::4]
    nblk = len(yr) // BS
    blk_errs = []
    for b in range(nblk):
        s = slice(b*BS, (b+1)*BS)
        err2 = sum((yr[i]-yp[i])**2 for i in range(b*BS, (b+1)*BS))
        blk_errs.append((err2, b))
    blk_errs.sort(reverse=True)
    # Also compute total error energy vs sign of (|yp| - |yr|): are we OVER-cutting or UNDER-cutting?
    over_e = under_e = 0.0
    for b in range(nblk):
        er = math.sqrt(sum(yr[i]**2 for i in range(b*BS,(b+1)*BS))/BS)
        ep = math.sqrt(sum(yp[i]**2 for i in range(b*BS,(b+1)*BS))/BS)
        e2 = sum((yr[i]-yp[i])**2 for i in range(b*BS,(b+1)*BS))
        if ep < er: over_e += e2
        else: under_e += e2
    print(f"\n  --- {cap} ch0 VelOnly (ch2/3=0): overcut_err={100*over_e/(over_e+under_e):.1f}% undercut_err={100*under_e/(over_e+under_e):.1f}% ---")
    # Print top 10 worst blocks with FFT dominant freq and RMS ratios!
    seen = []
    for err2, b in blk_errs:
        if any(abs(b - sb) < 8 for sb in seen): continue
        seen.append(b)
        s0 = b*BS; s1 = (b+1)*BS
        rr = math.sqrt(sum(yr[i]**2 for i in range(s0,s1))/BS)
        rp = math.sqrt(sum(yp[i]**2 for i in range(s0,s1))/BS)
        r0 = math.sqrt(sum(y0[i]**2 for i in range(s0,s1))/BS)
        # Quick DFT peak frequency of y0 in this block (bins 1..60, df=187.5Hz)
        best_f = 0; best_p = 0.0
        for k in range(1, 64):
            sc = ss = 0.0; w = 2*math.pi*k/BS
            for m in range(BS): v = y0[s0+m]; sc += v*math.cos(w*m); ss += v*math.sin(w*m)
            p = sc*sc + ss*ss
            if p > best_p: best_p = p; best_f = k * fs / BS
        # Also compute ratio in low (<300Hz), mid (300-1500Hz), high (>1500Hz)
        print(f"    b={b:4d} (t={b*BS/fs:5.2f}s): err_rms={math.sqrt(err2/BS):.5f} | rms u={r0:.4f} ref={rr:.4f} pred={rp:.4f} (g_ref={rr/max(r0,1e-9):.3f} g_pred={rp/max(r0,1e-9):.3f}) dom_f={best_f:6.0f}Hz")
        if len(seen) >= 8: break
