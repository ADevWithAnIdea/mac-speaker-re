"""Probe 162: Fast triage of all 3 high-leverage gaps!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; BS = 256

print("=== 1A. Isolate Stress synthetic (100Hz@1.15 + 521Hz@0.35, Thermal OFF) by sub-limiter ===")
N = int(0.5 * fs)
x_st = array.array("f", [0.0] * (4 * N))
for i in range(N):
    x_st[4*i+0] = 1.15*math.sin(2*math.pi*100*i/fs) + 0.35*math.sin(2*math.pi*521*i/fs)
    x_st[4*i+1] = 0.85*math.sin(2*math.pi*150*i/fs) + 0.30*math.sin(2*math.pi*600*i/fs)
    x_st[4*i+2] = 0.25*math.sin(2*math.pi*4000*i/fs)
    x_st[4*i+3] = 0.15*math.sin(2*math.pi*5000*i/fs)

# Also pure 100Hz@1.15 alone on ch0!
x_100 = array.array("f", [0.0] * (4 * N))
for i in range(N):
    x_100[4*i+0] = 1.15*math.sin(2*math.pi*100*i/fs)

def eval_ov(label, x, ov):
    ref = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)
    pred = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(x, in_ch=4, block_size=256)
    r = oracle.compare_f32(ref, pred)
    r0 = math.sqrt(sum(v*v for v in ref[4096::4]) / (len(ref)//4 - 1024))
    p0 = math.sqrt(sum(v*v for v in pred[4096::4]) / (len(pred)//4 - 1024))
    sn = r["snr_db"]; ma = r["max_abs"]
    print(f"  {label:38s}: SNR={sn:6.2f}dB max={ma:.5f} | ch0 rms pred={p0:.4f} ref={r0:.4f}")

# PIDs: 1048580=Peak, 1048581=Disp, 1048582=Vel, 1048583=Pow, 1048584=Temp, 1048587=CR
for name, x in [("Stress", x_st), ("100Hz@1.15", x_100)]:
    for sub, pk, dp, vl, pw, cr in [
        ("PeakOnly CR=1",      1,0,0,0,1),
        ("DispOnly CR=1",      0,1,0,0,1),
        ("VelOnly  CR=1",      0,0,1,0,1),
        ("PowOnly  CR=1",      0,0,0,1,1),
        ("Peak+Disp CR=1",     1,1,0,0,1),
        ("Peak+Disp+Vel CR=1", 1,1,1,0,1),
        ("AllNoTemp CR=1",     1,1,1,1,1),
        ("DispOnly CR=0",      0,1,0,0,0),
    ]:
        ov = [("LSM",1048580,float(pk)),("LSM",1048581,float(dp)),("LSM",1048582,float(vl)),
              ("LSM",1048583,float(pw)),("LSM",1048584,0.0),("LSM",1048587,float(cr))]
        eval_ov(f"{name:10s} {sub}", x, ov)

print("\n=== 2. Real captures with ch2/ch3 MUTED (Masking OFF) vs UNMUTED (Masking ON)! ===")
for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    # Unmuted (live Oracle)
    ref_on = oracle.run_box("LSM", in_cf, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off")
    pred_on = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(in_cf, in_ch=4, block_size=256)
    r_on = oracle.compare_f32(ref_on, pred_on)
    # Muted ch2/ch3
    in_m = array.array("f", in_cf)
    for i in range(0, len(in_m), 4):
        in_m[i+2] = 0.0; in_m[i+3] = 0.0
    ref_off = oracle.run_box("LSM", in_m, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off")
    pred_off = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(in_m, in_ch=4, block_size=256)
    r_off = oracle.compare_f32(ref_off, pred_off)
    # Also compare ref_on vs ref_off on ch0/ch1 to see how strong masking actually is!
    r_diff = oracle.compare_f32(array.array("f", ref_on[0::4]), array.array("f", ref_off[0::4]))
    s_on = r_on["snr_db"]; s_off = r_off["snr_db"]; s_m = r_diff["snr_db"]
    print(f"  {cap:26s}: MaskON={s_on:5.2f}dB  MaskOFF(ch2/3=0)={s_off:5.2f}dB  | Oracle(ON vs OFF ch0)={s_m:5.2f}dB")

print("\n=== 3. Check ALL PowerGroup PIDs and test override on TempOnly Tw 4k@0.25 (2-node & Rm=0) ===")
pg_pids = [(k, v["name"], v["val"]) for k, v in sorted(params.items()) if "Power" in v["name"]]
for k, nm, val in pg_pids:
    print(f"  pid={k:8d} {nm:38s} val={val}")

ov_t = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]
ov_0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_pg = [("LSM", k, 1000.0 if "HardLimit" in nm else (100.0 if "SoftLimit" in nm else val))
         for k, nm, val in pg_pids if "HardLimit" in nm or "SoftLimit" in nm]
N3 = int(3.5 * fs)
x_tw = array.array("f", [0.0] * (4 * N3))
for i in range(N3): x_tw[4*i+2] = 0.25 * math.sin(2*math.pi*4000*i/fs)
y0_tw = oracle.run_box("LSM", x_tw, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_0)[2::4]
for label, ex in [
    ("Tw 2-node base", []),
    ("Tw 2-node PG=1000", ov_pg),
    ("Tw 1-node Rm=0 base", [("LSM", 19461, 0.0)]),
    ("Tw 1-node Rm=0 PG=1000", [("LSM", 19461, 0.0)] + ov_pg),
]:
    y = oracle.run_box("LSM", x_tw, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t + ex)[2::4]
    drops = []
    prev = 1.0
    for b in range(2, N3 // BS):
        num = den = 0.0; base = b*BS
        for k in range(180, 256): u = y0_tw[base+k]; num += y[base+k]*u; den += u*u
        gb = num/den if den > 1e-10 else 1.0
        if gb < prev - 0.005 and gb < 0.88:
            drops.append((b, round(gb, 5)))
        prev = gb
    print(f"  {label:24s}: {drops}")
