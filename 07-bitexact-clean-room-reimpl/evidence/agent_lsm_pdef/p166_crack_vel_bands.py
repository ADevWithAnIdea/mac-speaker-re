"""Probe 166: Directly measure Oracle's exact 5-band filterbank W_0(f), W_4(f), and g_min saturation law!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; BS = 256; N = 4096
pb = 1034 * 1024
ov_v0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_00 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]

def steady_g(freq, amp, ov):
    x = array.array("f", [0.0]*(4*N))
    for i in range(512, N): x[4*i+0] = amp * math.sin(2*math.pi*freq*(i-512)/fs)
    yr = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_00)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(x, in_ch=4, block_size=256)[0::4]
    nr = np_ = den = 0.0
    for i in range(2560, 3840): u=y0[i]; nr+=yr[i]*u; np_+=yp[i]*u; den+=u*u
    return nr/den, np_/den

print("=== 1. Directly measure Oracle W_0(f)+W_4(f) via saturated VelOnly (MaxVelAtten=60dB, g_min=0.001, amp=0.9)! ===")
# With MaxVelAtten=60dB (pid pb+22 = 60) and VelLimit0=0.001 (pid pb+9 = 0.001), Bands 1,2,3 all saturate to g=0.001!
# So g_steady(f) = W_0(f)*1.0 + W_4(f)*1.0 + (1 - W_0 - W_4)*0.001  ==>  EXACT W_0(f) + W_4(f)!!
ov_sat = ov_v0 + [("LSM", pb+22, 60.0), ("LSM", pb+9, 0.001)]
print("  freq     W_oracle    W_pred     diff     (Note: BandCenters = 160, 400, 600, 900, 2000 Hz)")
for freq in [150, 160, 180, 200, 225, 250, 275, 300, 325, 350, 375, 400, 450, 521, 600, 750, 900, 1000, 1100, 1200, 1400, 1600, 1800, 1950, 2000]:
    gr, gp = steady_g(float(freq), 0.90, ov_sat)
    print(f"  {freq:5d}Hz: {gr:+.6f}  {gp:+.6f}  {gp-gr:+.6f}")

print("\n=== 2. Check why 521Hz had g_ref=0.245 < 0.2818! Sweep MaxVelAtten (6, 11, 20, 40 dB) & amp (0.45, 0.9) at 521Hz & 450Hz! ===")
for freq in [450.0, 521.0, 600.0]:
    for mva in [6.0, 11.0, 20.0, 40.0]:
        ov = ov_v0 + [("LSM", pb+22, mva)]
        gr, gp = steady_g(freq, 0.90, ov)
        gmin = 10.0 ** (-mva / 20.0)
        print(f"  f={freq:5.1f}Hz MaxVelAtten={mva:4.1f}dB (10^-dB/20={gmin:.6f}): g_ref={gr:.6f}  g_pred={gp:.6f}  g_ref/gmin={gr/gmin:.6f}")

print("\n=== 3. Check 350Hz with VelIgnoreLow=0, VelLimit0=0.04558, amp=0.50 (WHY was SNR 19.96dB?!) ===")
for amp in [0.10, 0.20, 0.30, 0.50, 0.80]:
    ov = ov_v0 + [("LSM", pb+23, 0.0)]
    gr, gp = steady_g(350.0, amp, ov)
    print(f"  350Hz VelIgnoreLow=0 amp={amp:.2f}: g_ref={gr:.6f}  g_pred={gp:.6f}  ratio={gp/gr:.6f}")
