"""Probe 165: Crack the EXACT crossover error at 188, 350, 521, 800 Hz (VelOnly & PeakOnly)!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; BS = 256
ov_v0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_v1 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)]
ov_p0 = [("LSM",1048580,1.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_00 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_01 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)]

# Print ch0 BandCenters & VelIgnoreLow/High & VelocityLimit0!
pb = 1034 * 1024
print("=== ch0 protection params ===")
for lo in [9, 10, 11, 17, 18, 19, 20, 21, 22, 23, 24]:
    print(f"  pid={pb+lo} lo={lo:2d} {params[pb+lo]['name']:28s} = {params[pb+lo]['val']}")

print("\n=== 1. Steady-state gain g_ref vs g_pred across frequencies (VelOnly CR=0 & CR=1, PeakOnly CR=0)! ===")
N = 4096
for label, ov, ov0, amp_scale in [
    ("VelOnly CR=0", ov_v0, ov_00, 1.0),
    ("VelOnly CR=1", ov_v1, ov_01, 1.0),
    ("PeakOnly CR=0", ov_p0, ov_00, 2.5),
]:
    print(f"  --- {label} ---")
    for freq, base_amp in [(150, 0.70), (200, 0.65), (250, 0.60), (300, 0.55), (350, 0.50), (450, 0.45), (521, 0.45), (600, 0.45), (800, 0.50), (1000, 0.55), (1200, 0.60), (1950, 0.80), (4000, 0.80)]:
        amp = base_amp * amp_scale
        x = array.array("f", [0.0]*(4*N))
        for i in range(512, N): x[4*i+0] = amp * math.sin(2*math.pi*freq*(i-512)/fs)
        yr = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov0)[0::4]
        yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(x, in_ch=4, block_size=256)[0::4]
        # Steady state [2560..3840]
        numr=nump=den=0.0
        for i in range(2560, 3840):
            u = y0[i]; numr += yr[i]*u; nump += yp[i]*u; den += u*u
        gr = numr/den; gp = nump/den
        rs = oracle.compare_f32(array.array("f", yr[2560:3840]), array.array("f", yp[2560:3840]))
        print(f"    f={freq:6.1f}Hz: g_ref={gr:.6f}  g_pred={gp:.6f}  ratio={gp/gr:.6f}  steady_SNR={rs['snr_db']:6.2f}dB")

print("\n=== 2. Check VelIgnoreLowBand=0 vs 1 on 350Hz, 200Hz, and music_synth (ch2/3=0)!! ===")
for vig in [0.0, 1.0]:
    ov = ov_v1 + [("LSM", pb + 23, vig)]
    x = array.array("f", [0.0]*(4*N))
    for i in range(512, N): x[4*i+0] = 0.50 * math.sin(2*math.pi*350.0*(i-512)/fs)
    yr = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_01)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(x, in_ch=4, block_size=256)[0::4]
    numr=nump=den=0.0
    for i in range(2560, 3840): u=y0[i]; numr+=yr[i]*u; nump+=yp[i]*u; den+=u*u
    rs = oracle.compare_f32(array.array("f", yr[2560:3840]), array.array("f", yp[2560:3840]))
    print(f"  350Hz VelIgnoreLow={int(vig)}: g_ref={numr/den:.6f} g_pred={nump/den:.6f} steady_SNR={rs['snr_db']:.2f}dB")

print("\n=== 3. WAIT A SECOND! Check VelOnly with BandCenters OVERRIDDEN (e.g. single wide band!) on 350/521/800Hz! ===")
# Check if 350/521/800Hz error disappears when tone is INSIDE a single band vs on a crossover!
for freq in [350.0, 521.0, 800.0]:
    # Move Band 2 center right onto freq!
    ov = ov_v0 + [("LSM", pb + 19, freq)]
    x = array.array("f", [0.0]*(4*N))
    for i in range(512, N): x[4*i+0] = 0.50 * math.sin(2*math.pi*freq*(i-512)/fs)
    yr = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(x, in_ch=4, block_size=256)[0::4]
    rs = oracle.compare_f32(array.array("f", yr[2560:3840]), array.array("f", yp[2560:3840]))
    print(f"  f={freq:5.1f}Hz with Band2Center={freq:5.1f}Hz: steady_SNR={rs['snr_db']:6.2f}dB")
