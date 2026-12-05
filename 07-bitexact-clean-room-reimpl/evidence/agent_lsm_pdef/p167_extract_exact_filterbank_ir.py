"""Probe 167: Extract Oracle's EXACT 5-band filterbank impulse responses h_0[n] and h_4[n] & DFT spectrum!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; pb = 1034 * 1024

# Single impulse at t=1024 (in chunk 4 -> output centered at 1024+352 = 1376!)
N = 4096
x = array.array("f", [0.0] * (4 * N))
x[4 * 1024 + 0] = 1.0

ov_base = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0),
           ("LSM",pb+22,60.0),("LSM",pb+9,1e-6),("LSM",1048577,10000.0),("LSM",1048594,10000.0)]

# 1) Extract h_0[n]: VelIgnoreLow=1, VelIgnoreHigh=0 -> Band 0 has g=1.0, Bands 1..4 have g=0.001!
# Wait: attack ramp is 160 samples, so put a loud pre-trigger impulse at t=512 (or steady tone?) to already be at g=0.001!
# Even cleaner: put a 521Hz burst at t=0..512 (saturates Bands 1..4 to g=0.001, and with FastRelease=10000ms they STAY at 0.001!)
# Actually, let's check both a clean impulse at t=1024 with VelLimit=1e-6 (so g=0.001 from t=1024-192 onward!)
# Wait: at t=1024, attack ramp finishes at 1024+160 -> output center is 1024+352, so entire 320-tap kernel [1376-160..1376+160] = [1216..1536] is AFTER ramp finishes!
# Let's verify g=0.001 is flat across [1216..1536] by ALSO running with VelIgnoreLow=0, VelIgnoreHigh=0 (all 5 bands = 0.001)!
ov_all = ov_base + [("LSM",pb+23,0.0),("LSM",pb+24,0.0)]
ov_b0  = ov_base + [("LSM",pb+23,1.0),("LSM",pb+24,0.0)]
ov_b4  = ov_base + [("LSM",pb+23,0.0),("LSM",pb+24,1.0)]

y_all = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_all)[0::4]
y_b0  = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_b0)[0::4]
y_b4  = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_b4)[0::4]

p_all = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_all).process_interleaved(x, in_ch=4, block_size=256)[0::4]
p_b0  = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_b0).process_interleaved(x, in_ch=4, block_size=256)[0::4]
p_b4  = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_b4).process_interleaved(x, in_ch=4, block_size=256)[0::4]

# Exact h_0 = (y_b0 - y_all) / (1 - 0.001)!!
c = 1024 + 352  # 1376
h0_ref  = [(y_b0[c + lag] - y_all[c + lag]) / 0.999 for lag in range(-200, 201)]
h0_pred = [(p_b0[c + lag] - p_all[c + lag]) / 0.999 for lag in range(-200, 201)]
h4_ref  = [(y_b4[c + lag] - y_all[c + lag]) / 0.999 for lag in range(-200, 201)]
h4_pred = [(p_b4[c + lag] - p_all[c + lag]) / 0.999 for lag in range(-200, 201)]

# Check non-zero support of h0_ref and h4_ref!
nz0 = [lag for lag in range(-200, 201) if abs(h0_ref[lag + 200]) > 1e-7]
nz4 = [lag for lag in range(-200, 201) if abs(h4_ref[lag + 200]) > 1e-7]
print(f"h0_ref non-zero lag support: [{min(nz0)} .. {max(nz0)}] (len={max(nz0)-min(nz0)+1}), sum={sum(h0_ref):.6f}")
print(f"h4_ref non-zero lag support: [{min(nz4)} .. {max(nz4)}] (len={max(nz4)-min(nz4)+1}), sum={sum(h4_ref):.6f}")

# Check symmetry h0_ref[+lag] vs h0_ref[-lag]!
asym0 = max(abs(h0_ref[200+lag] - h0_ref[200-lag]) for lag in range(1, 180))
print(f"h0_ref symmetry max|h[+k]-h[-k]| = {asym0:.2e}")

# Compare h0_ref vs h0_pred at lags 0, 1, 2, 10, 40, 80, 120, 150, 158, 159, 160, 161!
print("\n=== h0_ref vs h0_pred sample-by-sample ===")
for lag in [-161, -160, -159, -158, -120, -80, -40, -10, -1, 0, 1, 10, 40, 80, 120, 158, 159, 160, 161]:
    r = h0_ref[200+lag]; p = h0_pred[200+lag]
    print(f"  lag={lag:+4d}: ref={r:+.8f}  pred={p:+.8f}  diff={p-r:+.8f}  ratio={r/p if abs(p)>1e-9 else 0:.6f}")

# Compute exact DTFT of h0_ref and h4_ref at fine frequency grid (25 Hz steps)!
print("\n=== Exact DTFT H0(f) of h0_ref vs h0_pred (0..600 Hz in 25 Hz steps) ===")
for f in range(0, 625, 25):
    w = 2.0 * math.pi * f / fs
    Hr = sum(h0_ref[200+lag] * math.cos(w * lag) for lag in range(-180, 181))
    Hp = sum(h0_pred[200+lag] * math.cos(w * lag) for lag in range(-180, 181))
    print(f"  f={f:4d}Hz: H0_ref={Hr:+.6f}  H0_pred={Hp:+.6f}  diff={Hp-Hr:+.6f}")

# Also compute 320-pt DFT bins k=0..16 of h0_ref and h4_ref!
print("\n=== 320-pt DFT bins k=0..16 of h0_ref & h4_ref (df=150 Hz) ===")
for k in range(17):
    w = 2.0 * math.pi * k / 320.0
    H0k = sum(h0_ref[200+lag] * math.cos(w * lag) for lag in range(-160, 161))
    H4k = sum(h4_ref[200+lag] * math.cos(w * lag) for lag in range(-160, 161))
    print(f"  k={k:2d} ({k*150:4d}Hz): H0={H0k:+.6f}  H4={H4k:+.6f}")
