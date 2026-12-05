import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

# Probe 1: VelOnly single impulse (1.0) at i = 2048 -> output center = 2048 + 352 = 2400!
# Print y_or - y_pr around lag = -160 (i = 2240) and lag = +160 (i = 2560)!
N = 4096
xi = array('f', [0.0]*(4*N))
xi[2048*4] = 1.0
ov_vel = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
]
yo = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_vel)[0::4]
yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_vel).process_interleaved(xi, in_ch=4, block_size=256)[0::4]

print("=== VelOnly impulse (1.0): yo vs yp around lag = -160 (i=2240) and lag = +160 (i=2560) ===")
for lag in [-162, -161, -160, -159, -158, 158, 159, 160, 161, 162]:
    i = 2400 + lag
    print(f"  lag={lag:+4d} (i={i}): yo={yo[i]:+.8e}  yp={yp[i]:+.8e}  diff={yo[i]-yp[i]:+.8e}")

# Probe 2: Even cleaner! Drive PeakOnly with 450 Hz (B1) @ 1.4 on blk 4..7 so g_1 ≈ 0.70, g_2 = 1.0,
# AND add a delta impulse of 0.01 at i = 2048 (output center = 2400) — subtract run WITHOUT delta!
# That gives the EXACT impulse response sum_b g_b h_b[lag] = delta[lag] - (1-g_1)*h_1[lag]!!
x_base = array('f', [0.0]*(4*N))
x_plus = array('f', [0.0]*(4*N))
for i in range(512, N):
    v = 1.4 * math.sin(2*math.pi*450.0*i/fs)
    x_base[4*i] = v
    x_plus[4*i] = v
x_plus[2048*4] += 0.001  # tiny delta so g_1 barely changes? Even better: test VelOnly Sat521 + tiny delta at i=2048!
# On VelOnly Sat521 with MaxVelAtten=12dB: B1 AND B2 are BOTH saturated (fixed g_1, g_2? Wait: B1+B2 cancels h[160]!).
# What about PeakOnly 450 Hz @ 1.4 (only B1 cut!) + tiny delta 1e-4 at i=2048 where sin(450)=0 (doesn't change peak!)?
ov_pk = [
    ("LSM", 1048583, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048580, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048590, 0.0), ("LSM", 1048587, 0.0),
]
# Find zero-crossing of 450 Hz near i=2048
zc = min(range(2000, 2100), key=lambda i: abs(math.sin(2*math.pi*450.0*i/fs)))
eps = 0.01
x_plus = array('f', x_base)
x_plus[zc*4] += eps
yb = oracle.run_box("LSM", x_base, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
yp2 = oracle.run_box("LSM", x_plus, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
c0 = zc + 352
print(f"\n=== Direct differential impulse response of B1 (450Hz@1.4 + {eps} delta at zc={zc}, center={c0}) ===")
# Compute theoretical h_1[lag] for lag = -162..162
W1 = [0.0]*161
W1[2] = 0.5; W1[3] = 1.0
def h1_idft(lag):
    return (2.0 * (W1[2]*math.cos(2*math.pi*2*lag/320.0) + W1[3]*math.cos(2*math.pi*3*lag/320.0))) / 320.0
# Estimate (1 - g1) from lag = 0: (yp2[c0] - yb[c0])/eps = 1 - (1-g1)*h1(0)
resp0 = (yp2[c0] - yb[c0]) / eps
one_minus_g1 = (1.0 - resp0) / h1_idft(0)
print(f"  At lag=0: resp={resp0:.6f}, h1(0)={h1_idft(0):.6f} => 1-g1 = {one_minus_g1:.6f}")
for lag in [-162, -161, -160, -159, -158, -1, 0, 1, 158, 159, 160, 161, 162]:
    r = (yp2[c0 + lag] - yb[c0 + lag]) / eps
    if lag == 0: r -= 1.0
    h1_est = -r / one_minus_g1
    print(f"  lag={lag:+4d}: h1_oracle={h1_est:+.7f}   h1_idft={h1_idft(lag):+.7f}   ratio={h1_est/h1_idft(lag) if abs(h1_idft(lag))>1e-6 else 0:+.4f}")
