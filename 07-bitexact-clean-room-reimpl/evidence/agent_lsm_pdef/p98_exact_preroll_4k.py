import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
]

rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
vlim0 = params[1058825]["val"]
g0 = bl/(rdc*mms); d1 = (rms + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0

# Check 4000 Hz (pure Band 4!) AND 150 Hz (pure Band 0!) AND 1950 Hz (pure Band 4!)
# Measure g_or[blk] for blk = 16..22 AND compare to Stage10b g_pr[blk] AND exact sim_for_pre!
N = 8192
for freq, amp in [(150.0, 1.5), (450.0, 0.5), (1950.0, 1.5), (4000.0, 2.5)]:
    x = array('f', [0.0]*(4*N))
    for i in range(512, N):
        env = min(1.0, (i - 512) / 500.0)
        x[4*i] = env * amp * math.sin(2*math.pi*freq*(i - 512)/fs)
    yo = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    yu = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v).process_interleaved(x, in_ch=4, block_size=256)[0::4]
    print(f"\n=== f={freq} Hz (@{amp}) ===")
    for blk in range(16, 22):
        i0 = blk*256
        pk = max(range(i0+160, i0+256), key=lambda i: abs(yu[i]))
        go = yo[pk]/yu[pk]; gp = yp[pk]/yu[pk]
        print(f"  blk {blk}: g_or={go:.6f}  g_pr={gp:.6f}  diff={go-gp:+.6f}  (ratio={go/gp:.6f})")

# Wait! Why did p97 get 5% error? Compute vmax for 4000 Hz at blk 16..18 for pre = 0, 160, 192, 256, 320!
print("\n=== Direct check of g_wf = vlim0 / vmax at 4000 Hz (blk 16, 17, 18) vs g_or = (0.145341, 0.146032, 0.144569) ===")
freq, amp = 4000.0, 2.5
for pre in [0, 32, 64, 96, 128, 159, 160, 161, 162, 164, 168, 176, 192, 224, 256]:
    gs = []
    for blk in [16, 17, 18]:
        z1 = z2 = 0.0
        # Output at blk*256 uses u_band from blk*256 - 192, which is centered at blk*256 - 352!
        # Wait: in Stage10b, during chunk blk, u_band[i] is centered at blk*256 + i - 160,
        # and is DELAYED by 192 samples so it outputs in blk+1 (at i=192..255 of blk and i=0..191 of blk+1)!
        # AHA!! At blk*256 + 160..255, the gain applied is FROM CHUNK `blk` (which analyzed u_band centered at blk*256 - 160)!
        t0 = blk*256 - 160 - 512
        for k in range(-pre, 0):
            vv = amp * math.sin(2*math.pi*freq*(t0 + k)/fs) * vfs
            y = bv0 * vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
        vmax = 0.0
        for k in range(0, 256):
            vv = amp * math.sin(2*math.pi*freq*(t0 + k)/fs) * vfs
            y = bv0 * vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
            if abs(y) > vmax: vmax = abs(y)
        gs.append(0.99 * vlim0 / vmax)
    print(f"  pre={pre:3d}: 0.99*g_wf = ({gs[0]:.6f}, {gs[1]:.6f}, {gs[2]:.6f})")
