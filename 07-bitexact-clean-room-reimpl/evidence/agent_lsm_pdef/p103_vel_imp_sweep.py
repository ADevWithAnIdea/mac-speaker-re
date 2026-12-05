import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
vlim0 = params[1058825]["val"]
g0 = bl/(rdc*mms); d1 = (rms + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0

# 1. Measure Oracle g_band[4] on blk 7, 8, 9, 10 for impulse at i_imp = 1856..2112 (step 16)
# Use a tiny 6kHz probe ONLY on blk 7..10? No, 6kHz probe is fine if amp=1e-4 so it doesn't perturb H_v!
ov_vel = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
          ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048586, 0.0),
          ("LSM", 1048587, 0.0), ("LSM", 1048590, 0.0)]
ov_poff = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
           ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048586, 0.0),
           ("LSM", 1048587, 0.0), ("LSM", 1048590, 0.0)]

N = 4096
probe = [1e-4 * math.sin(2.0*math.pi*6000.0*n/fs) for n in range(N)]

def measure_g4(i_imp):
    x4 = array('f', [0.0]*(N*4))
    for n in range(N): x4[n*4] = probe[n]
    x4[i_imp*4] += 20.0
    yo = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_vel)
    yp = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_poff)
    # Also run WITHOUT impulse to get pure probe output!
    # Wait: impulse response of filterbank is zero outside i_imp+352 +/- 160!
    # Better: run WITH +probe and -probe (subtract and /2) to extract EXACT gain g4[t] at every sample!
    x4m = array('f', [0.0]*(N*4))
    for n in range(N): x4m[n*4] = -probe[n]
    x4m[i_imp*4] += 20.0
    yom = oracle.run_box("LSM", x4m, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_vel)
    ypm = oracle.run_box("LSM", x4m, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_poff)
    # (yo - yom) / (yp - ypm) = exact g4[t]!
    gs = []
    for blk in [7, 8, 9, 10]:
        num = den = 0.0
        for k in range(200, 250):
            t = blk*256 + k
            do = yo[t*4] - yom[t*4]
            dp = yp[t*4] - ypm[t*4]
            num += do*dp; den += dp*dp
        gs.append(num/den)
    return gs

print("i_imp  t_out(b8+r)   g[b7]     g[b8]     g[b9]     g[b10]")
for imp in [1856, 1888, 1920, 1951, 1952, 1968, 1984, 2000, 2016, 2032, 2048, 2064, 2080, 2096, 2111, 2112]:
    gs = measure_g4(imp)
    print(f"{imp:5d}  {imp+352:4d}(+{imp+352-2048:3d})  {gs[0]:.6f}  {gs[1]:.6f}  {gs[2]:.6f}  {gs[3]:.6f}")
