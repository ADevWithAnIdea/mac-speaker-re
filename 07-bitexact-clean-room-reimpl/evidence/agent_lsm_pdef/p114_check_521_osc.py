import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms_m = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
vlim0 = params[1058825]["val"]
g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0

# 1. Check PURE Band-1 (450 Hz) and PURE Band-2 (600 Hz) vs 521 Hz on VelOnly!
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]
N = 4096

def pred_sine_g(freq, amp, blk, ps, P, we):
    tb = blk*256
    z1 = z2 = 0.0; pk = 0.0
    for r in range(ps, we):
        t_in = tb + r - 352
        u = amp * math.sin(2.0*math.pi*freq*t_in/fs) if t_in >= 0 else 0.0
        vv = u * vfs
        y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
        if r >= P and abs(y) > pk: pk = abs(y)
    if pk <= 0.95*vlim0: return 1.0
    x = pk / vlim0
    L = vlim0 * (1.0 - 0.05*math.exp(-20.0*(x - 0.95)))
    return L / pk

for freq, amp in [(450.0, 0.5), (600.0, 0.5), (521.0, 0.5), (521.0, 0.1)]:
    x = array('f', [0.0]*(4*N))
    for i in range(N): x[4*i] = amp * math.sin(2.0*math.pi*freq*i/fs)
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    g_or = []
    for blk in range(8, 15):
        num = den = 0.0
        for k in range(200, 255):
            t = blk*256 + k
            u = amp * math.sin(2.0*math.pi*freq*(t - 352)/fs)
            num += y[t]*u; den += u*u
        g_or.append(num/den)
    gp = [0.99 * pred_sine_g(freq, amp, b, 0, 160, 416) for b in range(8, 15)]
    gp_nr = [pred_sine_g(freq, amp, b, 0, 160, 416) for b in range(8, 15)]
    print(f"\n=== f={freq} Hz, amp={amp} ===")
    print("  Oracle (b8..14): " + " ".join(f"{v:.6f}" for v in g_or))
    print("  0.99*wf(P=160) : " + " ".join(f"{v:.6f}" for v in gp))
    print("  1.00*wf(P=160) : " + " ".join(f"{v:.6f}" for v in gp_nr))

# 2. Check ACTUAL per-sample gain of 521 Hz (amp=0.5) on b10, b11!
x = array('f', [0.0]*(4*N))
for i in range(N): x[4*i] = 0.5 * math.sin(2.0*math.pi*521.0*i/fs)
y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
print("\n=== 521 Hz amp=0.5 gain across k=0,32,64,96,128,160,192,224,250 of b10,b11,b12 ===")
for blk in [10, 11, 12]:
    vals = []
    for k0 in [0, 32, 64, 96, 128, 160, 192, 224]:
        num=den=0.0
        for k in range(k0, k0+24):
            t = blk*256+k
            u = 0.5 * math.sin(2.0*math.pi*521.0*(t - 352)/fs)
            num += y[t]*u; den += u*u
        vals.append(f"{num/den:.5f}")
    print(f"  b{blk}: " + " ".join(vals))
