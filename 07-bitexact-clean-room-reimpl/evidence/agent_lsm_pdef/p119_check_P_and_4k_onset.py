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

# 1. Check p118's exact 24-sample 6000 Hz burst with ps=0, P=48, 49, 50, 52, 56, 64 vs Oracle!
# Oracle from p118:
#   r= +0: 0.22676, +8: 0.73805, +16: 0.99101, +32: 0.99101, +40: 0.30118, +48: 0.07028, +64: 0.04259, +96: 0.04180, +160: 0.04137
a241 = math.exp(-241.0*math.log(100.0)/(5.0*48.0))
def sim_burst(r_center, P):
    # u(r) = 8.0 * w(r - r_center) * sin(2*pi*6000*(r - r_center)/fs)
    z1 = z2 = 0.0; pk = 0.0
    for r in range(0, 448):
        k = r - r_center
        if -12 <= k <= 12:
            w = 0.5*(1.0 + math.cos(math.pi*k/12.0))
            u = 8.0 * w * math.sin(2.0*math.pi*6000.0*k/fs)
        else:
            u = 0.0
        vv = u * vfs
        y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
        if r >= P and abs(y) > pk: pk = abs(y)
    if pk <= 0.95*vlim0: gt = 1.0
    else:
        x = pk/vlim0; L = vlim0*(1.0 - 0.05*math.exp(-20.0*(x - 0.95)))
        gt = L / pk
    g8 = 0.0410
    return (0.99*gt) if gt < g8 else (gt - a241*(gt - g8))

rs = [0, 8, 16, 32, 40, 48, 64, 96, 160]
print("      " + " ".join(f"{r:+7d}" for r in rs))
print("  OR:  0.2268  0.7381  0.9910  0.9910  0.3012  0.0703  0.0426  0.0418  0.0414")
for P in [44, 48, 50, 52, 54, 56]:
    vals = [sim_burst(r, P) for r in rs]
    print(f"P={P:2d}: " + " ".join(f"{v:7.4f}" for v in vals))

# 2. WAIT A SECOND! On 4000 Hz, WHAT IF b9 runs H_v on [0..447] with ZERO-INIT,
#    AND THEN checks [48..447] AFTER subtracting/multiplying by something, OR what if
#    4000 Hz ONSET (b0..b5) reveals whether b0..b5 uses P=48 or P=160?!
#    LET'S CHECK 4000 Hz ON b0..b8 STARTING AT t_in = 1000 (clean onset in the middle of silence)!
print("\n=== 4000 Hz amp=2.0 starting at t_in = 1696 (t_out = 2048 = b8 + 0)! ===")
N = 4096
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]
for start_out in [2048, 2048+48, 2048+160, 2048+256]:
    t0_in = start_out - 352
    x = array('f', [0.0]*(4*N))
    for i in range(t0_in, N): x[4*i] = 2.0 * math.sin(2.0*math.pi*4000.0*(i - t0_in)/fs)
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    gs = []
    for b in [7, 8, 9, 10, 11]:
        num=den=0.0
        for k in range(200, 255):
            t = b*256+k
            if t >= start_out + 16:
                u = 2.0 * math.sin(2.0*math.pi*4000.0*(t - start_out)/fs)
                num += y[t]*u; den += u*u
        gs.append(num/den if den > 1e-6 else -1.0)
    print(f"  start_out=b8+{start_out-2048:3d}: b7..11 = " + " ".join(f"{v:8.5f}" for v in gs))
