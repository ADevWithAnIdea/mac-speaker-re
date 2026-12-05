import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms_m = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bx0 = g0/a0

# Check DispOnly on 80 Hz (amp=0.5, DispLim=0.10 mm = 1e-4 m) with FastRel=5ms and LowBandRel=5ms!
N = 4096
ov_d = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058818, 1e-4), ("LSM", 1048577, 5.0), ("LSM", 1048594, 5.0),
]
for freq, amp in [(80.0, 0.5), (150.0, 0.5), (450.0, 0.5)]:
    x = array('f', [0.0]*(4*N))
    for i in range(N): x[4*i] = amp * math.sin(2.0*math.pi*freq*i/fs)
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_d)[0::4]
    g_or = []
    for blk in [8, 9, 10, 11, 12]:
        num=den=0.0
        for k in range(200, 255):
            t = blk*256+k; u = amp*math.sin(2.0*math.pi*freq*(t-352)/fs)
            num += y[t]*u; den += u*u
        g_or.append(num/den)
    # Compare continuous H_x vs zero-init ps=0, P=160, we=416 (with C^1 soft knee vs 0.975 hard)
    dlim = 1e-4
    g_zi_soft = []
    g_cont_soft = []
    for blk in [8, 9, 10, 11, 12]:
        # zero-init
        tb = blk*256; z1=z2=0.0; pk=0.0
        for r in range(0, 416):
            u = amp*math.sin(2.0*math.pi*freq*(tb+r-352)/fs); vv = u*vfs
            yy = bx0*vv + z1; z1 = 2*bx0*vv - a1*yy + z2; z2 = bx0*vv - a2*yy
            if r >= 160 and abs(yy) > pk: pk = abs(yy)
        xn = pk/dlim; L = dlim*(1.0 - 0.05*math.exp(-20.0*(xn-0.95))) if xn > 0.95 else pk
        g_zi_soft.append(0.99 * L / pk)
        # continuous
        z1=z2=0.0; pk=0.0
        for t in range(352, tb+416):
            u = amp*math.sin(2.0*math.pi*freq*(t-352)/fs); vv = u*vfs
            yy = bx0*vv + z1; z1 = 2*bx0*vv - a1*yy + z2; z2 = bx0*vv - a2*yy
            if t >= tb+160 and abs(yy) > pk: pk = abs(yy)
        xn = pk/dlim; L = dlim*(1.0 - 0.05*math.exp(-20.0*(xn-0.95))) if xn > 0.95 else pk
        g_cont_soft.append(0.99 * L / pk)
    print(f"\n=== DispOnly f={freq} Hz ===")
    print("  Oracle      : " + " ".join(f"{v:.6f}" for v in g_or))
    print("  ZI   (0.99) : " + " ".join(f"{v:.6f}" for v in g_zi_soft))
    print("  ZI   (1.00) : " + " ".join(f"{v/0.99:.6f}" for v in g_zi_soft))
    print("  CONT (0.99) : " + " ".join(f"{v:.6f}" for v in g_cont_soft))
    print("  CONT (1.00) : " + " ".join(f"{v/0.99:.6f}" for v in g_cont_soft))
