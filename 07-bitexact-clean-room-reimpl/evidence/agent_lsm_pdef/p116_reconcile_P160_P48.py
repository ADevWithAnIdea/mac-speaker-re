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

# CHECK 1: On 4000 Hz, does AttackTime (1048593) change the P=160 transient?!
# Default AttackTime = 3.333333 ms (160 samples). Test AttackTime = 2.0 ms (96 samples) and 5.0 ms (240 samples)!
N = 4096
base = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]
print("=== 4000 Hz amp=2.0: Oracle g[b10..13] vs AttackTime (1048593) ===")
x4k = array('f', [0.0]*(4*N))
for i in range(N): x4k[4*i] = 2.0 * math.sin(2.0*math.pi*4000.0*i/fs)
for atk_s in [48, 96, 160, 240]:
    ov = base + [("LSM", 1048593, atk_s / 48.0)]
    y = oracle.run_box("LSM", x4k, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    # Also check Poff delay!
    ov_p = [(a,b,0.0 if b==1048582 else c) for (a,b,c) in ov]
    x_imp = array('f', [0.0]*(4*N)); x_imp[1000*4] = 1.0
    yp = oracle.run_box("LSM", x_imp, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_p)[0::4]
    dly = max(range(N), key=lambda i: abs(yp[i])) - 1000
    g_or = []
    for blk in [10, 11, 12, 13]:
        num = den = 0.0
        for k in range(200, 255):
            t = blk*256 + k
            u = 2.0 * math.sin(2.0*math.pi*4000.0*(t - dly)/fs)
            num += y[t]*u; den += u*u
        g_or.append(num/den)
    print(f"  atk={atk_s:3d} (dly={dly}): " + "  ".join(f"{v:.6f}" for v in g_or))

# CHECK 2: On 4000 Hz, test ALL (ps, P) pairs with P - ps = 160 AND check which matches b10..13!
print("\n=== 4000 Hz amp=2.0: Check ALL (ps, P) with we=P+256 ===")
def pred_4k(ps, P, we):
    out = []
    for blk in [10, 11, 12, 13]:
        tb = blk*256; z1=z2=0.0; pk=0.0
        for r in range(ps, we):
            u = 2.0 * math.sin(2.0*math.pi*4000.0*(tb + r - 352)/fs)
            vv = u*vfs
            y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
            if r >= P and abs(y) > pk: pk = abs(y)
        x = pk/vlim0; L = vlim0*(1.0 - 0.05*math.exp(-20.0*(x-0.95)))
        out.append(0.99 * L / pk)
    return out
for ps in [0, -112, -160, -192, -32]:
    for P_off in [160, 48]:
        P = ps + P_off
        vals = pred_4k(ps, P, P+256)
        print(f"  ps={ps:+4d}, P={P:+4d} (pre={P_off:3d}): " + "  ".join(f"{v:.6f}" for v in vals))

# CHECK 3: On impulse 2.0 at imp=1951..2048, ALSO check what happens when AttackTime = 96 vs 160!
print("\n=== Impulse 2.0: g4[b9] vs AttackTime (96 vs 160) ===")
imps = [1951, 1952, 1960, 1984, 1992, 1996, 2000, 2016, 2048]
for atk_s in [96, 160]:
    ov = base + [("LSM", 1048593, atk_s / 48.0)]
    ov_p = [(a,b,0.0 if b==1048582 else c) for (a,b,c) in ov]
    x_imp = array('f', [0.0]*(4*N)); x_imp[1000*4] = 1.0
    yp = oracle.run_box("LSM", x_imp, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_p)[0::4]
    dly = max(range(N), key=lambda i: abs(yp[i])) - 1000
    row = []
    for imp in imps:
        # keep t_out = imp + dly fixed to same b9+r!
        t_out_target = imp + 352
        imp_adj = t_out_target - dly
        x0 = array('f', [0.0]*(4*N)); x0[imp_adj*4] = 2.0
        xc = array('f', x0); xs = array('f', x0)
        for i in range(N):
            w = 2.0*math.pi*6000.0*i/fs
            xc[4*i] += 1e-4 * math.cos(w)
            xs[4*i] += 1e-4 * math.sin(w)
        y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        t = 9*256 + 240
        w = 2.0*math.pi*6000.0*(t - dly)/fs
        g9 = ((yc[t]-y0[t])*math.cos(w) + (ys[t]-y0[t])*math.sin(w)) / 1e-4
        row.append(f"{g9:5.3f}")
    print(f"  atk={atk_s:3d} (dly={dly}): " + " ".join(row))
