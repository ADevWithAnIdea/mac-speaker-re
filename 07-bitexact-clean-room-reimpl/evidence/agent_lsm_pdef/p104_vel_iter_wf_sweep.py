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

# Build exact 320-tap h_band[0..4]
ks = [1, 3, 4, 6, 13]
W = [[0.0]*161 for _ in range(5)]
for k in range(161):
    if k <= ks[0]: W[0][k] = 1.0
    elif k >= ks[4]: W[4][k] = 1.0
    else:
        for b in range(4):
            if ks[b] <= k <= ks[b+1]:
                t = (k - ks[b]) / float(ks[b+1] - ks[b])
                W[b][k] = 0.5*(1.0 + math.cos(math.pi*t))
                W[b+1][k] = 0.5*(1.0 - math.cos(math.pi*t))
                break
H = []
for b in range(5):
    hb = []
    for lag in range(-159, 161):
        s = W[b][0] + W[b][160]*(-1.0 if (lag & 1) else 1.0)
        for k in range(1, 160):
            s += 2.0*W[b][k]*math.cos(2.0*math.pi*k*lag/320.0)
        hb.append(s/320.0)
    H.append(hb)

def ub_imp(b, t_out, i_imp):
    lag_out = t_out - (i_imp + 352)
    lag_u = -lag_out
    if -159 <= lag_u <= 160:
        return 2.0 * H[b][lag_u + 159]
    return 0.0

def iter_wf_vel(vb, n):
    g = [1.0]*5
    for _ in range(12):
        # find worst sample under current g
        best_a = 0.0; wi = -1
        for i in range(n):
            s = sum(g[b]*vb[b][i] for b in range(5))
            if abs(s) > best_a: best_a = abs(s); wi = i
        if best_a <= 0.95 * vlim0: break
        s = sum(g[b]*vb[b][wi] for b in range(5))
        sgn = 1.0 if s >= 0 else -1.0
        cb = [sgn * g[b] * vb[b][wi] for b in range(5)]
        x = abs(s) / vlim0
        L = vlim0 * (1.0 - 0.05 * math.exp(-20.0*(x - 0.95)))
        rem = L
        act = [c > 0 for c in cb]
        for b in range(5):
            if not act[b]: rem -= cb[b]
        if rem <= 0.0:
            for b in range(5):
                if act[b]: g[b] = 0.0
            break
        lo, hi = 0.0, max(cb)
        for _ in range(50):
            mid = 0.5*(lo+hi)
            val = sum(min(mid, cb[b]) for b in range(5) if act[b])
            if val < rem: lo = mid
            else: hi = mid
        C = 0.5*(lo+hi)
        changed = False
        for b in range(5):
            if act[b] and cb[b] > C:
                g[b] *= (C / cb[b])
                changed = True
        if not changed: break
    return g

# Also measure Oracle g[b7, b8, b9] for Band 4 with clean +/-1e-4 probe AND check ALL 5 bands!
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
]
N = 4096
print("=== Oracle g[Band 4] across i_imp = 1856..2112 (clean 6kHz probe amp=1e-3) ===")
for imp in [1856, 1888, 1920, 1951, 1952, 1984, 2000, 2032, 2048, 2080, 2111, 2112]:
    xp = array('f', [0.0]*(4*N))
    x0 = array('f', [0.0]*(4*N))
    for i in range(N): xp[4*i] = 1e-3 * math.sin(2*math.pi*6000.0*i/fs)
    xp[imp*4] += 2.0; x0[imp*4] = 2.0
    yp = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    gs = []
    for b in [7, 8, 9]:
        pk = max(range(b*256+230, b*256+256), key=lambda t: abs(math.sin(2*math.pi*6000.0*(t-352)/fs)))
        up = 1e-3 * math.sin(2*math.pi*6000.0*(pk-352)/fs)
        gs.append((yp[pk] - y0[pk]) / up)
    # Also compute iter_wf on win=[0..415] (B) and win=[160..415] with pre=[0..159] (A)
    def run_m(blk, ps, ws, we):
        tb = blk*256
        vb = [[] for _ in range(5)]
        for b in range(5):
            z1=z2=0.0
            for r in range(ps, we):
                vv = ub_imp(b, tb+r, imp)*vfs
                y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
                if r >= ws: vb[b].append(y)
        return iter_wf_vel(vb, we-ws)[4]
    b8_B = 0.99 * run_m(8, 0, 0, 416)
    b9_B = 0.99 * run_m(9, 0, 0, 416)
    b8_A = 0.99 * run_m(8, 0, 160, 416)
    print(f"  imp={imp:4d} (b8+{imp+352-2048:3d}): OR=({gs[0]:.5f},{gs[1]:.5f},{gs[2]:.5f})  B_iter=({b8_B:.5f},{b9_B:.5f})  A_iter={b8_A:.5f}")
