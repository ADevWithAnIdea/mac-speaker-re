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

# Test exact (pre_start, win_start, win_end) relative to b9*256 (= 2304)!
# Oracle g4[b9] with FastRel=5ms (so g4[b9] ≈ g_tgt):
#   r = -1: 0.992, +0: 0.428, +4: 0.542, +8: 0.992, +16: 0.992, +32: 0.992, +40: 0.992, +44: 0.312, +48: 0.181, +64: 0.189, +96: 0.187
imps = [1951, 1952, 1956, 1960, 1968, 1984, 1992, 1996, 2000, 2016, 2048]
print("Test pre_start=0, win_start=P, win_end=448 (relative to b9*256):")
print("  OR :  0.992  0.428  0.542  0.992  0.992  0.992  0.992  0.312  0.181  0.189  0.187")
a241 = math.exp(-241.0*math.log(100.0)/(5.0*48.0))  # FastRel=5ms over ~241 samp from 0.186
for ps in [0, -1, 1]:
    for P in [40, 42, 44, 46, 48, 50]:
        row = []
        for imp in imps:
            tb = 9*256
            vb = [[] for _ in range(5)]
            for b in range(5):
                z1=z2=0.0
                for r in range(ps, 448):
                    vv = ub_imp(b, tb+r, imp)*vfs
                    y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
                    if r >= P: vb[b].append(y)
            gt = iter_wf_vel(vb, 448 - P)[4]
            g8 = 0.186
            g9 = (0.99*gt) if gt < g8 else (gt - a241*(gt - g8))
            row.append(f"{g9:6.3f}")
        print(f"ps={ps:+2d},P={P:2d}: " + " ".join(row))
