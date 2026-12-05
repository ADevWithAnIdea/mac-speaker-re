import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms_m = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
vlim0 = params[1058825]["val"]
gmin = 10.0**(-params[1058838]["val"]/20.0)
g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0

# Build 320-tap filterbank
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
        for k in range(1, 160): s += 2.0*W[b][k]*math.cos(2.0*math.pi*k*lag/320.0)
        hb.append(s/320.0)
    H.append(hb)

# Compute u_band[0..4][t_out] for 521 Hz @ 0.45 starting at t_in=0 (t_out=352)
N = 2048
x_in = [0.45*math.sin(2*math.pi*521.0*i/fs) for i in range(N)]
ub = [[0.0]*N for _ in range(5)]
for t_out in range(N):
    bi = t_out - 352
    for b in range(5):
        s = 0.0
        for lag in range(-159, 161):
            ii = bi + lag
            if 0 <= ii < N: s += x_in[ii] * H[b][lag+159]
        ub[b][t_out] = s

def wf_step(cb, fixed, L, gmin_rel):
    g = [1.0]*5
    if sum(cb) <= L: return g
    rem = L; smin = 0.0; maxc = 0.0; act = [0]*5
    for b in range(5):
        if fixed[b] or cb[b] <= 0 or gmin_rel[b] >= 1-1e-9: rem -= cb[b]
        else: act[b] = 1; smin += gmin_rel[b]*cb[b]; maxc = max(maxc, cb[b])
    if rem <= smin:
        for b in range(5):
            if act[b]: g[b] = gmin_rel[b]
        return g
    lo, hi = 0.0, maxc
    for _ in range(54):
        mid = 0.5*(lo+hi)
        val = sum(max(gmin_rel[b]*cb[b], min(cb[b], mid)) for b in range(5) if act[b])
        if val < rem: lo = mid
        else: hi = mid
    C = 0.5*(lo+hi)
    for b in range(5):
        if act[b]: g[b] = max(gmin_rel[b], min(1.0, C/cb[b]))
    return g

for blk in [0, 1, 2]:
    tb = blk*256
    vb = [[0.0]*288 for _ in range(5)]
    for b in range(5):
        z1=z2=0.0
        for r in range(0, 448):
            vv = ub[b][tb+r]*vfs
            y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
            if r >= 160: vb[b][r-160] = y
    print(f"\n=== blk {blk} (t_out={tb}..{tb+447}) ===")
    # 1) Print per-band max |vb[b]| AND iterative worst-peak WF trace!
    print("  max|vb[b]|:", [round(max(abs(v) for v in vb[b]), 5) for b in range(5)])
    fixed = [1, 0, 0, 0, 1]
    gv = [1.0]*5
    for it in range(6):
        wi = max(range(288), key=lambda i: abs(sum(gv[b]*vb[b][i] for b in range(5))))
        s = sum(gv[b]*vb[b][wi] for b in range(5))
        if abs(s) <= (0.95 if it==0 else 0.9999)*vlim0: break
        sgn = 1.0 if s>=0 else -1.0
        cb = [sgn*gv[b]*vb[b][wi] for b in range(5)]
        gmr = [min(1.0, gmin/gv[b]) for b in range(5)]
        xn = abs(s)/vlim0
        L = vlim0*(1 - 0.05*math.exp(-20*(xn-0.95))) if it==0 and xn>0.95 else vlim0
        gd = wf_step(cb, fixed, L, gmr)
        gv = [max(gmin, gv[b]*gd[b]) for b in range(5)]
        print(f"  iter {it}: wi={wi:3d} (t={tb+160+wi:3d}) |s|={abs(s):.5f} cb={[round(c,4) for c in cb]} -> gv={[round(g,5) for g in gv]}")
    # 2) ALSO test non-iterative per-band-peak WF (peak of each band independently!)
    pks = [max(abs(v) for v in vb[b]) for b in range(5)]
    xn = sum(pks)/vlim0
    L = vlim0*(1 - 0.05*math.exp(-20*(xn-0.95))) if xn>0.95 else vlim0
    g_ind = wf_step(pks, fixed, L, [gmin]*5)
    print(f"  indep-band-peak WF: gv={[round(g,5) for g in g_ind]}")
    # 3) ALSO test 1-iteration WF on worst sample, with 0.99!
    # 4) ALSO test checking ONLY r in [160..415] (256 samples, NOT 288)!
    gv2 = [1.0]*5
    for it in range(6):
        wi = max(range(256), key=lambda i: abs(sum(gv2[b]*vb[b][i] for b in range(5))))
        s = sum(gv2[b]*vb[b][wi] for b in range(5))
        if abs(s) <= (0.95 if it==0 else 0.9999)*vlim0: break
        sgn = 1.0 if s>=0 else -1.0
        cb = [sgn*gv2[b]*vb[b][wi] for b in range(5)]
        gmr = [min(1.0, gmin/gv2[b]) for b in range(5)]
        xn = abs(s)/vlim0
        L = vlim0*(1 - 0.05*math.exp(-20*(xn-0.95))) if it==0 and xn>0.95 else vlim0
        gd = wf_step(cb, fixed, L, gmr)
        gv2 = [max(gmin, gv2[b]*gd[b]) for b in range(5)]
    print(f"  256-samp [160..415] iter_wf: gv={[round(g,5) for g in gv2]}")
