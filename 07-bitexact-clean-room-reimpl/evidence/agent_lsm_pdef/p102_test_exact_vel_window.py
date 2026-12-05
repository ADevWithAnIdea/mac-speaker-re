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

# Build exact 320-tap h_band[0..4] (lag_u = -159..+160)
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

# Test on VelOnly impulse at i_imp = 1951, 1952, 2000, 2048!
# Remember from p101 (with 0.01 6kHz probe, or clean impulse):
#   i_imp=1951: g[b8]=0.156961, g[b9]=0.273396
#   i_imp=1952: g[b8]=0.159522, g[b9]=0.211309
#   i_imp=2000: g[b8]=0.182488, g[b9]=0.183564
#   i_imp=2048: g[b8]=0.188522, g[b9]=0.186824
# Compute u_band[b][t] for an impulse 2.0 at i_imp (so output center = i_imp + 352)!
# In output time t_out (where delayed_ub[t_out] = u_band[t_out - 192] = 2.0 * h_b[t_out - (i_imp + 352)]):
# Note: our h_b[lag_u + 159] has impulse response at output lag_out = -lag_u in [-160..+159]!
def ub_imp(b, t_out, i_imp):
    lag_out = t_out - (i_imp + 352)
    lag_u = -lag_out
    if -159 <= lag_u <= 160:
        return 2.0 * H[b][lag_u + 159]
    return 0.0

def wf_vel(vb_at_i):
    # vb_at_i: list of 5 floats for v_band[0..4]
    s = sum(vb_at_i)
    if abs(s) <= 0.95 * vlim0: return [1.0]*5
    sgn = 1.0 if s >= 0 else -1.0
    cb = [sgn*v for v in vb_at_i]
    x = abs(s) / vlim0
    L = vlim0 * (1.0 - 0.05 * math.exp(-20.0*(x - 0.95)))
    # waterfill
    rem = L
    act = [c > 0 for c in cb]
    for b in range(5):
        if not act[b]: rem -= cb[b]
    lo, hi = 0.0, max(cb)
    for _ in range(50):
        mid = 0.5*(lo+hi)
        val = sum(min(mid, cb[b]) for b in range(5) if act[b])
        if val < rem: lo = mid
        else: hi = mid
    C = 0.5*(lo+hi)
    return [min(1.0, C/cb[b]) if act[b] else 1.0 for b in range(5)]

def eval_v_window(i_imp, blk, pre_start_rel, win_start_rel, win_end_rel):
    # Relative to blk*256 (output time of delayed_ub[0])!
    # Run zero-init H_v from t_out = blk*256 + pre_start_rel to blk*256 + win_end_rel - 1
    # Take worst peak in t_out in [blk*256 + win_start_rel .. blk*256 + win_end_rel - 1]
    t_base = blk*256
    vb = [[] for _ in range(5)]
    for b in range(5):
        z1 = z2 = 0.0
        for r in range(pre_start_rel, win_end_rel):
            vv = ub_imp(b, t_base + r, i_imp) * vfs
            y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
            if r >= win_start_rel:
                vb[b].append(y)
    # Find worst sample
    n = win_end_rel - win_start_rel
    wi = max(range(n), key=lambda i: abs(sum(vb[b][i] for b in range(5))))
    g = wf_vel([vb[b][wi] for b in range(5)])
    return g[4]

print("=== Test H_v window hypotheses on VelOnly impulse (i_imp=1951,1952,2000,2048) ===")
print("  Oracle g[b8], g[b9]: 1951=(0.1570,0.2734)  1952=(0.1595,0.2113)  2000=(0.1825,0.1836)  2048=(0.1885,0.1868)")
for name, ps, ws, we in [
    ("A: pre=[0..159], win=[160..415] (len 256)",     0, 160, 416),
    ("B: pre=[0..-1],  win=[0..415]   (len 416)",     0,   0, 416),
    ("C: pre=[-160..-1], win=[0..415] (len 416)",  -160,   0, 416),
    ("D: pre=[0..159], win=[160..447] (len 288)",     0, 160, 448),
    ("E: pre=[32..191], win=[192..447] (old)",       32, 192, 448),
]:
    out = []
    for imp in [1951, 1952, 2000, 2048]:
        g8 = 0.99 * eval_v_window(imp, 8, ps, ws, we)
        g9_wf = eval_v_window(imp, 9, ps, ws, we)
        # if g9_wf < g8: g9 = 0.99*g9_wf else release from g8 toward g9_wf (241 samples, 200ms)
        a241 = math.exp(-241.0*math.log(100.0)/(200.0*48.0))
        g9 = (0.99 * g9_wf) if g9_wf < g8 else (g9_wf - a241*(g9_wf - g8))
        out.append(f"{imp}=({g8:.4f},{g9:.4f})")
    print(f"  {name:44s}: " + "  ".join(out))
