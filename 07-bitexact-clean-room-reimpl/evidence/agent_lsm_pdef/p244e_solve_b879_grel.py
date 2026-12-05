import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]
vlim = cfg0.velocity_limit[0]

rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c

df = SR / 320.0
kc = [int(round(cfg0.band_centers[b] / df)) for b in range(5)]
W = [[0.0]*161 for _ in range(5)]
for k in range(161):
    if k <= kc[0]: W[0][k] = 1.0
    elif k >= kc[4]: W[4][k] = 1.0
    else:
        for b in range(4):
            if kc[b] <= k <= kc[b+1]:
                t = (k - kc[b]) / float(kc[b+1] - kc[b])
                c = 0.5*(1.0 + math.cos(math.pi*t))
                W[b][k] = c; W[b+1][k] = 1.0 - c
                break
H = [[0.0]*319 for _ in range(5)]
for b in range(5):
    for i in range(319):
        m = i - 159
        s = W[b][0] + W[b][160]*((-1.0)**m)
        for k in range(1, 160):
            s += 2.0 * W[b][k] * math.cos(2.0*math.pi*k*m/320.0)
        H[b][i] = s / 320.0

p = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
raw = array.array("f"); raw.frombytes(p.read_bytes())
chs = oracle.deinterleave(raw, 4)
b0, b1 = 860, 895; Nc = (b1-b0)*256
u = list(chs[0][b0*256:b1*256])
v = []; z1 = z2 = 0.0
for x in u:
    vv = x * cfg0.volts_full_scale
    y = bv0*vv + z1; z1 = -a1_c*y + z2; z2 = -bv0*vv - a2_c*y
    v.append(y)

# Precompute v_band[b][n] for all n
vb_all = [[0.0]*Nc for _ in range(5)]
for n in range(159, Nc-159):
    for b in range(5):
        vb_all[b][n] = sum(v[n + (j-159)] * H[b][j] for j in range(319))

# Oracle reference g_or on b=875..884 (FastRel=200, LowRel=100, IgnLo=0, MaxAtt=30):
# From p242f: b875:0.634 b876:0.160 b877:0.363 b878:0.352 b879:0.335 b880:0.338 b881:0.336 b882:0.362 b883:0.421 b884:0.457
a_low  = math.exp(-math.log(100.0)/(100e-3*SR))
a_fast = math.exp(-math.log(100.0)/(200e-3*SR))

def wf(cb, L):
    rem = L; act = [b for b in range(5) if cb[b] > 0]
    for b in range(5):
        if cb[b] <= 0: rem -= cb[b]
    if sum(cb[b] for b in act) <= rem: return [1.0]*5
    lo, hi = 0.0, max(cb)
    for _ in range(45):
        mid = 0.5*(lo+hi)
        if sum(min(mid, cb[b]) for b in act) < rem: lo = mid
        else: hi = mid
    C = 0.5*(lo+hi)
    return [min(1.0, C/cb[b]) if b in act else 1.0 for b in range(5)]

def sim(mode):
    g_cur = [1.0]*5
    out = []
    for bi in range(10, 26):
        # Release curve over chunk
        g_rel = [1.0 - ((a_low if b==0 else a_fast)**256)*(1.0 - g_cur[b]) for b in range(5)]
        # Window indices in vb_all (t_out = bi*256+48..+447 -> u_idx = t_out - 352)
        idxs = [bi*256 + 48 + t - 352 for t in range(400)]
        if mode == "from_1":
            gv = [1.0]*5
        elif mode == "from_grel":
            gv = g_rel[:]
        elif mode == "from_gcur":
            gv = g_cur[:]
        elif mode == "from_grel_1iter":
            gv = g_rel[:]
        elif mode == "prop_from_grel":
            # Proportional scaling from g_rel: cut ALL bands by same factor L / worst_val!
            gv = g_rel[:]
            wi = max(idxs, key=lambda idx: abs(sum(gv[b]*vb_all[b][idx] for b in range(5))))
            wv = abs(sum(gv[b]*vb_all[b][wi] for b in range(5)))
            if wv > vlim:
                fac = vlim / wv
                gv = [g*fac for g in gv]
        if mode != "prop_from_grel":
            n_it = 1 if mode == "from_grel_1iter" else 12
            for it in range(n_it):
                wi = max(idxs, key=lambda idx: abs(sum(gv[b]*vb_all[b][idx] for b in range(5))))
                s = sum(gv[b]*vb_all[b][wi] for b in range(5))
                if abs(s) <= (0.95 if it==0 else 0.999999)*vlim: break
                sgn = 1.0 if s >= 0 else -1.0
                cb = [sgn*gv[b]*vb_all[b][wi] for b in range(5)]
                gd = wf(cb, vlim)
                gv = [gv[b]*gd[b] for b in range(5)]
        # Update g_cur
        for b in range(5):
            if mode == "from_1":
                gt = gv[b]
            else:
                gt = gv[b] if gv[b] < (g_cur[b] if mode=="from_gcur" else g_rel[b]) - 1e-7 else 1.0
            if gt < g_cur[b]:
                g_cur[b] = 0.99 * gt
            else:
                a = a_low if b == 0 else a_fast
                g_cur[b] = gt - (a**256)*(gt - g_cur[b])
        if 15 <= bi <= 24:
            out.append((b0+bi, round(g_cur[0], 3), round(g_cur[1], 3), round(g_cur[2], 3)))
    return out

print("Oracle b875..884 g[0] (approx from p242f): [0.200, 0.306, 0.416, 0.362, 0.336, 0.339, 0.337, 0.363, 0.421, 0.457]")
for mode in ["from_1", "from_grel", "from_gcur", "from_grel_1iter", "prop_from_grel"]:
    res = sim(mode)
    print(f"  {mode:16s} g[0]: {[r[1] for r in res]}")
    print(f"  {'':16s} g[1]: {[r[2] for r in res]}")
    print(f"  {'':16s} g[2]: {[r[3] for r in res]}")
