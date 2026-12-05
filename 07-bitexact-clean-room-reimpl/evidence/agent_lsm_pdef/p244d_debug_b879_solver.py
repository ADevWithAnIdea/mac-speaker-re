import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]
vlim = cfg0.velocity_limit[0]

# Run b=860..895 through Oracle and check EVERY block b=875..884 for:
# What is max_i |v_b[i]| for each band b=0..4, and what is max_i |sum_b v_b[i]|?
rdc, bl, mms, rms, kms = cfg0.rdc_ohms, cfg0.bl_tm, cfg0.mms_grams*1e-3, cfg0.rms_kg_s, cfg0.kms_n_m
g0_ts = bl/(rdc*mms); d1 = (rms+bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*SR; a0_c = K*K+d1*K+w0_sq
bv0 = g0_ts*K/a0_c; a1_c = 2.0*(w0_sq-K*K)/a0_c; a2_c = (K*K-d1*K+w0_sq)/a0_c

# Reconstruct 5-band kernels identically to stage10b_lsm_pdef.c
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
# Run H_v on u
v = []; z1 = z2 = 0.0
for x in u:
    vv = x * cfg0.volts_full_scale
    y = bv0*vv + z1; z1 = -a1_c*y + z2; z2 = -bv0*vv - a2_c*y
    v.append(y)

# Filter v into 5 bands (aligned to t_out = n + 352 -> sample idx = n + 352 - 352? Wait: band output at t_out = m uses u[m-192-159..m-192+159]!)
# Check blocks 875..884:
for bi in range(15, 25):
    # Window in our C code: t_out = bi*256 + 48 .. bi*256 + 447 (400 samples)
    # Center of FIR for t_out = m is u_idx = m - 352!
    # Wait: let's check peaks of each band v_b AND total v in [bi*256+48 .. bi*256+447]!
    vb = [[0.0]*400 for _ in range(5)]
    for t in range(400):
        c_idx = bi*256 + 48 + t - 352
        for b in range(5):
            if 159 <= c_idx < Nc - 159:
                vb[b][t] = sum(v[c_idx + (j-159)] * H[b][j] for j in range(319))
    bmax = [max(abs(vb[b][t]) for t in range(400))/vlim for b in range(5)]
    tot_max = max(abs(sum(vb[b][t] for b in range(5))) for t in range(400))/vlim
    # Simulate our 12-iter waterfill vs 1-iter waterfill!
    gv = [1.0]*5
    for it in range(12):
        wi = max(range(400), key=lambda t: abs(sum(gv[b]*vb[b][t] for b in range(5))))
        s = sum(gv[b]*vb[b][wi] for b in range(5))
        if abs(s) <= (0.95 if it==0 else 0.999999)*vlim: break
        sgn = 1.0 if s >= 0 else -1.0
        cb = [sgn*gv[b]*vb[b][wi] for b in range(5)]
        # waterfill
        rem = vlim; act = [b for b in range(5) if cb[b] > 0]
        for b in range(5):
            if cb[b] <= 0: rem -= cb[b]
        lo, hi = 0.0, max(cb)
        for _ in range(40):
            mid = 0.5*(lo+hi)
            if sum(min(mid, cb[b]) for b in act) < rem: lo = mid
            else: hi = mid
        C = 0.5*(lo+hi)
        for b in act: gv[b] *= min(1.0, C/cb[b])
    print(f"  b={b0+bi}: bmax/v={[round(x,2) for x in bmax]} tot={tot_max:5.2f}x | 12-iter gv={[round(x,3) for x in gv]}")
