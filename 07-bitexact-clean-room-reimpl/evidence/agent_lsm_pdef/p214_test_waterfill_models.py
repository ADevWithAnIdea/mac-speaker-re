import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
P0 = 1034 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg = st0.cfg_c.ch[0]
v_lim = cfg.velocity_limit[0]
vfs = cfg.volts_full_scale

rdc, bl, mms, rms, kms = cfg.rdc_ohms, cfg.bl_tm, cfg.mms_grams*1e-3, cfg.rms_kg_s, cfg.kms_n_m
g0_ts = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0_sq = kms / mms
K = 2.0 * SR; a0_c = K*K + d1*K + w0_sq
bv0 = g0_ts * K / a0_c; a1_c = 2.0 * (w0_sq - K*K) / a0_c; a2_c = (K*K - d1*K + w0_sq) / a0_c
def hv_steady(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return abs((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * vfs

# Inspect EXACT waveform of v0(t) and v2(t) for 150 + 600 Hz at ph=0.00 vs ph=pi/2!
# Run H_v(z) on steady 150 Hz and 600 Hz with phase shift!
def hv_complex(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm1 = 1.0 / z
    return ((bv0 - bv0 * zm1 * zm1) / (1.0 + a1_c * zm1 + a2_c * zm1 * zm1)) * vfs

h150 = hv_complex(150.0)
h600 = hv_complex(600.0)
print(f"H_v(150): mag={abs(h150):.4f}, ang={math.degrees(math.atan2(h150.imag, h150.real)):+.1f} deg")
print(f"H_v(600): mag={abs(h600):.4f}, ang={math.degrees(math.atan2(h600.imag, h600.real)):+.1f} deg")

# Compute exact v0[n], v2[n] over 1 period (320 samples) for ph=0 and ph=pi/2!
for ph in (0.0, math.pi/4, math.pi/2, math.pi):
    p0 = math.atan2(h150.imag, h150.real)
    p2 = math.atan2(h600.imag, h600.real) + ph
    v0 = [1.5 * math.sin(2*math.pi*150*n/SR + p0) for n in range(320)]
    v2 = [1.5 * math.sin(2*math.pi*600*n/SR + p2) for n in range(320)]
    # Test: what if solver uses:
    # (M1) Standard worst-sample iterative waterfill starting from g=(1,1)
    # (M2) Projected gradient / L2-min-norm QP on g_cur:
    #      min ||g - g_rel||^2  s.t. |g0*v0[n] + g2*v2[n]| <= 1
    # (M3) Band-by-band / energy-weighted / L2-norm waterfill:
    #      g_new[b] = g_rel[b] - lambda * c_b  (equalizing g_new? No, proportional to v_b!)
    # (M4) Iterative worst-sample: g_b *= (L/pk) or g_b -= delta * |v_b| / sum(v_b^2)
    # First check what max |g0*v0 + g2*v2| is for Oracle's actual steady (g0, g2) at Rel=50ms and Rel=200ms!
    if ph == 0.0:
        for lbl, g0, g2 in [("Oracle Rel=50", 0.2466, 0.3785), ("Oracle Rel=200", 0.1905, 0.4349), ("Oracle Rel=2000", 0.1678, 0.3719), ("Ours", 0.3289, 0.3177)]:
            pk = max(abs(g0*v0[n] + g2*v2[n]) for n in range(320))
            pk_i = max(range(320), key=lambda n: abs(g0*v0[n] + g2*v2[n]))
            print(f"  ph=0 {lbl:16s}: g=({g0:.4f},{g2:.4f}) -> pk={pk:.4f} at i={pk_i} (v0={v0[pk_i]:+.3f}, v2={v2[pk_i]:+.3f}, g0*v0={g0*v0[pk_i]:+.3f}, g2*v2={g2*v2[pk_i]:+.3f})")

    # Simulate M2 (projected gradient / min ||g - g_rel||^2 on worst sample) over 30 blocks with Rel=50ms and 200ms!
    for rel_ms in (50.0, 200.0):
        alpha = math.exp(-math.log(100.0) * 256.0 / (rel_ms * 1e-3 * SR))
        # Also simulate M1_grel (waterfill starting from g_rel)
        for mode in ("WF_from_grel", "QP_min_dg2", "WF_from_gcur_099"):
            g0, g2 = 1.0, 1.0
            for blk in range(35):
                # fade-in ramp over first 8 blocks (1920 samples)
                e = min(1.0, (blk + 1) / 8.0)
                if mode == "WF_from_gcur_099":
                    gr0, gr2 = g0, g2
                else:
                    gr0 = 1.0 - alpha * (1.0 - g0)
                    gr2 = 1.0 - alpha * (1.0 - g2)
                ga0, ga2 = gr0, gr2
                for it in range(12):
                    pk_i = max(range(320), key=lambda n: abs(ga0*e*v0[n] + ga2*e*v2[n]))
                    s = ga0*e*v0[pk_i] + ga2*e*v2[pk_i]
                    if abs(s) <= 0.999: break
                    sgn = 1.0 if s >= 0 else -1.0
                    c0 = sgn * ga0 * e * v0[pk_i]
                    c2 = sgn * ga2 * e * v2[pk_i]
                    if mode in ("WF_from_grel", "WF_from_gcur_099"):
                        # standard waterfill on (c0, c2) with L=0.98
                        L = 0.98
                        pos = [c for c in (c0, c2) if c > 0]
                        neg = sum(c for c in (c0, c2) if c < 0)
                        rem = L - neg
                        if len(pos) == 2:
                            if min(pos) >= rem / 2:
                                C = rem / 2
                            else:
                                C = rem - min(pos)
                        elif len(pos) == 1:
                            C = rem
                        else:
                            break
                        if c0 > C: ga0 *= C / c0
                        if c2 > C: ga2 *= C / c2
                    elif mode == "QP_min_dg2":
                        # min (dg0)^2 + (dg2)^2 s.t. (ga0+dg0)*w0 + (ga2+dg2)*w2 = L
                        w0 = sgn * e * v0[pk_i]
                        w2 = sgn * e * v2[pk_i]
                        L = 0.98
                        exc = (ga0*w0 + ga2*w2) - L
                        if exc <= 0: break
                        # only cut positive contributors
                        d2 = (w0*w0 if w0 > 0 else 0.0) + (w2*w2 if w2 > 0 else 0.0)
                        if d2 < 1e-12: break
                        lam = exc / d2
                        if w0 > 0: ga0 = max(0.01, ga0 - lam * w0)
                        if w2 > 0: ga2 = max(0.01, ga2 - lam * w2)
                # update g0, g2
                if ga0 < g0: g0 = 0.99 * ga0
                else: g0 = 1.0 - alpha * (1.0 - g0)
                if ga2 < g2: g2 = 0.99 * ga2
                else: g2 = 1.0 - alpha * (1.0 - g2)
            if ph == 0.0:
                print(f"  ph=0 Rel={rel_ms:5.1f} {mode:16s}: g=({g0:.4f}, {g2:.4f})")
