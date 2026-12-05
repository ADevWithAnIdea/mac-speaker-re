import sys, math, cmath
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]
tmod = 6144
rdc = ps[tmod+1]["val"]; bl = ps[tmod+4]["val"]; mms = ps[tmod+5]["val"]*1e-3
rms = ps[tmod+6]["val"]; kms = ps[tmod+7]["val"]
rle2 = ps[tmod+15]["val"]; le = ps[tmod+16]["val"]; le2 = ps[tmod+17]["val"]

dt = 256.0 / SR
a_vc = math.exp(-dt / cfg0.tau_vc); a_mg = math.exp(-dt / cfg0.tau_mag)
def temp_at_block(P, b):
    t1 = t2 = 0.0
    for _ in range(b):
        t1 = a_vc * t1 + (1.0 - a_vc) * cfg0.rth_vc * P
        t2 = a_mg * t2 + (1.0 - a_mg) * cfg0.rth_mag * P
    return cfg0.ambient_c + t1 + t2
def infer_Y(b_soft, amp=0.85):
    lo, hi = 0.01, 100.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if temp_at_block(mid, b_soft) < cfg0.temp_soft_limit: lo = mid
        else: hi = mid
    return 0.5*(lo+hi) / (0.5*(amp*cfg0.volts_full_scale)**2)

# All 15 measured Oracle data points! (f, b_soft, _le, _le2, _rle2)
data = [
    (100,   152, le, le2, rle2),
    (200,   154, le, le2, rle2),
    (521,   180, le, le2, rle2),
    (1000,  159, le, le2, rle2),
    (2500,  165, le, le2, rle2),
    (5000,  186, le, le2, rle2),
    (8000,  222, le, le2, rle2),
    (10000, 251, le, le2, rle2),
    (12000, 282, le, le2, rle2),
    (15000, 324, le, le2, rle2),
    (18000, 359, le, le2, rle2),
    (20000, 376, le, le2, rle2),
    (15000, 532, le, le2, 100.0),  # RLe2 = 100!
    (5000,  178, 62e-6, 0.0, rle2), # Le=62uH, Le2=0!
    (5000,  327, 150e-6, 0.0, rle2),# Le=150uH, Le2=0!
]

Y_obs = [infer_Y(b) for _, b, _, _, _ in data]

def Ze_s(s, _le, _le2, _rle2):
    zm = (bl*bl*s) / (mms*s*s + rms*s + kms)
    zl = s*_le + ((s*_le2*_rle2)/(s*_le2 + _rle2) if (_le2 > 0 and _rle2 > 0) else 0.0)
    return rdc + zm + zl

# Test candidate discretizations:
# 1. Exact continuous Re(1/Ze(jw))
# 2. Backward Euler s = fs*(1 - z^-1) -> Re(Y)
# 3. Al-Alaoui (mix of Bilinear + Backward Euler: s = a*s_bil + (1-a)*s_be)
# 4. Matched-Z / Impulse-Invariant / 1-pole exponential on RL
# 5. Bilinear with pre-warped or 2x/4x oversampling? Wait: check Y_obs(15k, RLe2=100) vs Y_obs(5k, Le=150, Le2=0)!
print(f"Key check points:")
for idx in [5, 9, 11, 12, 13, 14]:
    f, b, _le, _le2, _rle2 = data[idx]
    yc = 1.0 / Ze_s(1j*2*math.pi*f, _le, _le2, _rle2)
    z = cmath.exp(1j*2*math.pi*f/SR)
    ybe = 1.0 / Ze_s(SR*(1-1/z), _le, _le2, _rle2)
    # Also check: what if Le is discretized as Backward Euler (1-z^-1) and mechanical as Bilinear?!
    s_bil = 2*SR*(z-1)/(z+1); s_be = SR*(1-1/z)
    # Hybrid: zm(s_bil), zl(s_be)
    z_hyb = rdc + (bl*bl*s_bil)/(mms*s_bil*s_bil + rms*s_bil + kms) + s_be*_le + ((s_be*_le2*_rle2)/(s_be*_le2+_rle2) if _le2>0 else 0.0)
    y_hyb = 1.0 / z_hyb
    # WAIT A SECOND: what if P = Re(Y) with Forward-Backward / Tustin on Z_m and ZOH on RL?
    # What if Y(z) = 1 / Ze(s_m) where s_m = fs*(1 - z^-1) / (alpha + (1-alpha)*z^-1)?
    print(f"  f={f:5d} Le={_le*1e6:3.0f} Le2={_le2*1e6:2.0f} R2={_rle2:5.2f}: Y_obs={Y_obs[idx]:.4f} | Re(Yc)={yc.real:.4f} | Re(Y_BE)={ybe.real:.4f} | |Yc|={abs(yc):.4f}")

# WAIT A SECOND! Check parametric s(z) = fs * (1 - z^-1) / ((1-th) + th*z^-1) for th in [-0.5 .. 0.5]!
# Note th=0.5 is Bilinear, th=0.0 is Backward Euler, th=-0.5 is super-BE!
# Also check P = Re(Y(z) * z^p) or |Y(z)|^2 * R_eff!
print("\n=== SCAN GENERALIZED s(z) = fs*(1-z^-1) / ((1-th) + th*z^-1) FOR Re(1/Ze(s)) ===")
for th_i in range(-6, 11):
    th = th_i * 0.05
    sse = 0.0
    for idx, (f, b, _le, _le2, _rle2) in enumerate(data):
        z = cmath.exp(1j*2*math.pi*f/SR)
        s = SR * (1 - 1/z) / ((1 - th) + th/z)
        y = 1.0 / Ze_s(s, _le, _le2, _rle2)
        sse += (y.real - Y_obs[idx])**2
    print(f"  th={th:+5.2f}: RMSE = {math.sqrt(sse/len(data)):.5f}")

# WAIT A SECOND! Check if Oracle uses |Y(z)|^2 * Rdc with a DIFFERENT discretization OR Re(Y) with a 1-pole / 2-pole filter!
# Wait: look at data[14] (f=5000, Le=150uH, Le2=0): Y_obs = ? vs Re(Yc)!
# Let's check Re(Yc), |Yc|^2*Rdc, Re(Y_BE), |Y_BE|^2*Rdc, and ALSO 1/(Rdc + j*w*Le) with Rdc vs (Rdc+R_eff)!
print("\n=== CHECK DATA[13] & DATA[14] (Le2=0, pure single inductor!) ===")
for idx in [13, 14]:
    f, b, _le, _le2, _rle2 = data[idx]
    w = 2*math.pi*f
    z = cmath.exp(1j*w/SR)
    # Exact continuous Re(1/(R+jwL)) = R/(R^2 + w^2 L^2)
    r_cont = rdc / (rdc*rdc + (w*_le)**2)
    # 1-pole ZOH: a = exp(-R/(L*fs)), H(z) = (1-a)/(R*(1-a*z^-1))
    a = math.exp(-rdc/(_le*SR))
    hz = (1-a) / (rdc * (1 - a/z))
    # 1-pole matched-Z / Backward Euler: H_be(z) = 1 / (R + L*fs*(1-z^-1))
    hbe = 1.0 / (rdc + _le*SR*(1 - 1/z))
    # 1-pole Bilinear: H_bil(z) = 1 / (R + L*2*fs*(1-z^-1)/(1+z^-1))
    hbil = 1.0 / (rdc + _le*2*SR*(1-1/z)/(1+1/z))
    print(f"  f={f} Le={_le*1e6:.0f}uH (Le2=0): Y_obs={Y_obs[idx]:.5f}")
    print(f"    cont Re(Y)={r_cont:.5f}, |Y|={1/math.hypot(rdc,w*_le):.5f}")
    print(f"    ZOH  Re(H)={hz.real:.5f}, |H|^2*R={abs(hz)**2*rdc:.5f}, Re(H*z)={(hz*z).real:.5f}")
    print(f"    BE   Re(H)={hbe.real:.5f}, |H|^2*R={abs(hbe)**2*rdc:.5f}")
    print(f"    BIL  Re(H)={hbil.real:.5f}, |H|^2*R={abs(hbil)**2*rdc:.5f}")
