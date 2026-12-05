import sys, math, cmath, array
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
en_lr2 = ps[tmod+13]["val"] > 0.5; rle2 = ps[tmod+15]["val"]; le = ps[tmod+16]["val"]; le2 = ps[tmod+17]["val"]
print(f"Woofer thermal bank 6: Rdc={rdc:.4f}, Bl={bl:.4f}, Mms={mms*1e3:.4f}g, Rms={rms:.4f}, Kms={kms:.1f}, enLR2={en_lr2}, RLe2={rle2:.4f}, Le={le*1e6:.2f}uH, Le2={le2*1e6:.2f}uH")
print(f"Foster RC: Rvc={cfg0.rth_vc:.3f}, tau_vc={cfg0.tau_vc:.3f}, Rmag={cfg0.rth_mag:.3f}, tau_mag={cfg0.tau_mag:.3f}, amb={cfg0.ambient_c:.1f}, soft={cfg0.temp_soft_limit:.1f}, hard={cfg0.temp_hard_limit:.1f}")

dt = 256.0 / SR
a_vc = math.exp(-dt / cfg0.tau_vc)
a_mg = math.exp(-dt / cfg0.tau_mag)
def temp_at_block(P_watts, b):
    t1 = t2 = 0.0
    for _ in range(b):
        t1 = a_vc * t1 + (1.0 - a_vc) * cfg0.rth_vc * P_watts
        t2 = a_mg * t2 + (1.0 - a_mg) * cfg0.rth_mag * P_watts
    return cfg0.ambient_c + t1 + t2

def infer_P_for_bsoft(b_soft, t_target=None):
    if t_target is None: t_target = cfg0.temp_soft_limit
    lo, hi = 0.01, 100.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if temp_at_block(mid, b_soft) < t_target: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

def measure_bsoft(sig_fn, extra_ovs=(), N_blk=450):
    N = N_blk * 256; z = [0.0]*N
    x0 = [sig_fn(n) for n in range(N)]
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", z), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048584,1.0)] + list(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    for b in range(5, N_blk):
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
        if ro / max(ru, 1e-12) < 0.998:
            return b
    return -1

def Ze_s(s, _le=le, _le2=le2, _rle2=rle2, _en=True):
    zm = (bl*bl*s) / (mms*s*s + rms*s + kms)
    zl = 0.0
    if _en:
        zl = s*_le
        if _le2 > 0 and _rle2 > 0:
            zl += (s*_le2*_rle2) / (s*_le2 + _rle2)
    return rdc + zm + zl

def models_at_f(f, _le=le, _le2=le2, _rle2=rle2, _en=True):
    w = 2*math.pi*f
    jw = 1j * w
    z = cmath.exp(1j * w / SR)
    s_bil = 2*SR * (z - 1) / (z + 1)
    s_be  = SR * (1 - 1/z)
    # 2x oversampled bilinear (96 kHz!)
    z2 = cmath.exp(1j * w / (2*SR))
    s_bil2 = 4*SR * (z2 - 1) / (z2 + 1)
    # Half-rate / impulse-invariant / matched-Z?
    Yc   = 1.0 / Ze_s(jw, _le, _le2, _rle2, _en)
    Yb   = 1.0 / Ze_s(s_bil, _le, _le2, _rle2, _en)
    Yb2  = 1.0 / Ze_s(s_bil2, _le, _le2, _rle2, _en)
    Ybe  = 1.0 / Ze_s(s_be, _le, _le2, _rle2, _en)
    z_le2 = (jw*_le2*_rle2)/(jw*_le2+_rle2) if (_en and _le2>0 and _rle2>0) else 0.0
    return {
        "Re(Yc)":        Yc.real,
        "|Yc|^2*Rdc":    (abs(Yc)**2) * rdc,
        "|Yc|^2*(R+Re2)":(abs(Yc)**2) * (rdc + z_le2.real),
        "|Yc|":          abs(Yc),
        "Re(Ybil)":      Yb.real,
        "Re(Ybil2x)":    Yb2.real,
        "Re(Y_BE)":      Ybe.real,
        "|Y_BE|^2*Rdc":  (abs(Ybe)**2) * rdc,
        "|Y_BE|":        abs(Ybe),
        "Re(Yc_noLe2)":  (1.0 / Ze_s(jw, _le, 0.0, _rle2, _en)).real,
        "|Yc_noLe2|":    abs(1.0 / Ze_s(jw, _le, 0.0, _rle2, _en)),
    }

vfs = cfg0.volts_full_scale
Vrms2 = 0.5 * (0.50 * vfs)**2
pts = [(100,152),(200,154),(521,180),(1000,159),(2500,165),(5000,186),(8000,222),(10000,251),(12000,282),(15000,324),(18000,359),(20000,376)]

Y_or = {f: infer_P_for_bsoft(bs) / Vrms2 for f, bs in pts}

print("\n=== 1. ORACLE Y_eff(f) (ABSOLUTE & NORM TO 1kHz) vs CANDIDATE ADMITTANCE MODELS ===")
cands = list(models_at_f(1000.0).keys())
print(f"{'freq':>6s} {'b_s':>4s} {'Y_or':>7s} {'Yo/Y1k':>7s} | " + " ".join(f"{c[:9]:>9s}" for c in cands[:7]))
err_sum = {c: 0.0 for c in cands}
for f, bs in pts:
    yo_n = Y_or[f] / Y_or[1000]
    m1k = models_at_f(1000.0)
    mf  = models_at_f(f)
    vals = []
    for c in cands:
        mn = mf[c] / m1k[c]
        err_sum[c] += (mn - yo_n)**2
        if c in cands[:7]:
            vals.append(f"{mn:9.4f}")
    print(f"{f:6d} {bs:4d} {Y_or[f]:7.4f} {yo_n:7.4f} | " + " ".join(vals))

print("\n  RMSE vs Oracle Y_or/Y1k across all 12 freqs (100Hz..20kHz):")
for c in sorted(cands, key=lambda k: err_sum[k]):
    print(f"    {c:20s}: RMSE = {math.sqrt(err_sum[c]/len(pts)):.4f}  (at 1kHz: model={models_at_f(1000.0)[c]:.4f}, Y_or={Y_or[1000]:.4f})")

print("\n=== 2. 2-TONE LINEARITY TEST (200 Hz + 15000 Hz) & RLe2 / Le OVERRIDES ===")
a2 = 0.50 / math.sqrt(2.0)
b_200 = measure_bsoft(lambda n: a2*math.sin(2*math.pi*200*n/SR), N_blk=500)
b_15k = measure_bsoft(lambda n: a2*math.sin(2*math.pi*15000*n/SR), N_blk=1100)
b_mix = measure_bsoft(lambda n: a2*math.sin(2*math.pi*200*n/SR) + a2*math.sin(2*math.pi*15000*n/SR), N_blk=450)
p_200 = infer_P_for_bsoft(b_200); p_15k = infer_P_for_bsoft(b_15k); p_mix = infer_P_for_bsoft(b_mix)
print(f"  200Hz(0.3536) alone: b={b_200} -> P={p_200:.4f} W")
print(f"  15kHz(0.3536) alone: b={b_15k} -> P={p_15k:.4f} W")
print(f"  SUM  (200+15k)     : b={b_mix} -> P={p_mix:.4f} W | P_200 + P_15k = {p_200+p_15k:.4f} W (ratio = {p_mix/(p_200+p_15k):.4f})")
b_15k_rle0 = measure_bsoft(lambda n: 0.50*math.sin(2*math.pi*15000*n/SR), [("LSM", tmod+15, 100.0)], N_blk=500)
b_15k_le0  = measure_bsoft(lambda n: 0.50*math.sin(2*math.pi*15000*n/SR), [("LSM", tmod+16, 0.0), ("LSM", tmod+17, 0.0)], N_blk=400)
print(f"  15kHz(0.50) stock b=324 | RLe2=100 -> b={b_15k_rle0} | Le=0,Le2=0 -> b={b_15k_le0}")
