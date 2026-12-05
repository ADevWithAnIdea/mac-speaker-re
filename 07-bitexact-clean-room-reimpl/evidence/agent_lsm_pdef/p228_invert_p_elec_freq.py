import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
ps = oracle.get_box_params("AID37_general", "LSM")
b6 = 6144; b18 = 18 * 1024; P0 = 1034 * 1024
rdc, bl, mms_g, rms, kms = ps[b6+1]["val"], ps[b6+4]["val"], ps[b6+5]["val"], ps[b6+6]["val"], ps[b6+7]["val"]
rle2, le, le2 = ps[b6+15]["val"], ps[b6+16]["val"], ps[b6+17]["val"]
vfs = ps[P0+0]["val"]
rth_vc, tau_vc = ps[b18+3]["val"], ps[b18+4]["val"]
rth_mag, tau_mag = ps[b18+5]["val"], ps[b18+6]["val"]
t_amb = ps[b18+7]["val"]
t_soft, t_hard, t_head = ps[P0+4]["val"], ps[P0+3]["val"], ps[P0+26]["val"]
print(f"Woofer thermal: rth_vc={rth_vc}, tau_vc={tau_vc}, rth_mag={rth_mag}, tau_mag={tau_mag}, amb={t_amb}, soft={t_soft}, hard={t_hard}, head={t_head}")
print(f"Woofer elec b6: rdc={rdc}, bl={bl}, mms_g={mms_g}, rms={rms}, kms={kms}, rle2={rle2}, le={le}, le2={le2}, vfs={vfs}")

# Exact Oracle b_hard from p227 (amp=0.85, CR=0):
oracle_bh = {100: 205, 200: 207, 521: 244, 1000: 214, 2500: 223, 5000: 251, 10000: 346}

# Simulate exact 2-node Foster RC (including soft-zone gain reduction!) for a given constant p_unit!
dt = 256.0 / SR
d_vc = math.exp(-dt / tau_vc)
d_mag = math.exp(-dt / tau_mag)
def sim_bhard(p_unit):
    dt_vc = 0.0; dt_mag = 0.0; g_cur = 1.0
    for b in range(600):
        p_act = p_unit * g_cur * g_cur
        dt_vc = dt_vc * d_vc + rth_vc * p_act * (1.0 - d_vc)
        dt_mag = dt_mag * d_mag + rth_mag * p_act * (1.0 - d_mag)
        t_vc = t_amb + dt_vc + dt_mag
        if t_vc >= t_hard + t_head:
            return b + 1  # +1 for 352-sample latency alignment
        elif t_vc >= t_soft:
            dt_s = t_vc - t_soft
            gt = math.exp(-0.0024 - 0.0095 * (dt_s ** 1.52) / (t_hard - t_soft))
            if gt < g_cur: g_cur = 0.99 * gt
    return -1

# Invert oracle_bh to exact p_unit_oracle(f) via bisection!
def inv_punit(target_b):
    lo, hi = 0.0, 200.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        b = sim_bhard(mid)
        if b != -1 and b <= target_b: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)

vrms2 = 0.5 * (0.85 * vfs) ** 2
mms = mms_g * 1e-3

print(f"\n{'freq':>6s} | {'O_bh':>4s} | {'Y_or_eff':>8s} | {'Re(Yc)':>8s} | {'Re(Ybil)':>8s} | {'Re(Ybe)':>8s} | {'Re(Yfe)':>8s} | {'|Yc|^2*ReZ':>10s} | {'noLe2':>8s}")
for f, bh in oracle_bh.items():
    p_or = inv_punit(bh)
    y_or = p_or / vrms2
    w = 2*math.pi*f; s_c = 1j*w
    z = complex(math.cos(w/SR), math.sin(w/SR))
    s_bil = 2*SR*(z - 1)/(z + 1)
    s_be  = SR*(1 - 1/z)
    s_fe  = SR*(z - 1)
    def y_of(s, use_le2=True):
        zm = (bl*bl*s)/(mms*s*s + rms*s + kms)
        zl = s*le + ((s*le2*rle2)/(s*le2 + rle2) if use_le2 else 0.0)
        return 1.0 / (rdc + zm + zl)
    yc = y_of(s_c); ybil = y_of(s_bil); ybe = y_of(s_be); yfe = y_of(s_fe); yn2 = y_of(s_c, False)
    print(f"{f:6d} | {bh:4d} | {y_or:8.5f} | {yc.real:8.5f} | {ybil.real:8.5f} | {ybe.real:8.5f} | {yfe.real:8.5f} | {abs(yc)**2*(rdc + (rle2*(w*le2)**2)/(rle2**2+(w*le2)**2)):10.5f} | {yn2.real:8.5f}")
