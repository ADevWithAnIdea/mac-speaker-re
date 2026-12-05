import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]

def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(58):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

# Fit exact tau_0, T_ad, tau_min from p91 data (0 dBFS 10 blks -> -24 dBFS, plus long cold release at t=8s!)
N = SR * 9
a0 = 1.0
a24 = 10.0**(-24.0/20.0)
a60 = 10.0**(-60.0/20.0)

# Test A: 0 dBFS for 10 blks -> -24 dBFS for 4s -> 0 dBFS for 0.5s (t=4.1..4.6s) -> -24 dBFS (t=4.6..9s)
# Wait: better, run 0 dBFS for 6s -> -24 dBFS for 3s to get EXACT asymptotic tau_min!
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a0 if i < SR*6 else a24
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x[2*i] = v; x[2*i+1] = v
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -28.0)])

def get_L(x, y, b):
    s0 = b*512 + 384; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

print("=== EXACT ASYMPTOTIC tau_min (after 6s of 0 dBFS, then -24 dBFS) ===")
L_f1 = -24.0 + 0.67770 - 1.0
b_drop = (SR * 6) // 512 # 562.5
for b in range(566, 610):
    Lb = get_L(x, y, b)
    Lp = get_L(x, y, b-1)
    if Lp > Lb + 1e-4 and Lb > L_f1 + 0.01:
        tau = -(512.0/SR) / math.log((Lb - L_f1) / (Lp - L_f1))
        print(f"  b={b} (dt_after={((b-562.5)*512/SR):.4f}s): L={Lb:10.6f}  tau={tau:.7f} s")

# Test B: exact per-64-sample hop tau1(k) on 0 dBFS (10 blks) -> -24 dBFS, and solve 3-param (tau0, T_ad, tau_min)
N2 = SR * 4
x2 = array.array("f", [0.0]*(2*N2))
for i in range(N2):
    amp = a0 if i < 512*10 else a24
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x2[2*i] = v; x2[2*i+1] = v
y2 = oracle.run_box("Norm", x2, 2, block_size=512, overrides=[("Norm", 28, -28.0)])

pts = []
for b in range(60, 310, 5):
    Lb = get_L(x2, y2, b)
    Lp = get_L(x2, y2, b-1)
    tau = -(512.0/SR) / math.log((Lb - L_f1) / (Lp - L_f1))
    t_mid = (b - 0.5) * 512.0 / SR
    pts.append((t_mid, tau))

# Grid/Newton fit tau(t) = tmin + (t0 - tmin) * exp(-t / Tad)
best = (1e9, 0, 0, 0)
for tmin_i in range(600, 680, 2):
    tmin = tmin_i * 1e-4
    # linear regression of log(tau - tmin) vs t
    ys = [math.log(tau - tmin) for t, tau in pts if tau > tmin + 0.05]
    ts = [t for t, tau in pts if tau > tmin + 0.05]
    mt = sum(ts)/len(ts); my = sum(ys)/len(ys)
    slope = sum((t-mt)*(yv-my) for t, yv in zip(ts, ys)) / sum((t-mt)**2 for t in ts)
    inter = my - slope * mt
    Tad = -1.0 / slope
    t0 = math.exp(inter) + tmin
    err = max(abs(tau - (tmin + (t0 - tmin)*math.exp(-t/Tad))) / tau for t, tau in pts)
    if err < best[0]:
        best = (err, t0, Tad, tmin)
print(f"\n=== 3-PARAM FIT tau(t) = tmin + (t0 - tmin)*exp(-t/Tad) ===")
print(f"  max_rel_err={best[0]:.7f}  t0={best[1]:.6f} s  T_ad={best[2]:.6f} s  tau_min={best[3]:.6f} s")

# WAIT: also test tau_rate(t) = 1 / tau(t) or log(tau(t)) = log_min + (log_max - log_min) * exp(-t / T)!!
# Wait: if log(tau) decays exponentially, slope of log(tau) wouldn't be constant! Here slope of log(tau-tmin) IS constant!
# Wait: what if tau(t) = max(tmin, t0 * exp(-t/Tad)) (NO +tmin asymptotic offset, hard clamp at tmin)?!
for name, fn in [
    ("asymptotic tmin + (t0-tmin)*exp(-t/T)", lambda t, t0, T, tm: tm + (t0-tm)*math.exp(-t/T)),
    ("hard clamp max(tmin, t0*exp(-t/T))",    lambda t, t0, T, tm: max(tm, t0*math.exp(-t/T))),
]:
    pass
# Check hard clamp residual:
ys = [math.log(tau) for t, tau in pts if tau > 1.0]
ts = [t for t, tau in pts if tau > 1.0]
mt = sum(ts)/len(ts); my = sum(ys)/len(ys)
slope = sum((t-mt)*(yv-my) for t, yv in zip(ts, ys)) / sum((t-mt)**2 for t in ts)
inter = my - slope * mt
Tad_hc = -1.0 / slope; t0_hc = math.exp(inter)
print(f"  hard-clamp fit (tau>1.0): t0={t0_hc:.6f} s  T_ad={Tad_hc:.6f} s")
for t, tau in pts[::5]:
    p_asym = best[3] + (best[1]-best[3])*math.exp(-t/best[2])
    p_hc = t0_hc * math.exp(-t/Tad_hc)
    print(f"    t={t:6.4f}s: emp={tau:9.6f}  asym_err={tau-p_asym:+.6f}  hc_err={tau-p_hc:+.6f}")
