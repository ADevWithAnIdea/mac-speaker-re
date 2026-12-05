import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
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
    for _ in range(55):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def get_L512(x, y, b):
    s0 = b*512 + 384; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

# Measure exact tau1(t) on const -24 dBFS during b=55..255 (where B1 wins, target L_f1 = -24 + 0.6777 - 1.0 = -24.3223!)
N = SR * 4
a24 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    v = math.sin(2.0*math.pi*1000.0*i/SR) * a24
    x[2*i] = v; x[2*i+1] = v
y = oracle.run_box("Norm", x, 2, block_size=512)

L_f1 = -24.3223
print("=== EXACT EMPIRICAL tau1(t) ON const -24 dBFS (b=60..240) ===")
prev_L = get_L512(x, y, 55)
prev_b = 55
for b in range(65, 255, 10):
    L = get_L512(x, y, b)
    dt = (b - prev_b) * 512.0 / SR
    # Average tau over [prev_b, b]: (L - L_f1) / (prev_L - L_f1) = exp(-dt / tau)
    tau_emp = -dt / math.log((L - L_f1) / (prev_L - L_f1))
    t_mid = 0.5 * (b + prev_b) * 512.0 / SR
    # Compare with tau_init * exp(-t / T_ad) + tau_min
    tau_mod = 0.064 + (64.0 - 0.064) * math.exp(-t_mid / 0.64)
    print(f"  b={b:3d} (t_mid={t_mid:5.3f}s): L={L:9.5f}  tau_emp={tau_emp:8.5f} s  tau_mod(64/0.64)={tau_mod:8.5f} s  ratio={tau_emp/tau_mod:.5f}")
    prev_L = L; prev_b = b
