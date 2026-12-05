import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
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
def get_L_end(x, y, s1):
    s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

a18 = 10.0**(-18.0/20.0)
a16 = 10.0**(-16.0/20.0)
a14 = 10.0**(-14.0/20.0)
a10 = 10.0**(-10.0/20.0)

def xray_L_I(segs, k_probe, ov):
    # Append 1 block of -10 dBFS right at block k_probe (total length = k_probe + 1 blocks)
    # Wait: make sure -10 dBFS is only 1 block (4096 samples = 8 blocks of 512).
    # At end of block k_probe (sample (k_probe+1)*4096), L_up_cap_512 = -11.32 (above -14!),
    # B1 = -17.32 (below -14!), B2 never moves (8 < 47 blocks!),
    # and the -10 dBFS block hasn't exited the 2-block p4k_pipe yet!
    N = (k_probe + 1) * 4096
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        end = min(pos + nb*4096, k_probe*4096)
        for i in range(pos, end):
            v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
            x[2*i] = v; x[2*i+1] = v
        pos += nb*4096
        if pos >= k_probe*4096:
            break
    # Probe block at k_probe:
    for i in range(k_probe*4096, (k_probe+1)*4096):
        v = math.sin(2.0*math.pi*1000.0*i/SR) * a10
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
    return get_L_end(x, y, (k_probe + 1) * 4096)

print("=== X-RAY 1: TRUE HIDDEN L_I(k) DURING CONSTANT -14 dBFS (p28=-18) ===")
for label, ov in [("default", [("Norm", 28, -18.0)]),
                  ("VAD p45=5s", [("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])]:
    print(f"\n  [{label}] p28=-18 -> const -14 dBFS:")
    for k in [10, 12, 15, 20, 30, 50, 80, 120, 160, 180, 185, 186, 187, 190, 200, 220, 260, 300]:
        LI = xray_L_I([(k, a14)], k, ov)
        print(f"    k={k:3d} ({k*4096/SR:6.3f}s): L_I = {LI:10.6f}")

print("\n=== X-RAY 2: TRUE HIDDEN L_I(dk) DURING -14 (T_pre) -> -16 (p28=-18) ===")
for T_pre, label, ov in [
    (180, "T=180 default",    [("Norm", 28, -18.0)]),
    (300, "T=300 default",    [("Norm", 28, -18.0)]),
    (300, "T=300 VAD p45=5s", [("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)]),
    (300, "T=300 VAD p45=10s",[("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 10.0)]),
]:
    print(f"\n  [{label}]:")
    for dk in [0, 2, 4, 6, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100]:
        LI = xray_L_I([(T_pre, a14), (dk, a16)], T_pre + dk, ov)
        print(f"    dk={dk:3d} ({dk*4096/SR:5.2f}s): L_I = {LI:10.6f}")
