import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]

print("=== 1. FINE B-SPLINE ERROR SCAN [-35 .. -10] ===")
DC = 1.0 / 65536.0
x_dc = array.array("f", [DC]*(2*512))
for L in [-35.0, -34.0, -31.0, -30.0, -29.5, -29.1, -29.01, -29.001, -29.0, -28.999, -28.99, -28.9, -28.5, -28.0, -27.0, -25.0, -23.5, -18.0, -17.5, -12.0]:
    y_o = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, L)])
    st = Stage01Norm(sample_rate=SR, exp_reset_lkfs=L)
    y_m = st.process_interleaved(x_dc, block_size=512)
    cmp = oracle.compare_f32(y_o, y_m)
    d144 = f2u(y_o[2*144]) - f2u(y_m[2*144])
    d511 = f2u(y_o[2*511]) - f2u(y_m[2*511])
    print(f"  L={L:8.3f}: d144={d144:+3d} ULP  d511={d511:+3d} ULP  max_ulp={cmp['max_ulp']:2d}")

print("\n=== 2. TEST EXACT BRANCH 1 tau1(t) UPDATE LAWS ACROSS bs=64, 128, 256, 512 ===")
N = SR * 4
a0 = 1.0
a24 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a0 if i < 5120 else a24
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x[2*i] = v; x[2*i+1] = v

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

k200 = math.tan(math.pi * 200.0 / SR)
b0 = f32(k200 / (1.0 + k200))
a1 = f32((k200 - 1.0) / (1.0 + k200))
def get_L_at(y, sample_end):
    us = []
    for i in range(sample_end - 40, sample_end):
        x0 = x[2*(i-144)]; x1 = x[2*(i-1-144)]
        if abs(x0) > 1e-4 and abs(x1) > 1e-4:
            g0 = y[2*i]/x0; g1 = y[2*(i-1)]/x1
            us.append((g0 + a1*g1)/(2.0*b0))
    us.sort()
    return inv_curve(20.0*math.log10(us[len(us)//2]))

ys_o = {bs: oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 28, -28.0)]) for bs in [64, 128, 256, 512]}

# Wait: also check bs=32 and bs=16!
for bs in [16, 32]:
    ys_o[bs] = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 28, -28.0)])

print("  L at b=300 (t=3.211s) across bs=16..512:")
for bs in [16, 32, 64, 128, 256, 512]:
    print(f"    bs={bs:3d}: b100={get_L_at(ys_o[bs], 101*512):9.5f}  b200={get_L_at(ys_o[bs], 201*512):9.5f}  b300={get_L_at(ys_o[bs], 301*512):9.5f}")

# Simulate candidate update laws for tau & L_det1 on exact p_fast sequence!
# Precompute exact p_fast (using vDSP-like or simple exact steady p_fast after b=5; for accuracy use Stage01Norm? Better: compute exact sidechain in Python for 1kHz!)
# Actually, let's just simulate the B1 ODE from b=10 (L = -7.452657 at sample 10*512) with L_f1 = -24.32230!
# Wait: test EXACT sample-rate vs chunk-rate forward-Euler / exp updates for tau and L_det1!
def sim_b1(bs, mode):
    # Start at i=0 with exact L_f1(i) approximate: 0 dBFS for i<5120, -24 dBFS for i>=5120, 30ms p_fast
    a_pf = math.exp(-1.0 / (SR * 0.030))
    p_fast = 0.0
    g_1k = 10.0**(0.67770/10.0)
    L_det1 = -28.0
    tau = 64.0
    res = {}
    for chunk_start in range(0, N, bs):
        # Update per chunk vs per 64
        if mode == "chunk_euler_tau_before":
            # wait: update tau once per chunk using Forward Euler (1 - dt/0.64)
            pass
        for i in range(chunk_start, min(chunk_start+bs, N)):
            p_in = (a0*a0 if i < 5120 else a24*a24) * g_1k
            p_fast = a_pf * p_fast + (1.0 - a_pf) * p_in
            if mode == "chunk_end_all":
                pass
            elif (i & 63) == 0:
                Lf1 = 10.0*math.log10(max(p_fast, 1e-12)) - 1.0
                Lf8 = Lf1 - 7.0
                if mode == "hop64_exp":
                    if Lf8 > -70.0:
                        a = math.exp(-64.0/(SR*0.64))
                        tau = a*tau + (1.0-a)*0.064
                    if Lf8 >= L_det1: L_det1 = Lf8
                    elif Lf1 < L_det1:
                        c = 1.0 - math.exp(-(64.0/SR)/tau)
                        L_det1 += c*(Lf1 - L_det1)
        if mode == "chunk_end_all":
            # Update BOTH tau (Euler) and L_det1 ONCE PER CHUNK!
            Lf1 = 10.0*math.log10(max(p_fast, 1e-12)) - 1.0
            Lf8 = Lf1 - 7.0
            dt = bs / SR
            if Lf8 > -70.0:
                tau = tau + (dt / 0.64) * (0.064 - tau)
            if Lf8 >= L_det1: L_det1 = Lf8
            elif Lf1 < L_det1:
                c = 1.0 - math.exp(-dt / tau)
                L_det1 += c*(Lf1 - L_det1)
        elif mode == "chunk_end_exp_tau":
            Lf1 = 10.0*math.log10(max(p_fast, 1e-12)) - 1.0
            Lf8 = Lf1 - 7.0
            dt = bs / SR
            if Lf8 > -70.0:
                a = math.exp(-dt / 0.64)
                tau = a*tau + (1.0-a)*0.064
            if Lf8 >= L_det1: L_det1 = Lf8
            elif Lf1 < L_det1:
                c = 1.0 - math.exp(-dt / tau)
                L_det1 += c*(Lf1 - L_det1)
        elif mode == "chunk_euler_tau_hop64_L":
            # Already updated L? No, do it cleanly below
            pass
        end_i = chunk_start + bs
        if end_i in (101*512, 201*512, 301*512):
            res[end_i // 512 - 1] = L_det1
    return res

print("\n  Compare chunk_end_all (Euler tau) vs chunk_end_exp_tau vs Oracle:")
for mode in ["chunk_end_all", "chunk_end_exp_tau"]:
    print(f"  [{mode}]")
    for bs in [16, 32, 64, 128, 256, 512]:
        r = sim_b1(bs, mode)
        o300 = get_L_at(ys_o[bs], 301*512)
        o200 = get_L_at(ys_o[bs], 201*512)
        print(f"    bs={bs:3d}: sim200={r[200]:9.5f} (err={r[200]-o200:+.5f})  sim300={r[300]:9.5f} (err={r[300]-o300:+.5f})")
