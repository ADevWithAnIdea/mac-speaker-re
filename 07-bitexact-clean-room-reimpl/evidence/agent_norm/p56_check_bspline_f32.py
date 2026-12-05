import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC = 1.0 / 65536.0

def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def ulp_diff(a, b):
    ia = struct.unpack("i", struct.pack("f", a))[0]
    ib = struct.unpack("i", struct.pack("f", b))[0]
    return abs(ia - ib)

# Probe Oracle at bs=1 (exact scalar steady-state gain = f32(10^(g_db/20)) * DC -> actually at bs=1, y[144] = g_init * DC!)
# Wait: at bs=1, after 144 samples, y[144] = f32(g_init * DC) -> divide by DC gives exact f32(g_init)!
knots = [-40, -34, -30, -29, -28.5, -24, -20.5, -18, -15, -12, -10, -6, 0]
print("=== Oracle exact f32(g_init) at 13 reset loudness values (bs=1, n=256) ===")
x = array.array("f", [DC] * (2 * 256))

def pwl_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    if L <= T: return -(M / (M + U)) * (L - T)
    return -((abs(T) - D) / abs(T)) * (L - T)

def bsp3_d(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return (t*t*t)/6.0
    return 0.0

def eval_d(L):
    h = 5.5; T = -12.0
    k0 = int(math.floor((L - T) / h))
    v = 0.0
    for k in range(k0 - 1, k0 + 3):
        Lk = T + k * h
        v += pwl_d(Lk) * bsp3_d((L - Lk) / h)
    return v

def eval_f32(L):
    h = f32(5.5); T = f32(-12.0); M = f32(8.0); U = f32(9.0); D = f32(10.0)
    Lf = f32(L)
    k0 = int(math.floor(f32(f32(Lf - T) / h)))
    v = f32(0.0)
    for k in range(k0 - 1, k0 + 3):
        Lk = f32(T + f32(float(k) * h))
        if Lk <= f32(T - f32(M + U)): pk = M
        elif Lk <= T: pk = f32(f32(-M / f32(M + U)) * f32(Lk - T))
        else: pk = f32(f32(-f32(f32(abs(T)) - D) / f32(abs(T))) * f32(Lk - T))
        u = abs(f32(f32(Lf - Lk) / h))
        if u < 1.0: w = f32(f32(f32(2.0/3.0) - f32(u*u)) + f32(0.5 * f32(f32(u*u)*u)))
        elif u < 2.0: t = f32(2.0 - u); w = f32(f32(f32(t*t)*t) / f32(6.0))
        else: w = f32(0.0)
        v = f32(v + f32(pk * w))
    return v

# Also check if knots are uniform around -29 (knee_lo) instead of T=-12, or different h (e.g. 5.5 vs exact)
# Print exact Oracle g_db vs eval_d(L) vs eval_f32(L)
for L in knots:
    y = oracle.run_box("Norm", x, 2, block_size=1, overrides=[("Norm", 28, float(L))])
    # Extract g from y[2*144] / DC (since DC = 2^-16 is exact power of 2, multiplying by 65536 is 0-ULP exact!)
    g_ref = f32(y[2 * 144] * 65536.0)
    gd_db = eval_d(L)
    g_d = f32(10.0 ** (gd_db / 20.0))
    gf_db = eval_f32(L)
    g_f = f32(10.0 ** (gf_db / 20.0))
    g_ref_db = 20.0 * math.log10(g_ref)
    print(f"  L={L:6.1f}: ref_db={g_ref_db:11.7f} d_err={g_ref_db-gd_db:+.7f} (ulp_d={ulp_diff(g_ref, g_d):2d}) f_err={g_ref_db-gf_db:+.7f} (ulp_f={ulp_diff(g_ref, g_f):2d})")
