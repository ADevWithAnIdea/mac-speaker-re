import array, ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC = 1.0 / 65536.0

def f32(x): return struct.unpack("f", struct.pack("f", x))[0]

def eval_curve(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5
    k = int(math.floor(u))
    t = u - k
    w0 = ((1.0 - t) ** 3) / 6.0
    w1 = (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0
    w2 = (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0
    w3 = (t ** 3) / 6.0
    return (w0 * pwl(T + 5.5 * (k - 1)) + w1 * pwl(T + 5.5 * k)
          + w2 * pwl(T + 5.5 * (k + 1)) + w3 * pwl(T + 5.5 * (k + 2)))

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = f32(k200 / (1.0 + k200))
a1_200 = f32((k200 - 1.0) / (1.0 + k200))

# Test 100 Hz, 1000 Hz, 4000 Hz, 8000 Hz at blk=200 (bs=64) against f64 vs f32 sc1/sc2 & bilinear vs exp p_fast!
n = 16384
def sim_b1(xL, sc_double=False, pf_mode="exp", pf_f32=False, sc_hp=1, stage1_formula=False):
    # Stage 1 BS.1770
    if stage1_formula:
        # Exact ITU-R BS.1770-4 analog formula
        f0 = 1681.974450955533
        G = 3.999843853973347
        Q = 0.7071752369554196
        K = math.tan(math.pi * f0 / SR)
        Vh = 10.0**(G / 20.0)
        Vb = Vh**0.4996667741545416
        a0 = 1.0 + K / Q + K * K
        b1_0 = (Vh + Vb * K / Q + K * K) / a0
        b1_1 = 2.0 * (K * K - Vh) / a0
        b1_2 = (Vh - Vb * K / Q + K * K) / a0
        a1_1 = 2.0 * (K * K - 1.0) / a0
        a1_2 = (1.0 - K / Q + K * K) / a0
    else:
        b1_0, b1_1, b1_2 = 1.53512485958697, -2.69169618940638, 1.19839281085285
        a1_1, a1_2 = -1.69065929318241, 0.73248077421585
    if sc_hp:
        k = math.tan(math.pi * 80.0 / SR)
        nm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
        b2_0, b2_1, b2_2 = nm, -2.0 * nm, nm
        a2_1, a2_2 = 2.0 * (k * k - 1.0) * nm, (1.0 - math.sqrt(2.0) * k + k * k) * nm
    else:
        b2_0, b2_1, b2_2 = 1.0, -2.0, 1.0
        a2_1, a2_2 = -1.99004745483398, 0.99007225036621
    if not sc_double:
        b1_0, b1_1, b1_2, a1_1, a1_2 = map(f32, (b1_0, b1_1, b1_2, a1_1, a1_2))
        b2_0, b2_1, b2_2, a2_1, a2_2 = map(f32, (b2_0, b2_1, b2_2, a2_1, a2_2))

    z1a = z2a = z1b = z2b = 0.0
    p_fast = 0.0
    pf_z1 = 0.0
    a_pf = math.exp(-1.0 / (SR * 0.030))
    if pf_mode == "bilinear":
        # fc = 1/(2*pi*0.030) = 5.30516477 Hz
        kp = math.tan(math.pi / (2.0 * math.pi * 0.030 * SR))
        bp0 = kp / (1.0 + kp); ap1 = (kp - 1.0) / (1.0 + kp)
    elif pf_mode == "f32_exp":
        a_pf = f32(a_pf)

    L_det1 = -18.0
    out_L = {}
    for i in range(len(xL)):
        if i == 64: z1a = z2a = z1b = z2b = 0.0
        xi = xL[i]
        if sc_double:
            t = b1_0 * xi + z1a
            z1a = b1_1 * xi - a1_1 * t + z2a
            z2a = b1_2 * xi - a1_2 * t
            w = b2_0 * t + z1b
            z1b = b2_1 * t - a2_1 * w + z2b
            z2b = b2_2 * t - a2_2 * w
        else:
            t = f32(f32(b1_0 * xi) + z1a)
            z1a = f32(f32(f32(b1_1 * xi) - f32(a1_1 * t)) + z2a)
            z2a = f32(f32(b1_2 * xi) - f32(a1_2 * t))
            w = f32(f32(b2_0 * t) + z1b)
            z1b = f32(f32(f32(b2_1 * t) - f32(a2_1 * w)) + z2b)
            z2b = f32(f32(b2_2 * t) - f32(a2_2 * w))
        p = w * w
        if pf_mode == "bilinear":
            pf_out = bp0 * p + pf_z1
            pf_z1 = bp0 * p - ap1 * pf_out
            p_fast = pf_out
        elif pf_f32:
            p_fast = f32(f32(f32(a_pf) * p_fast) + f32(f32(1.0 - f32(a_pf)) * f32(p)))
        else:
            p_fast = a_pf * p_fast + (1.0 - a_pf) * p
        if (i & 63) == 0:
            L_f8 = 10.0 * math.log10(max(p_fast, 1e-12)) - 8.0
            if L_f8 > L_det1: L_det1 = L_f8
        if i == 200 * 64 + 63:
            out_L[200] = L_det1
        if i == 5 * 64 + 63:
            out_L[5] = L_det1
        if i == 10 * 64 + 63:
            out_L[10] = L_det1
    return out_L

for freq in [100.0, 1000.0, 4000.0]:
    x = array.array("f", [0.0] * (2 * n))
    xL = [0.0] * n
    for i in range(n):
        v = f32(math.sin(2.0 * math.pi * freq * i / SR))
        x[2 * i] = v; x[2 * i + 1] = DC; xL[i] = v
    yr = oracle.run_box("Norm", x, 2, block_size=64)
    refs = {}
    for blk in [5, 10, 200]:
        i = blk * 64 + 32
        ur = (yr[2*i+1]/DC + a1_200*(yr[2*(i-1)+1]/DC)) / (2.0 * b0_200)
        refs[blk] = inv_curve(20.0 * math.log10(ur))
    print(f"\n=== f = {freq:.0f} Hz (refs: b5={refs[5]:.5f}, b10={refs[10]:.5f}, b200={refs[200]:.5f}) ===")
    for name, kw in [
        ("f32 sc, f64 exp    ", dict(sc_double=False, pf_mode="exp")),
        ("f64 sc, f64 exp    ", dict(sc_double=True,  pf_mode="exp")),
        ("f64 sc, bilinear pf", dict(sc_double=True,  pf_mode="bilinear")),
        ("f32 sc, bilinear pf", dict(sc_double=False, pf_mode="bilinear")),
        ("f32 sc, f32 exp    ", dict(sc_double=False, pf_mode="f32_exp", pf_f32=True)),
        ("f64 sc, formula s1 ", dict(sc_double=True,  pf_mode="exp", stage1_formula=True)),
    ]:
        o = sim_b1(xL, **kw)
        print(f"  {name:20s}: d5={refs[5]-o[5]:+.6f}  d10={refs[10]-o[10]:+.6f}  d200={refs[200]-o[200]:+.6f}")
