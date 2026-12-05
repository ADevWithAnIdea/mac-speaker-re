import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0: t = 2.0 - a; return t*t*t / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    return sum(pwl_gain(T + k * h, T, M, U, D) * bspline3((L - (T + k * h)) / h) for k in range(k0 - 1, k0 + 3))

def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = k200 / (1.0 + k200); a1_200 = (k200 - 1.0) / (1.0 + k200)

b1_bs = [1.53512485958697, -2.69169618940638, 1.19839281085285]
a1_bs = [1.0, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
b_hp80 = [n80, -2.0*n80, n80]
a_hp80 = [1.0, 2.0*(k80*k80 - 1.0)*n80, (1.0 - math.sqrt(2.0)*k80 + k80*k80)*n80]

def filter_biquad(xs, b, a):
    out_arr = [0.0] * len(xs)
    z1 = z2 = 0.0
    b0, b1, b2 = b; _, a1, a2 = a
    for i, xi in enumerate(xs):
        o = b0 * xi + z1
        z1 = b1 * xi - a1 * o + z2
        z2 = b2 * xi - a2 * o
        out_arr[i] = o
    return out_arr

def extract_clean_L_ora(xin, yref, bs=512):
    n_f = len(xin) // 2
    x_dc = array.array("f", xin)
    for i in range(n_f): x_dc[2*i+1] += dc
    y_dc = oracle.run_box("Norm", x_dc, block_size=bs)

    n_blk = n_f // bs
    L_ora = []
    for b in range(n_blk):
        # Extract g at last two samples of block (where 200Hz LPF has settled, or invert 200Hz LPF!)
        # For clean g[n], use direct division if |x[n-144]| > 1e-3, else DC diff!
        def get_g(n):
            if n < 144: return 10.0 ** (eval_bspline_curve(-18.0)/20.0)
            xl = xin[2*(n-144)]; xr = xin[2*(n-144)+1]
            if abs(xl) >= abs(xr) and abs(xl) > 5e-4:
                return yref[2*n] / xl
            if abs(xr) > 5e-4:
                return yref[2*n+1] / xr
            return (y_dc[2*n+1] - yref[2*n+1]) / dc
        # Use median over 5 samples near end of block of (g[n] + a1*g[n-1])/(2*b0)
        us = []
        for off in range(max(2, bs - 8), bs):
            n = b * bs + off
            if n >= 145:
                g1 = get_g(n); g0 = get_g(n - 1)
                us.append((g1 + a1_200 * g0) / (2.0 * b0_200))
        if not us:
            L_ora.append(-18.0)
        else:
            us.sort()
            u = us[len(us)//2]
            L_ora.append(inv_bspline(20.0 * math.log10(max(u, 1e-9))))
    return L_ora

# Inspect clean L_ora on system_sounds, speech, music_synth around key events!
for clip in ["system_sounds", "speech", "music_synth"]:
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in)
    yref = oracle.read_f32(p_out)
    n_f = len(xin) // 2
    L_ora = extract_clean_L_ora(xin, yref, bs=512)
    # Count how many blocks have |dL| > 1e-4 at m8==0 vs m8!=0!
    m8_0 = sum(1 for b in range(1, len(L_ora)) if abs(L_ora[b]-L_ora[b-1]) > 1e-4 and b%8 == 0)
    m8_n = sum(1 for b in range(1, len(L_ora)) if abs(L_ora[b]-L_ora[b-1]) > 1e-4 and b%8 != 0)
    print(f"\n=== {clip}: {len(L_ora)} blocks, min_L={min(L_ora):.3f}, max_L={max(L_ora):.3f}, chg(m8=0)={m8_0}, chg(m8!=0)={m8_n} ===")
    if clip == "system_sounds":
        wL = filter_biquad(filter_biquad([xin[2*i] for i in range(n_f)], b1_bs, a1_bs), b_hp80, a_hp80)
        wR = filter_biquad(filter_biquad([xin[2*i+1] for i in range(n_f)], b1_bs, a1_bs), b_hp80, a_hp80)
        for b in list(range(165, 200)) + list(range(278, 315)):
            p_blk = sum(wL[i]*wL[i] + wR[i]*wR[i] for i in range(b*512, (b+1)*512)) / 512.0
            L_blk = 10.0 * math.log10(p_blk + 1e-18) - 0.691
            print(f"  b={b:3d} (m8={b%8}): L_blk={L_blk:+6.1f} | L_ora={L_ora[b]:+9.5f} dL={L_ora[b]-L_ora[b-1]:+9.5f}")
