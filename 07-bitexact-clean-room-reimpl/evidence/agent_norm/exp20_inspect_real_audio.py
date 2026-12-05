import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000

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

# Sidechain filters: BS.1770 stage 1 + Butterworth 2nd-order 80 Hz HPF
b1_bs = [1.53512485958697, -2.69169618940638, 1.19839281085285]
a1_bs = [1.0, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
b_hp80 = [n80, -2.0*n80, n80]
a_hp80 = [1.0, 2.0*(k80*k80 - 1.0)*n80, (1.0 - math.sqrt(2.0)*k80 + k80*k80)*n80]

def filter_biquad(x, b, a):
    y = [0.0] * len(x)
    z1 = z2 = 0.0
    b0, b1, b2 = b
    _, a1, a2 = a
    for i, xi in enumerate(x):
        out = b0 * xi + z1
        z1 = b1 * xi - a1 * out + z2
        z2 = b2 * xi - a2 * out
        y[i] = out
    return y

k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = k200 / (1.0 + k200)
a1_200 = (k200 - 1.0) / (1.0 + k200)

for clip in ["speech", "music_synth", "system_sounds"]:
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in)
    yref = oracle.read_f32(p_out)
    n_f = len(xin) // 2
    xL = [xin[2*i] for i in range(n_f)]
    xR = [xin[2*i+1] for i in range(n_f)]
    # K-weight + HP80
    wL = filter_biquad(filter_biquad(xL, b1_bs, a1_bs), b_hp80, a_hp80)
    wR = filter_biquad(filter_biquad(xR, b1_bs, a1_bs), b_hp80, a_hp80)

    # Extract oracle gain at every block (using max |x[i-144]| in last 128 samples of block)
    n_blk = n_f // 512
    print(f"\n================ {clip} ({n_blk} blocks = {n_f/SR:.2f}s) ================")
    p_fast = 0.0
    alpha_64 = math.exp(-64.0 / (SR * 0.030))
    prev_L = -18.0
    printed = 0
    for b in range(min(n_blk, 400)):
        # Update p_fast in 8 sub-blocks of 64
        p_blk = 0.0
        for sb in range(8):
            s0 = b * 512 + sb * 64
            ps = sum(wL[i]*wL[i] + wR[i]*wR[i] for i in range(s0, s0 + 64)) / 64.0
            p_blk += ps
            p_fast = alpha_64 * p_fast + (1.0 - alpha_64) * ps
        p_blk /= 8.0
        L_blk = 10.0 * math.log10(p_blk + 1e-18) - 0.691
        L_f6 = 10.0 * math.log10(p_fast + 1e-18) - 0.691 - 1.25 - 6.0

        # Estimate oracle target gain u in block b from samples in second half of block
        g_est = None
        best_a = 1e-3
        for i in range(max(144, b*512 + 256), b*512 + 512):
            a = abs(xin[2*(i-144)])
            if a > best_a:
                best_a = a
                g_est = yref[2*i] / xin[2*(i-144)]
            a2 = abs(xin[2*(i-144)+1])
            if a2 > best_a:
                best_a = a2
                g_est = yref[2*i+1] / xin[2*(i-144)+1]
        if g_est is not None and g_est > 0:
            L_ora = inv_bspline(20.0 * math.log10(g_est))
        else:
            L_ora = float("nan")

        dL = (L_ora - prev_L) if not math.isnan(L_ora) else 0.0
        if not math.isnan(L_ora):
            if (b < 20 or b % 16 == 0 or abs(dL) > 0.15) and printed < 45:
                print(f"  b={b:3d} (m8={b%8}, {(b+1)*512/SR:5.2f}s): L_blk={L_blk:+6.2f} L_f6={L_f6:+6.2f} | L_ora={L_ora:+7.3f} dL={dL:+7.4f}")
                printed += 1
            prev_L = L_ora
