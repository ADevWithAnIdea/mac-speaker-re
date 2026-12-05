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

# Verify DC trick doesn't alter sidechain on system_sounds!
p_in = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/00_in.f32"
p_out = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/01_Norm.f32"
xin = oracle.read_f32(p_in)
yref = oracle.read_f32(p_out)
n_f = len(xin) // 2

# Add dc to R only, compare y_L against yref_L!
x_dc = array.array("f", xin)
for i in range(n_f):
    x_dc[2*i+1] += dc
y_dc = oracle.run_box("Norm", x_dc, block_size=512)
max_L_diff = max(abs(y_dc[2*i] - yref[2*i]) for i in range(n_f))
print(f"DC probe invariance check on system_sounds y_L: max_abs_diff = {max_L_diff:.3e}")

# Now extract EXACT L_ora[b] on EVERY block of system_sounds using (y_dc_R - yref_R) / dc!
# WAIT A SECOND! (y_dc_R[i] - yref_R[i]) / dc = g[i] * ((x_R[i-144] + dc) - x_R[i-144]) / dc = EXACT g[i] ON EVERY SINGLE SAMPLE EVEN WHEN x=0!!
g_exact = [(y_dc[2*i+1] - yref[2*i+1]) / dc for i in range(n_f)]
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = k200 / (1.0 + k200); a1_200 = (k200 - 1.0) / (1.0 + k200)

# Compute sidechain K-weighted block power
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

wL = filter_biquad(filter_biquad([xin[2*i] for i in range(n_f)], b1_bs, a1_bs), b_hp80, a_hp80)
wR = filter_biquad(filter_biquad([xin[2*i+1] for i in range(n_f)], b1_bs, a1_bs), b_hp80, a_hp80)

n_blk = n_f // 512
L_ora = []
for b in range(n_blk):
    n = b * 512 + 511
    if n < 145:
        L_ora.append(-18.0)
    else:
        u = (g_exact[n] + a1_200 * g_exact[n-1]) / (2.0 * b0_200)
        L_ora.append(inv_bspline(20.0 * math.log10(max(u, 1e-9))))

print("\n=== system_sounds EXACT block-by-block L_ora (b=45..340, showing all interesting transitions) ===")
p_fast = 0.0
alpha_64 = math.exp(-64.0 / (SR * 0.030))
for b in range(min(n_blk, 360)):
    p_blk = sum(wL[i]*wL[i] + wR[i]*wR[i] for i in range(b*512, (b+1)*512)) / 512.0
    for sb in range(8):
        s0 = b*512 + sb*64
        ps = sum(wL[i]*wL[i] + wR[i]*wR[i] for i in range(s0, s0+64)) / 64.0
        p_fast = alpha_64 * p_fast + (1.0 - alpha_64) * ps
    L_blk = 10.0 * math.log10(p_blk + 1e-18) - 0.691
    L_f6 = 10.0 * math.log10(p_fast + 1e-18) - 8.0
    dL = L_ora[b] - L_ora[b-1] if b > 0 else 0.0
    if (45 <= b <= 90 and b % 4 == 0) or (160 <= b <= 196 and (b % 2 == 0 or abs(dL) > 0.1)) or (235 <= b <= 315 and (b % 4 == 0 or abs(dL) > 0.15)):
        print(f"  b={b:3d} (m8={b%8}, {(b+1)*512/SR:5.2f}s): L_blk={L_blk:+6.1f} L_f6={L_f6:+6.1f} | L_ora={L_ora[b]:+8.4f} dL={dL:+8.5f}")
