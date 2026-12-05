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

p_in = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/00_in.f32"
xin = oracle.read_f32(p_in)
n_f = len(xin) // 2
x_dc = array.array("f", xin)
for i in range(n_f): x_dc[2*i+1] += dc

def get_L(ov):
    y0 = oracle.run_box("Norm", xin, block_size=512, overrides=ov)
    y1 = oracle.run_box("Norm", x_dc, block_size=512, overrides=ov)
    n_blk = n_f // 512
    Ls = []
    for b in range(n_blk):
        def get_g(n):
            if n < 144: return 10.0 ** (eval_bspline_curve(-18.0)/20.0)
            xl = xin[2*(n-144)]; xr = xin[2*(n-144)+1]
            if abs(xl) >= abs(xr) and abs(xl) > 5e-4: return y0[2*n] / xl
            if abs(xr) > 5e-4: return y0[2*n+1] / xr
            return (y1[2*n+1] - y0[2*n+1]) / dc
        us = [(get_g(b*512+off) + a1_200*get_g(b*512+off-1))/(2.0*b0_200) for off in range(504, 512) if b*512+off >= 145]
        us.sort()
        Ls.append(inv_bspline(20.0 * math.log10(max(us[len(us)//2], 1e-9))) if us else -18.0)
    return Ls

L_st = get_L(None)
L_a2 = get_L([("Norm", 13, 2.0)])
L_q0 = get_L([("Norm", 3, 0.0)])
L_q2 = get_L([("Norm", 3, 2.0)])

print("  blk  |   stock(a3,q3)  |    algo=2       |    qual=0       |    qual=2")
for b in [58, 59, 60, 61, 64, 72, 76, 78, 80, 84, 88, 120, 168, 170, 176, 187, 190, 240, 260, 280, 285, 288, 304, 320]:
    print(f"  b={b:3d} | {L_st[b]:+14.5f} | {L_a2[b]:+14.5f} | {L_q0[b]:+14.5f} | {L_q2[b]:+14.5f}")
