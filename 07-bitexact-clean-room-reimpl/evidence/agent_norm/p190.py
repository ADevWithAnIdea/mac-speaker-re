import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC = 1.0 / 65536.0
def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

print("=== 1. Exact x-intercept of cold L_det1 decay during t=0 silence ===")
pts = []
for T_sil in (50, 60, 70, 80, 90):
    nb = T_sil + 10
    x = array.array("f", [0.0] * (2 * nb * 512))
    amp40 = 10.0**(-40.0/20.0)
    for b in range(nb):
        for k in range(512):
            i = b*512 + k
            if b >= T_sil:
                s = amp40 * math.sin(2*math.pi*1000.0*i/SR)
                x[2*i] = s; x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512)
    # b = T_sil + 3 is right after onset drop of B3
    b = T_sil + 3
    i0, i1 = b*512+256, b*512+512
    er = sum(y[2*i]**2 + y[2*i+1]**2 for i in range(i0, i1))
    ei = sum(x[2*(i-144)]**2 + x[2*(i-144)+1]**2 for i in range(i0, i1))
    L = inv_bs(10*math.log10(max(er/ei, 1e-18)))
    pts.append((T_sil, L))
    print(f"  T_sil={T_sil:2d}: L(T+3)={L:.6f}")

# Linear regression on (T_sil, L):
# Note L(T) = -18 + (L_floor - (-18))*(1 - exp(-(T - T0)*dt/64))
for i in range(len(pts)-1):
    dL = pts[i+1][1] - pts[i][1]
    dT = pts[i+1][0] - pts[i][0]
    slope = dL / dT
    print(f"  slope({pts[i][0]}->{pts[i+1][0]}) = {slope:.6f} dB/blk")
# Extrapolate back to -18.0:
slope_avg = (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])
T_zero = pts[0][0] - (pts[0][1] - (-18.0)) / slope_avg
print(f"  Linear intercept at L=-18.0: T_sil = {T_zero:.2f} blks (so b_start = {T_zero+3:.2f} or T0={T_zero:.2f})")

print("\n=== 2. Check Lf1 at every 64-sample hop inside music_synth b=533..545 ===")
cap_dir = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
xin = oracle.read_f32(cap_dir / "00_in.f32")
b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
b2 = [n80, -2*n80, n80, 2*(k80*k80 - 1)*n80, (1 - math.sqrt(2.0)*k80 + k80*k80)*n80]
z1L = [0.0, 0.0]; z2L = [0.0, 0.0]; z1R = [0.0, 0.0]; z2R = [0.0, 0.0]
a_pf = math.exp(-1.0 / (SR * 0.030)); b_pf = 1.0 - a_pf
p_fast = 0.0
for b in range(546):
    if b == 1:
        z1L = [0.0, 0.0]; z2L = [0.0, 0.0]; z1R = [0.0, 0.0]; z2R = [0.0, 0.0]
    hops = []
    for k in range(512):
        i = b*512 + k
        xl, xr = xin[2*i], xin[2*i+1]
        yl = b1[0]*xl + z1L[0]; z1L[0] = b1[1]*xl - b1[3]*yl + z1L[1]; z1L[1] = b1[2]*xl - b1[4]*yl
        yr = b1[0]*xr + z1R[0]; z1R[0] = b1[1]*xr - b1[3]*yr + z1R[1]; z1R[1] = b1[2]*xr - b1[4]*yr
        wl = b2[0]*yl + z2L[0]; z2L[0] = b2[1]*yl - b2[3]*wl + z2L[1]; z2L[1] = b2[2]*yl - b2[4]*wl
        wr = b2[0]*yr + z2R[0]; z2R[0] = b2[1]*yr - b2[3]*wr + z2R[1]; z2R[1] = b2[2]*yr - b2[4]*wr
        p_fast = a_pf * p_fast + b_pf * (wl*wl + wr*wr)
        if (i & 63) == 0:
            hops.append(10.0 * math.log10(max(p_fast, 1e-18)) - 1.0)
    if 533 <= b <= 545:
        print(f"  b={b}: " + " ".join(f"{v:7.3f}" for v in hops))
