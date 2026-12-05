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

# TEST A: Measure exact L_det1 after T_sil blocks of pure silence at t=0!
# Trick: After T_sil blocks of pure silence, play a -40 dBFS tone so onset triggers -1.5 dB on B3 (dropping B3 to -19.5),
# OR play a -10 dBFS burst at b=0..1 to warm B1? No, we want cold B1!
# Wait: at b=97 of stepped_pink, B3 dropped from -18 to -19.5 (via onset -1.5 dB), exposing B1 directly!
# Let's do T_sil = 20, 50, 97, 150, 200 blocks of pure silence, then 10 blocks of -40 dBFS (which triggers -1.5 dB on B3 -> -19.5, and B2 is already < -20 if T_sil >= 48!).
print("=== TEST A: Exact cold L_det1 decay vs T_sil blocks of pure silence ===")
for T_sil in (50, 75, 97, 120, 150, 200):
    nb = T_sil + 20
    x = array.array("f", [0.0] * (2 * nb * 512))
    amp40 = 10.0**(-40.0/20.0)
    for b in range(nb):
        for k in range(512):
            i = b*512 + k
            if b >= T_sil:
                s = amp40 * math.sin(2*math.pi*1000.0*i/SR)
                x[2*i] = s
                x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512)
    # Measure L at b = T_sil + 5..12
    Ls = []
    for b in range(T_sil+3, T_sil+10):
        i0, i1 = b*512+256, b*512+512
        er = sum(y[2*i]**2 + y[2*i+1]**2 for i in range(i0, i1))
        ei = sum(x[2*(i-144)]**2 + x[2*(i-144)+1]**2 for i in range(i0, i1))
        Ls.append(inv_bs(10*math.log10(max(er/ei, 1e-18))))
    # Predict L_det1 for different L_floor values at b = T_sil + 5
    b_meas = T_sil + 5
    dt_tot = b_meas * 512.0 / SR
    L_meas = Ls[2]
    # Infer L_floor assuming tau = 64.0 s from b=0:
    L_floor_inf = -18.0 + (L_meas - (-18.0)) / (1.0 - math.exp(-dt_tot / 64.0))
    print(f"  T_sil={T_sil:3d} (b={b_meas:3d}): L_ora={L_meas:.5f} | L_b+3..+8={[round(v,4) for v in Ls[:6]]} | inferred L_floor={L_floor_inf:.2f} dB")

# TEST B: Inspect stepped_pink b=94..102 and music_synth b=520..548 raw sidechain p_fast!
print("\n=== TEST B: music_synth b=525..548 exact L_fast and L_f1 ===")
cap_dir = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
xin = oracle.read_f32(cap_dir / "00_in.f32")
ref = oracle.read_f32(cap_dir / "01_Norm.f32")
# Run simple BS1770 + 80Hz biquad in Python on music_synth up to b=555
b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
b2 = [n80, -2*n80, n80, 2*(k80*k80 - 1)*n80, (1 - math.sqrt(2.0)*k80 + k80*k80)*n80]
z1L = [0.0, 0.0]; z2L = [0.0, 0.0]; z1R = [0.0, 0.0]; z2R = [0.0, 0.0]
a_pf = math.exp(-1.0 / (SR * 0.030)); b_pf = 1.0 - a_pf
p_fast = 0.0
for b in range(552):
    if b == 1:
        z1L = [0.0, 0.0]; z2L = [0.0, 0.0]; z1R = [0.0, 0.0]; z2R = [0.0, 0.0]
    lf1_min, lf1_max, lf8_max = 999.0, -999.0, -999.0
    for k in range(512):
        i = b*512 + k
        xl, xr = xin[2*i], xin[2*i+1]
        # s1
        yl = b1[0]*xl + z1L[0]; z1L[0] = b1[1]*xl - b1[3]*yl + z1L[1]; z1L[1] = b1[2]*xl - b1[4]*yl
        yr = b1[0]*xr + z1R[0]; z1R[0] = b1[1]*xr - b1[3]*yr + z1R[1]; z1R[1] = b1[2]*xr - b1[4]*yr
        # s2
        wl = b2[0]*yl + z2L[0]; z2L[0] = b2[1]*yl - b2[3]*wl + z2L[1]; z2L[1] = b2[2]*yl - b2[4]*wl
        wr = b2[0]*yr + z2R[0]; z2R[0] = b2[1]*yr - b2[3]*wr + z2R[1]; z2R[1] = b2[2]*yr - b2[4]*wr
        p_fast = a_pf * p_fast + b_pf * (wl*wl + wr*wr)
        if (i & 63) == 0:
            lf = 10.0 * math.log10(max(p_fast, 1e-18))
            lf1_min = min(lf1_min, lf - 1.0)
            lf1_max = max(lf1_max, lf - 1.0)
            lf8_max = max(lf8_max, lf - 8.0)
    if 524 <= b <= 548:
        i0, i1 = b*512+256, b*512+512
        er = sum(ref[2*j]**2 + ref[2*j+1]**2 for j in range(i0, i1))
        ei = sum(xin[2*(j-144)]**2 + xin[2*(j-144)+1]**2 for j in range(i0, i1))
        Lo = inv_bs(10*math.log10(max(er/ei, 1e-18)))
        print(f"  b={b:3d}: Lo={Lo:8.4f} | Lf1=[{lf1_min:7.3f}, {lf1_max:7.3f}] Lf8_max={lf8_max:7.3f}")
