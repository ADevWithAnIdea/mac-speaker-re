import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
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

print("=== 1. Check T_sil=50 at bs=64, 128, 256, 512 (is the ~7.6-blk offset sample-based or chunk-based?) ===")
T_sil = 50
nb = T_sil + 10
x = array.array("f", [0.0] * (2 * nb * 512))
amp40 = 10.0**(-40.0/20.0)
for b in range(nb):
    for k in range(512):
        i = b*512 + k
        if b >= T_sil:
            s = amp40 * math.sin(2*math.pi*1000.0*i/SR)
            x[2*i] = s; x[2*i+1] = s
for bs in (64, 128, 256, 512):
    y = oracle.run_box("Norm", x, 2, block_size=bs)
    b = T_sil + 4
    i0, i1 = b*512+256, b*512+512
    er = sum(y[2*i]**2 + y[2*i+1]**2 for i in range(i0, i1))
    ei = sum(x[2*(i-144)]**2 + x[2*(i-144)+1]**2 for i in range(i0, i1))
    L = inv_bs(10*math.log10(max(er/ei, 1e-18)))
    print(f"  bs={bs:3d}: L(b=54)={L:.6f}")

print("\n=== 2. Check music_synth b=533..548 at bs=64 vs bs=512 ===")
cap_dir = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
xin = oracle.read_f32(cap_dir / "00_in.f32")
xin_sub = xin[:2 * 560 * 512]
y512 = oracle.run_box("Norm", xin_sub, 2, block_size=512)
y64  = oracle.run_box("Norm", xin_sub, 2, block_size=64)
for b in range(533, 549):
    i0, i1 = b*512+256, b*512+512
    ei = sum(xin_sub[2*(j-144)]**2 + xin_sub[2*(j-144)+1]**2 for j in range(i0, i1))
    e5 = sum(y512[2*j]**2 + y512[2*j+1]**2 for j in range(i0, i1))
    e6 = sum(y64[2*j]**2 + y64[2*j+1]**2 for j in range(i0, i1))
    L5 = inv_bs(10*math.log10(max(e5/ei, 1e-18)))
    L6 = inv_bs(10*math.log10(max(e6/ei, 1e-18)))
    print(f"  b={b}: L_ora(bs=512)={L5:8.4f}  L_ora(bs=64)={L6:8.4f}  diff={L6-L5:+.4f}")

print("\n=== 3. Check 0 -> -60 dBFS release at b=22..28 (bs=64 vs bs=512) ===")
n_burst = 19 * 512
n_tot = 35 * 512
a60 = 10.0**(-60.0/20.0)
x_r = array.array("f", [0.0] * (2 * n_tot))
for i in range(n_tot):
    s = math.sin(2*math.pi*1000.0*i/SR) * (1.0 if i < n_burst else a60)
    x_r[2*i] = s; x_r[2*i+1] = s
yr512 = oracle.run_box("Norm", x_r, 2, block_size=512)
yr64  = oracle.run_box("Norm", x_r, 2, block_size=64)
for b in range(21, 30):
    i0, i1 = b*512+256, b*512+512
    ei = sum(x_r[2*(j-144)]**2 + x_r[2*(j-144)+1]**2 for j in range(i0, i1))
    e5 = sum(yr512[2*j]**2 + yr512[2*j+1]**2 for j in range(i0, i1))
    e6 = sum(yr64[2*j]**2 + yr64[2*j+1]**2 for j in range(i0, i1))
    L5 = inv_bs(10*math.log10(max(e5/ei, 1e-18)))
    L6 = inv_bs(10*math.log10(max(e6/ei, 1e-18)))
    print(f"  b={b}: L_ora(bs=512)={L5:9.5f}  L_ora(bs=64)={L6:9.5f}  diff={L6-L5:+.5f}")
