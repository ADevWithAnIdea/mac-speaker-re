import array, math, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DC = 1.0 / 65536.0  # -96.3 dBFS

# Invert 200Hz smoother + B-spline to extract Oracle L_eff per 512-block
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

def get_L_from_dc_probe(x, bs=512):
    # Right channel has DC probe (1/65536), left channel has stimulus
    y = oracle.run_box("Norm", x, 2, block_size=bs)
    nb = len(x) // (2 * bs)
    Ls = []
    for b in range(nb):
        i = b * bs + bs - 1
        if i < 144:
            Ls.append(None)
            continue
        g = y[2*i + 1] / DC
        gdb = 20.0 * math.log10(max(g, 1e-12))
        Ls.append(inv_bs(gdb))
    return Ls

print("=== TEST 1: t=0 silence decay of L_det1 (2.0 s = 188 blks of pure silence vs -80/-70/-65/-60 dBFS) ===")
nb = 188
for name, db in [("silence(0)", None), ("-80dBFS", -80.0), ("-72dBFS", -72.0), ("-68dBFS", -68.0), ("-65dBFS", -65.0), ("-60dBFS", -60.0), ("-50dBFS", -50.0)]:
    x = array.array("f", [0.0] * (2 * nb * 512))
    amp = 0.0 if db is None else 10.0**(db/20.0)
    for i in range(nb * 512):
        x[2*i] = amp * math.sin(2*math.pi*1000.0*i/SR)
        x[2*i+1] = DC
    Ls = get_L_from_dc_probe(x)
    print(f"  {name:12s}: b=1:{Ls[1]:.6f} b=10:{Ls[10]:.6f} b=50:{Ls[50]:.6f} b=100:{Ls[100]:.6f} b=187:{Ls[187]:.6f}  drop(187-1)={Ls[187]-Ls[1]:+.6f}")

print("\n=== TEST 2: 0 dBFS (0.2s = 19 blks) -> quiet tail (0.5s = 47 blks) ===")
nb_on, nb_off = 19, 47
nb2 = nb_on + nb_off
for name, db in [("silence(0)", None), ("-80dBFS", -80.0), ("-72dBFS", -72.0), ("-68dBFS", -68.0), ("-65dBFS", -65.0), ("-60dBFS", -60.0), ("-50dBFS", -50.0), ("-30dBFS", -30.0)]:
    x = array.array("f", [0.0] * (2 * nb2 * 512))
    amp2 = 0.0 if db is None else 10.0**(db/20.0)
    for i in range(nb2 * 512):
        amp = 1.0 if i < nb_on * 512 else amp2
        x[2*i] = amp * math.sin(2*math.pi*1000.0*i/SR)
        x[2*i+1] = DC
    Ls = get_L_from_dc_probe(x)
    print(f"  0->{name:11s}: b=18:{Ls[18]:.5f} b=22:{Ls[22]:.5f} b=25:{Ls[25]:.5f} b=30:{Ls[30]:.5f} b=40:{Ls[40]:.5f} b=65:{Ls[65]:.5f}")
