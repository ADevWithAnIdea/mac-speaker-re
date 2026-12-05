import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000; dt4k = 4096.0/SR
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

a24 = 10.0**(-24.0/20.0); a20 = 10.0**(-20.0/20.0)
x = array.array("f", [0.0]*(2*130*4096))
for i in range(130*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a24 if i < 100*4096 else a20)
    x[2*i] = x[2*i+1] = s

for p28 in (-20.0, -24.0, -26.0):
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
    print(f"\n=== -24(k=0..99) -> -20(k=100..129), p28={p28} ===")
    for k in [50, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 114, 116]:
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
        L = inv_bs(10*math.log10(er/ei))
        print(f"  k={k:3d}: Lo={L:10.6f}")

# Also test steady -24 dBFS at 200Hz, 1kHz, 4kHz with p28=-18.0 for 20s (k=230) to read EXACT LKFS offset!
print("\n=== STEADY 20s TONE (p28=-18.0) AT 200Hz, 1kHz, 4kHz, -24 dBFS ===")
for freq in (200.0, 1000.0, 4000.0):
    xt = array.array("f", [0.0]*(2*240*4096))
    for i in range(240*4096):
        s = math.sin(2.0*math.pi*freq*i/SR)*a24
        xt[2*i] = xt[2*i+1] = s
    yt = oracle.run_box("Norm", xt, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    b = 235*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xt[2*(j-144)]**2+xt[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(yt[2*j]**2+yt[2*j+1]**2 for j in range(i0,i1))
    print(f"  freq={freq:6.1f} Hz (-24 dBFS): Lo(k=235) = {inv_bs(10*math.log10(er/ei)):10.6f}")
