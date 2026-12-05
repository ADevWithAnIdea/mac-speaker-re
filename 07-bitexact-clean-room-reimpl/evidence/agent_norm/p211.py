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

a10 = 10.0**(-10.0/20.0)
a40 = 10.0**(-40.0/20.0)
a26 = 10.0**(-26.0/20.0)
a09 = 10.0**(-9.0/20.0)

for case in ("A_no_drop", "B_drop_at_263"):
    nb = 360
    x = array.array("f", [0.0]*(2*nb*512))
    for b in range(nb):
        if b < 244:
            amp = a10 if (b % 9) < 4 else a40
        elif b < 260:
            amp = a40 if case == "A_no_drop" else 0.0
        elif b in (267, 268, 275, 276, 283, 284, 291, 292):
            amp = a09  # X-ray unlock pulse: Lf~-10.5, Lf-2=-12.5 > L_I=-13.5 -> unlocks L_I!
        else:
            amp = a40 if case == "A_no_drop" else a26
        for j in range(512):
            i = b*512 + j
            s = amp * math.sin(2.0*math.pi*1000.0*i/SR)
            x[2*i] = s; x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    print(f"\n--- {case} ---")
    for b in [240, 248, 256, 260, 262, 263, 264, 268, 272, 276, 280, 284, 288, 292, 296, 304, 312, 320, 336, 352]:
        i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
        er = sum(y[2*j]**2 + y[2*j+1]**2 for j in range(i0, i1))
        if ei < 1e-12: print(f"  b={b:3d} (k={b//8:2d}): SIL")
        else: print(f"  b={b:3d} (k={b//8:2d}): Lo={inv_bs(10*math.log10(max(er/ei,1e-18))):8.4f}")
