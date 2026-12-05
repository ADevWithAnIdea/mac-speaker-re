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

def find_jump(L_center, freq=1000.0, L_hi=-14.0):
    a1 = 10.0**(L_hi/20.0)
    vals = []
    for i_step in range(-25, 26):
        L_in = L_center + 0.004 * i_step
        a2 = 10.0**(L_in/20.0)
        xb = array.array("f", [0.0]*(2*90*4096))
        for i in range(90*4096):
            s = math.sin(2.0*math.pi*freq*i/SR)*(a1 if i < 30*4096 else a2)
            xb[2*i] = xb[2*i+1] = s
        yb = oracle.run_box("Norm", xb, 2, block_size=512, overrides=[("Norm", 28, L_hi)])
        b = 85*8; i0, i1 = b*512+256, b*512+512
        ei = sum(xb[2*(j-144)]**2+xb[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(yb[2*j]**2+yb[2*j+1]**2 for j in range(i0,i1))
        vals.append((L_in, inv_bs(10*math.log10(er/ei))))
    jumps = []
    for idx in range(1, len(vals)):
        d = vals[idx][1] - vals[idx-1][1]
        if abs(d) > 0.008:
            jumps.append((0.5*(vals[idx-1][0]+vals[idx][0]), d, vals[idx-1][0], vals[idx][0]))
    print(f"  freq={freq:6.1f} Hz around {L_center:6.2f} dBFS (L_hi={L_hi}):")
    for jm, d, l0, l1 in jumps:
        print(f"    JUMP at L_in = {jm:9.4f} [{l0:.3f}, {l1:.3f}] (dLo={d:+.5f})")

print("=== EXACT HISTOGRAM BIN JUMP LOCATIONS (0.004 dB resolution) ===")
find_jump(-26.00, 1000.0, -14.0)
find_jump(-36.00, 1000.0, -24.0)
find_jump(-18.00, 1000.0, -8.0)
find_jump(-26.00, 200.0, -14.0)
find_jump(-26.00, 4000.0, -14.0)
