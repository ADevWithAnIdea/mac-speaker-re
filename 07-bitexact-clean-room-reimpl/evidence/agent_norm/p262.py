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

def read_exact_bin_L(L_in):
    # Steady L_in for k=0..299 (25.6 s -> W_init decayed to 0.006!), p28 = L_in - 2.0,
    # then step UP +4 dB at k=300 so L_d3_track unlocks at k=301 -> Lo(301) = EXACT bin_L(L_in)!!
    k1 = 300; k2 = 4
    a1 = 10.0**(L_in/20.0); a2 = 10.0**((L_in + 4.0)/20.0)
    x = array.array("f", [0.0]*(2*(k1+k2)*4096))
    for i in range((k1+k2)*4096):
        s = math.sin(2.0*math.pi*1000.0*i/SR)*(a1 if i < k1*4096 else a2)
        x[2*i] = x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, L_in - 2.0)])
    b = 301*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
    return inv_bs(10*math.log10(er/ei))

print("=== DIRECT READOUT OF ORACLE'S EXACT bin_L[j] TABLE ===")
print("  L_in     |  our_L_m   |  Oracle bin_L(k=301) |  bin_L - our_L_m")
for L_in in [-40.05, -39.95, -30.05, -29.95, -26.05, -26.01, -25.99, -25.95, -24.00, -20.05, -19.95, -10.05, -9.95, -4.05, -3.95]:
    bL = read_exact_bin_L(L_in)
    Lm = L_in - 0.024171
    print(f" {L_in:8.2f}  | {Lm:9.4f}  |     {bL:10.6f}     |  {bL - Lm:+.6f}")
