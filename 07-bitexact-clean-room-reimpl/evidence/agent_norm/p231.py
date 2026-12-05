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

print("=== 1. STEP-BY-STEP KINK DETECTOR ON 3-LEVEL: -14(96) -> -20(48) -> -30(96) ===")
k1, k2, k3 = 96, 48, 96
a14 = 10.0**(-14.0/20.0); a20 = 10.0**(-20.0/20.0); a30 = 10.0**(-30.0/20.0)
x3 = array.array("f", [0.0]*(2*(k1+k2+k3)*4096))
for i in range((k1+k2+k3)*4096):
    k = i // 4096
    amp = a14 if k < k1 else (a20 if k < k1+k2 else a30)
    s = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x3[2*i] = s; x3[2*i+1] = s
y3 = oracle.run_box("Norm", x3, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
Ls = {}
for k in range(170, 236):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x3[2*(j-144)]**2+x3[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y3[2*j]**2+y3[2*j+1]**2 for j in range(i0,i1))
    Ls[k] = inv_bs(10*math.log10(er/ei))
print("  k   |    Lo     |   dLo     |  ddLo")
for k in range(180, 226):
    d1 = Ls[k] - Ls[k-1]
    d2 = (Ls[k] - Ls[k-1]) - (Ls[k-1] - Ls[k-2])
    print(f" {k:3d}  | {Ls[k]:8.4f}  | {d1:+8.5f}  | {d2:+8.5f}")

print("\n=== 2. 3-LEVEL WITH BIGGER -20 MASS: -14(60) -> -20(80) -> -34(100) ===")
k1, k2, k3 = 60, 80, 100
a34 = 10.0**(-34.0/20.0)
x4 = array.array("f", [0.0]*(2*(k1+k2+k3)*4096))
for i in range((k1+k2+k3)*4096):
    k = i // 4096
    amp = a14 if k < k1 else (a20 if k < k1+k2 else a34)
    s = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x4[2*i] = s; x4[2*i+1] = s
y4 = oracle.run_box("Norm", x4, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
Ls4 = {}
for k in range(155, 238):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x4[2*(j-144)]**2+x4[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y4[2*j]**2+y4[2*j+1]**2 for j in range(i0,i1))
    Ls4[k] = inv_bs(10*math.log10(er/ei))
print("  k   |    Lo     |   dLo     |  ddLo")
for k in range(160, 226):
    d1 = Ls4[k] - Ls4[k-1]
    d2 = (Ls4[k] - Ls4[k-1]) - (Ls4[k-1] - Ls4[k-2])
    print(f" {k:3d}  | {Ls4[k]:8.4f}  | {d1:+8.5f}  | {d2:+8.5f}")

print("\n=== 3. STEP-UP -28 -> -22 FULL RANGE (k=125..235) ===")
k1, k2 = 120, 120
a28 = 10.0**(-28.0/20.0); a22 = 10.0**(-22.0/20.0)
xu = array.array("f", [0.0]*(2*(k1+k2)*4096))
for i in range((k1+k2)*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a28 if i < k1*4096 else a22)
    xu[2*i] = s; xu[2*i+1] = s
yu = oracle.run_box("Norm", xu, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
P1 = 10.0**(-28.0/10.0); P2 = 10.0**(-22.0/10.0)
Lsu = {}
for k in range(124, 238):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xu[2*(j-144)]**2+xu[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(yu[2*j]**2+yu[2*j+1]**2 for j in range(i0,i1))
    Lsu[k] = inv_bs(10*math.log10(er/ei))
f1 = {k: (10.0**(Lsu[k]/10.0) - P2)/(P1 - P2) for k in Lsu}
Wtot = {k: 1.0/(1.0 - f1[k]/f1[k-1]) for k in range(125, 238) if 0 < f1[k]/f1[k-1] < 0.999}
for k in range(132, 236, 4):
    if k in Wtot and k-1 in Wtot:
        dec = (Wtot[k] - 1.0) / Wtot[k-1]
        tau = -dt4k / math.log(dec) if 0.5 < dec < 0.9999 else -1
        print(f"  k={k:3d}: Lo={Lsu[k]:8.4f} | f_old={f1[k-1]:.4f} | Wtot={Wtot[k]:7.3f} | tau={tau:6.3f}")
