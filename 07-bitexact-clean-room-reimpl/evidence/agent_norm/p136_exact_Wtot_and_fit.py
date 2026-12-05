import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(58):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def get_L4k(x, y, k):
    s1 = (k + 1) * 4096; s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_sig(amps_per_4k):
    N = len(amps_per_4k) * 4096
    x = array.array("f", [0.0]*(2*N))
    for k, amp in enumerate(amps_per_4k):
        if amp > 0:
            for i in range(k*4096, (k+1)*4096):
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
    return x

a14 = 10.0**(-14.0/20.0)
a34 = 10.0**(-34.0/20.0)
P14 = 10.0**(-14.0/10.0)
P34 = 10.0**(-34.0/10.0)
dt = 4096.0 / SR
c5 = 1.0 - math.exp(-dt / 5.0)

# Step 1: Measure exact L_I of a 1-block probe of -6 dB at kp on steady -34 dB!
# Wait: at k = kp + 4, the 1-block -6 dB pulse enters the 38400-samp (9.375 blk) boxcar!
# Wait: earlier p121 showed off=0,1024 enters at dk=4 and stays 9 blocks; let's check exact L_m(dk=4,5)
# by testing a 1-block -6 dB pulse at k=120 on steady -14 dB (with -11 dB X-ray at k=124,125)!
a06 = 10.0**(-6.0/20.0)
a11 = 10.0**(-11.0/20.0)
print("=== Step 1: Calibrate exact weight-o-meter pulse (1-blk -6 dB at k=120 on steady -14 dB, X-ray -11 at k=120+dk) ===")
for dk in [3, 4, 5]:
    amps = [a14]*120 + [a06] + [a14]*(dk-1) + [a11]
    x = make_sig(amps)
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    print(f"  dk={dk}: Ld={get_L4k(x,yd,120+dk):.6f}  Lv={get_L4k(x,yv,120+dk):.6f}")

# Step 2: Now measure W_tot(dk0) during -14 (120) -> -34 (160) by replacing ONE block at kp = 120 + dk0 - 5
# with -6 dB? Wait: at k = kp + 4, it ALREADY entered! So to get a SINGLE-block push into the histogram,
# put the -6 dB pulse at kp = 120 + dk0 - 4, and read at k = 120 + dk0 (ONLY 1 block has entered!)
# WITH an X-ray block at k = 120 + dk0 of amplitude L_base + 3.0 dB!
# Wait: also run the exact same X-ray block WITHOUT the -6 dB pulse to get exact baseline!
print("\n=== Step 2: Measure W_tot(dk0) during -14 (120) -> -34 using 1-blk -6 dB at kp=120+dk0-4 + X-ray at 120+dk0 ===")
# First get base L_d and L_vi for all dk
base_amps = [a14]*120 + [a34]*160
xb = make_sig(base_amps)
ydb = oracle.run_box("Norm", xb, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yvb = oracle.run_box("Norm", xb, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
Ld_b = [get_L4k(xb, ydb, 120 + dk) for dk in range(155)]
Lv_b = [get_L4k(xb, yvb, 120 + dk) for dk in range(155)]
Lvi_b = [Lv_b[0]] + [Lv_b[k-1] + (Lv_b[k] - Lv_b[k-1])/c5 for k in range(1, 155)]

# Exact P_probe for 1-blk -6 dB on -34 dB at dk=4:
# Wait: let's also measure on steady -14 dB at dk=4!
# On steady -14 dB (W_def=38.5, W_vad=23.3): we get exact P_entry(dk=4)!
# Better yet, put a 10-block pulse? No, 1-block pulse at kp=120+dk0-4 gives ONE push of bin b_entry at k=120+dk0!
# Wait: does the -6 dB pulse at kp=120+dk0-4 trigger B1/B2 at k=120+dk0 (4 blks = 0.34 s later)?
# Let's check with a -10 dB pulse on steady -34 first? No, at dk0=110, Ld_b = -22.8 dB.
# Wait: at kp+4, B1 of a -10 dB pulse was -25.28 dB in p133 Test 1 (k=123), and -26.0 by k=124!
# So a -10 dB pulse has ZERO B1/B2 contamination at dk=4 as long as L_base > -28 dB!
a10 = 10.0**(-10.0/20.0)
# First calibrate exact L_entry(dk=4) of a 1-blk -10 dB pulse on -34 dB?
# Wait: on -14 dB, 1-blk -10 dB only raises L_m slightly; on -34 dB, 1-blk -10 dB gives
# P_m = (1 * P10 + 8.375 * P34) / 9.375 -> L_m = -19.7 dB (or partial overlap at dk=4!).
# Let's check dk=4 and dk=5 for 1-blk -10 dB on -34 dB with X-ray -16 dB (wait, on steady -34 dB,
# X-ray -16 dB has B1 = -23.3 dB! So use -24 dB bg, 1-blk -10 dB at k=120, X-ray -21 dB at k=120+dk!)
a24 = 10.0**(-24.0/20.0); a21 = 10.0**(-21.0/20.0)
print("  Calibration on steady -24 dB (p28=-24) + 1-blk -10 dB at k=120, X-ray -21 at k=120+dk:")
for dk in [3, 4, 5, 6]:
    amps = [a24]*120 + [a10] + [a24]*(dk-1) + [a21]
    x = make_sig(amps)
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -24.0)])
    yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -24.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    Ld = get_L4k(x, yd, 120+dk); Lv = get_L4k(x, yv, 120+dk)
    print(f"    dk={dk}: Ld={Ld:.6f} (dP={10**(Ld/10)-10**(-2.4):.4e})  Lv={Lv:.6f} (dP={10**(Lv/10)-10**(-2.4):.4e})")

# Now run Step 2 on -14 (120) -> -34 (160) with 1-blk -10 dB pulse at kp=120+dk0-4, X-ray at 120+dk0 = L_b + 3.0 dB!
print("\n  dk0 | f_old_d  Ld_b      Ld_p      dPd         | f_old_v  Lvi_b     Lvi_p     dPv        | ratio dPv/dPd")
for dk0 in [20, 40, 60, 75, 90, 105, 120]:
    kp = 120 + dk0 - 4
    k1 = 120 + dk0
    Lxr = max(Ld_b[dk0], Lvi_b[dk0]) + 3.0
    axr = 10.0**(Lxr/20.0)
    amps_p = base_amps[:k1] + [axr]
    amps_p[kp] = a10
    xp = make_sig(amps_p)
    ydp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    yvp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    Ldp = get_L4k(xp, ydp, k1)
    Lvp_prev = get_L4k(xp, yvp, k1-1)
    Lvp = get_L4k(xp, yvp, k1)
    Lvip = Lvp_prev + (Lvp - Lvp_prev)/c5 if Lvp < Lvp_prev else Lvp
    dPd = 10**(Ldp/10) - 10**(Ld_b[dk0]/10)
    dPv = 10**(Lvip/10) - 10**(Lvi_b[dk0]/10)
    fod = (10**(Ld_b[dk0]/10) - P34) / (P14 - P34)
    fov = (10**(Lvi_b[dk0]/10) - P34) / (P14 - P34)
    rat = dPv / dPd if abs(dPd) > 1e-12 else 0.0
    print(f"  {dk0:3d} | {fod:7.4f}  {Ld_b[dk0]:8.4f}  {Ldp:8.4f}  {dPd:10.4e} | {fov:7.4f}  {Lvi_b[dk0]:8.4f}  {Lvip:8.4f}  {dPv:10.4e} | {rat:6.3f}")
