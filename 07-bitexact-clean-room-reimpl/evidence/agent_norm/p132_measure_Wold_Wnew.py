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

def make_step_with_probe(n1, a1, n2, a2, k_probe=None, a_probe=None):
    # Note: det3 window is ~38400 samples (~9.4 blks) delayed by ~13312 (~3.25 blks).
    # Instead of 1 block (which gets diluted by 9.4x boxcar), inject a probe of 10 blocks
    # OR even better: inject a 1-block probe at k_probe and measure the SUM of dP?
    # Wait: in p114, how did we measure W cleanly? Let's inject a short 1-block burst at -4 dB
    # at k_probe, and wait until the boxcar contains it cleanly, OR check a 10-block step!
    # Actually: a 1-block burst of amp_p inside a -34 dB region gives L_I = -14 dB for ~9 blocks!
    # Even cleaner: put a 1-block burst of -2 dB at k_probe. Its 9-block boxcar gives ~-11.7 dB for 9 blocks.
    # No, simplest of all: compare two runs that are identical up to k0, and at k0+1..k0+12
    # one stays at -34 and one switches to -4 dB! At the FIRST block where -4 dB enters cleanly
    # (when L_I rises to e.g. -14 dB), wait: we know the EXACT L_I(k) from the boxcar!
    pass

# Even simpler: run -14 (120) -> -34 (150), and for selected dk_sw, switch to -10 dB for 15 blks
# starting at 120 + dk_sw - 10 (so at k = 120 + dk_sw + 3, L_I has been steady -10 dB for 1 block!)
# WAIT: when switching from -34 to -10, the FIRST block where -10 enters the boxcar gives
# L_I = -10 - 10*log10(9.375) = -19.7 dB, then -16.7, -14.9, -13.7, -12.7, -11.9, -11.3, -10.7, -10.2, -10.0!
# We can measure the EXACT L_I sequence of a single step -34 -> -10 from a known steady state first,
# OR just compare a tiny +10 dB spike (e.g. -24 -> -14? no, -14 -> -34 -> -10 at dk_sw).
# Actually, let's check what p114 did! Let's just run a 1-block delta probe of amp = -4 dB at k_p,
# and ALSO run the exact same 1-block delta probe on a steady -34 dB signal where we know L_I(k)!
# Even better: from steady -34 dB, if we add a 1-block pulse at -4 dB, the boxcar output L_I(dk)
# is ~-13.7 dB for 9 blocks! Since P(-13.7) >> P(-34), we can read out the EXACT weight added
# per block AND W_tot(dk)!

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
a06 = 10.0**(-6.0/20.0)
P14 = 10.0**(-14.0/10.0)
P34 = 10.0**(-34.0/10.0)
dt = 4096.0 / SR
c5 = 1.0 - math.exp(-dt / 5.0)

# Base signal: 120 blks of -14, then 160 blks of -34
base_amps = [a14]*120 + [a34]*160
x_base = make_sig(base_amps)
yd_base = oracle.run_box("Norm", x_base, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yv_base = oracle.run_box("Norm", x_base, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])

Ld_base = [get_L4k(x_base, yd_base, k) for k in range(280)]
Lv_base = [get_L4k(x_base, yv_base, k) for k in range(280)]
Lvi_base = [Lv_base[0]] + [Lv_base[k-1] + (Lv_base[k] - Lv_base[k-1])/c5 for k in range(1, 280)]

# Calibrate a 10-block pulse of -6 dB starting at k_p:
# At k_p + 13 (when boxcar is 100% inside the -6 dB pulse, L_I = -6.000 dB!),
# Wait: before k_p+13, the boxcar ramps through -15.7..-6.0 dB for 9 blocks (k_p+4 .. k_p+12),
# and at k_p+13 it is PURE -6.0 dB!
# Even simpler: inject a 1-block pulse at k_p of -6 dB, wait until k_p + 5 (first full block where
# the 1-block -6 dB pulse is completely inside the 38400-sample boxcar!).
# At k_p + 4, the 1-block pulse is partially/fully inside; at k_p + 5, it is 100% inside, so L_I = -6 - 10*log10(38400/4096) = -15.72 dB!
# Wait: compare delta P between k_p+4 and k_p+5? Better: we know L_I(k_p+5) = -15.72 dB (exact!),
# Wait: -15.72 dB is close to -14 dB! Let's use a 1-block pulse of -2 dB -> L_I = -11.72 dB!
# No, wait: if we want the EXACT weight W_tot(k) at a SINGLE block k WITHOUT changing earlier blocks:
# At block k = k_p + 4, the 1-block pulse at k_p enters the boxcar for the FIRST TIME!
# Let's check exact entry block and L_I value on a quiet steady -34 dB baseline first!

a02 = 10.0**(-2.0/20.0)
# Test on steady -34 (p28 = -34) with 1-block pulse of -2 dB at k_p = 150
amps_cal = [a34]*150 + [a02] + [a34]*20
x_cal = make_sig(amps_cal)
yd_cal = oracle.run_box("Norm", x_cal, 2, block_size=512, overrides=[("Norm", 28, -34.0)])
print("=== Calibration: 1-blk -2 dB pulse at k=150 on steady -34 dB (p28=-34) ===")
for k in range(152, 166):
    L = get_L4k(x_cal, yd_cal, k)
    print(f"  k={k} (dk={k-150:2d}): L={L:.6f}  P={10**(L/10):.6e}")

# Now inject a 1-block -2 dB pulse at k_p = 120 + dk0 - 4 for various dk0!
# At k = 120 + dk0 (the FIRST block the pulse enters!), ONLY ONE block has been pushed with L_I = L_entry!
# Before k = 120 + dk0, the entire history is 100% IDENTICAL to x_base!
# Therefore, at k = 120 + dk0:
#   P_pert(k) = (W_old_sum * P_base(k) + 1 * P_entry) / (W_old_sum + 1)  (approximately, if W_new is pushed with weight 1!)
# So (P_entry - P_pert) / (P_pert - P_base) = W_eff(k)!!
print("\n=== Probing W_eff(dk) during -14 (120) -> -34 transition (1-blk -2 dB pulse entering at k=120+dk) ===")
print("  dk  | f_old_def  dP_def      W_def_rel  | f_old_vad  dP_vad      W_vad_rel")
# Note: in calibration above, let's see which dk_entry is first nonzero!
# We'll test dk0 = 20, 40, 60, 75, 90, 105, 120, 140
for dk0 in [10, 30, 50, 65, 80, 95, 110, 130]:
    kp = 120 + dk0 - 4
    amps = list(base_amps)
    amps[kp] = a02
    xp = make_sig(amps)
    ydp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    yvp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    # Check k = kp + 4 and k = kp + 5
    k1 = kp + 4
    Ld_p = get_L4k(xp, ydp, k1)
    Ld_b = Ld_base[k1]
    dPd = 10**(Ld_p/10) - 10**(Ld_b/10)
    # For VAD: since L_pert > L_base, check if VAD is instant attack or release:
    # At k1, L_hist jumps UP -> wait: if L_hist(k1) > L_smooth(k1-1), VAD attacks instantly;
    # otherwise it still releases with c5! Let's invert c5 if L_v(k1) < L_v(k1-1), else take L_v(k1)!
    Lv_p_prev = get_L4k(xp, yvp, k1-1)
    Lv_p = get_L4k(xp, yvp, k1)
    if Lv_p < Lv_p_prev:
        Lvi_p = Lv_p_prev + (Lv_p - Lv_p_prev)/c5
    else:
        Lvi_p = Lv_p
    Lvi_b = Lvi_base[k1]
    dPv = 10**(Lvi_p/10) - 10**(Lvi_b/10)
    fod = (10**(Ld_b/10) - P34) / (P14 - P34)
    fov = (10**(Lvi_b/10) - P34) / (P14 - P34)
    # Using approximate P_entry = 10**(-12.7/10) for display; we'll compute exact from cal
    Pe = 10**(-12.7/10)
    Wd = (Pe - 10**(Ld_p/10)) / dPd if dPd > 1e-9 else 0
    Wv = (Pe - 10**(Lvi_p/10)) / dPv if dPv > 1e-9 else 0
    print(f"  {dk0:3d} |  {fod:8.5f}  {dPd:10.4e}  {Wd:8.2f}  |  {fov:8.5f}  {dPv:10.4e}  {Wv:8.2f}  (Ld_b={Ld_b:.3f}->{Ld_p:.3f}, Lv_b={Lvi_b:.3f}->{Lvi_p:.3f})")
