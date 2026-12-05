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

print("=== EXACT IMPULSE RESPONSE h[m] OF BRANCH 3 p_m (single 512-block pulse!) ===")
# Warmup: 160 blks of -10 dBFS (sets L_I ~ -11.35, L_gate ~ -10),
# Wait: 160 blks of -50 dBFS (L_gate decays to ~-24, gth ~ -44; L_I frozen at -11.356),
# Then at b_p = 320 + off (off=0..7): ONE single 512-sample block of -10 dBFS (so Branch 1 = -10-8=-18 < -11.35, Branch 2 stays -50!),
# Followed by -50 dBFS for 160 blocks (b = 321..480)!
# Notice: if h[m] > 0 at lag m = k*8 - b_p, then p_m(k) = h[m] * P_pulse + P_50!
# Wait: to read the EXACT value of L_m(k) (not just whether it fired!), remember:
#   P_I_new = (W*dec * P_I_old + P_m(k)) / (W*dec + 1)
# So if L_m(k) is between -40 and -12 dB:
#   dL(k) = L_I_new - L_I_old = 10*log10((W*dec + P_m(k)/P_I_old) / (W*dec + 1))!
# If P_m(k) << P_I_old (say -30 dB vs -11.35 dB), dL(k) is constant ~ -10*log10(1 + 1/(W*dec)) ~ -0.17 dB whenever L_m(k) > gth!
# Better: use a LOUDER pulse (-2 dBFS for 1 block? wait: -2 dBFS for 1 blk has B1 = -2 - 4 - 8 = -14 < -11.35! Wait: 30ms LPF over 10.67ms reaches 1-exp(-10.67/30)=0.30 -> -5.2 dB -> Lf8 = -2 - 5.2 - 8 = -15.2 < -11.35!).
# Wait: even better, use a 1-block pulse of +0 dBFS (0 dBFS -> Lf8 = -13.2 < -11.35)!
# Then P_pulse = 1.0 (+0.66 dB), so 1/75 * P_pulse = -18.8 dB (ONLY 7.5 dB below L_I = -11.35 -> HUGE sensitivity to h[m]!!)!
# AND let's also run a SECOND pulse at -18 dBFS (to probe where L_m(k) crosses gth)!

a10 = 10.0**(-10.0/20.0)
a50 = 10.0**(-50.0/20.0)
a0  = 1.0  # 0 dBFS

for label, amp_p, b_list in [("0dBFS 1-blk pulse", a0, [320, 322, 324, 326]), ("-6dBFS 1-blk pulse", 0.5, [320])]:
    print(f"\n--- {label} ---")
    for b_p in b_list:
        nb = 480
        x = array.array("f", [0.0]*(2*nb*512))
        for b in range(nb):
            if b < 160: amp = a10
            elif b == b_p: amp = amp_p
            else: amp = a50
            for j in range(512):
                i = b*512 + j
                s = amp * math.sin(2.0*math.pi*1000.0*i/SR)
                x[2*i] = s; x[2*i+1] = s
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -10.0)])
        prev = None
        print(f"  b_p={b_p}:")
        for k in range(41, 60):
            b = k*8
            i0, i1 = b*512+256, b*512+512
            ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
            er = sum(y[2*j]**2 + y[2*j+1]**2 for j in range(i0, i1))
            L = inv_bs(10*math.log10(max(er/ei, 1e-18)))
            dL = 0.0 if prev is None else L - prev
            prev = L
            lag = b - b_p
            if abs(dL) > 0.0001 or (16 <= lag <= 128):
                print(f"    k={k:2d} lag={lag:3d} blks: L={L:8.4f} dL={dL:+8.5f}")
