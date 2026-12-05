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
    s1 = (k + 1) * 4096
    s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_segs(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 4096
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*4096):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*4096
    return x

a12 = 10.0**(-12.0/20.0)
a14 = 10.0**(-14.0/20.0)
a15 = 10.0**(-15.0/20.0)
a16 = 10.0**(-16.0/20.0)
a18 = 10.0**(-18.0/20.0)

# Unclamp L_det3 to -14.000 using ONE 4096-sample block of -12 dBFS at k=299 (wait: that 1 block of -12 dBFS enters the 8-blk window at dk=2..9, raising P slightly by ~0.5% during dk=2..9;
# OR EVEN BETTER: put 1 block of -12 dBFS at k=299 AND compare against p105 X-ray (NO -12 pulse!) at dk=0..100!)
# Better yet: put 1 block of -12 dBFS at k=280 (20 blocks BEFORE step!), then 20 blocks of -14 (so -12 has already been absorbed and L_det3 is ALREADY at -14.000!! Wait: once L_det3 snaps to -14.0 at k=280, during k=281..299 L_det3 stays at -14.00x (downward tracking is unclamped!), so by k=299 L_det3 == L_I == -14.000 with ZERO disturbance at dk=0!!)
# OH!! GENIUS!!
def run_unclamped_step(T_pre, amp1, amp2, p28, ov_extra=[]):
    # Put 1 block of (amp1 * 10^(+2.5/20)) at T_pre - 25 (or just at k = T_pre - 1? No, at T_pre - 25 is cleaner? Wait: at T_pre-25, L_I jumps to -13.99 and decays back toward -14.00 by T_pre!)
    # Even cleaner: put 1 block of +2.5 dB at k = 250, then 100 blocks of amp1 (k=251..350), then 220 blocks of amp2!
    # By k=350 (100 blocks later), the 1-block pulse is 99% gone AND L_det3 is ALREADY at -14.0000!!
    amp_u = amp1 * (10.0**(2.5/20.0))
    n_after_u = 100 if T_pre >= 200 else 15
    segs = [(T_pre - n_after_u - 1, amp1), (1, amp_u), (n_after_u, amp1), (220, amp2)]
    x = make_segs(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)] + ov_extra)
    return x, y

print("=== 1. EXACT IMPULSE RESPONSE KERNEL h(dk) = rem(dk-1) - rem(dk) ON -14 (350) -> -16 [default] ===")
x, y = run_unclamped_step(350, a14, a16, -18.0)
L0 = get_L4k(x, y, 349)
L_inf = -16.000  # check end
L_end = get_L4k(x, y, 350 + 219)
print(f"  L0={L0:.6f}  L_end(219)={L_end:.6f}")
P0 = 10.0**(L0/10.0); Pinf = 10.0**(-16.0/10.0)
rems = []
for dk in range(0, 210):
    L = get_L4k(x, y, 350 + dk)
    P = 10.0**(L/10.0)
    rems.append((P - Pinf) / (P0 - Pinf))

print("  dk    t(s)      L(dk)       rem(dk)     h(dk)=-drem   h(dk)/h(dk-1)  dL/blk")
for dk in [0,1,2,3,4,5,6,7,8,9,10,12,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,118,120,122,125,130,135,140,150,160,180,200]:
    h = (rems[dk-1] - rems[dk]) if dk >= 1 else 0.0
    hp = (rems[dk-2] - rems[dk-1]) if dk >= 2 else 0.0
    rat = h / hp if abs(hp) > 1e-6 else 0.0
    L = get_L4k(x, y, 350 + dk)
    Lp = get_L4k(x, y, 350 + dk - 1)
    print(f"  {dk:3d}  {dk*4096/SR:6.3f}  {L:10.6f}  {rems[dk]:10.6f}  {h:11.6f}  {rat:11.5f}    {L-Lp:+.6f}")

print("\n=== 2. COMPARE rem(dk) ACROSS STEP SIZES: -14->-15 (1dB), -14->-16 (2dB), -14->-18 (4dB) [default] ===")
res_steps = {}
for name, amp2, L2, p28 in [("-14->-15 (1dB)", a15, -15.0, -18.0),
                             ("-14->-16 (2dB)", a16, -16.0, -18.0),
                             ("-14->-18 (4dB)", a18, -18.0, -22.0)]:
    xs, ys = run_unclamped_step(350, a14, amp2, p28)
    P0s = 10.0**(get_L4k(xs, ys, 349)/10.0)
    P2s = 10.0**(L2/10.0)
    res_steps[name] = [(10.0**(get_L4k(xs, ys, 350+dk)/10.0) - P2s)/(P0s - P2s) for dk in range(160)]

print("  dk    rem(1dB)    rem(2dB)    rem(4dB)   |  dB_frac(1dB) dB_frac(2dB) dB_frac(4dB)")
for dk in [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 125, 130, 140, 150]:
    r1 = res_steps["-14->-15 (1dB)"][dk]
    r2 = res_steps["-14->-16 (2dB)"][dk]
    r4 = res_steps["-14->-18 (4dB)"][dk]
    # Also compute dB fraction!
    print(f"  {dk:3d}  {r1:10.6f}  {r2:10.6f}  {r4:10.6f}")
