import array, ctypes, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{SCR}/p174_b3.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p
]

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

a14 = 10.0**(-14.0/20.0); a18 = 10.0**(-18.0/20.0); a22 = 10.0**(-22.0/20.0); a34 = 10.0**(-34.0/20.0)

tests = [
    ("DS1: -14(120)->-34", [(120, a14), (150, a34)], 120, -14.0, [25, 45, 65, 80, 88, 100, 120, 140]),
    ("DS2: -14(20)->-34",  [(20, a14),  (120, a34)],  20, -14.0, [25, 40, 55, 65, 80, 100, 115]),
    ("DS3: 0->-34",        [(100, a34)],               0, -14.0, [25, 30, 35, 45, 60, 80, 95]),
    ("DS4: -14(240)->-34", [(240, a14), (120, a34)], 240, -14.0, [25, 45, 65, 80, 100, 115]),
    ("DS5: -14(80)->-22(40)->-34", [(80, a14), (40, a22), (100, a34)], 120, -14.0, [0, 20, 40, 60, 80, 95]),
    ("DS6: -14(80)->-18(40)->-34", [(80, a14), (40, a18), (100, a34)], 120, -14.0, [0, 20, 40, 60, 80, 95]),
]

for name, segs, k0, p28, dks in tests:
    x = make_segs(segs)
    yo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
    ys = array.array("f", [0.0]*len(x))
    lib.run_sim(x.buffer_info()[0], ys.buffer_info()[0], len(x)//2, 512,
                p28, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5, 0)
    print(f"\n=== {name} ===")
    for dk in dks:
        Lo = get_L4k(x, yo, k0 + dk)
        Ls = get_L4k(x, ys, k0 + dk)
        print(f"  dk={dk:3d}: L_ora={Lo:8.4f}  L_sim={Ls:8.4f}  err={Ls-Lo:+8.4f}")
