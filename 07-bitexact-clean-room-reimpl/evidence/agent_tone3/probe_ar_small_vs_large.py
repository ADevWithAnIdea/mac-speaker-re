"""SMALL-STEP (2 dB: 0.10 -> 0.126 -> 0.10) vs LARGE-STEP (34 dB: 0.01 -> 0.5 -> 0.01) test of enable_ar=1!
Uses a full 1.5-second (72,000-sample) half-period so even rel=200ms settles to 0.05%!
Also tests WHICH domain the 1-pole AR smoother operates in: env^p (p = 0.5, 1.0, 2.0), dB, or linear G!
"""
import array
import math
import sys

ROOT = "/Users/user/gravity/audio_investigation/bitexact_reimpl"
sys.path.insert(0, ROOT)
import oracle

fs = 48000.0

def solo_t2_slot0(att_ms, rel_ms):
    ov = []
    for s in range(25):
        base = 14 + s * 10
        if s == 0:
            ov.extend([
                ("Tone2", base + 0, 3.0),
                ("Tone2", base + 1, 15.0),
                ("Tone2", base + 2, -24.0),
                ("Tone2", base + 3, 12000.0),
                ("Tone2", base + 4, 0.5),
                ("Tone2", base + 5, 2.0),
                ("Tone2", base + 6, -50.0),
                ("Tone2", base + 7, 1.0),
            ])
        else:
            ov.append(("Tone2", base + 0, 1.0))
    ov.extend([("Tone2", 616, float(att_ms)), ("Tone2", 617, float(rel_ms)), ("Tone2", 618, 1.0)])
    return ov

def sim_lpg_f64(gin):
    K = math.tan(math.pi * 20.0 / fs)
    Q = 0.651326
    d = 1.0 + K / Q + K * K
    b0 = K * K / d; b1 = 2 * b0; b2 = b0
    a1 = 2 * (K * K - 1) / d; a2 = (1 - K / Q + K * K) / d
    z1 = gin[0] * (1.0 - b0); z2 = gin[0] * (b2 - a2)
    out = [0.0] * len(gin)
    for i, x in enumerate(gin):
        y = b0 * x + z1; z1 = b1 * x - a1 * y + z2; z2 = b2 * x - a2 * y; out[i] = y
    return out

# 1. Small 2 dB step: 0.10 -> 0.12589 -> 0.10, settled 1.5s each!
N_pre = 16384
N_seg = 73728  # 1.536 s (multiple of 512)
N = N_pre + 2 * N_seg
buf_sm = array.array("f", [0.0] * (2 * N))
for n in range(N):
    buf_sm[2 * n] = 1e-4 * math.cos(0.5 * math.pi * n + 0.25 * math.pi)
    amp = 0.12589254 if (N_pre <= n < N_pre + N_seg) else 0.10
    buf_sm[2 * n + 1] = amp * math.sin(0.5 * math.pi * n + 0.25 * math.pi)

def fit_a_small(g_ora, bs, start, end, r0, r1):
    g_s = sum(g_ora[start - 512 : start]) / 512.0
    g_e = sum(g_ora[end - 512 : end]) / 512.0
    L = 32768
    n_ora = [(g_ora[start + k] - g_s) / (g_e - g_s) for k in range(L)]
    def loss(a):
        env = r0; gin = [r0**-0.5] * (L + 512)
        g0 = r0**-0.5; ge = r1**-0.5
        for b in range(0, L, bs):
            env = a * env + (1.0 - a) * r1
            gv = env ** -0.5
            for k in range(b, min(L, b + bs)): gin[512 + k] = gv
        gout = sim_lpg_f64(gin)[512:]
        return math.sqrt(sum(((gout[k] - g0)/(ge - g0) - n_ora[k])**2 for k in range(0, L, 4)) / (L // 4))
    lo, hi = 0.05, 0.999
    for _ in range(40):
        m1 = lo + (hi - lo)/3; m2 = hi - (hi - lo)/3
        if loss(m1) < loss(m2): hi = m2
        else: lo = m1
    a = 0.5*(lo + hi)
    return a, loss(a)

print("=== 1. SMALL 2-dB STEP (0.10 -> 0.126 -> 0.10, 1.5s settle, bs=512 & bs=256) ===")
for bs in [256, 512]:
    for att_ms, rel_ms in [(20.0, 100.0), (100.0, 200.0)]:
        y = oracle.run_box("Tone2", buf_sm, in_ch=2, block_size=bs, mvsc=0.0, overrides=solo_t2_slot0(att_ms, rel_ms))
        g_ora = [y[2 * n] / buf_sm[2 * n] for n in range(N)]
        dt = bs / fs
        aa, ra = fit_a_small(g_ora, bs, N_pre, N_pre + N_seg, 0.10, 0.12589254)
        ar, rr = fit_a_small(g_ora, bs, N_pre + N_seg, N, 0.12589254, 0.10)
        ta = -dt / math.log(aa) * 1e3
        tr = -dt / math.log(ar) * 1e3
        print(f"  bs={bs:3d} att={att_ms:5.1f}: a={aa:.6f} (exp={math.exp(-dt/(att_ms*1e-3)):.6f}) tau_eff={ta:7.3f} (ratio={ta/att_ms:.5f}) rmse={ra:.5f}")
        print(f"  bs={bs:3d} rel={rel_ms:5.1f}: a={ar:.6f} (exp={math.exp(-dt/(rel_ms*1e-3)):.6f}) tau_eff={tr:7.3f} (ratio={tr/rel_ms:.5f}) rmse={rr:.5f}")

# 2. LARGE 34-dB STEP (0.01 -> 0.5 -> 0.01, 1.5s settle, bs=512, att=20, rel=100): compare AR domain (env^1, env^2, dB, G)!
print("\n=== 2. LARGE 34-dB STEP (0.01 -> 0.50 -> 0.01, 1.5s settle, bs=512, att=20, rel=100) ===")
buf_lg = array.array("f", [0.0] * (2 * N))
for n in range(N):
    buf_lg[2 * n] = 1e-4 * math.cos(0.5 * math.pi * n + 0.25 * math.pi)
    amp = 0.5 if (N_pre <= n < N_pre + N_seg) else 0.01
    buf_lg[2 * n + 1] = amp * math.sin(0.5 * math.pi * n + 0.25 * math.pi)
y = oracle.run_box("Tone2", buf_lg, in_ch=2, block_size=512, mvsc=0.0, overrides=solo_t2_slot0(20.0, 100.0))
g_ora = [y[2 * n] / buf_lg[2 * n] for n in range(N)]

def eval_domain(dom_name, fn_sim, start, end, r0, r1, tau_ms):
    g_s = sum(g_ora[start - 512 : start]) / 512.0
    g_e = sum(g_ora[end - 512 : end]) / 512.0
    L = 32768
    n_ora = [(g_ora[start + k] - g_s) / (g_e - g_s) for k in range(L)]
    dt = 512.0 / fs
    a = math.exp(-dt / (tau_ms * 1e-3))
    gin = [r0**-0.5] * (L + 512)
    g0 = r0**-0.5; ge = r1**-0.5
    st = fn_sim(None, r0, a, True)
    for b in range(0, L, 512):
        st, gv = fn_sim(st, r1, a, False)
        for k in range(b, min(L, b + 512)): gin[512 + k] = gv
    gout = sim_lpg_f64(gin)[512:]
    rmse = math.sqrt(sum(((gout[k] - g0)/(ge - g0) - n_ora[k])**2 for k in range(0, L, 4)) / (L // 4))
    return rmse

def dom_amp(st, r, a, init):
    if init: return r
    st = a*st + (1-a)*r; return st, st**-0.5
def dom_pwr(st, r, a, init):
    if init: return r*r
    st = a*st + (1-a)*(r*r); return st, st**-0.25
def dom_db(st, r, a, init):
    if init: return 20*math.log10(r)
    st = a*st + (1-a)*(20*math.log10(r)); return st, 10**(-0.5*st/20)
def dom_g(st, r, a, init):
    if init: return r**-0.5
    st = a*st + (1-a)*(r**-0.5); return st, st
def dom_sqrt(st, r, a, init):
    if init: return math.sqrt(r)
    st = a*st + (1-a)*math.sqrt(r); return st, st**-1.0

for name, fn in [("env^1 (amp)", dom_amp), ("env^2 (pwr)", dom_pwr), ("env^0.5 (sqrt)", dom_sqrt), ("dB", dom_db), ("linear G", dom_g)]:
    ra = eval_domain(name, fn, N_pre, N_pre + N_seg, 0.01, 0.5, 20.0)
    rr = eval_domain(name, fn, N_pre + N_seg, N, 0.5, 0.01, 100.0)
    print(f"  domain={name:15s} | att(20ms) rmse={ra:.5f} | rel(100ms) rmse={rr:.5f}")
