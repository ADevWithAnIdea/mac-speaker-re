"""Measure EXACT a_att(bs, att_ms) and a_rel(bs, rel_ms) to 5 significant digits on Oracle!
Uses decoupled Tone2 Slot 0 (f0=12000 Hz, Q=0.5, ch_mask=1, L=probe, R=stepped 12 kHz tone!)
so G_oracle[n] is read directly sample-by-sample with ZERO BP distortion!
Tests att_ms = 10, 20, 50, 100 ms and rel_ms = 50, 100, 200 ms at bs = 64, 256, 512!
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
                ("Tone2", base + 7, 1.0),  # L only!
            ])
        else:
            ov.append(("Tone2", base + 0, 1.0))
    ov.extend([("Tone2", 616, float(att_ms)), ("Tone2", 617, float(rel_ms)), ("Tone2", 618, 1.0)])
    return ov

# Build decoupled input: L = 1e-4 * cos(pi/2*n + pi/4) (tiny probe!),
# R = 0.01 (-40 dB) for n < 16384, then 0.5 (-6 dB) for 16384 <= n < 32768, then 0.01 for 32768 <= n < 49152!
# Note: at R = 0.01 (-40 dB, L+R = -43 dB, +7 dB above T=-50 -> well in linear region, NO knee!),
# and at R = 0.5 (-6 dB, L+R = -9 dB, +41 dB above T=-50, cut = 20.5 dB < 24 dB -> well in linear region, NO clamp!).
N = 49152
buf = array.array("f", [0.0] * (2 * N))
for n in range(N):
    buf[2 * n] = 1e-4 * math.cos(0.5 * math.pi * n + 0.25 * math.pi)
    amp = 0.5 if (16384 <= n < 32768) else 0.01
    buf[2 * n + 1] = amp * math.sin(0.5 * math.pi * n + 0.25 * math.pi)

# Fit exact a_att and a_rel by simulating block-RMS + exact lp_g (WIN_1ULP) and minimizing RMSE on G(t)!
# Even better: simulate lp_g in Python? Just use the exact bilinear 20 Hz Q=0.651326 in double (0.01% accurate, zero bias)
# and normalize by exact steady-state G_lo and G_hi!
def sim_lpg_f64(gin):
    K = math.tan(math.pi * 20.0 / fs)
    Q = 0.651326
    d = 1.0 + K / Q + K * K
    b0 = K * K / d; b1 = 2 * b0; b2 = b0
    a1 = 2 * (K * K - 1) / d; a2 = (1 - K / Q + K * K) / d
    z1 = gin[0] * (1.0 - b0); z2 = gin[0] * (b2 - a2)
    out = [0.0] * len(gin)
    for i, x in enumerate(gin):
        y = b0 * x + z1
        z1 = b1 * x - a1 * y + z2
        z2 = b2 * x - a2 * y
        out[i] = y
    return out

def fit_a(g_ora, bs, start, end, r_lo, r_hi, is_att):
    # Normalize g_ora by its own steady states to eliminate any 0.5% bs=8 lp_g DC bias!
    g_start = sum(g_ora[start - 512 : start]) / 512.0
    g_end   = sum(g_ora[end - 512 : end]) / 512.0
    # Compute normalized trajectory (g - g_start) / (g_end - g_start) over [start .. start + 6000]!
    L = 6000
    n_ora = [(g_ora[start + k] - g_start) / (g_end - g_start) for k in range(L)]

    def loss(a):
        # Simulate env from r_lo to r_hi (or reverse) at block rate bs, pass through lp_g, normalize!
        env = r_lo if is_att else r_hi
        r_t = r_hi if is_att else r_lo
        gin = [0.0] * (L + 512)
        g0 = (r_lo ** -0.5) if is_att else (r_hi ** -0.5)  # R=2 -> G ∝ env^(-0.5)!
        ge = (r_hi ** -0.5) if is_att else (r_lo ** -0.5)
        for k in range(512): gin[k] = g0
        for b in range(0, L, bs):
            env = a * env + (1.0 - a) * r_t
            gv = env ** -0.5
            for k in range(b, min(L, b + bs)): gin[512 + k] = gv
        gout = sim_lpg_f64(gin)[512:]
        se = 0.0
        for k in range(L):
            n_m = (gout[k] - g0) / (ge - g0)
            d = n_m - n_ora[k]
            se += d * d
        return math.sqrt(se / L)

    # Golden-section search on a in [0.05, 0.999]
    lo, hi = 0.01, 0.999
    for _ in range(40):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if loss(m1) < loss(m2): hi = m2
        else: lo = m1
    a_best = 0.5 * (lo + hi)
    return a_best, loss(a_best)

print(f"{'bs':>4s} {'tau_ms':>6s} {'type':>4s} | {'a_meas':>9s} {'a_exp':>9s} | {'tau_eff':>8s} {'ratio':>8s} | {'rmse':>8s}")
for bs in [64, 256, 512]:
    for att_ms, rel_ms in [(10.0, 50.0), (20.0, 100.0), (100.0, 200.0)]:
        ov = solo_t2_slot0(att_ms, rel_ms)
        y = oracle.run_box("Tone2", buf, in_ch=2, block_size=bs, mvsc=0.0, overrides=ov)
        g_ora = [y[2 * n] / buf[2 * n] for n in range(N)]
        dt = bs / fs
        a_att, r_att = fit_a(g_ora, bs, 16384, 32768, 0.01, 0.5, True)
        a_rel, r_rel = fit_a(g_ora, bs, 32768, 49152, 0.01, 0.5, False)
        for typ, tau_ms, a_m, rm in [("att", att_ms, a_att, r_att), ("rel", rel_ms, a_rel, r_rel)]:
            a_e = math.exp(-dt / (tau_ms * 1e-3))
            tau_eff = -dt / math.log(a_m) * 1e3
            print(f"{bs:4d} {tau_ms:6.1f} {typ:>4s} | {a_m:9.6f} {a_e:9.6f} | {tau_eff:8.3f} {tau_eff/tau_ms:8.5f} | {rm:8.5f}")
