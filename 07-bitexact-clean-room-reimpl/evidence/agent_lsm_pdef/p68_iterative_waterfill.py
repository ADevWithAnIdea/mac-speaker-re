import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

# Build exact 5-band 319-tap FIR kernels for ch0
bcs = [float(params[1058833 + b]["val"]) for b in range(5)]
ks = [round(fc / (fs / 320.0)) for fc in bcs]
W = [[0.0] * 161 for _ in range(5)]
for k in range(161):
    if k <= ks[0]: W[0][k] = 1.0
    elif k >= ks[4]: W[4][k] = 1.0
    else:
        for b in range(4):
            if ks[b] <= k <= ks[b + 1]:
                t = (k - ks[b]) / (ks[b + 1] - ks[b])
                W[b][k] = 0.5 * (1.0 + math.cos(math.pi * t))
                W[b + 1][k] = 0.5 * (1.0 - math.cos(math.pi * t))
                break
H_band = [[(W[b][0] + W[b][160] * ((-1) ** lag)
            + sum(2 * W[b][k] * math.cos(2 * math.pi * k * lag / 320.0) for k in range(1, 160))) / 320.0
           for lag in range(-159, 160)] for b in range(5)]

def wf(c, fixed, L, g_min_arr):
    if sum(c) <= L: return [1.0] * 5
    rem_L = L; sum_min = 0.0; max_c = 0.0; active = [False] * 5
    for b in range(5):
        if fixed[b] or c[b] <= 0.0:
            rem_L -= c[b]
        else:
            active[b] = True; sum_min += g_min_arr[b] * c[b]
            if c[b] > max_c: max_c = c[b]
    if rem_L <= sum_min:
        return [g_min_arr[b] if active[b] else 1.0 for b in range(5)]
    lo, hi = 0.0, max_c
    for _ in range(54):
        m = 0.5 * (lo + hi)
        if sum(min(c[b], max(g_min_arr[b] * c[b], m)) for b in range(5) if active[b]) < rem_L:
            lo = m
        else:
            hi = m
    C = 0.5 * (lo + hi)
    return [min(1.0, max(g_min_arr[b], C / c[b])) if active[b] else 1.0 for b in range(5)]

def sim_peak_iter(u_in, iter_mode="iter_wf"):
    N = len(u_in)
    u_band = [[0.0] * N for _ in range(5)]
    for b in range(5):
        hb = H_band[b]
        for n in range(N):
            base = n - 319
            u_band[b][n] = sum(u_in[base + j] * hb[j] for j in range(319) if 0 <= base + j < N)
    u_del = [[0.0] * 192 + u_band[b][:-192] for b in range(5)]
    eff_amp = 1.0 - 10.0 ** (-36.0 / 20.0)
    alpha_fast = math.exp(-math.log(100.0) / (200.0 * 1e-3 * fs))
    alpha_low  = math.exp(-math.log(100.0) / (100.0 * 1e-3 * fs))
    ramp = [0.5 * (1.0 - math.cos(math.pi * (k + 1) / 160.0)) for k in range(160)]

    g_cur = [1.0] * 5; g_prev = [1.0] * 5; y = [0.0] * N; active = False
    for c0 in range(0, N, 256):
        c1 = c0 + 256
        g_wf = [1.0] * 5
        if iter_mode == "iter_wf":
            # Iteratively clamp worst peak of sum_b g_wf[b] * u_band[b][n]
            for _ in range(16):
                best_v = 0.0; best_n = c0
                for n in range(c0, c1):
                    s = sum(g_wf[b] * u_band[b][n] for b in range(5))
                    if abs(s) > best_v: best_v = abs(s); best_n = n
                if best_v <= eff_amp * (1.0 + 1e-7):
                    break
                s = sum(g_wf[b] * u_band[b][best_n] for b in range(5))
                sgn = 1.0 if s >= 0 else -1.0
                gd = wf([sgn * g_wf[b] * u_band[b][best_n] for b in range(5)], [False] * 5, eff_amp, [0.0] * 5)
                for b in range(5): g_wf[b] *= gd[b]
                active = True
        elif iter_mode == "iter_wf_raw_c":
            # Same, except solve for absolute g_wf directly on u_band[b][best_n] with upper bound g_wf[b]!
            for _ in range(16):
                best_v = 0.0; best_n = c0
                for n in range(c0, c1):
                    s = sum(g_wf[b] * u_band[b][n] for b in range(5))
                    if abs(s) > best_v: best_v = abs(s); best_n = n
                if best_v <= eff_amp * (1.0 + 1e-7):
                    break
                s = sum(g_wf[b] * u_band[b][best_n] for b in range(5))
                sgn = 1.0 if s >= 0 else -1.0
                cb = [sgn * u_band[b][best_n] for b in range(5)]
                # waterfill with upper bound g_wf[b] * cb[b]
                lo, hi = 0.0, max(g_wf[b] * cb[b] for b in range(5))
                for _ in range(54):
                    m = 0.5 * (lo + hi)
                    val = sum(min(g_wf[b] * cb[b], m) if cb[b] > 0 else g_wf[b] * cb[b] for b in range(5))
                    if val < eff_amp: lo = m
                    else: hi = m
                C = 0.5 * (lo + hi)
                for b in range(5):
                    if cb[b] > 0:
                        g_wf[b] = min(g_wf[b], max(0.0, C / cb[b]))
                active = True
        elif iter_mode == "seq_sample":
            # Scan samples in chronological order n = c0..c1-1!
            for n in range(c0, c1):
                s = sum(g_wf[b] * u_band[b][n] for b in range(5))
                if abs(s) > eff_amp:
                    sgn = 1.0 if s >= 0 else -1.0
                    gd = wf([sgn * g_wf[b] * u_band[b][n] for b in range(5)], [False] * 5, eff_amp, [0.0] * 5)
                    for b in range(5): g_wf[b] *= gd[b]
                    active = True
        elif iter_mode == "peak_per_band":
            # Triangle inequality: c_b = max_n |u_band[b][n]|!
            cb = [max(abs(u_band[b][n]) for n in range(c0, c1)) for b in range(5)]
            if sum(cb) > eff_amp:
                g_wf = wf(cb, [False] * 5, eff_amp, [0.0] * 5)
                active = True

        if not active:
            for i in range(c0, c1): y[i] = u_in[i - 352] if i >= 352 else 0.0
            continue
        g_floor = [min(g_wf[b], g_prev[b]) for b in range(5)]
        atk_t = [None] * 5; atk_s = [0.0] * 5
        for b in range(5):
            if g_wf[b] < g_cur[b] - 1e-9:
                atk_s[b] = g_cur[b]; atk_t[b] = 0.99 * g_wf[b]
        for i in range(c0, c1):
            k = i - c0
            acc = 0.0
            for b in range(5):
                if atk_t[b] is not None:
                    g_cur[b] = atk_s[b] + ramp[k] * (atk_t[b] - atk_s[b]) if k < 160 else atk_t[b]
                else:
                    al = alpha_low if b == 0 else alpha_fast
                    if g_cur[b] < g_floor[b]:
                        g_cur[b] = g_floor[b] - al * (g_floor[b] - g_cur[b])
                acc += g_cur[b] * u_del[b][i]
            y[i] = acc
        g_prev = g_wf
    return array.array("f", y)

ov_pk0 = [("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0),
          ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]

print("=== 1. Test ALL 4 multi-peak solver variants on TWO DISJOINT PULSES in same chunk! ===")
u2p = [0.0] * 4096
for k in range(-64, 65):
    w = 0.5 * (1.0 + math.cos(math.pi * k / 64.0))
    u2p[2000 + k] += 1.4 * w * math.cos(2.0 * math.pi * 450.0 * k / fs)
u2p[2100] += 2.0
x2p = array.array("f", [0.0] * (4096 * 4))
for i in range(4096): x2p[i * 4] = u2p[i]
ref_2p = array.array("f", oracle.run_box("LSM", x2p, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk0)[::4])

for mode in ("iter_wf", "iter_wf_raw_c", "seq_sample", "peak_per_band"):
    pr = sim_peak_iter(u2p, mode)
    res = oracle.compare_f32(ref_2p, pr)
    print(f"  2-disjoint {mode:15s}: p1={pr[2352]:.6f} (or={ref_2p[2352]:.6f}), p2={pr[2452]:.6f} (or={ref_2p[2452]:.6f}) | SNR={res['snr_db']:6.2f} dB, max_abs={res['max_abs']:.6f}")

print("\n=== 2. Test ALL 4 multi-peak solver variants on PeakOnly 2-tone (450 + 900 Hz)! ===")
N8 = 8192
u2t = [min(1.0, i / 500.0) * (0.9 * math.sin(2 * math.pi * 450 * i / fs) + 0.7 * math.sin(2 * math.pi * 900 * i / fs)) for i in range(N8)]
x2t = array.array("f", [0.0] * (N8 * 4))
for i in range(N8): x2t[i * 4] = u2t[i]
ref_2t = array.array("f", oracle.run_box("LSM", x2t, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk0)[::4])

for mode in ("iter_wf", "iter_wf_raw_c", "seq_sample", "peak_per_band"):
    pr = sim_peak_iter(u2t, mode)
    res = oracle.compare_f32(ref_2t, pr)
    print(f"  2-tone     {mode:15s}: SNR={res['snr_db']:6.2f} dB, max_abs={res['max_abs']:.6f}")
