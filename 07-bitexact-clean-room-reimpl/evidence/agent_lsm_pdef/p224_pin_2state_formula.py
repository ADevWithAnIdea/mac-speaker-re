import math

SR = 48000.0
dt = 640.0 / SR  # 13.3333 ms

# Exact ground truth from p221 & p223 (e_inf = 61.7, 5 hops after step: b201, b204, b206, b209, b211)
# Note: in p221, b201 = hop 0 (half-window overlap), b204 = hop 1, b206 = hop 2, b209 = hop 3, b211 = hop 4!
gt_p221 = [
    # (ma_ms, maf_ms, mar_db, settle_s, e0, [h0, h1, h2, h3, h4])
    ( 15.0, 15.0, 75.0, 1.60, 42.8, [51.6, 58.1, 60.4, 60.4, 61.9]),
    ( 40.0, 15.0, 75.0, 1.60, 42.8, [47.0, 52.1, 55.1, 57.1, 58.8]),
    ( 75.0, 15.0, 75.0, 1.60, 42.8, [45.5, 49.6, 52.4, 54.5, 56.3]),
    (150.0, 15.0, 75.0, 1.60, 42.8, [44.6, 48.0, 50.6, 52.8, 54.7]),
    (300.0, 15.0, 75.0, 1.60, 42.8, [44.2, 47.2, 49.8, 52.0, 54.0]),
    (1000., 15.0, 75.0, 1.60, 42.8, [45.0, 49.0, 52.0, 54.5, 56.5]),
    ( 75.0, 15.0, 75.0, 1.07, 23.3, [30.4, 40.9, 46.5, 51.4, 54.2]),
    ( 75.0, 15.0, 75.0, 1.07,  3.8, [16.7, 34.9, 43.5, 50.6, 54.1]),
    (150.0, 15.0, 75.0, 1.07, 23.3, [29.0, 39.2, 45.2, 50.6, 53.7]),
    (150.0, 15.0, 75.0, 1.07,  3.8, [15.1, 34.3, 43.7, 51.6, 55.2]),
    ( 75.0, 15.0, 40.0, 1.07, 23.3, [32.4, 45.5, 51.6, 55.9, 58.2]),
    ( 75.0, 15.0, 40.0, 1.07,  3.8, [21.2, 43.9, 52.2, 57.3, 59.5]),
    ( 75.0,  5.0, 75.0, 1.07, 42.8, [47.9, 53.9, 56.8, 58.4, 59.8]),
    ( 75.0,  5.0, 75.0, 1.07, 23.3, [40.2, 54.2, 58.2, 59.2, 61.1]),
    ( 75.0,  5.0, 75.0, 1.07,  3.8, [37.9, 56.8, 60.3, 60.4, 61.9]),
    # Plus p223 settle=0.32s MA=300 and MA=1000!
    (300.0, 15.0, 75.0, 0.32, 42.7, [46.7, 50.7, 53.8, 56.0, 57.6]),
    (1000., 15.0, 75.0, 0.32, 42.8, [48.1, 53.8, 57.1, 59.0, 60.2]),
]

# Notice: on hop 0 (half-window overlap of -50 and -30 dBFS):
# A 640-pt Hann window centered on the step has 50% power of -30 dBFS -> v_inst = 61.7 - 3.01 = 58.7 dB!
# WAIT: what if the hop is 320 samples (50% overlap) instead of 640 samples?!
# No, p223 showed 2 updates per 5 blocks = 640 samples! Wait: what if hop is 640 samples AND at b201
# only 256/640 samples are new -> Hann weight of last 256/640 samples is ~0.35 -> -4.5 dB!
# Let's test BOTH dt=640/SR and dt=320/SR, and check different blend laws & e_slow time-constants!
def eval_model(blend_kind, slow_mult, dt_samp, h0_drop_db, tau_scale=1.0, diff_src="v_minus_eslow"):
    dt_s = dt_samp / SR
    n_hops_per_step = round(640 / dt_samp)
    sq_err = 0.0; cnt = 0
    worst = (0.0, "")
    for ma, maf, mar, settle_s, e0, hs in gt_p221:
        e_inf = 61.7
        # Simulate from t=0 over settle_s at e0!
        n_set = int(round(settle_s / dt_s))
        e_slow = 0.0
        e_out = 0.0
        a_slow_ref = math.exp(-dt_s / (slow_mult * ma * 1e-3 * tau_scale))
        a_slow = math.exp(-dt_s / (ma * 1e-3 * tau_scale))
        a_fast = math.exp(-dt_s / (maf * 1e-3 * tau_scale))
        def step_one(v, e_s, e_o):
            d = (v - e_s) if diff_src == "v_minus_eslow" else (v - e_o)
            u = min(max(d / mar, 0.0), 1.0)
            if blend_kind == "lin_alpha":
                a = a_slow + u * (a_fast - a_slow)
            elif blend_kind == "harm_rate":
                r = (1.0 / (ma*1e-3*tau_scale)) + u * (1.0 / (maf*1e-3*tau_scale) - 1.0 / (ma*1e-3*tau_scale))
                a = math.exp(-dt_s * r)
            elif blend_kind == "log_tau":
                tau = (ma*1e-3*tau_scale) * ((maf / ma) ** u)
                a = math.exp(-dt_s / tau)
            elif blend_kind == "lin_tau":
                tau = (ma*1e-3*tau_scale) * (1.0 - u) + (maf*1e-3*tau_scale) * u
                a = math.exp(-dt_s / tau)
            elif blend_kind == "one_minus_a_lin":
                # (1 - a) = (1 - a_slow) + u * ((1 - a_fast) - (1 - a_slow)) -> same as lin_alpha!
                a = a_slow + u * (a_fast - a_slow)
            elif blend_kind == "pow_a":
                # a = a_slow^(1-u) * a_fast^u -> same as harm_rate!
                a = (a_slow ** (1.0 - u)) * (a_fast ** u)
            e_o_new = a * e_o + (1.0 - a) * v
            e_s_new = a_slow_ref * e_s + (1.0 - a_slow_ref) * v
            return e_s_new, e_o_new
        for _ in range(n_set):
            e_slow, e_out = step_one(e0, e_slow, e_out)
        # Now 5 640-sample windows after step!
        preds = []
        for w in range(5):
            for sub in range(n_hops_per_step):
                v = (e_inf - h0_drop_db) if (w == 0 and sub == 0) else e_inf
                e_slow, e_out = step_one(v, e_slow, e_out)
            preds.append(e_out)
        for k in range(1, 5): # compare h1..h4 (pure full-step hops!)
            err = preds[k] - hs[k]
            sq_err += err * err; cnt += 1
            if abs(err) > worst[0]:
                worst = (abs(err), f"MA={ma} MAF={maf} MAR={mar} set={settle_s} e0={e0} h{k}: pred={preds[k]:.1f} gt={hs[k]:.1f}")
    return math.sqrt(sq_err / cnt), worst

results = []
for blend in ("lin_alpha", "harm_rate", "log_tau", "lin_tau"):
    for slow_mult in (1.0, 2.0, 3.0, 4.0):
        for dt_samp in (640, 320):
            for h0_drop in (0.0, 3.0, 6.0):
                for diff_src in ("v_minus_eslow", "v_minus_eout"):
                    rmse, worst = eval_model(blend, slow_mult, dt_samp, h0_drop, 1.0, diff_src)
                    results.append((rmse, blend, slow_mult, dt_samp, h0_drop, diff_src, worst))
results.sort()
for r in results[:12]:
    print(f"RMSE={r[0]:5.2f} dB | {r[1]:10s} slow_m={r[2]:.1f} dt={r[3]:3d} h0d={r[4]:.1f} {r[5]:13s} | worst: {r[6][1]}")
