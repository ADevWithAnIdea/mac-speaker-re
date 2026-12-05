import math

SR = 48000.0
dt = 640.0 / SR

# Ground truth from p221 & p223: (ma_ms, maf_ms, mar_db, settle_s, e0, [h0, h1, h2, h3, h4])
gt = [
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
    (300.0, 15.0, 75.0, 0.32, 42.7, [46.7, 50.7, 53.8, 56.0, 57.6]),
    (1000., 15.0, 75.0, 0.32, 42.8, [48.1, 53.8, 57.1, 59.0, 60.2]),
]

# Also test: WHAT IF the 2nd state is NOT an LPF on v_inst with MA, but
# e_slow = LPF(v_inst, tau_slow) AND e_fast = LPF(v_inst, tau_fast) AND
# e_out uses u = (v - e_slow)/mar, OR:
# WHAT IF u = clamp((v_inst - e_slow) / mar, 0, 1) and
#   (A) tau = ma * (1-u) + maf * u
#   (B) 1/tau = 1/ma + u * (1/maf - 1/ma)
#   (C) alpha = a_slow + u * (a_fast - a_slow)
#   (D) tau = ma * (maf/ma)^u
#   (E) e_slow updates ONLY on release? No, settle=0.32s vs 2.67s proved e_slow attacks at MA!
#   (F) WHAT IF e_slow attacks with MA, and e_out uses BOTH e_slow AND e_fast:
#       specifically, look at MA=15, MAF=15: h0=51.6, h1=58.1, h2=60.4 ->
#       (61.7 - 51.6)/(61.7 - 42.8) = 10.1/18.9 = 0.534!
#       (61.7 - 58.1)/(61.7 - 51.6) = 3.6/10.1 = 0.356! (exp(-13.333/15) = 0.411!)
#       WAIT A SECOND! WHY IS 0.356 FASTER THAN exp(-13.333/15) = 0.411?!
#       CHECK exp(-13.333 / 15 * 1.15) OR 1 - 13.333/15?!
#       Wait: at MA=MAF=15ms, dt=13.333ms:
#         exp(-dt/15ms) = 0.4111
#         exp(-1.1*dt/15ms) = 0.376
#         1 / (1 + dt/15ms) = 0.529
#       Wait: remember in p220 1A, EVERY SINGLE MA=MAF (15, 30, 75, 150, 300ms) had:
#         tau_hop2 = 0.909 * MA (EXACTLY 1 / 1.10!!) — WAIT A SECOND!!
#         CHECK 640 vs 704?! NO! CHECK e_inf = 62.2 (NOT 61.7! Remember p223 Section 1 said steady_pre = 62.2!!)!

print("CHECK e_inf = 62.2 on MA=MAF=15, 30, 75, 150, 300ms:")
# From p220 1A:
# MA=15: 51.6 -> 58.1 -> 60.4: (62.2-58.1)/(62.2-51.6) = 4.1/10.6 = 0.387 (exp(-13.33/15)=0.411)
# WAIT: what is exp(-13.333 / 15) vs 640-pt Hann 50% overlap (320-sample hop, 2 hops = 640 samples)?!
# Check exact step-response from h0 to h1..h4 with e_inf = 62.2 and free alpha/tau formula!

e_inf = 62.2
best = []
for blend in ("lin_alpha", "harm_rate", "log_tau", "lin_tau", "smoothstep_alpha", "pow_u_harm", "pow_u_alpha"):
    for p_exp in (0.5, 1.0, 1.5, 2.0):
        if "pow_u" not in blend and p_exp != 1.0: continue
        for slow_mult in (1.0, 1.5, 2.0, 3.0):
            for tau_k in (0.91, 1.0, 1.10):
                for h0_frac in (0.5, 0.7, 0.85, 1.0): # h0 effective step fraction
                    sq = 0.0; n = 0
                    worst = (0.0, "")
                    for ma, maf, mar, set_s, e0, hs in gt:
                        # Compute exact e_slow after settle_s from 0.0 at e0!
                        a_sref = math.exp(-dt / (slow_mult * ma * 1e-3 * tau_k))
                        n_set = int(round(set_s / dt))
                        e_slow = e0 * (1.0 - (a_sref ** n_set))
                        # Also advance e_slow 1 hop (h0)
                        v0 = e0 + h0_frac * (e_inf - e0)
                        e_slow = a_sref * e_slow + (1.0 - a_sref) * v0
                        e_out = hs[0] # start from exact measured h0!
                        a_s = math.exp(-dt / (ma * 1e-3 * tau_k))
                        a_f = math.exp(-dt / (maf * 1e-3 * tau_k))
                        for k in range(1, 5):
                            u = min(max((e_inf - e_slow) / mar, 0.0), 1.0)
                            if blend == "lin_alpha": a = a_s + u * (a_f - a_s)
                            elif blend == "harm_rate": a = (a_s**(1.0-u)) * (a_f**u)
                            elif blend == "log_tau": a = math.exp(-dt / ((ma*1e-3*tau_k) * ((maf/ma)**u)))
                            elif blend == "lin_tau": a = math.exp(-dt / ((ma*1e-3*tau_k)*(1-u) + (maf*1e-3*tau_k)*u))
                            elif blend == "smoothstep_alpha":
                                us = u*u*(3.0 - 2.0*u)
                                a = a_s + us * (a_f - a_s)
                            elif blend == "pow_u_harm":
                                up = u ** p_exp
                                a = (a_s**(1.0-up)) * (a_f**up)
                            elif blend == "pow_u_alpha":
                                up = u ** p_exp
                                a = a_s + up * (a_f - a_s)
                            e_out = a * e_out + (1.0 - a) * e_inf
                            e_slow = a_sref * e_slow + (1.0 - a_sref) * e_inf
                            err = e_out - hs[k]
                            sq += err * err; n += 1
                            if abs(err) > worst[0]:
                                worst = (abs(err), f"MA={ma} MAF={maf} MAR={mar} set={set_s} e0={e0} h{k}: p={e_out:.1f} g={hs[k]:.1f}")
                    best.append((math.sqrt(sq/n), blend, p_exp, slow_mult, tau_k, h0_frac, worst))
best.sort()
for b in best[:10]:
    print(f"RMSE={b[0]:5.2f} dB | {b[1]:16s} p={b[2]:.1f} sm={b[3]:.1f} tk={b[4]:.2f} h0f={b[5]:.2f} | worst: {b[6][1]}")
