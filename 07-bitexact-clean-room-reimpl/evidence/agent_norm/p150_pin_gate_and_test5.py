import math

SR = 48000.0
dt4k = 4096.0 / SR
# Oracle dk_unfreeze from p148 Sec 1 (-14 (120x4k) -> L2 (140x4k)):
ORA = [
    (-36, 23), (-40, 25), (-44, 35), (-48, 46), (-52, 57),
    (-56, 68), (-60, 79), (-64, 89), (-66, 95), (-68, 100),
]

# Test p_gate fed by:
#   src=0: p4_now (raw current 4096-blk power)
#   src=1: p4_del (delayed by d4k blocks)
#   src=2: p_m (75x512 boxcar delayed by 26x512)
def gen_pm(L2):
    P1 = 10.0**((-14.0 - 0.02538)/10.0)
    P2 = 10.0**((L2 - 0.02538)/10.0)
    # 120 blks of P1, then 140 blks of P2
    p512 = [P1]*(120*8) + [P2]*(140*8)
    pm = []
    for dk in range(140):
        k = 120 + dk
        end = k*8 - 26
        start = end - 75
        s = sum(p512[max(0, start):max(0, end)])
        pm.append(s / 75.0)
    return pm

for src in ["p4_now", "p4_del3", "p_m"]:
    best = (999, 0, 0)
    for tau_i in range(90, 112, 2):
        tau = tau_i * 0.01
        ag = math.exp(-dt4k / tau)
        for G_i in range(140, 260, 2):
            G = G_i * 0.1
            max_err = 0
            for L2, dk_ora in ORA[1:]: # skip -36 (not gated)
                P1 = 10.0**((-14.0 - 0.02538)/10.0)
                P2 = 10.0**((L2 - 0.02538)/10.0)
                pm = gen_pm(L2) if src == "p_m" else None
                pg = P1
                dk_sim = 140
                for dk in range(1, 138):
                    if src == "p4_now": pin = P2
                    elif src == "p4_del3": pin = P1 if dk <= 3 else P2
                    else: pin = pm[dk]
                    pg = ag * pg + (1.0 - ag) * pin
                    L_ref = 10.0 * math.log10(max(pg, 1e-18)) - 0.691
                    # Note: L2 bin is L2 - 0.02538 + 0.691? Wait: L_m(L2) = L2 - 0.02538!
                    # Since P1 already had -0.02538 (without +0.691), 10*log10(pg) IS already LKFS!
                    L_ref = 10.0 * math.log10(max(pg, 1e-18))
                    if L_ref - G <= L2 - 0.025:
                        dk_sim = dk
                        break
                max_err = max(max_err, abs(dk_sim - dk_ora))
            if max_err < best[0]:
                best = (max_err, tau, G)
    print(f"src={src:8s}: best max_blk_err={best[0]} at tau={best[1]:.2f}s, G={best[2]:.1f} dB")
    # Print detail
    tau, G = best[1], best[2]
    ag = math.exp(-dt4k / tau)
    row = "   "
    for L2, dk_ora in ORA[1:]:
        P1 = 10.0**((-14.0 - 0.02538)/10.0)
        P2 = 10.0**((L2 - 0.02538)/10.0)
        pm = gen_pm(L2) if src == "p_m" else None
        pg = P1; dk_sim = 140
        for dk in range(1, 138):
            pin = P2 if src=="p4_now" else (P1 if (src=="p4_del3" and dk<=3) else (P2 if src=="p4_del3" else pm[dk]))
            pg = ag * pg + (1.0 - ag) * pin
            if 10.0*math.log10(max(pg, 1e-18)) - G <= L2 - 0.025:
                dk_sim = dk; break
        row += f"{L2}:{dk_sim}/{dk_ora} "
    print(row)
