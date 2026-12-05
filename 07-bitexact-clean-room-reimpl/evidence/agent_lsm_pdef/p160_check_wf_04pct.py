"""Probe 160: Why is Wf (hi=6) 0.45% hotter in Oracle than Re(1/Ze) with LR2?"""
import sys, math
from array import array

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0; BS = 256; DT = BS / SR
praw = oracle.get_box_params("AID37_general", "LSM")
pv = {k: v["val"] for k, v in praw.items()}
ov_t = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]
ov_off = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]

def bsoft(ch, freq, amp, ex):
    N = (int(1.8 * SR) // BS) * BS
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    for i in range(N): x4[4 * i + ch] = amp * math.sin(w * i)
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t + ex)[ch::4]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off + ex)[ch::4]
    for b in range(2, N // BS):
        num = den = 0.0
        for k in range(180, 256): u = y0[b*BS+k]; num += y[b*BS+k]*u; den += u*u
        if den > 1e-10 and num/den < 0.999:
            return b, num/den
    return -1, 1.0

for label, ch, freq, amp, ex in [
    ("Wf 1k default",          0, 1000.0, 0.85, []),
    ("Wf 1k EnLR2=0 (6157=0)", 0, 1000.0, 0.85, [("LSM", 6157, 0.0)]),
    ("Wf 1k Bl=0 EnLR2=0",     0, 1000.0, 0.85, [("LSM", 6148, 0.0), ("LSM", 6157, 0.0)]),
    ("Wf 1k Bl=0 EnLR2=1",     0, 1000.0, 0.85, [("LSM", 6148, 0.0)]),
    ("Wf 521 default",         0,  521.0, 0.85, []),
    ("Wf 521 EnLR2=0",         0,  521.0, 0.85, [("LSM", 6157, 0.0)]),
    ("Wf 10k Bl=0 EnLR2=0",    0,10000.0, 0.85, [("LSM", 6148, 0.0), ("LSM", 6157, 0.0)]),
    ("Wf 10k Bl=0 EnLR2=1",    0,10000.0, 0.85, [("LSM", 6148, 0.0)]),
    ("Wf 10k Bl=0 RLe2=100",   0,10000.0, 0.85, [("LSM", 6148, 0.0), ("LSM", 6159, 100.0)]),
    ("Wf 10k Bl=0 Le2=1e-7",   0,10000.0, 0.85, [("LSM", 6148, 0.0), ("LSM", 6161, 1e-7)]),
]:
    b, g = bsoft(ch, freq, amp, ex)
    # Compute Foster T at b assuming pure V^2/Rdc (no Bl, no LR2) to get exact implied P_oracle / P_dc!
    hi_th = 18; rth_vc = pv[(hi_th<<10)|3]; tau_vc = pv[(hi_th<<10)|4]
    rth_mg = pv[(hi_th<<10)|5]; tau_mg = pv[(hi_th<<10)|6]; t_amb = pv[(hi_th<<10)|7]
    vgain = pv[1034*1024]; rdc = pv[(6<<10)|1]
    P_dc = ((amp * vgain)**2 / 2.0) / rdc
    dTv = rth_vc * P_dc * (1.0 - math.exp(-b * DT / tau_vc))
    dTm = rth_mg * P_dc * (1.0 - math.exp(-b * DT / tau_mg))
    T_dc = t_amb + dTv + dTm
    implied_ratio = (120.0 - t_amb) / (dTv + dTm)
    print(f"  {label:24s}: b={b:3d} g={g:.5f}  T_if_dc={T_dc:6.2f}C  P_oracle/P_dc={implied_ratio:.5f}")
