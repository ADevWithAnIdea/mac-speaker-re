"""Probe 156: Test exact Foster + hi=6/7 + LR2 thermal controller on probe11 TempOnly tweeter & woofer!"""
import sys, math
from array import array

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
BS = 256
DT = BS / SR
praw = oracle.get_box_params("AID37_general", "LSM")
pv = {k: v["val"] for k, v in praw.items()}

ov_t = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]
ov_off = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
]

def Z_sp(freq, hi_sp):
    rdc = pv[(hi_sp << 10) | 1]
    bl  = pv[(hi_sp << 10) | 4]
    mms = pv[(hi_sp << 10) | 5] * 1e-3
    rms = pv[(hi_sp << 10) | 6]
    kms = pv[(hi_sp << 10) | 7]
    w = 2.0 * math.pi * freq
    Zm = complex(rms, w * mms - kms / w)
    Ze = complex(rdc, 0.0) + (bl * bl) / Zm
    if pv[(hi_sp << 10) | 13] > 0.5:
        rle2 = pv[(hi_sp << 10) | 15]
        le   = pv[(hi_sp << 10) | 16]
        le2  = pv[(hi_sp << 10) | 17]
        jwL2 = complex(0.0, w * le2)
        Ze += complex(0.0, w * le) + (jwL2 * rle2) / (jwL2 + rle2)
    return Ze

def get_oracle_gains(ch, freq, amp_heat, heat_s, cool_s, amp_cool):
    n1 = int(heat_s * SR)
    N = int((heat_s + cool_s) * SR)
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    for i in range(N):
        x4[4 * i + ch] = (amp_heat if i < n1 else amp_cool) * math.sin(w * i)
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t)
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off)
    yc = y[ch::4]; y0c = y0[ch::4]
    nblk = N // BS
    g = [1.0] * nblk
    for b in range(nblk):
        num = den = 0.0
        base = b * BS
        for k in range(180, 256):
            u = y0c[base + k]
            num += yc[base + k] * u
            den += u * u
        if den > 1e-10:
            g[b] = num / den
    return g, yc, y0c

# Fetch exact Oracle gain trajectories for probe11's two TempOnly cases!
g_tw, yc_tw, y0_tw = get_oracle_gains(2, 4000.0, 0.25, 3.0, 3.0, 0.01)
g_wf, yc_wf, y0_wf = get_oracle_gains(0, 1000.0, 0.85, 6.0, 2.0, 0.05)

print("=== Oracle events on probe11 TempOnly tweeter (6s) ===")
for b in range(2, len(g_tw)):
    if g_tw[b] < g_tw[b-1] - 0.002:
        print(f"  Tw b={b:4d} (t={b*DT:5.3f}s): {g_tw[b-1]:.6f} -> {g_tw[b]:.6f}")
print(f"  Tw cooldown: b562={g_tw[562]:.5f} b700={g_tw[700]:.5f} b900={g_tw[900]:.5f} b1120={g_tw[1120]:.5f}")

print("\n=== Oracle events on probe11 TempOnly woofer (8s) ===")
for b in range(2, len(g_wf)):
    if g_wf[b] < g_wf[b-1] - 0.002:
        print(f"  Wf b={b:4d} (t={b*DT:5.3f}s): {g_wf[b-1]:.6f} -> {g_wf[b]:.6f}")
print(f"  Wf cooldown: b1125={g_wf[1125]:.5f} b1250={g_wf[1250]:.5f} b1400={g_wf[1400]:.5f} b1495={g_wf[1495]:.5f}")

# WAIT A SECOND! Look at Wf 6s: does it have a 3rd hard cut between 4s and 6s?!
# And let's inspect the EXACT T_vc, dTv, dTm at every event on Wf 6s!
for label, ch, freq, amp_h, heat_s, amp_c, g_ref in [
    ("Tw 4k@0.25", 2, 4000.0, 0.25, 3.0, 0.01, g_tw),
    ("Wf 1k@0.85", 0, 1000.0, 0.85, 6.0, 0.05, g_wf),
]:
    is_tw = (ch >= 2)
    hi_sp = 7 if is_tw else 6
    hi_th = 19 if is_tw else 18
    vgain = pv[(1034 + ch) * 1024]
    rth_vc = pv[(hi_th<<10)|3]; tau_vc = pv[(hi_th<<10)|4]
    rth_mg = pv[(hi_th<<10)|5]; tau_mg = pv[(hi_th<<10)|6]
    t_amb  = pv[(hi_th<<10)|7]
    Ze = Z_sp(freq, hi_sp)
    P0 = ((vgain**2)/2.0) * (1.0/Ze).real
    a_vc = math.exp(-DT / tau_vc); a_mg = math.exp(-DT / tau_mg)
    dTv = dTm = 0.0
    n1_blk = int(heat_s * SR) // BS
    print(f"\n--- Foster trace for {label} ---")
    for b in range(len(g_ref)):
        amp = amp_h if b < n1_blk else amp_c
        P_b = P0 * ((amp * g_ref[b])**2)
        dTv = a_vc * dTv + (1.0 - a_vc) * rth_vc * P_b
        dTm = a_mg * dTm + (1.0 - a_mg) * rth_mg * P_b
        T = t_amb + dTv + dTm
        if b > 2 and g_ref[b] < g_ref[b-1] - 0.004:
            # Also check steady-state T_inf_vc and T_inf_tot for g_ref[b]
            P_out = P0 * ((amp * g_ref[b])**2)
            print(f"  b={b:4d}: g={g_ref[b]:.5f} (from {g_ref[b-1]:.5f}) T={T:7.3f} (dTv={dTv:6.3f}, dTm={dTm:6.3f}) P_out={P_out:.4f}W  T_eq_vc={t_amb+dTm+rth_vc*P_out:7.2f}  T_eq_tot={t_amb+(rth_vc+rth_mg)*P_out:7.2f}")
