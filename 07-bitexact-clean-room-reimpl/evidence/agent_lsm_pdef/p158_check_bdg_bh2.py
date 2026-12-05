"""Probe 158: Print exact T_vc, dT/dt, g, dg around b_dg and b_h2 on Wf 1k Rm=0 & Tw 4k@0.25!"""
import sys, math
from array import array

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0; BS = 256; DT = BS / SR
praw = oracle.get_box_params("AID37_general", "LSM")
pv = {k: v["val"] for k, v in praw.items()}
ov_t = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,1.0),("LSM",1048587,0.0)]
ov_off = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]

def Z_sp(freq, hi_sp):
    rdc = pv[(hi_sp<<10)|1]; bl = pv[(hi_sp<<10)|4]; mms = pv[(hi_sp<<10)|5]*1e-3
    rms = pv[(hi_sp<<10)|6]; kms = pv[(hi_sp<<10)|7]
    w = 2.0*math.pi*freq
    Ze = complex(rdc,0.0) + (bl*bl)/complex(rms, w*mms - kms/w)
    rle2 = pv[(hi_sp<<10)|15]; le = pv[(hi_sp<<10)|16]; le2 = pv[(hi_sp<<10)|17]
    jwL2 = complex(0, w*le2)
    return Ze + complex(0, w*le) + (jwL2*rle2)/(jwL2+rle2)

def inspect(label, ch, freq, amp, dur_s, rm_ov=None):
    N = int(round(dur_s * SR / BS)) * BS
    x4 = array("f", [0.0]*(4*N))
    w = 2.0*math.pi*freq/SR
    for i in range(N): x4[4*i+ch] = amp*math.sin(w*i)
    is_tw = (ch >= 2); hi_sp = 7 if is_tw else 6; hi_th = 19 if is_tw else 18
    ex = [] if rm_ov is None else [("LSM", (hi_th<<10)|5, rm_ov)]
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t+ex)[ch::4]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off+ex)[ch::4]
    nblk = N // BS
    g = [1.0]*nblk
    for b in range(nblk):
        num = den = 0.0; base = b*BS
        for k in range(180, 256): u = y0[base+k]; num += y[base+k]*u; den += u*u
        if den > 1e-10: g[b] = num/den
    vgain = pv[(1034+ch)*1024]
    rth_vc = pv[(hi_th<<10)|3]; tau_vc = pv[(hi_th<<10)|4]
    rth_mg = pv[(hi_th<<10)|5] if rm_ov is None else rm_ov; tau_mg = pv[(hi_th<<10)|6]
    t_amb = pv[(hi_th<<10)|7]
    P0 = ((vgain**2)/2.0) * (1.0/Z_sp(freq, hi_sp)).real
    a_vc = math.exp(-DT/tau_vc); a_mg = math.exp(-DT/tau_mg)
    dTv = dTm = 0.0
    print(f"\n=== {label} ===")
    for b in range(nblk):
        P_b = P0 * ((amp * g[b])**2)
        T_prev = t_amb + dTv + dTm
        dTv = a_vc*dTv + (1.0-a_vc)*rth_vc*P_b
        dTm = a_mg*dTm + (1.0-a_mg)*rth_mg*P_b
        T = t_amb + dTv + dTm
        dg = g[b] - g[b-1] if b > 0 else 0.0
        dg_prev = g[b-1] - g[b-2] if b > 1 else 0.0
        # Print around every interesting event
        if (b > 5 and abs(dg) > 0.004) or (b > 20 and dg_prev > 1e-6 and dg > 1.5*dg_prev and dg < 0.001) or (b > 5 and b % 50 == 0 and g[b] < 0.90):
            print(f"  b={b:4d} (t={b*DT:5.3f}s): g={g[b]:.6f} dg={dg:+.7f}  T={T:7.3f} dT={T-T_prev:+.4f} (dTv={dTv:6.3f}, dTm={dTm:5.3f})")

inspect("Wf 1k@0.85 Rm=0 (5.5s)", 0, 1000.0, 0.85, 5.5, rm_ov=0.0)
inspect("Tw 4k@0.25 Rm=0 (5.5s)", 2, 4000.0, 0.25, 5.5, rm_ov=0.0)
inspect("Tw 4k@0.25 2-node (3.5s)", 2, 4000.0, 0.25, 3.5)
inspect("Wf 1k@0.85 2-node (5.5s)", 0, 1000.0, 0.85, 5.5)
