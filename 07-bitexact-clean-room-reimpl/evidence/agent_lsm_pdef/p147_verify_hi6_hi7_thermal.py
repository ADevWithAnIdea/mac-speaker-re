import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

p = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; dt = 256.0 / fs
ov_t = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]

def bsoft(ch, freq, amp, ex):
    N = (int(1.8*fs)//256)*256
    x4 = array("f", [0.0]*(4*N))
    for i in range(N): x4[4*i+ch] = amp*math.sin(2*math.pi*freq*i/fs)
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t+ex)[ch::4]
    for blk in range(2, N//256):
        num=den=0.0
        for k in range(200,255): t=blk*256+k; u=amp*math.sin(2*math.pi*freq*(t-352)/fs); num+=y[t]*u; den+=u*u
        if num/den < 0.9999: return blk, num/den
    return None, 1.0

print("=== 1. CONFIRM hi=6 (woofer) and hi=7 (tweeter) are the EXACT thermal speaker models! ===")
print("  Wf 521Hz default            :", bsoft(0, 521.0, 0.85, []))
print("  Wf 521Hz hi=6 Rdc=6.0 (6145):", bsoft(0, 521.0, 0.85, [("LSM", 6145, 6.0)]))
print("  Wf 521Hz hi=6 Bl=0.0  (6148):", bsoft(0, 521.0, 0.85, [("LSM", 6148, 0.0)]))
print("  Wf 1kHz  hi=6 Bl=0.0  (6148):", bsoft(0, 1000.0, 0.85, [("LSM", 6148, 0.0)]))
print("  Tw 4kHz  default            :", bsoft(2, 4000.0, 0.25, []))
print("  Tw 4kHz  hi=7 Rdc=6.0 (7169):", bsoft(2, 4000.0, 0.25, [("LSM", 7169, 6.0)]))
print("  Tw 4kHz  hi=7 Bl=0.0  (7172):", bsoft(2, 4000.0, 0.25, [("LSM", 7172, 0.0)]))

# 2. Compute exact T_vc at b_soft for ALL 5 cases using hi=6 (ch0) and hi=7 (ch2)!
ch_info = {}
for c, hi_th, hi_rc in [(0, 6, 18), (2, 7, 19)]:
    mb = hi_th * 1024; tb = hi_rc * 1024; pb = (1034 + c) * 1024
    ch_info[c] = {
        "rdc": p[mb+1]["val"], "bl": p[mb+4]["val"], "mms": p[mb+5]["val"]*1e-3,
        "rms": p[mb+6]["val"], "kms": p[mb+7]["val"],
        "vfs": p[pb+0]["val"], "rpar": p[pb+1]["val"],
        "rth_vc": p[tb+3]["val"], "tau_vc": p[tb+4]["val"],
        "rth_mag": p[tb+5]["val"], "tau_mag": p[tb+6]["val"],
        "amb": p[tb+7]["val"],
    }

def elec_Z(inf, freq, rdc_eff):
    w = 2.0*math.pi*freq
    zm = complex(inf["rms"], w*inf["mms"] - inf["kms"]/w)
    return rdc_eff + (inf["bl"]**2)/zm

cases = [
    ("Tw 4k@0.25", 2, 4000.0, 0.25, 128),
    ("Tw 4k@0.40", 2, 4000.0, 0.40,  44),
    ("Tw 1k@0.25", 2, 1000.0, 0.25, 127),
    ("Wf 1k@0.85", 0, 1000.0, 0.85, 159),
    ("Wf 521@.85", 0,  521.0, 0.85, 180),
]
print("\n=== 2. Exact T_vc at b_soft using hi=6 / hi=7 (target = 120.00 C!) ===")
for mode in ["v2_rdc", "i2_rdc", "re_vi", "i2_rdc_rpar", "re_vi_rpar", "i2_rdc_cauer", "re_vi_cauer"]:
    ts = []
    for cname, ch, freq, amp, b_s in cases:
        inf = ch_info[ch]
        v_rms = amp * inf["vfs"] / math.sqrt(2.0)
        r_z = inf["rdc"] + (inf["rpar"] if "rpar" in mode else 0.0)
        Z = elec_Z(inf, freq, r_z)
        if "v2" in mode: pw = v_rms**2 / inf["rdc"]
        elif "i2" in mode: pw = (v_rms / abs(Z))**2 * inf["rdc"]
        else: pw = (v_rms**2) * (Z.real / (abs(Z)**2))
        if "cauer" in mode:
            # Cauer 2-node ladder: C_vc = tau_vc/rth_vc, C_mag = tau_mag/rth_mag
            cvc = inf["tau_vc"]/inf["rth_vc"]; cmg = inf["tau_mag"]/inf["rth_mag"]
            tvc = inf["amb"]; tmg = inf["amb"]
            # sub-step for exactness
            for _ in range(b_s * 10):
                dts = dt / 10.0
                q12 = (tvc - tmg) / inf["rth_vc"]
                q2a = (tmg - inf["amb"]) / inf["rth_mag"]
                tvc += dts * (pw - q12) / cvc
                tmg += dts * (q12 - q2a) / cmg
            ts.append(tvc)
        else:
            d_vc = math.exp(-dt / inf["tau_vc"]); d_mg = math.exp(-dt / inf["tau_mag"])
            dt_vc = 0.0; dt_mg = 0.0
            for _ in range(b_s):
                dt_vc = dt_vc*d_vc + inf["rth_vc"]*pw*(1.0 - d_vc)
                dt_mg = dt_mg*d_mg + inf["rth_mag"]*pw*(1.0 - d_mg)
            ts.append(inf["amb"] + dt_vc + dt_mg)
    print(f"  {mode:14s}: " + "  ".join(f"{cases[i][0]}={ts[i]:6.2f}C" for i in range(5)))
