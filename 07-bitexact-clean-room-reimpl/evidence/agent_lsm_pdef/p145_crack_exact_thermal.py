import sys, math
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

p = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; dt = 256.0 / fs

print("=== Channel mapping (tuning_idx, spkr_type, Rdc, Rpar, Rth, Tau, Amb) ===")
ch_info = {}
for c in range(4):
    ti = int(round(p[2052 + c]["val"]))
    st = int(round(p[21504 + c]["val"]))
    mb = 12288 + ti * 1024
    tb = 18432 + st * 1024
    pb = (1034 + c) * 1024
    info = {
        "ti": ti, "st": st,
        "rdc": p[mb+1]["val"], "bl": p[mb+4]["val"], "mms": p[mb+5]["val"]*1e-3,
        "rms": p[mb+6]["val"], "kms": p[mb+7]["val"],
        "vfs": p[pb+0]["val"], "rpar": p[pb+1]["val"],
        "thard": p[pb+3]["val"], "tsoft": p[pb+4]["val"], "thead": p[pb+26]["val"],
        "rth_vc": p[tb+3]["val"], "tau_vc": p[tb+4]["val"],
        "rth_mag": p[tb+5]["val"], "tau_mag": p[tb+6]["val"],
        "amb": p[tb+7]["val"],
        "rcal": p[tb+1]["val"], "tcal": p[tb+0]["val"], "alpha": p[tb+2]["val"],
    }
    ch_info[c] = info
    print(f"  ch{c}: ti={ti} st={st} Rdc={info['rdc']:.4f} Rpar={info['rpar']:.3f} Rcal={info['rcal']:.3f}@{info['tcal']}C Vfs={info['vfs']:.3f} Rth_vc={info['rth_vc']:.2f} Tau_vc={info['tau_vc']:.2f} Rth_mag={info['rth_mag']:.2f} Tau_mag={info['tau_mag']:.2f} Amb={info['amb']:.1f}")

# Observed exact first_cut (T_soft=120C) and hard-drop (T_hard=135C or 140C?) blocks from p144:
cases = [
    ("Tw 4k@0.25", 2, 4000.0, 0.25, 128, 185),
    ("Tw 4k@0.40", 2, 4000.0, 0.40,  44,  59),
    ("Tw 1k@0.25", 2, 1000.0, 0.25, 127, 183),
    ("Wf 1k@0.85", 0, 1000.0, 0.85, 159, 214),
    ("Wf 521@.85", 0,  521.0, 0.85, 180, 244),
]

def elec_Z(info, freq, rdc_eff):
    w = 2.0*math.pi*freq
    # Mechanical impedance Zm = Rms + j*(w*Mms - Kms/w)
    zm = complex(info["rms"], w*info["mms"] - info["kms"]/w)
    z_mot = (info["bl"]**2) / zm
    return rdc_eff + z_mot

print("\n=== Test Power Models & RC Topologies against exact first_cut block (target T_soft = 120.0 C!) ===")
for model_name, p_mode in [
    ("V^2 / Rdc (pure)",           "v2_rdc"),
    ("I^2 * Rdc (back-EMF)",       "i2_rdc"),
    ("Re(V * I*) (total elec)",    "re_vi"),
    ("I^2 * Rdc (Rdc+Rpar in Z)",  "i2_rdc_rpar"),
    ("I^2 * (Rdc+Rpar)",           "i2_tot"),
    ("Re(V*I*) with Rdc+Rpar",     "re_vi_rpar"),
    ("I^2 * Rdc (Rcal=3.93)",      "i2_rcal"),
    ("I^2 * Rdc(T) Cu=0.00393",    "i2_rdc_cu"),
    ("Re(V*I*) Cu=0.00393",        "re_vi_cu"),
]:
    t_softs = []
    for cname, ch, freq, amp, b_soft, b_hard in cases:
        inf = ch_info[ch]
        v_rms = amp * inf["vfs"] / math.sqrt(2.0)
        d_vc = math.exp(-dt / inf["tau_vc"])
        d_mg = math.exp(-dt / inf["tau_mag"])
        dt_vc = 0.0; dt_mg = 0.0
        for b in range(b_soft):
            t_cur = inf["amb"] + dt_vc + dt_mg
            r_eff = inf["rdc"]
            if "cu" in p_mode:
                r_eff = inf["rdc"] * (1.0 + 0.00393 * (t_cur - 25.0))
            if p_mode == "v2_rdc":
                pw = (v_rms**2) / r_eff
            elif p_mode == "i2_rdc":
                Z = elec_Z(inf, freq, r_eff)
                I = v_rms / abs(Z)
                pw = (I**2) * r_eff
            elif p_mode == "re_vi":
                Z = elec_Z(inf, freq, r_eff)
                pw = (v_rms**2) * (Z.real / (abs(Z)**2))
            elif p_mode == "i2_rdc_rpar":
                Z = elec_Z(inf, freq, r_eff + inf["rpar"])
                I = v_rms / abs(Z)
                pw = (I**2) * r_eff
            elif p_mode == "i2_tot":
                Z = elec_Z(inf, freq, r_eff + inf["rpar"])
                I = v_rms / abs(Z)
                pw = (I**2) * (r_eff + inf["rpar"])
            elif p_mode == "re_vi_rpar":
                Z = elec_Z(inf, freq, r_eff + inf["rpar"])
                pw = (v_rms**2) * (Z.real / (abs(Z)**2))
            elif p_mode == "i2_rcal":
                Z = elec_Z(inf, freq, inf["rcal"])
                I = v_rms / abs(Z)
                pw = (I**2) * inf["rcal"]
            elif p_mode == "i2_rdc_cu":
                Z = elec_Z(inf, freq, r_eff)
                I = v_rms / abs(Z)
                pw = (I**2) * r_eff
            elif p_mode == "re_vi_cu":
                Z = elec_Z(inf, freq, r_eff)
                pw = (v_rms**2) * (Z.real / (abs(Z)**2))
            dt_vc = dt_vc * d_vc + inf["rth_vc"] * pw * (1.0 - d_vc)
            dt_mg = dt_mg * d_mg + inf["rth_mag"] * pw * (1.0 - d_mg)
        t_softs.append(inf["amb"] + dt_vc + dt_mg)
    s = "  ".join(f"{cases[i][0]}={t_softs[i]:6.2f}C" for i in range(5))
    print(f"  {model_name:26s}: {s}")
