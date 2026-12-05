import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034 * 1024; P2 = 1036 * 1024
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cfg2 = st0.cfg_c.ch[2]
print("LsmChConfig fields:", [f[0] for f in cfg2._fields_ if "tw" in f[0] or "mask" in f[0]])

# 1. Inspect system_sounds_v100_Pdef ch2 640-pt DFT & sorted bins at blk 15..66!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef"
inp = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
ic = oracle.deinterleave(inp, 4)
ir = [cfg2.tweeter_resp[i] for i in range(1024)]
tg = cfg2.tweeter_gain
N_ss = 70 * 256
pa = [0.0] * N_ss
for n in range(N_ss):
    s = 0.0; m = min(n + 1, 1024)
    for k in range(m): s += ic[2][n - k] * ir[k]
    pa[n] = s * tg
hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / 640.0)) for i in range(640)]
wnorm = sum(w*w for w in hann)

print("\n=== system_sounds_v100 ch2 sorted-bin SPL (blk 10..66) ===")
for blk in (10, 15, 20, 22, 25, 30, 40, 50, 55, 58, 60, 62, 65):
    end = (blk + 1) * 256
    seg = [pa[end - 640 + i] * hann[i] if end - 640 + i >= 0 else 0.0 for i in range(640)]
    pwrs = []
    for k in range(40, 134):
        re = sum(seg[n] * math.cos(2*math.pi*k*n/640.0) for n in range(640))
        im = sum(seg[n] * math.sin(2*math.pi*k*n/640.0) for n in range(640))
        pwrs.append(2.0 * (re*re + im*im) / (640.0 * wnorm * 4e-10))
    pwrs.sort()
    n75 = len(pwrs) - len(pwrs)//4
    n50 = len(pwrs) // 2
    spl_all = 10*math.log10(max(sum(pwrs), 1e-22)) + 14.0
    spl_75  = 10*math.log10(max(sum(pwrs[:n75]), 1e-22)) + 14.0
    spl_50  = 10*math.log10(max(sum(pwrs[:n50]), 1e-22)) + 14.0
    # Also check geometric mean of bottom 75%!
    g75 = sum(math.log10(max(p, 1e-22)) for p in pwrs[:n75]) / n75 * 10.0 + 14.0 + 10*math.log10(n75)
    print(f"  blk={blk:2d}: all={spl_all:5.1f}  bot75_sum={spl_75:5.1f}  bot50_sum={spl_50:5.1f}  bot75_gmean={g75:5.1f}  top5_bins={[round(10*math.log10(max(p,1e-22))+14,1) for p in pwrs[-5:]]}")

# 2. Fit the EXACT 2-state MaskAttack ODE against p221's exact measured hops!
print("\n=== Fit exact 2-state MaskAttack ODE on p221 data ===")
# Ground-truth measured hops [b201, b204, b206, b209, b211] (note: b201 has half-window = -3dB!)
gt = [
    # (ma_ms, maf_ms, mar_db, d, e0, hops[1..4])
    ( 75.0, 15.0, 75.0, 20, 42.8, [49.6, 52.4, 54.5, 56.3]),
    ( 75.0, 15.0, 75.0, 40, 23.3, [40.9, 46.5, 51.4, 54.2]),
    ( 75.0, 15.0, 75.0, 60,  3.8, [34.9, 43.5, 50.6, 54.1]),
    (150.0, 15.0, 75.0, 20, 42.8, [48.0, 50.6, 52.8, 54.7]),
    (150.0, 15.0, 75.0, 40, 23.3, [39.2, 45.2, 50.6, 53.7]),
    (150.0, 15.0, 75.0, 60,  3.8, [34.3, 43.7, 51.6, 55.2]),
    ( 75.0, 15.0, 40.0, 20, 42.8, [50.9, 54.0, 56.2, 57.9]),
    ( 75.0, 15.0, 40.0, 40, 23.3, [45.5, 51.6, 55.9, 58.2]),
    ( 75.0, 15.0, 40.0, 60,  3.8, [43.9, 52.2, 57.3, 59.5]),
    ( 75.0,  5.0, 75.0, 20, 42.8, [53.9, 56.8, 58.4, 59.8]),
    ( 75.0,  5.0, 75.0, 40, 23.3, [54.2, 58.2, 59.2, 61.1]),
    ( 75.0,  5.0, 75.0, 60,  3.8, [56.8, 60.3, 60.4, 61.9]),
]
dt = 640.0 / SR  # 13.3333 ms
for model_name in ("single_harm", "2state_harm", "2state_log", "2state_pow2", "2state_lin_tau"):
    tot_err = 0.0; cnt = 0
    for ma, maf, mar, d, e0, h_gt in gt:
        e_inf = 61.7
        e_out = e0; e_slow = e0
        # hop 0 (half-overlap at b201): approximate v_inst = e_inf - 2.5 dB
        preds = []
        for hop in range(5):
            v = e_inf - 2.5 if hop == 0 else e_inf
            if model_name == "single_harm":
                u = min(max((v - e_out) / mar, 0.0), 1.0)
                rate = (1.0 / (ma*1e-3)) + u * (1.0 / (maf*1e-3) - 1.0 / (ma*1e-3))
                c = math.exp(-dt * rate)
                e_out = c * e_out + (1.0 - c) * v
            else:
                u = min(max((v - e_slow) / mar, 0.0), 1.0)
                if model_name == "2state_harm":
                    rate = (1.0 / (ma*1e-3)) + u * (1.0 / (maf*1e-3) - 1.0 / (ma*1e-3))
                    c = math.exp(-dt * rate)
                elif model_name == "2state_log":
                    tau = (ma*1e-3) * ((maf / ma) ** u)
                    c = math.exp(-dt / tau)
                elif model_name == "2state_pow2":
                    tau = (ma*1e-3) * ((maf / ma) ** (u * u))
                    c = math.exp(-dt / tau)
                elif model_name == "2state_lin_tau":
                    tau = (ma*1e-3) * (1.0 - u) + (maf*1e-3) * u
                    c = math.exp(-dt / tau)
                e_out = c * e_out + (1.0 - c) * v
                cs = math.exp(-dt / (ma * 1e-3))
                e_slow = cs * e_slow + (1.0 - cs) * v
            if hop >= 1: preds.append(e_out)
        for p, g in zip(preds, h_gt):
            tot_err += (p - g)**2; cnt += 1
    print(f"  {model_name:16s}: RMSE = {math.sqrt(tot_err/cnt):.2f} dB")
