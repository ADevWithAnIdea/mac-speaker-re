import sys, math, struct, plistlib
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms_m = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0

with open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb") as fp:
    pl = plistlib.load(fp)
ir0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
tw_gain = pl["ChannelData"][0]["TweeterGain"]
ir128 = [ir0[m]*tw_gain for m in range(128)]

def extract_oracle_emask_def(ch2_sig):
    N = (len(ch2_sig) // 256) * 256
    amp0 = 0.8
    x4 = array('f', [0.0]*(4*N))
    for i in range(N):
        x4[4*i] = amp0 * math.sin(2.0*math.pi*450.0*i/fs)
        x4[4*i + 2] = ch2_sig[i]
    ov = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048577, 1.0),
        ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
        ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.55), ("LSM", 1058827, 1.05),
        ("LSM", 1058828, 0.0),  ("LSM", 1058829, 50.0), ("LSM", 1058830, 100.0), ("LSM", 1058831, 120.0),
    ]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    es = []
    for blk in range(N // 256):
        num=den=0.0
        for k in range(200, 255):
            t=blk*256+k; u=amp0*math.sin(2.0*math.pi*450.0*(t-352)/fs) if t>=352 else 0.0
            num+=y0[t]*u; den+=u*u
        if den < 1e-9: es.append(0.0); continue
        tb=blk*256; z1=z2=0.0; pk=0.0
        for r in range(0, 448):
            u=amp0*math.sin(2.0*math.pi*450.0*(tb+r-352)/fs) if tb+r>=352 else 0.0
            vv=u*vfs; yy=bv0*vv+z1; z1=-a1*yy+z2; z2=-bv0*vv-a2*yy
            if r>=160 and abs(yy)>pk: pk=abs(yy)
        es.append(((num/den)*pk - 0.05) / 0.01)
    return es

# Precompute 320-pt Hann DFT for k=20..67
N_dft = 320
hann = [0.5*(1.0 - math.cos(2.0*math.pi*i/N_dft)) for i in range(N_dft)]
wnorm = sum(w*w for w in hann)
ks = list(range(20, 68))
ctab = [[math.cos(2*math.pi*k*i/N_dft)*hann[i] for i in range(N_dft)] for k in ks]
stab = [[math.sin(2*math.pi*k*i/N_dft)*hann[i] for i in range(N_dft)] for k in ks]
p_ref2 = 4e-10
dt = 256.0 / fs
c_rel = math.exp(-dt / 0.300)

# Load 128000 samples (500 blks = 2.67s) of all 3 captures!
data = {}
for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    raw = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    ch2 = raw[2::4][:128000]
    e_or = extract_oracle_emask_def(ch2)
    pa = [0.0]*len(ch2)
    for i in range(len(ch2)):
        s = 0.0
        for m in range(min(128, i+1)): s += ch2[i-m]*ir128[m]
        pa[i] = s
    # Compute sorted dB array per block
    bins_db = []
    for blk in range(len(ch2)//256):
        end = (blk+1)*256
        if end < N_dft:
            bins_db.append([-100.0]*len(ks)); continue
        seg = pa[end - N_dft : end]
        dbs = []
        for idx in range(len(ks)):
            re = sum(seg[i]*ctab[idx][i] for i in range(N_dft))
            im = sum(seg[i]*stab[idx][i] for i in range(N_dft))
            p = 2.0*(re*re + im*im) / (N_dft * wnorm * p_ref2)
            dbs.append(10.0*math.log10(max(p, 1e-18)))
        dbs.sort()
        bins_db.append(dbs)
    data[cap] = (e_or, bins_db)

def eval_model(q_frac, offset_db, hyst_db, use_lag1, agg_mode="quant"):
    errs = {}
    for cap, (e_or, bins_db) in data.items():
        e_pre = -20.0; e_sm = -20.0; e_prev = -20.0
        sq = 0.0; cnt = 0
        for blk in range(len(e_or)):
            sd = bins_db[blk]
            if agg_mode == "quant":
                v = sd[int(q_frac * (len(sd)-1))] + offset_db
            elif agg_mode == "tmean":
                kmax = max(1, int(q_frac * len(sd)))
                v = sum(sd[:kmax])/kmax + offset_db
            if v < -20.0: v = -20.0
            # Hysteresis
            if hyst_db > 0.0:
                if v >= e_pre: e_pre = v
                elif v < e_pre - hyst_db: e_pre = (v + hyst_db) if v > -10.0 else v
            else:
                e_pre = v
            # Adaptive attack / release
            if e_pre > e_sm:
                u = min((e_pre - e_sm) / 75.0, 1.0)
                rate = (1.0/0.075) + u * (1.0/0.015 - 1.0/0.075)
                c = math.exp(-dt * rate)
            else:
                c = c_rel
            e_prev = e_sm
            e_sm = c*e_sm + (1.0 - c)*e_pre
            pred = max(0.0, e_prev if use_lag1 else e_sm)
            # Evaluate on blocks where either Oracle or Pred > 5 dB!
            if e_or[blk] > 5.0 or pred > 5.0:
                d = pred - max(0.0, e_or[blk])
                sq += d*d; cnt += 1
        errs[cap] = math.sqrt(sq/cnt) if cnt else 0.0
    avg = sum(errs.values())/3.0
    return avg, errs

print("=== Grid search over 320-pt DFT quantile/tmean + offset + hysteresis + lag on DEFAULT Oracle E_mask ===")
best = (999.0, None)
for agg_mode in ["quant", "tmean"]:
    for q in [0.40, 0.50, 0.60, 0.70, 0.80]:
        for off in [28.0, 30.0, 32.0, 34.0, 36.0]:
            for hyst in [0.0, 6.0, 9.0, 12.0, 14.5]:
                for lag1 in [False, True]:
                    avg, errs = eval_model(q, off, hyst, lag1, agg_mode)
                    if avg < best[0]:
                        best = (avg, (agg_mode, q, off, hyst, lag1, errs))
print(f"BEST: avg RMS={best[0]:.2f} dB -> {best[1]}")
# Print top comparison table around best
for hyst in [0.0, 6.0, 9.5, 12.0, 14.5]:
    for lag1 in [False, True]:
        avg, errs = eval_model(0.50, 32.0, hyst, lag1, "quant")
        print(f"  med(0.50) off=+32 hyst={hyst:4.1f} lag1={str(lag1):5s}: avg={avg:5.2f} dB  sys={errs['system_sounds_v100_Pdef']:5.2f}  sp={errs['speech_v100_Pdef']:5.2f}  mus={errs['music_synth_v100_Pdef']:5.2f}")
