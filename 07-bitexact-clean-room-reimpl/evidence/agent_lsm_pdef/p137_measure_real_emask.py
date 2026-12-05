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

# Load TweeterResponse IR[0]
with open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb") as fp:
    pl = plistlib.load(fp)
ir0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
tw_gain = pl["ChannelData"][0]["TweeterGain"]

# Measure Oracle's EXACT E_mask[blk] (with DEFAULT MaskBandMin=2999.4, MaskBandMax=10000, MaskAttack=0.075, MaskRelease=0.3, MaskAttackFast=15, MaskAttackRange=75)
# on first 3 seconds (144000 samples = 562 blocks) of system_sounds, speech, music_synth ch2!
def extract_oracle_emask(ch2_sig, fast=False):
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
    if fast:
        ov += [("LSM", 1058823 + 2048, 0.001), ("LSM", 1058824 + 2048, 0.001), ("LSM", 1058843 + 2048, 1.0)]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    # Precompute pk450 for a steady block (it's periodic with period 5 blocks? No, compute exact per block!)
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

# Load first 65536 frames (256 blocks = 1.36s) of system_sounds_v100, speech_v100, music_synth_v100
cap_dir = oracle.CAPTURES_DIR
for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    raw = oracle.read_f32(cap_dir / cap / "09_ControlFreak.f32")
    ch2 = raw[2::4][:65536]
    e_fast = extract_oracle_emask(ch2, fast=True)
    e_def  = extract_oracle_emask(ch2, fast=False)
    # Convolve ch2 with ir0*tw_gain (first 128 taps = 99.96% energy, fast!)
    pa = [0.0]*len(ch2)
    ir128 = [ir0[m]*tw_gain for m in range(128)]
    for i in range(len(ch2)):
        s = 0.0
        mmax = min(128, i+1)
        for m in range(mmax): s += ch2[i-m]*ir128[m]
        pa[i] = s
    # Compute 320-pt Hann DFT bins k=20..67 (3000..10050 Hz) per block!
    N_dft = 320
    hann = [0.5*(1.0 - math.cos(2.0*math.pi*i/N_dft)) for i in range(N_dft)]
    wnorm = sum(w*w for w in hann)
    # Precompute cos/sin for k=20..67
    ks = list(range(20, 68))
    ctab = [[math.cos(2*math.pi*k*i/N_dft)*hann[i] for i in range(N_dft)] for k in ks]
    stab = [[math.sin(2*math.pi*k*i/N_dft)*hann[i] for i in range(N_dft)] for k in ks]
    p_ref2 = 4e-10
    # Compare aggregators against e_fast on blocks where e_fast > 15 dB!
    aggs = {name: [] for name in ["am_db", "gm_db", "med_db", "q25_db", "q35_db", "q65_db", "sfm_pen", "am_minus_6_1m_sfm"]}
    or_vals = []
    for blk in range(4, len(ch2)//256):
        end = (blk+1)*256
        if end < N_dft: continue
        seg = pa[end - N_dft : end]
        ps = []
        dbs = []
        for idx in range(len(ks)):
            re = sum(seg[i]*ctab[idx][i] for i in range(N_dft))
            im = sum(seg[i]*stab[idx][i] for i in range(N_dft))
            # power per bin in Pa^2: 2*(re^2+im^2)/(N_dft*wnorm)
            p = 2.0*(re*re + im*im) / (N_dft * wnorm * p_ref2)
            ps.append(max(p, 1e-18))
            dbs.append(10.0*math.log10(max(p, 1e-18)))
        if e_fast[blk] < 15.0: continue
        or_vals.append(e_fast[blk])
        am = sum(ps)/len(ps)
        gm_db = sum(dbs)/len(dbs)
        am_db = 10.0*math.log10(am)
        sfm = (10.0**(gm_db/10.0)) / am
        sd = sorted(dbs)
        n_b = len(sd)
        aggs["am_db"].append(am_db)
        aggs["gm_db"].append(gm_db)
        aggs["med_db"].append(sd[n_b//2])
        aggs["q25_db"].append(sd[n_b//4])
        aggs["q35_db"].append(sd[int(0.35*n_b)])
        aggs["q65_db"].append(sd[int(0.65*n_b)])
        # Johnston-style tonality alpha = min(1, gm_db_minus_am_db / -60)? Try simple am_db + 10*log10(sfm) (=gm_db) and 0.5*(am+gm)
        aggs["sfm_pen"].append(0.5*(am_db + gm_db))
        aggs["am_minus_6_1m_sfm"].append(am_db - 15.0*(1.0 - sfm))
    print(f"\n=== {cap} ({len(or_vals)} active blks with E_fast > 15 dB) ===")
    for name, vals in aggs.items():
        diffs = [o - v for o, v in zip(or_vals, vals)]
        avg = sum(diffs)/len(diffs)
        rms = math.sqrt(sum((d-avg)**2 for d in diffs)/len(diffs))
        ma  = max(abs(d-avg) for d in diffs)
        print(f"  {name:18s}: offset={avg:+6.2f} dB  RMS={rms:5.2f} dB  max_err={ma:5.2f} dB")
