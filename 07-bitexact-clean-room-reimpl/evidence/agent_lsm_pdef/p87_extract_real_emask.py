import sys, math, struct, plistlib
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
ov_meter = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),
    ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.40), ("LSM", 1058827, 0.75),
    ("LSM", 1058828, 0.0),  ("LSM", 1058829, 35.0), ("LSM", 1058830, 70.0), ("LSM", 1058831, 120.0),
]

def amp_521(y0, i0, i1):
    re = im = 0.0
    M = i1 - i0
    for k in range(M):
        i = i0 + k
        w = 0.5*(1.0 - math.cos(2*math.pi*k/M))
        ph = 2*math.pi*521.0*i/fs
        re += w * y0[i] * math.cos(ph)
        im += w * y0[i] * math.sin(ph)
    return 2.0 * math.hypot(re, im) / (0.5 * M)

amp_per_vl = 0.429961

# Load TweeterResponse from public AID37 tuning plist!
pl = plistlib.load(open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb"))
tr0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
tg0 = pl["ChannelData"][0]["TweeterGain"]
H2_640 = []
for k in range(321):
    f = k * 75.0
    re = sum(tr0[n]*math.cos(2*math.pi*f*n/fs) for n in range(1024))
    im = sum(tr0[n]*math.sin(2*math.pi*f*n/fs) for n in range(1024))
    H2_640.append(re*re + im*im)

# Fast pure-Python DFT only on bins k=40..133 (3000..9975 Hz) for 640-pt Hann-windowed frames!
# Wait: 94 bins * 640 samples per chunk = 60k ops -> for 400 chunks, use Goertzel or precomputed cos/sin?
# Better: precompute 160-pt? No, 256-pt or 640-pt in C? Or just compute on 200 chunks (1.07s) -> 12M ops = 1s in Python?
# Even faster: test on 300 chunks sampled every 4 chunks (every 21.3ms) = 75 frames -> 0.2 seconds in Python!

hann640 = [0.5*(1.0 - math.cos(2.0*math.pi*n/640.0)) for n in range(640)]
w_norm = sum(w*w for w in hann640)  # sum w^2 = 240
# Precompute cos/sin tables for k=40..133
cos_t = {}
sin_t = {}
for k in range(40, 134):
    w = 2.0*math.pi*k/640.0
    cos_t[k] = [hann640[n]*math.cos(w*n) for n in range(640)]
    sin_t[k] = [hann640[n]*math.sin(w*n) for n in range(640)]

p_ref2 = (20e-6)**2

# Zwicker Bark bands inside [3000..10000 Hz]:
# [3000,3150], [3150,3700], [3700,4400], [4400,5300], [5300,6400], [6400,7700], [7700,9500], [9500,10000]
BARK_EDGES = [3000, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 10000]

def analyze_frame(buf640):
    # Compute SPL (dB re 20 uPa) per bin k=40..133 using TweeterResponse |H2_640[k]|^2
    # Parseval: for a sine of RMS=V_rms, |sum w[n] x[n] e^{-jwn}|^2 = (sum w)^2 * V_rms^2 / 2?
    # Wait: for Hann, sum(w) = 320, so |X[k]|^2 = (320^2 / 2) * V_rms^2 = 51200 * V_rms^2.
    # For white noise of total variance sigma^2, E[|X[k]|^2] = sum(w^2) * sigma^2 = 240 * sigma^2.
    # Power in bin k (one-sided V_rms^2) = 2 * |X[k]|^2 / (640 * w_norm) = |X[k]|^2 / 76800!
    scale = (tg0 * tg0) / (320.0 * w_norm * p_ref2)
    p_spl = []
    for k in range(40, 134):
        ct = cos_t[k]; st = sin_t[k]
        re = 0.0; im = 0.0
        for n in range(640):
            x = buf640[n]
            re += x * ct[n]
            im += x * st[n]
        p_spl.append((re*re + im*im) * scale * H2_640[k])
    # Compute candidate instant features:
    # 1) gm_bin: geom mean of all 94 bins + 29.8 dB
    gm_bin = sum(10.0*math.log10(max(p, 1e-12)) for p in p_spl) / len(p_spl) + 29.8
    # 2) am_bin: arith mean of all 94 bins + 29.8 dB
    am_bin = 10.0*math.log10(max(sum(p_spl)/len(p_spl), 1e-12)) + 29.8
    # 3) sfm_db = gm_bin - am_bin (<= 0)
    sfm_db = gm_bin - am_bin
    # 4) bark bands: mean power per bark band
    bark_p = []
    bark_gm = []
    for bi in range(len(BARK_EDGES)-1):
        f0, f1 = BARK_EDGES[bi], BARK_EDGES[bi+1]
        vals = [p_spl[k-40] for k in range(40, 134) if f0 <= k*75.0 < f1]
        if vals:
            bark_p.append(sum(vals)/len(vals))
            bark_gm.append(sum(10.0*math.log10(max(v, 1e-12)) for v in vals)/len(vals))
    bark_gm_mean = sum(bark_gm)/len(bark_gm) + 29.8
    bark_med = sorted(10.0*math.log10(max(v, 1e-12)) for v in bark_p)[len(bark_p)//2] + 29.8
    # 5) tonal-rejected mean: reject bins > median + 10 dB
    dbs = [10.0*math.log10(max(p, 1e-12)) for p in p_spl]
    med_db = sorted(dbs)[len(dbs)//2]
    # Also compute 2*gm - am (i.e. gm + sfm_db!)
    gm_plus_sfm = gm_bin + sfm_db
    return gm_bin, am_bin, sfm_db, bark_med, med_db + 29.8, gm_plus_sfm

for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    n_tot = min(len(in_cf) // 4, 240000)  # up to 5s
    n_tot = (n_tot // 256) * 256
    ch2 = [in_cf[4*i + 2] for i in range(n_tot)]
    # Run Oracle meter on real ch2!
    x = array('f', [0.0]*(4*n_tot))
    for i in range(n_tot):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = ch2[i]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter)[0::4]
    print(f"\n=== {cap} (n={n_tot} = {n_tot/fs:.2f}s) ===")
    print("  blk    t(s) | E_or  | gm_bin  am_bin  sfm_dB  med_db  barkMed  gm+sfm")
    n_blk = n_tot // 256
    # Sample every 16 chunks (~85ms) where either E_or > 5 or ch2 is active!
    for b in range(4, n_blk, 16):
        i0 = b*256
        a = amp_521(y0, i0+64, i0+256)
        e_or = (a / amp_per_vl - 0.05) * 100.0
        if i0 >= 640:
            buf = ch2[i0-640:i0]
        else:
            buf = [0.0]*(640-i0) + ch2[:i0]
        if e_or > 2.0 or max(abs(v) for v in buf) > 1e-3:
            gm, am, sfm, bmed, mdb, gms = analyze_frame(buf)
            print(f"  {b:4d} {i0/fs:6.3f} | {e_or:5.1f} | {gm:6.1f}  {am:6.1f}  {sfm:+6.1f}  {mdb:6.1f}  {bmed:7.1f}  {gms:6.1f}")
