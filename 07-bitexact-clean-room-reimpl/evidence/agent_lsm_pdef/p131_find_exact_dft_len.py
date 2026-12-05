import sys, math, plistlib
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

# 1. Inspect TweeterResponse IR peak location!
with open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb") as f:
    pl = plistlib.load(f)
tw_ir = pl["ChannelData"][0]["TweeterResponse"]
pk_i = max(range(len(tw_ir)), key=lambda i: abs(tw_ir[i]))
print(f"TweeterResponse len={len(tw_ir)}, peak at idx={pk_i}, val={tw_ir[pk_i]:.6f}, energy<256={sum(x*x for x in tw_ir[:256])/sum(x*x for x in tw_ir):.4f}, energy<512={sum(x*x for x in tw_ir[:512])/sum(x*x for x in tw_ir):.4f}")

def measure_emask(ch2_sig, mb_min=3000.0, mb_max=10000.0, ma=0.001, mr=0.001, blks=None):
    N = len(ch2_sig)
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
        ("LSM", 1058821 + 2048, mb_min), ("LSM", 1058822 + 2048, mb_max),
        ("LSM", 1058823 + 2048, ma),     ("LSM", 1058824 + 2048, mr),
        ("LSM", 1058843 + 2048, 1.0),    ("LSM", 1058844 + 2048, 70.0),
    ]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    if blks is None: blks = list(range(8, 16))
    res = []
    for blk in blks:
        num = den = 0.0
        for k in range(200, 255):
            t = blk*256 + k
            u = amp0 * math.sin(2.0*math.pi*450.0*(t - 352)/fs)
            num += y0[t]*u; den += u*u
        g_meas = num / den
        tb = blk*256; z1=z2=0.0; pk=0.0
        for r in range(0, 448):
            u = amp0 * math.sin(2.0*math.pi*450.0*(tb + r - 352)/fs) if (tb + r >= 352) else 0.0
            vv = u * vfs
            yy = bv0*vv + z1; z1 = -a1*yy + z2; z2 = -bv0*vv - a2*yy
            if r >= 160 and abs(yy) > pk: pk = abs(yy)
        res.append((g_meas * pk - 0.05) / 0.01)
    return res

# 2. Test comb with bin spacing df = 48000 / L for L = 128, 256, 320, 512, 640, 1024!
# Use ZERO phase (all cos(2*pi*k*i/L)) so time-domain peakiness is MAXIMUM!
# If the DFT length is EXACTLY L (with Rect window), |X[k]| is 100% constant across ALL shifts!
N = 4096
print("\n=== ZERO-PHASE comb at df = 48000/L across b8..b15 (tests exact DFT length L!) ===")
for L in [128, 256, 320, 512, 640, 1024]:
    klo = int(math.ceil(3000.0 * L / fs))
    khi = int(math.floor(10000.0 * L / fs))
    n_k = khi - klo + 1
    amp = 0.05 * math.sqrt(2.0 / n_k)
    sig = [0.0]*N
    for k in range(klo, khi + 1):
        w = 2.0 * math.pi * k / L
        for i in range(N): sig[i] += amp * math.cos(w * i)
    es = measure_emask(sig, 3000.0, 10000.0, blks=list(range(8, 16)))
    spread = max(es) - min(es)
    print(f"  L={L:4d} (df={fs/L:6.2f} Hz, {n_k:3d} bins): spread={spread:5.2f} dB  vals=" + " ".join(f"{v:5.2f}" for v in es))

# 3. ALSO test a SINGLE tone at 5000 Hz, sweeping MaskBandMax in 5 Hz steps around 5000..5500 Hz!
print("\n=== Single tone at 5000 Hz: sweep MaskBandMax around 5000..5400 Hz (reveals exact bin width!) ===")
sig5k = [0.2 * math.sin(2.0*math.pi*5000.0*i/fs) for i in range(N)]
for fmax in [4900, 4950, 5000, 5050, 5100, 5150, 5200, 5300, 5400, 5500]:
    e = measure_emask(sig5k, 4800.0, float(fmax), blks=[12])[0]
    print(f"  [4800..{fmax:4d}]: E={e:6.2f} dB")
