import sys, math, struct, plistlib, random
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

def measure_emask_oracle(ch2_sig, mb_min=3000.0, mb_max=10000.0, ma=0.001, mr=0.001, blks=None):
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
    if blks is None: blks = list(range(6, N//256))
    res = []
    for blk in blks:
        num=den=0.0
        for k in range(200, 255):
            t=blk*256+k; u=amp0*math.sin(2.0*math.pi*450.0*(t-352)/fs); num+=y0[t]*u; den+=u*u
        tb=blk*256; z1=z2=0.0; pk=0.0
        for r in range(0, 448):
            u=amp0*math.sin(2.0*math.pi*450.0*(tb+r-352)/fs) if tb+r>=352 else 0.0
            vv=u*vfs; yy=bv0*vv+z1; z1=-a1*yy+z2; z2=-bv0*vv-a2*yy
            if r>=160 and abs(yy)>pk: pk=abs(yy)
        res.append(((num/den)*pk - 0.05) / 0.01)
    return res

# TEST 1: Pin down EXACT quantile q (0.0 .. 1.0) using 20 equalized 150-Hz bins in [6000..8850 Hz]
# where H_tw0 is smooth! Put M_high bins at 80 dB and (20 - M_high) bins at 50 dB (30 dB gap!!)!
# A pure q-th quantile will jump sharply by +30 dB at M_high = (1 - q) * 20!
N = 4096
p_ref = 20e-6
def h_mag(f):
    re=im=0.0; w=2*math.pi*f/fs
    for n, h in enumerate(ir0): re+=h*math.cos(w*n); im-=h*math.sin(w*n)
    return math.hypot(re, im) * tw_gain

print("=== TEST 1: 20 bins [6000..8850 Hz] (df=150 Hz): M_high bins at 80 dB, (20-M_high) at 50 dB ===")
bins20 = [40 + j for j in range(20)]  # 6000..8850 Hz
for mh in [0, 1, 2, 4, 6, 8, 9, 10, 11, 12, 14, 16, 18, 20]:
    # spread mh bins evenly across the 20 bins
    hi_set = set(bins20[int(i * 20 / mh)] for i in range(mh)) if mh > 0 else set()
    sig = [0.0]*N
    for k in bins20:
        f = k * 150.0
        spl = 80.0 if k in hi_set else 50.0
        amp = (p_ref * 10**(spl/20.0) * math.sqrt(2.0)) / h_mag(f)
        ph = ((k * 2654435761) & 0xFFFF) / 65536.0 * 2.0 * math.pi
        w = 2.0*math.pi*f/fs
        for i in range(N): sig[i] += amp * math.cos(w*i + ph)
    e = measure_emask_oracle(sig, 5950.0, 8900.0, blks=[12])[0]
    print(f"  M_high={mh:2d}/20 ({100*mh/20:4.0f}% high): E_or = {e:6.2f} dB")

# TEST 2: Exact window test on 320-pt DFT!
# Single tone at f = (40 + frac) * 150 Hz (6000 .. 6075 Hz) with MaskBand=[5950..6050] (1 bin k=40!)
print("\n=== TEST 2: 320-pt DFT Window shape (1 bin k=40 = 6000 Hz, tone swept k=40.0..41.5) ===")
for df_bin in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
    f = (40.0 + df_bin) * 150.0
    sig = [0.05 * math.sin(2.0*math.pi*f*i/fs) for i in range(N)]
    e = measure_emask_oracle(sig, 5950.0, 6050.0, blks=[12])[0]
    print(f"  k={40+df_bin:5.2f} ({f:6.1f} Hz): E_or = {e:6.2f} dB")
