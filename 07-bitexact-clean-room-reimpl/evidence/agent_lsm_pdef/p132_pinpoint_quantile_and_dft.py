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

# Load float32 TweeterResponse
with open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb") as fp:
    pl = plistlib.load(fp)
raw = pl["ChannelData"][0]["TweeterResponse"]
tw_ir = struct.unpack(f"<{len(raw)//4}f", raw)
tw_gain = pl["ChannelData"][0]["TweeterGain"]
def H_tw_mag(freq):
    re = im = 0.0; w = 2.0*math.pi*freq/fs
    for n, h in enumerate(tw_ir):
        re += h*math.cos(w*n); im -= h*math.sin(w*n)
    return math.hypot(re, im) * tw_gain

def measure_emask(ch2_sig, mb_min, mb_max, blks=[12]):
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
        ("LSM", 1058823 + 2048, 0.001),  ("LSM", 1058824 + 2048, 0.001),
        ("LSM", 1058843 + 2048, 1.0),    ("LSM", 1058844 + 2048, 70.0),
    ]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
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

# TEST 1: Put 10 pre-equalized tones at k = 20..29 of 320-pt DFT (3000, 3150, ..., 4350 Hz)
# with acoustic SPL = 50, 52, 54, 56, 58, 60, 62, 64, 66, 68 dB SPL (exact 2 dB staircase!!)!
# Pre-divide by H_tw_mag(f) so each tone produces EXACT known Pa RMS at the tweeter output!
N = 4096
print("=== TEST 1: 10 equalized tones at 3000..4350 Hz (150 Hz steps) with exact 2 dB SPL staircase ===")
p_ref = 20e-6
sig10 = [0.0]*N
target_spls = [50.0 + 2.0*j for j in range(10)]
for j in range(10):
    f = (20 + j) * 150.0
    pa_rms = p_ref * (10.0 ** (target_spls[j] / 20.0))
    amp = (pa_rms * math.sqrt(2.0)) / H_tw_mag(f)
    ph = (j * 1.2345)
    w = 2.0*math.pi*f/fs
    for i in range(N): sig10[i] += amp * math.cos(w*i + ph)

# Sweep M = 1..10 by moving MaskBandMax from 3050 to 4400 in steps of 150 Hz!
for j in range(10):
    fmax = 3050.0 + j * 150.0
    e = measure_emask(sig10, 2950.0, fmax, blks=[12, 13])
    print(f"  M={j+1:2d} (bins 50..{50+2*j:2d} dB, [2950..{fmax:4.0f}]): E = {e[0]:6.2f}, {e[1]:6.2f} dB")

# TEST 2: Same 10 tones, now REVERSE order (68, 66, ..., 50 dB) AND SHUFFLED order!
sig10_rev = [0.0]*N
for j in range(10):
    f = (20 + j) * 150.0
    pa_rms = p_ref * (10.0 ** (target_spls[9 - j] / 20.0))
    amp = (pa_rms * math.sqrt(2.0)) / H_tw_mag(f)
    ph = (j * 1.2345)
    w = 2.0*math.pi*f/fs
    for i in range(N): sig10_rev[i] += amp * math.cos(w*i + ph)
print("\n=== TEST 2: Reversed 2 dB staircase (68..50 dB) ===")
for j in range(10):
    fmax = 3050.0 + j * 150.0
    e = measure_emask(sig10_rev, 2950.0, fmax, blks=[12, 13])
    print(f"  M={j+1:2d} (bins 68..{68-2*j:2d} dB, [2950..{fmax:4.0f}]): E = {e[0]:6.2f}, {e[1]:6.2f} dB")

# TEST 3: Single equalized 50.0 dB SPL tone at 3000 Hz, 4500 Hz, 6000 Hz, 9000 Hz inside 1-bin band!
# Reveals exact dB offset between physical Pa SPL and Oracle E_mask!
print("\n=== TEST 3: Single 60.0 dB SPL tone inside 1-bin band (reveals exact dB calibration!) ===")
for f in [3000.0, 4500.0, 6000.0, 7500.0, 9000.0]:
    pa_rms = p_ref * (10.0 ** (60.0 / 20.0))
    amp = (pa_rms * math.sqrt(2.0)) / H_tw_mag(f)
    sig1 = [amp * math.sin(2.0*math.pi*f*i/fs) for i in range(N)]
    e = measure_emask(sig1, f - 50.0, f + 50.0, blks=[12])[0]
    print(f"  f={f:6.1f} Hz (60.00 dB SPL, |H_tw|={20*math.log10(H_tw_mag(f)):+6.2f} dB): E_mask = {e:6.2f} dB (offset = {e-60.0:+6.2f} dB)")
