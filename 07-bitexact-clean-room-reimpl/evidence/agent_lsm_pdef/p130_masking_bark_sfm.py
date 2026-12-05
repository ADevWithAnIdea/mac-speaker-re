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

# Load TweeterResponse from plist to know |H_tw(f)|!
with open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb") as f:
    pl = plistlib.load(f)
tw_ir = pl["ChannelData"][0]["TweeterResponse"]
tw_gain = pl["ChannelData"][0]["TweeterGain"]
def H_tw_db(freq):
    re = im = 0.0
    w = 2.0*math.pi*freq/fs
    for n, h in enumerate(tw_ir):
        re += h * math.cos(w*n); im -= h * math.sin(w*n)
    return 20.0*math.log10(max(1e-12, math.hypot(re, im) * tw_gain))

def measure_emask(ch2_sig, mb_min=3000.0, mb_max=10000.0, ma=0.001, mr=0.001, maf=1.0, mar=70.0, blks=None):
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
        ("LSM", 1058843 + 2048, maf),    ("LSM", 1058844 + 2048, mar),
    ]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    if blks is None: blks = [N//256 - 2]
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

def make_comb(bins_amps, N=4096):
    s = [0.0]*N
    for k, amp in bins_amps:
        ph = ((k * 2654435761) & 0xFFFF) / 65536.0 * 2.0 * math.pi
        w = 2.0 * math.pi * (k * 75.0) / fs
        for i in range(N): s[i] += amp * math.cos(w * i + ph)
    return s

# TEST A: Sweep 1 single boosted bin (+20 dB) across k = 40..130 (step 6) on flat 94-bin comb!
all_bins = list(range(40, 134))
amp_each = 0.05 * math.sqrt(2.0 / 94.0)
print("=== TEST A: 94-bin flat comb (base=66.98 dB), boost 1 bin k by +20 dB vs |H_tw(k*75)| ===")
for kb in [40, 44, 48, 52, 56, 60, 68, 76, 84, 92, 100, 110, 120, 130]:
    sig = make_comb([(k, amp_each*(10.0 if k==kb else 1.0)) for k in all_bins])
    e = measure_emask(sig, 3000.0, 10000.0)[0]
    print(f"  k={kb:3d} ({kb*75:5d} Hz): E={e:6.2f} dB (delta={e-66.98:+6.2f})  |H_tw|={H_tw_db(kb*75):+6.2f} dB")

# TEST B: Map EXACT critical band edges inside [3000..10000] by sweeping a 1-bin tone at f = 6000 Hz
# while shrinking [MaskBandMin, MaskBandMax] OR zeroing a sliding 4-bin notch!
# Even cleaner: put a flat comb on [3000..10000], set MaskBandMin = 3000, sweep MaskBandMax from 3100 to 10000!
print("\n=== TEST B: Sweep MaskBandMax (MaskBandMin=3000) on flat 94-bin comb (reveals EVERY band edge!) ===")
sig_flat = make_comb([(k, amp_each) for k in all_bins])
for fmax in [3100, 3200, 3400, 3600, 3800, 4000, 4200, 4400, 4600, 4800, 5000, 5200, 5400, 5600, 6000, 6400, 6600, 7000, 7600, 7800, 8500, 9400, 9600, 10000]:
    e = measure_emask(sig_flat, 3000.0, float(fmax))[0]
    print(f"  [3000..{fmax:5d}]: E={e:6.2f} dB")

# TEST C: Step response of flat 94-bin comb!
# Test timing (latency/hop of 640-pt DFT + 1024-tap TweeterResponse) AND the +9.6 dB release plateau!
print("\n=== TEST C1: Sharp burst onset at t_in = 1024 (b4+0) with ma=0.001, mr=0.001 ===")
N2 = 6144
sig_onset = [0.0]*N2
comb_full = make_comb([(k, amp_each) for k in all_bins], N2)
for i in range(1024, 3072): sig_onset[i] = comb_full[i]
es = measure_emask(sig_onset, 3000.0, 10000.0, ma=0.001, mr=0.001, blks=list(range(3, 18)))
for b, v in zip(range(3, 18), es):
    print(f"  b{b:2d} (t={b*256:4d}): E={v:6.2f} dB")

print("\n=== TEST C2: Staircase -60 -> -30 -> -40 -> -20 -> -60 dBFS (steps of 2048 samp = 8 blks, mr=0.005s) ===")
N3 = 10240
comb3 = make_comb([(k, amp_each) for k in all_bins], N3)  # amp_each gives 0.05 RMS = -26 dBFS
# scale relative to comb3: 0 dB = comb3 (~67 dB SPL), -30 dB = 0.0316x (~37 dB), -10 dB = 0.316x (~57 dB), +10 dB = 3.16x (~77 dB)
sig_st = [0.0]*N3
for i in range(N3):
    blk = i // 256
    if blk < 8:    sc = 0.03162  # ~37 dB
    elif blk < 16: sc = 1.0      # ~67 dB
    elif blk < 24: sc = 0.3162   # ~57 dB (-10 dB step down)
    elif blk < 32: sc = 3.162    # ~77 dB (+20 dB step up)
    else:          sc = 0.03162  # ~37 dB (-40 dB step down)
    sig_st[i] = sc * comb3[i]
es_st = measure_emask(sig_st, 3000.0, 10000.0, ma=0.001, mr=0.005, blks=list(range(4, 40)))
for b, v in zip(range(4, 40), es_st):
    print(f"  b{b:2d}: E={v:6.2f} dB", end="\n" if (b-3)%4==0 else "  ")
print()
