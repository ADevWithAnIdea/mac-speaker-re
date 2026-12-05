import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms_m = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
# Compute steady-state |H_v(521 Hz)|
g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0
# |H_v(e^{jw})| at 521 Hz
w521 = 2.0*math.pi*521.0/fs
z1 = complex(math.cos(-w521), math.sin(-w521))
z2 = z1*z1
Hv521 = abs((bv0*(1.0 - z2)) / (1.0 + a1*z1 + a2*z2))

# Build linear E_mask meter on ch0 using steady 450 Hz (pure Band 1, zero 2-band ripple!)
w450 = 2.0*math.pi*450.0/fs
z1_4 = complex(math.cos(-w450), math.sin(-w450))
Hv450 = abs((bv0*(1.0 - z1_4*z1_4)) / (1.0 + a1*z1_4 + a2*z1_4*z1_4))

# Calibrate exact V_lim -> E_mask linear map:
# ME0=0, ME1=20, ME2=40, ME3=60, VL0=0.05, VL1=0.15, VL2=0.25 -> V_lim = 0.05 + 0.005 * E_mask (for E in [0..40])
# Even wider range: ME0=0, ME1=50, ME2=100, ME3=120, VL0=0.05, VL1=0.55, VL2=1.05 -> V_lim = 0.05 + 0.01 * E_mask for E in [0..100]!
def measure_emask(ch2_sig, mb_min=3000.0, mb_max=10000.0, ma=0.001, mr=0.001, maf=1.0, mar=70.0, blks=None):
    N = len(ch2_sig)
    # Drive ch0 with pure Band-1 450 Hz @ 0.8 FS (peak v = 0.8 * vfs * Hv450 ≈ 1.25 m/s >> 1.05 m/s!)
    amp0 = 0.8
    x4 = array('f', [0.0]*(4*N))
    for i in range(N):
        x4[4*i] = amp0 * math.sin(2.0*math.pi*450.0*i/fs)
        x4[4*i + 2] = ch2_sig[i]
    ov = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048577, 1.0),  # FastRel = 1ms so meter tracks every chunk instantly!
        ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
        # ch0 masking curve (hi=1034 -> pids 1058825..1058831)
        ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.55), ("LSM", 1058827, 1.05),
        ("LSM", 1058828, 0.0),  ("LSM", 1058829, 50.0), ("LSM", 1058830, 100.0), ("LSM", 1058831, 120.0),
        # ch2 masking detector params (hi=1036 -> pids 1060869..1060892; let's check ch2 pids!)
    ]
    # Note: ch2 pids = ch0 pid + 2*1024 = ch0 pid + 2048!
    ov += [
        ("LSM", 1058821 + 2048, mb_min), ("LSM", 1058822 + 2048, mb_max),
        ("LSM", 1058823 + 2048, ma),     ("LSM", 1058824 + 2048, mr),
        ("LSM", 1058843 + 2048, maf),    ("LSM", 1058844 + 2048, mar),
    ]
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    # Also run ch2=0 to get exact baseline g0 (at V_lim = 0.05)!
    if blks is None: blks = [N//256 - 2]
    # For each blk, exact peak v_unlim on [160..447] (ps=0, P=160, we=448):
    res = []
    for blk in blks:
        num = den = 0.0
        for k in range(200, 255):
            t = blk*256 + k
            u = amp0 * math.sin(2.0*math.pi*450.0*(t - 352)/fs)
            num += y0[t]*u; den += u*u
        g_meas = num / den
        # exact peak of zero-init H_v on [160..447]
        tb = blk*256; z1=z2=0.0; pk=0.0
        for r in range(0, 448):
            u = amp0 * math.sin(2.0*math.pi*450.0*(tb + r - 352)/fs) if (tb + r >= 352) else 0.0
            vv = u * vfs
            yy = bv0*vv + z1; z1 = -a1*yy + z2; z2 = -bv0*vv - a2*yy
            if r >= 160 and abs(yy) > pk: pk = abs(yy)
        # g_meas ≈ 0.99 * v_lim / pk (when attacking) or 1.00 * v_lim / pk (when releasing)
        # Use 0.995 avg or measure with ch2=0 baseline! Let's compute raw v_lim = g_meas * pk!
        v_lim_est = g_meas * pk
        e_db = (v_lim_est - 0.05) / 0.01
        res.append(e_db)
    return res

# Sanity check baseline ch2=0 and flat 94-bin comb!
N = 4096
print("Baseline ch2=0 (should be ~0.0 dB):", [round(v, 3) for v in measure_emask([0.0]*N, blks=[10, 11, 12, 13])])

# Helper: build multi-tone comb on exact 75 Hz bins (df = 48000/640 = 75.0 Hz)
def make_comb(bins_amps, N=4096):
    # random deterministic phases so peak factor is low
    s = [0.0]*N
    for k, amp in bins_amps:
        ph = ((k * 2654435761) & 0xFFFF) / 65536.0 * 2.0 * math.pi
        w = 2.0 * math.pi * (k * 75.0) / fs
        for i in range(N):
            s[i] += amp * math.cos(w * i + ph)
    return s

# TEST 1: Window shape test! Single tone at k = 67.0, 67.25, 67.50 (5025..5062.5 Hz) inside [3000..10000] AND inside narrow [4950..5100]!
print("\n=== TEST 1: Fractional-bin single tone sweep (k=67.0..67.5) ===")
for k_frac in [67.0, 67.125, 67.25, 67.375, 67.5]:
    sig = [0.2 * math.sin(2.0*math.pi*(k_frac*75.0)*i/fs) for i in range(N)]
    e_wide = measure_emask(sig, 3000.0, 10000.0, blks=[12, 13])
    e_narr = measure_emask(sig, 4950.0, 5100.0, blks=[12, 13])
    print(f"  k={k_frac:6.3f} ({k_frac*75:6.1f} Hz): E_wide={e_wide[0]:6.2f},{e_wide[1]:6.2f}  E_narrow[4950..5100]={e_narr[0]:6.2f},{e_narr[1]:6.2f}")

# TEST 2: 94-bin comb (k=40..133, [3000..9975 Hz]) — ZEROING M bins vs BOOSTING M bins!
# Total RMS = 0.05 -> each bin amp = 0.05 * sqrt(2/94)
amp_each = 0.05 * math.sqrt(2.0 / 94.0)
all_bins = list(range(40, 134))
print("\n=== TEST 2A: 94-bin flat comb (k=40..133), ZEROING M bins (evenly spaced vs contiguous at 5kHz) ===")
for M in [0, 1, 2, 4, 8, 16, 32, 47, 64, 80, 90, 93]:
    # Evenly spaced zeroing
    z_even = set(all_bins[int(i * 94 / M)] for i in range(M)) if M > 0 else set()
    sig_e = make_comb([(k, amp_each) for k in all_bins if k not in z_even])
    ee = measure_emask(sig_e, 3000.0, 10000.0, blks=[13])[0]
    # Contiguous zeroing starting at k=60 (4500 Hz)
    z_cont = set(range(60, 60 + M))
    sig_c = make_comb([(k, amp_each) for k in all_bins if k not in z_cont])
    ec = measure_emask(sig_c, 3000.0, 10000.0, blks=[13])[0]
    print(f"  M_zero={M:2d}/94: E_even={ee:6.2f} dB   E_contig={ec:6.2f} dB")

print("\n=== TEST 2B: 94-bin flat comb, BOOSTING M bins by +20 dB (10x amp) ===")
for M in [0, 1, 2, 4, 8, 16, 32, 47, 64, 94]:
    b_even = set(all_bins[int(i * 94 / M)] for i in range(M)) if M > 0 else set()
    sig_e = make_comb([(k, amp_each*(10.0 if k in b_even else 1.0)) for k in all_bins])
    ee = measure_emask(sig_e, 3000.0, 10000.0, blks=[13])[0]
    b_cont = set(range(60, 60 + M))
    sig_c = make_comb([(k, amp_each*(10.0 if k in b_cont else 1.0)) for k in all_bins])
    ec = measure_emask(sig_c, 3000.0, 10000.0, blks=[13])[0]
    print(f"  M_boost={M:2d}/94 (+20dB): E_even={ee:6.2f} dB   E_contig={ec:6.2f} dB")
