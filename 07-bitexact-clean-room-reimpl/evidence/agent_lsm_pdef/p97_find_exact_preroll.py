import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
]

# Get Ch0 TS params from bank 12 (12288)
rdc = params[12289]["val"]
bl  = params[12292]["val"]
mms = params[12293]["val"] * 1e-3
rms = params[12294]["val"]
kms = params[12295]["val"]
vfs = params[1058816]["val"]
vlim0 = params[1058825]["val"]

# Bilinear H_v(z)
g0 = bl / (rdc * mms)
d1 = (rms + bl*bl/rdc) / mms
w0_sq = kms / mms
K = 2.0 * fs
a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0
a2 = (K*K - d1*K + w0_sq)/a0
bv0 = (g0 * K) / a0

# Measure Oracle exact peak g_or on blk 16, 17, 18, 19, 20 for 6 exact-bin single tones (no crossover leakage!)
# Remember: with exact single-bin tone and x_norm >> 1, g_wf[b] = vlim0 / max_{i in chunk} |v_b[i]|!
# Wait: on steady sine, does g_or oscillate slightly from chunk to chunk because phase at chunk start varies?!
# YES!! Printing g_or on blk 16, 17, 18, 19, 20 for 150, 450, 600, 900, 1950, 4000 Hz will IMMEDIATELY
# reveal the EXACT phase/sample-count of the zero-init pre-roll!!
N = 8192
test_cases = [(150.0, 1.5), (450.0, 0.5), (600.0, 0.5), (900.0, 0.8), (1950.0, 1.5), (4000.0, 2.5)]
or_data = {}
for freq, amp in test_cases:
    x = array('f', [0.0]*(4*N))
    for i in range(512, N):
        env = min(1.0, (i - 512) / 500.0)
        x[4*i] = env * amp * math.sin(2*math.pi*freq*(i - 512)/fs)
    yo = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v)[0::4]
    yu = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
    # Read exact g_or at k=160..255 of blocks 16..22 (where g_or is flat or gently releasing!)
    gs = []
    for blk in range(16, 23):
        i0 = blk*256
        pk = max(range(i0+160, i0+256), key=lambda i: abs(yu[i]))
        gs.append(yo[pk] / yu[pk])
    or_data[freq] = (amp, gs, x)
    print(f"f={freq:6.1f} Hz g_or[b16..22]: " + " ".join(f"{g:.6f}" for g in gs))

# Now test candidate pre-roll lengths `pre` (from 0 to 256!) AND candidate window offsets!
# For a pure exact-bin tone (started at i=512, steady by blk 16 = i=4096):
# u_band[b] in chunk `blk` (centered at blk*256 - 160 .. blk*256 + 255 - 160) is:
#   u_band[blk*256 + k] = amp * sin(2*pi*freq*(blk*256 + k - 160 - 512)/fs)
# Wait: with zero-init H_v starting `pre` samples before `blk*256 + off`, what is max_{k=0..255} |v[k]|?
# Then g_wf(blk) = vlim0 / max_v, and g_applied(blk) = 0.99 * g_wf(blk) (when attacking)!
# Actually, let's simulate the exact 2-chunk 0.99 / release state machine over blk 14..22 for each `pre`!
def sim_for_pre(pre, start_shift=0, zero_before_win=True, use_window_end=256):
    # Compute total relative error across all 6 freqs * blocks 18..22
    err_sum = 0.0
    for freq, (amp, gs_or, _) in or_data.items():
        g_cur = 1.0
        g_prev = 1.0
        # FastReleaseTime = 200ms (except Band 0 = 150 Hz has LowBandReleaseTime = 100ms!)
        rel_ms = 100.0 if freq <= 150.0 else 200.0
        alpha = math.exp(-math.log(100.0) / (rel_ms * 1e-3 * fs))
        for blk in range(10, 23):
            # u_band[i] for steady sine: phase index = blk*256 + i - 160 - 512
            # Wait: at blk*256 + i, center is blk*256 + i - 160!
            z1 = 0.0; z2 = 0.0
            t0 = blk*256 - 160 - 512 + start_shift
            # pre-roll from -pre to -1
            for k in range(-pre, 0):
                vv = amp * math.sin(2*math.pi*freq*(t0 + k)/fs) * vfs
                y = bv0 * vv + z1
                z1 = -a1 * y + z2
                z2 = -bv0 * vv - a2 * y
            vmax = 0.0
            for k in range(0, use_window_end):
                vv = amp * math.sin(2*math.pi*freq*(t0 + k)/fs) * vfs
                y = bv0 * vv + z1
                z1 = -a1 * y + z2
                z2 = -bv0 * vv - a2 * y
                if abs(y) > vmax: vmax = abs(y)
            g_wf = vlim0 / vmax
            # 2-chunk schedule:
            gf = min(g_wf, g_prev)
            if g_wf < g_cur - 1e-9:
                g_cur = 0.99 * g_wf
            else:
                # 256 samples of release toward gf (we sample near end of chunk ~k=210)
                g_cur = gf - (alpha**256) * (gf - g_cur)
            g_prev = g_wf
            if blk >= 18:
                go = gs_or[blk - 16]
                err_sum += ((g_cur - go) / go)**2
    return math.sqrt(err_sum / (len(or_data) * 5))

print("\n=== Sweeping pre = 0..256 (start_shift=0) ===")
results = []
for pre in range(0, 257):
    e = sim_for_pre(pre, 0)
    results.append((e, pre))
results.sort()
print("Top 10 pre values:")
for e, pre in results[:10]:
    print(f"  pre={pre:3d}: rel_RMSE = {e:.6f} ({-20*math.log10(max(e,1e-12)):.2f} dB)")

print("\n=== Also sweep (pre, start_shift) around best and around 0, 160, 192, 256, 320 ===")
best2 = []
for sh in [-64, -32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32, 64]:
    for pre in [0, 32, 64, 96, 128, 159, 160, 161, 192, 224, 256, 320]:
        e = sim_for_pre(pre, sh)
        best2.append((e, pre, sh))
best2.sort()
for e, pre, sh in best2[:12]:
    print(f"  pre={pre:3d} sh={sh:+3d}: rel_RMSE = {e:.6f} ({-20*math.log10(max(e,1e-12)):.2f} dB)")
