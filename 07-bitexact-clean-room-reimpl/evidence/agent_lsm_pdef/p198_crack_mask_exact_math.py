import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
P0 = 1034 * 1024
P2 = 1036 * 1024
HV600 = 1.863108
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cc0 = st0.cfg_c.ch[0]
cc2 = st0.cfg_c.ch[2]

def invert_vlim(vlim):
    vl = [cc0.velocity_limit[i] for i in range(3)]
    me = [cc0.mask_energy[i] for i in range(4)]
    if vlim <= vl[0] + 5e-4: return -99.0
    if vlim <= vl[1]:
        return me[0] + (vlim - vl[0]) / (vl[1] - vl[0]) * (me[1] - me[0])
    elif vlim <= vl[2]:
        return me[1] + (vlim - vl[1]) / (vl[2] - vl[1]) * (me[2] - me[1])
    elif vlim < 0.78:
        return me[2] + (vlim - vl[2]) / (2.0 - vl[2]) * (me[3] - me[2])
    else:
        return 999.0

def run_probe(x2, extra=None, amp0=0.40):
    N = len(x2)
    x0 = [amp0 * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x0), z, array.array("f", x2), z])
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
           ("LSM", P0+22, 30.0), ("LSM", 1048577, 10.0)]
    if extra: ovs.extend(extra)
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    return yo, yu

def vlim_at(y, yu, b, amp0=0.40):
    s0 = b * 256 + 160
    ru = math.sqrt(sum(yu[i]**2 for i in range(s0, s0+96)))
    ry = math.sqrt(sum(y[i]**2 for i in range(s0, s0+96)))
    return (ry / (ru + 1e-12)) * amp0 * HV600 / 0.94658

rng = random.Random(77)

# Check TweeterResponse IR peak index!
tw_ir = [cc2.tweeter_resp[i] for i in range(1024)]
pk_tw = max(range(1024), key=lambda i: abs(tw_ir[i]))
print(f"TweeterResponse IR: peak at sample {pk_tw} (val={tw_ir[pk_tw]:.5f}), sum_sq={sum(v*v for v in tw_ir):.6f}")

print("\n=== TEST 1: Band-fill fraction sweep inside ch2 [3000..10000 Hz]! ===")
# Generate white noise, FFT-filter to [3000 .. 3000 + frac*7000] Hz, keep CONSTANT PSD (-50 dBFS/Hz-equiv)!
# Use simple dense sum of 280 random-phase cosines spaced by 25 Hz across [3000..10000] (period=1920, non-periodic-looking!)
N1 = 64 * 256
# Better: pre-generate 280 cosines across [3000..10000] at 25 Hz spacing
freqs_all = [3000.0 + i * 25.0 for i in range(281)]
phs_all = [rng.uniform(0, 2*math.pi) for _ in range(281)]
# Scale so full 281 tones has same PSD as WN@-50dBFS:
# Full-band WN@-50dBFS has RMS=10^(-50/20)=0.003162 over 24kHz -> in 7kHz band RMS = 0.003162*sqrt(7/24) = 0.001708
# Per tone amp = 0.001708 * sqrt(2 / 281) = 0.0001441 (constant PSD!)
a_tone = 0.0001441 * 2.0 # ~ -44 dBFS equivalent so comfortably in middle of curve!
for frac in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
    n_use = int(round(frac * 281))
    # Also test centered vs low-edge vs high-edge? Start with [3000 .. 3000 + frac*7000]
    x2 = [0.0] * N1
    for j in range(n_use):
        w = 2*math.pi*freqs_all[j]/SR
        ph = phs_all[j]
        for n in range(N1): x2[n] += a_tone * math.sin(w*n + ph)
    yo, yu = run_probe(x2)
    vl = sum(vlim_at(yo, yu, b) for b in range(48, 60)) / 12.0
    print(f"  fill={int(frac*100):3d}% [3000..{3000+frac*7000:5.0f}Hz]: vlim_O={vl:.5f}  Em_O={invert_vlim(vl):6.2f} dB")

print("\n=== TEST 2: Exact Step ON (-50 dBFS at b=16) & Step OFF (at b=64), NEVER saturates! ===")
N2 = 128 * 256
wn2 = [rng.gauss(0.0, 1.0) for _ in range(N2)]
for db in (-50.0, -30.0, -10.0):
    sc = 10.0 ** (db / 20.0)
    x2 = [wn2[n] * sc if (16*256 <= n < 64*256) else 0.0 for n in range(N2)]
    yo, yu = run_probe(x2)
    print(f"\n--- Step 0 -> {db:.0f} dBFS (b=16..63) -> 0 (b=64..127) ---")
    # Print onset b=16..34
    on_str = " ".join(f"b{b}:{invert_vlim(vlim_at(yo,yu,b)):.1f}" for b in range(16, 32))
    print(f"  ONSET : {on_str}")
    if db == -50.0:
        for b in range(16, 40):
            vl = vlim_at(yo, yu, b)
            print(f"    b={b:2d}: vlim={vl:.5f}  Em={invert_vlim(vl):6.2f} dB")
        print("  OFFSET (b=62..96):")
        for b in range(62, 96):
            vl = vlim_at(yo, yu, b)
            em = invert_vlim(vl)
            print(f"    b={b:2d}: vlim={vl:.5f}  Em={em:6.2f} dB")
            if b > 68 and em < -50: break

print("\n=== TEST 3: Exact HYSTERESIS test: WN steps -50 -> -52 -> -54 -> -56 -> -58 -> -60 -> -50 dBFS! ===")
# Each plateau = 32 blocks (8192 samples = 0.17s)
levels = [-50.0, -52.0, -54.0, -56.0, -58.0, -60.0, -58.0, -56.0, -54.0, -52.0, -50.0]
N3 = len(levels) * 32 * 256
wn3 = [rng.gauss(0.0, 1.0) for _ in range(N3)]
x2_h = [0.0] * N3
for idx, db in enumerate(levels):
    sc = 10.0 ** (db / 20.0)
    s0 = idx * 32 * 256
    for i in range(32 * 256):
        x2_h[s0 + i] = wn3[s0 + i] * sc
yo, yu = run_probe(x2_h)
for idx, db in enumerate(levels):
    b_start = idx * 32 + 20
    vl = sum(vlim_at(yo, yu, b) for b in range(b_start, b_start + 10)) / 10.0
    print(f"  step {idx:2d} (WN={db:5.1f} dBFS): vlim_O={vl:.5f}  Em_O={invert_vlim(vl):6.2f} dB  (Em - dBFS = {invert_vlim(vl)-db:6.2f})")
