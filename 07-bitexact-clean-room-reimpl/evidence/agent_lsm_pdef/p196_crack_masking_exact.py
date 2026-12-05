import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)

for c in (0, 2):
    cc = st0.cfg_c.ch[c]
    print(f"ch{c}: bw={cc.bandwidth} sys={cc.system_number} MaskBand=[{cc.mask_band_min:.0f}, {cc.mask_band_max:.0f}] "
          f"MaskAtk={cc.mask_attack_s:.4f}s MaskAtkFast={cc.mask_attack_fast_ms:.2f}ms MaskAtkRng={cc.mask_attack_range_db:.1f}dB "
          f"MaskRel={cc.mask_release_s:.4f}s")
    print(f"     VelLim={[round(cc.velocity_limit[i],5) for i in range(3)]} MaskE={[round(cc.mask_energy[i],3) for i in range(4)]} "
          f"tw_gain={cc.tweeter_gain:.4f} has_tw_resp={cc.has_tweeter_resp}")

# Helper: drive ch0 with smooth 600Hz sine (pure Band 2! 113dB exact single-band!),
# with MaxVelAtten=30dB so g0 directly reads out v_lim_oracle(b) to 5 digits!
# Wait: on 600Hz@amp, steady g = 0.94658 * v_lim / (amp * 1.863108)!
# So v_lim_oracle = g * amp * 1.863108 / 0.94658!
P0 = 1034 * 1024
P2 = 1036 * 1024
HV600 = 1.863108

def invert_vlim_to_emask(vlim, cc):
    # Piecewise linear interpolation in MaskEnergy0..3 -> VelocityLimit0..2
    # Wait: let's check how eval_masked_vlim maps MaskE[0..3] to VelLim[0..2]!
    vl = [cc.velocity_limit[i] for i in range(3)]
    me = [cc.mask_energy[i] for i in range(4)]
    if vlim <= vl[0] + 1e-6: return -99.0
    if vlim >= vl[2] - 1e-6: return 999.0
    if vlim <= vl[1]:
        t = (vlim - vl[0]) / (vl[1] - vl[0])
        return me[0] + t * (me[1] - me[0])
    else:
        t = (vlim - vl[1]) / (vl[2] - vl[1])
        return me[2] + t * (me[3] - me[2])

def run_mask_probe(x2, extra=None, amp0=0.40):
    N = len(x2)
    x0 = [amp0 * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x0), z, array.array("f", x2), z])
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
           ("LSM", P0+22, 30.0), ("LSM", 1048577, 10.0)]  # FastRelease=10ms so g tracks v_lim within 1-2 blocks!
    if extra: ovs.extend(extra)
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ovs)
    yp = oracle.deinterleave(st.process_interleaved(inp, 4, 256), 4)[0]
    return yo, yp, yu

def measure_block_vlim(y, yu, b, amp0=0.40):
    s0 = b * 256 + 160 # hold region!
    ru = math.sqrt(sum(yu[i]**2 for i in range(s0, s0+96)))
    ry = math.sqrt(sum(y[i]**2 for i in range(s0, s0+96)))
    g = ry / (ru + 1e-12)
    return g * amp0 * HV600 / 0.94658

print("\n=== TEST 1: Multi-tone bin-count test inside [MaskBandMin..MaskBandMax] on ch2! ===")
# Check ch0's actual MaskBandMin..Max and test N_tones = 1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64 tones
# spaced across [ch0.mask_band_min .. ch0.mask_band_max] with FIXED total RMS = 0.05!
cc0 = st0.cfg_c.ch[0]
cc2 = st0.cfg_c.ch[2]
f_lo = cc0.mask_band_min
f_hi = cc0.mask_band_max
print(f"Using ch0 MaskBand=[{f_lo:.0f}, {f_hi:.0f}] Hz (ch2 MaskBand=[{cc2.mask_band_min:.0f}, {cc2.mask_band_max:.0f}] Hz)")
# Note: 640-pt DFT df=75Hz -> bins in [f_lo..f_hi]
k_lo = int(round(f_lo / 75.0)); k_hi = int(round(f_hi / 75.0))
n_bins = k_hi - k_lo + 1
print(f"640-pt bins k={k_lo}..{k_hi} ({n_bins} bins)")
N = 64 * 256  # 16384 samples = 0.34s
rng = random.Random(42)
for n_tones in (1, 2, 4, 8, 12, 16, 20, 24, 30, 36, 48, n_bins):
    # Pick n_tones evenly across k_lo..k_hi, each with amp = 0.03 / sqrt(n_tones) (constant total power!)
    # AND ALSO test constant per-tone amp = 0.01!
    ks_sel = [k_lo + int(round(i * (n_bins - 1) / max(n_tones - 1, 1))) for i in range(n_tones)]
    phs = [rng.uniform(0, 2*math.pi) for _ in range(n_tones)]
    a_each = 0.01  # CONSTANT per-tone amplitude -> checks pure order statistic!
    x2 = [0.0] * N
    for idx_t, k in enumerate(ks_sel):
        w = 2*math.pi*(k*75.0)/SR
        ph = phs[idx_t]
        for n in range(N):
            x2[n] += a_each * math.sin(w * n + ph)
    yo, yp, yu = run_mask_probe(x2)
    vl_o = measure_block_vlim(yo, yu, 55)
    vl_p = measure_block_vlim(yp, yu, 55)
    print(f"  n_tones={n_tones:2d}/{n_bins} (const amp=0.01): vlim_O={vl_o:.5f} (Em={invert_vlim_to_emask(vl_o, cc0):5.1f}dB) | vlim_P={vl_p:.5f} (Em={invert_vlim_to_emask(vl_p, cc0):5.1f}dB)")

print("\n=== TEST 2: WN amplitude sweep (-70 .. -10 dBFS, steady) ===")
wn_base = [rng.gauss(0.0, 1.0) for _ in range(N)]
for db in (-70, -60, -55, -50, -45, -42, -38, -35, -30, -25, -20, -15, -10):
    sc = 10.0 ** (db / 20.0)
    x2 = [w * sc for w in wn_base]
    yo, yp, yu = run_mask_probe(x2)
    vl_o = sum(measure_block_vlim(yo, yu, b) for b in range(48, 60)) / 12.0
    vl_p = sum(measure_block_vlim(yp, yu, b) for b in range(48, 60)) / 12.0
    print(f"  WN@{db:3d}dBFS: vlim_O={vl_o:.5f} (Em_O={invert_vlim_to_emask(vl_o, cc0):5.2f}dB) | vlim_P={vl_p:.5f} (Em_P={invert_vlim_to_emask(vl_p, cc0):5.2f}dB)")

print("\n=== TEST 3: Step-up & Step-down WN (-80 -> -30 -> -80 dBFS) block-by-block! ===")
N3 = 128 * 256
wn3 = [rng.gauss(0.0, 1.0) for _ in range(N3)]
sc_hi = 10.0 ** (-30.0 / 20.0)
x2_step = [wn3[n] * sc_hi if (16*256 <= n < 64*256) else 0.0 for n in range(N3)]
yo, yp, yu = run_mask_probe(x2_step)
print("Step ON at b=16, OFF at b=64 (showing b=14..26 and b=62..80):")
for b in list(range(14, 27)) + list(range(62, 82, 2)):
    vo = measure_block_vlim(yo, yu, b)
    vp = measure_block_vlim(yp, yu, b)
    print(f"  b={b:2d}: vlim_O={vo:.5f} (Em_O={invert_vlim_to_emask(vo, cc0):5.2f}) | vlim_P={vp:.5f} (Em_P={invert_vlim_to_emask(vp, cc0):5.2f})")
