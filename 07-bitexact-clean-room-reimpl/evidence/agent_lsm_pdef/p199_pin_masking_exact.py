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

rng = random.Random(99)

print("=== 1. EXACT TRIM / ORDER-STATISTIC THRESHOLD (tones at 75Hz DFT grid inside ch2 [3000..10000], k=40..133 = 94 bins) ===")
# Put N_on tones of equal amplitude (amp=0.0005) on evenly-spaced DFT bins inside k=40..133!
N1 = 64 * 256
phs = [rng.uniform(0, 2*math.pi) for _ in range(94)]
for n_on in (15, 20, 22, 24, 26, 28, 30, 35, 40, 47, 60, 75, 94):
    # Pick first n_on bins starting at k=40 (low end) -> clean contiguous block, zero sidelobe confusion
    x2 = [0.0] * N1
    for j in range(n_on):
        w = 2*math.pi*((40 + j)*75.0)/SR
        ph = phs[j]
        for n in range(N1): x2[n] += 0.0005 * math.sin(w*n + ph)
    yo, yu = run_probe(x2)
    vl = sum(vlim_at(yo, yu, b) for b in range(48, 60)) / 12.0
    print(f"  n_on={n_on:2d}/94 ({100*n_on/94:4.1f}%): vlim={vl:.5f}  Em={invert_vlim(vl):6.2f} dB")

print("\n=== 2. EXACT RELEASE ODE & FLOOR (step -50 dBFS -> 0 at b=64) across MaskRelease = 0.15, 0.30, 0.60 s ===")
N2 = 128 * 256
wn2 = [rng.gauss(0.0, 1.0) * (10.0**(-50.0/20.0)) for _ in range(N2)]
x2_step = [wn2[n] if (16*256 <= n < 64*256) else 0.0 for n in range(N2)]
for mrel in (0.15, 0.30, 0.60):
    yo, yu = run_probe(x2_step, extra=[("LSM", P2+8, mrel)])
    pts = []
    for b in range(64, 80):
        em = invert_vlim(vlim_at(yo, yu, b))
        pts.append(f"b{b}:{em:.1f}")
        if b > 68 and em < -50: break
    print(f"  MaskRel={mrel:.2f}s: " + " ".join(pts))

print("\n=== 3. EXACT HYSTERESIS DROP THRESHOLD: -45 dBFS (64 blks) -> (-45 - drop) dBFS (64 blks)! ===")
N3 = 128 * 256
wn3 = [rng.gauss(0.0, 1.0) for _ in range(N3)]
sc0 = 10.0 ** (-45.0 / 20.0)
for drop in (0, 6, 8, 10, 12, 15, 18, 20, 25, 30):
    sc1 = 10.0 ** ((-45.0 - drop) / 20.0)
    x2_d = [wn3[n]*sc0 if n < 64*256 else wn3[n]*sc1 for n in range(N3)]
    yo, yu = run_probe(x2_d)
    em_before = sum(invert_vlim(vlim_at(yo, yu, b)) for b in range(52, 62)) / 10.0
    em_mid = sum(invert_vlim(vlim_at(yo, yu, b)) for b in range(88, 96)) / 8.0
    em_end = sum(invert_vlim(vlim_at(yo, yu, b)) for b in range(116, 126)) / 10.0
    print(f"  -45 -> {-45-drop:3d} dBFS (drop={drop:2d}dB): before={em_before:5.2f}  +30blk={em_mid:5.2f}  +60blk={em_end:5.2f}  (target~{46.5-drop:5.1f})")

print("\n=== 4. EXACT ATTACK ODE (step 0 -> -50 dBFS at b=16) across MaskAttack, MaskAttackFast, MaskAttackRange! ===")
for label, ov in [
    ("default (75ms,15ms,75dB)", []),
    ("Atk=300ms",                [("LSM", P2+7, 0.30)]),
    ("AtkFast=75ms (=Atk!)",     [("LSM", P2+27, 75.0)]),
    ("AtkFast=5ms",              [("LSM", P2+27, 5.0)]),
    ("AtkRng=150dB",             [("LSM", P2+28, 150.0)]),
    ("AtkRng=30dB",              [("LSM", P2+28, 30.0)]),
]:
    yo, yu = run_probe(x2_step, extra=ov)
    pts = [f"b{b}:{invert_vlim(vlim_at(yo,yu,b)):.1f}" for b in (22, 24, 26, 28, 30, 33, 36, 40, 50)]
    print(f"  {label:24s}: " + " ".join(pts))
