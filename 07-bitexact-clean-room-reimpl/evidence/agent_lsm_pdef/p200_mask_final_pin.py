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

print("=== 1. Introspect metadata for ch2 Mask* params ===")
for off in (5, 6, 7, 8, 27, 28):
    p = params.get(P2 + off, {})
    print(f"  P2+{off:2d} ({p.get('name')}): val={p.get('val')} min={p.get('min')} max={p.get('max')} unit={p.get('unit')}")

def invert_vlim(vlim):
    vl = [cc0.velocity_limit[i] for i in range(3)]
    me = [cc0.mask_energy[i] for i in range(4)]
    if vlim <= vl[0] + 5e-4: return -99.0
    if vlim <= vl[1]: return me[0] + (vlim - vl[0]) / (vl[1] - vl[0]) * (me[1] - me[0])
    elif vlim <= vl[2]: return me[1] + (vlim - vl[1]) / (vl[2] - vl[1]) * (me[2] - me[1])
    elif vlim < 0.78: return me[2] + (vlim - vl[2]) / (2.0 - vl[2]) * (me[3] - me[2])
    else: return 999.0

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
N2 = 128 * 256
wn2 = [rng.gauss(0.0, 1.0) for _ in range(N2)]

print("\n=== 2. Small-step UP (-60 dBFS -> -50 dBFS at b=64, delta=+10 dB!) across MaskAttack, MaskAttackFast, MaskAttackRange ===")
# Starting at -60 dBFS (Em ~ 31.5 dB, ALREADY above 22 dB!) -> step to -50 dBFS (Em ~ 41.5 dB)
sc_lo = 10.0 ** (-60.0 / 20.0)
sc_hi = 10.0 ** (-50.0 / 20.0)
x2_up = [wn2[n]*sc_lo if n < 64*256 else wn2[n]*sc_hi for n in range(N2)]
for label, ov in [
    ("default (0.075,15,75)", []),
    ("Atk=0.025",             [("LSM", P2+7, 0.025)]),
    ("Atk=0.150",             [("LSM", P2+7, 0.150)]),
    ("Atk=0.300",             [("LSM", P2+7, 0.300)]),
    ("Atk=1.000",             [("LSM", P2+7, 1.000)]),
    ("AtkFast=5ms",           [("LSM", P2+27, 5.0)]),
    ("AtkFast=75ms",          [("LSM", P2+27, 75.0)]),
    ("AtkRng=10dB",           [("LSM", P2+28, 10.0)]),
    ("AtkRng=200dB",          [("LSM", P2+28, 200.0)]),
]:
    yo, yu = run_probe(x2_up, extra=ov)
    pts = [f"b{b}:{invert_vlim(vlim_at(yo,yu,b)):.2f}" for b in (62, 65, 66, 68, 70, 73, 76, 80, 90, 110)]
    print(f"  {label:22s}: " + " ".join(pts))

print("\n=== 3. Check exact floor by stepping -60 dBFS -> 0 (vs -50 -> 0) at MaskRel=0.30s ===")
x2_off60 = [wn2[n]*sc_lo if (16*256 <= n < 64*256) else 0.0 for n in range(N2)]
yo, yu = run_probe(x2_off60)
print("  -60 -> 0:", " ".join(f"b{b}:{invert_vlim(vlim_at(yo,yu,b)):.2f}" for b in range(62, 72)))

print("\n=== 4. Check exact hop alignment on -60 -> -50 dBFS (every single block b=63..78!) ===")
yo, yu = run_probe(x2_up)
for b in range(63, 79):
    em = invert_vlim(vlim_at(yo, yu, b))
    print(f"  b={b:2d} (n={b*256:5d}, n%640={b*256%640:3d}, n%320={b*256%320:3d}): Em={em:6.3f} dB")
