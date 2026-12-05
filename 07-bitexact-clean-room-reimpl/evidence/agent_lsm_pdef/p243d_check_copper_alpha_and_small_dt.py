import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; P2 = 1036*1024; tmod = 6144
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]

dt = 256.0 / SR
a_vc = math.exp(-dt / cfg0.tau_vc); a_mg = math.exp(-dt / cfg0.tau_mag)
def temp_at_block(P, b):
    t1 = t2 = 0.0
    for _ in range(b):
        t1 = a_vc * t1 + (1.0 - a_vc) * cfg0.rth_vc * P
        t2 = a_mg * t2 + (1.0 - a_mg) * cfg0.rth_mag * P
    return cfg0.ambient_c + t1 + t2

def infer_P(b_soft, t_target):
    lo, hi = 0.01, 100.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if temp_at_block(mid, b_soft) < t_target: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

def measure_bsoft(f, amp=0.85, extra_ovs=(), N_blk=450):
    N = N_blk * 256; z = [0.0]*N
    x0 = [amp*math.sin(2*math.pi*f*n/SR) for n in range(N)]
    inp = oracle.interleave([array.array("f", x0), array.array("f", z), array.array("f", z), array.array("f", z)])
    ovs = [("LSM",1048587,0.0),("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048584,1.0)] + list(extra_ovs)
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="off", overrides=[("LSM",1048587,0.0)]), 4)[0]
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, 4, block_size=256, protection="default", overrides=ovs), 4)[0]
    for b in range(2, N_blk):
        i0, i1 = b*256, (b+1)*256
        ru = math.sqrt(sum(yu[k]**2 for k in range(i0,i1))/256)
        ro = math.sqrt(sum(yo[k]**2 for k in range(i0,i1))/256)
        if ro / max(ru, 1e-12) < 0.998:
            return b
    return -1

Vrms2 = 0.5 * (0.85 * cfg0.volts_full_scale)**2

print("=== 1. TEST COPPER RESISTANCE R(T): SWEEP TempSoftLimit = 60, 80, 100, 120, 140 C AT 1kHz & 15kHz ===")
for f in [1000, 15000]:
    print(f"  -- f = {f} Hz --")
    for tsoft in [60.0, 80.0, 100.0, 120.0, 140.0]:
        b = measure_bsoft(f, 0.85, [("LSM", P0+4, tsoft), ("LSM", P0+3, tsoft+15.0)], N_blk=600)
        Y = infer_P(b, tsoft) / Vrms2
        print(f"    T_soft={tsoft:5.1f}C (dT={tsoft-50:4.0f}C): b={b:3d} -> Y_eff = {Y:.5f} S")

print("\n=== 2. TEST SMALL dT (+10C, T_soft=60C) ACROSS FREQUENCIES 100..20000 Hz & Le=150uH ===")
for lbl, f, ex in [
    ("100Hz", 100, []), ("521Hz", 521, []), ("1kHz", 1000, []), ("5kHz", 5000, []),
    ("10kHz", 10000, []), ("15kHz", 15000, []), ("20kHz", 20000, []),
    ("5kHz Le=150 Le2=0", 5000, [("LSM", tmod+16, 150e-6), ("LSM", tmod+17, 0.0)]),
    ("15kHz Le=0 Le2=0",  15000, [("LSM", tmod+16, 0.0), ("LSM", tmod+17, 0.0)]),
]:
    b = measure_bsoft(f, 0.85, [("LSM", P0+4, 60.0), ("LSM", P0+3, 75.0)] + ex, N_blk=200)
    Y = infer_P(b, 60.0) / Vrms2
    print(f"  {lbl:20s}: b={b:3d} -> Y_eff(60C) = {Y:.5f} S")

print("\n=== 3. ALSO CHECK AmbientTemp (18432+7) = 25C vs 50C vs 80C FOR SAME dT=+50C! ===")
for amb in [25.0, 50.0, 80.0]:
    b = measure_bsoft(1000, 0.85, [("LSM", 18432+7, amb), ("LSM", P0+4, amb+50.0), ("LSM", P0+3, amb+65.0)], N_blk=250)
    print(f"  Amb={amb:4.0f}C, T_soft={amb+50:5.0f}C (dT=+50C): b_soft = {b}")
