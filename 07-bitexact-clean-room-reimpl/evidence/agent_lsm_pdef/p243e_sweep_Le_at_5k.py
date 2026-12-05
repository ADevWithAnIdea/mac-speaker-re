import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0; P0 = 1034*1024; tmod = 6144
ps = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(ps)
cfg0 = st0.cfg_c.ch[0]
rdc = ps[tmod+1]["val"]
dt = 256.0 / SR
a_vc = math.exp(-dt / cfg0.tau_vc); a_mg = math.exp(-dt / cfg0.tau_mag)
def temp_at_block(P, b):
    t1 = t2 = 0.0
    for _ in range(b):
        t1 = a_vc * t1 + (1.0 - a_vc) * cfg0.rth_vc * P
        t2 = a_mg * t2 + (1.0 - a_mg) * cfg0.rth_mag * P
    return cfg0.ambient_c + t1 + t2
def infer_Y(b_soft):
    lo, hi = 0.01, 100.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if temp_at_block(mid, b_soft) < cfg0.temp_soft_limit: lo = mid
        else: hi = mid
    return 0.5*(lo+hi) / (0.5*(0.85*cfg0.volts_full_scale)**2)

def measure_bsoft(f, extra_ovs=(), N_blk=1200):
    N = N_blk * 256; z = [0.0]*N
    x0 = [0.85*math.sin(2*math.pi*f*n/SR) for n in range(N)]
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

print("=== SWEEP Le AT f=5000 Hz (Le2=0, Bl=0 to isolate pure RL!) ===")
w = 2*math.pi*5000.0
for le_uH in [0, 30, 62, 100, 150, 200, 300, 500]:
    le = le_uH * 1e-6
    b = measure_bsoft(5000, [("LSM", tmod+4, 0.0), ("LSM", tmod+16, le), ("LSM", tmod+17, 0.0)], N_blk=1500)
    Y = infer_Y(b) if b > 0 else 0.0
    yc_re = rdc / (rdc*rdc + (w*le)**2)
    yc_mag = 1.0 / math.hypot(rdc, w*le)
    # 1-pole ZOH: a = exp(-R/(L*fs))
    if le > 0:
        a = math.exp(-rdc / (le * SR))
        z = complex(math.cos(w/SR), math.sin(w/SR))
        hz = (1 - a) / (rdc * (1 - a / z))
        zoh_re = hz.real
        # What about power = Re(V * I) where I is filtered by 1-pole (1-a)/(R*(1-a*z^-1))? That's hz.real!
        # What about power = (I_rms)^2 * R? That's abs(hz)^2 * rdc!
        zoh_i2r = (abs(hz)**2) * rdc
    else:
        zoh_re = zoh_i2r = 1.0/rdc
    print(f"  Le={le_uH:3d}uH: b={b:4d} Y_or={Y:.5f} | Re(Yc)={yc_re:.5f} |Yc|={yc_mag:.5f} | ZOH_Re={zoh_re:.5f} ZOH_I2R={zoh_i2r:.5f} | Y_or*R={Y*rdc:.4f}")
