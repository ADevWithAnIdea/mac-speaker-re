import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

PID_EN_PEAK = 1048580
PID_EN_DISP = 1048581
PID_EN_VEL  = 1048582
PID_EN_TEMP = 1048583
PID_EN_CURR = 1048584
PID_COMP_RES = 1048587
PID_FAST_PK = 1048590
PID_MAX_VEL_ATT = 1058838

ov_pk = [
    ("LSM", PID_EN_TEMP, 0.0), ("LSM", PID_EN_DISP, 0.0),
    ("LSM", PID_EN_VEL, 0.0), ("LSM", PID_EN_PEAK, 1.0),
    ("LSM", PID_EN_CURR, 0.0), ("LSM", PID_FAST_PK, 0.0),
    ("LSM", PID_COMP_RES, 0.0),
]

# 1. Inspect 220 Hz (single band, blk3=6e-7!) blk 2 sample-by-sample!
print("=== 1. PeakOnly 220 Hz ramped up — blk 2 g_or(k) vs g_pr(k) ===")
N = 4096
x220 = array('f', [0.0]*(4*N))
for i in range(N):
    env = min(1.0, i / 500.0)
    x220[4*i] = env * 1.4 * math.sin(2*math.pi*220.0*i/fs)
yu = oracle.run_box("LSM", x220, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                    overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
yo = oracle.run_box("LSM", x220, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                    overrides=ov_pk)[0::4]
st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
yp = st.process_interleaved(x220, in_ch=4, block_size=256)[0::4]

for k in range(0, 256, 8):
    i = 512 + k
    if abs(yu[i]) > 0.15:
        go = yo[i]/yu[i]
        gp = yp[i]/yu[i]
        # Compute theoretical raised cosine progress w(k) = (1 - go) / (1 - g_end)
        print(f"  k={k:3d}: yu={yu[i]:+.5f} yo={yo[i]:+.5f} yp={yp[i]:+.5f} | g_or={go:.6f} g_pr={gp:.6f} diff={go-gp:+.6e}")

# 2. Check PeakOnly 900 Hz blk 2 as well!
print("\n=== 1B. PeakOnly 900 Hz ramped up — blk 2 g_or(k) vs g_pr(k) ===")
x900 = array('f', [0.0]*(4*N))
for i in range(N):
    env = min(1.0, i / 500.0)
    x900[4*i] = env * 1.4 * math.sin(2*math.pi*900.0*i/fs)
yu9 = oracle.run_box("LSM", x900, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                     overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
yo9 = oracle.run_box("LSM", x900, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                     overrides=ov_pk)[0::4]
st9 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
yp9 = st9.process_interleaved(x900, in_ch=4, block_size=256)[0::4]
for k in range(0, 180, 12):
    i = 512 + k
    if abs(yu9[i]) > 0.15:
        go = yo9[i]/yu9[i]
        gp = yp9[i]/yu9[i]
        print(f"  k={k:3d}: yu={yu9[i]:+.5f} | g_or={go:.6f} g_pr={gp:.6f} diff={go-gp:+.6e}")

# 3. Sat521 slow decay — sweep ALL Ch0 release/attack/time params (using 'val'!)
print("\n=== 2. Sat521 slow decay — sweep parameters! ===")
N2 = 16384
xs = array('f', [0.0]*(4*N2))
for i in range(N2):
    xs[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
yus = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                     overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
base_ov = [
    ("LSM", PID_EN_TEMP, 0.0), ("LSM", PID_EN_DISP, 0.0),
    ("LSM", PID_EN_VEL, 1.0), ("LSM", PID_EN_PEAK, 0.0),
    ("LSM", PID_EN_CURR, 0.0), ("LSM", PID_COMP_RES, 0.0),
]

def run_sat(label, extra_ov):
    yo = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=base_ov + extra_ov)[0::4]
    vals = []
    for blk in [2, 4, 8, 16, 32, 60]:
        i0, i1 = blk*256, (blk+1)*256
        pk = max(range(i0+160, i1), key=lambda i: abs(yus[i]))
        vals.append(f"b{blk}={yo[pk]/yus[pk]:.6f}")
    print(f"  {label:38s}: " + "  ".join(vals))

run_sat("default", [])
# Print Ch0 params in 1048576..1060000
for pid, info in sorted(params.items()):
    if not isinstance(info, dict): continue
    if pid < 1048576 or pid > 1060000: continue
    nm = info.get("name", "")
    v0 = info.get("val", 0.0)
    if any(k in nm for k in ["Release", "Attack", "Time", "Filter", "Smoothing", "Rate", "Band"]):
        print(f"    param {pid}: {nm} = {v0}")
        if isinstance(v0, (int, float)) and v0 > 0 and "BandCenter" not in nm:
            run_sat(f"{pid}:{nm}={v0*0.2:.4g}", [("LSM", pid, v0*0.2)])
            run_sat(f"{pid}:{nm}={v0*5.0:.4g}", [("LSM", pid, v0*5.0)])
