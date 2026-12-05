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

# === MYSTERY 1: PeakOnly exact attack curve on a CLEAN constant-amplitude signal ===
# Put DC (pure Band 0!) starting at i = 2048 -> appears at output i = 2048+352 = 2400 (blk 9, k=96),
# OR starting at i = 2048-352 = 1696 -> appears at output i = 2048 (blk 8, k=0)!
# Wait: DC is pure Band 0 (W0(0) = 1.0, W1..4(0) = 0.0)!
print("=== MYSTERY 1A: PeakOnly pure DC step = 2.0 starting at input i=1696 (output i=2048 = blk 8, k=0) ===")
N = 4096
xdc = array('f', [0.0]*(4*N))
for i in range(1696, N):
    xdc[4*i] = 2.0
yu = oracle.run_box("LSM", xdc, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                    overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
yo = oracle.run_box("LSM", xdc, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                    overrides=ov_pk)[0::4]
st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
yp = st.process_interleaved(xdc, in_ch=4, block_size=256)[0::4]

for blk in range(6, 12):
    i0, i1 = blk*256, (blk+1)*256
    me = max(abs(yo[i]-yp[i]) for i in range(i0, i1))
    print(f"DC blk {blk} [{i0}..{i1-1}]: max_err={me:.6e}  yo[i0]={yo[i0]:.6f} yo[i1-1]={yo[i1-1]:.6f}  yp[i1-1]={yp[i1-1]:.6f}")

# Print exact ramp inside the attacking block!
for blk in [7, 8]:
    i0 = blk*256
    print(f"DC blk {blk} samples (every 16):")
    for k in range(0, 256, 16):
        i = i0 + k
        print(f"  k={k:3d} i={i}: yu={yu[i]:+.6f} yo={yo[i]:+.6f} yp={yp[i]:+.6f} diff={yo[i]-yp[i]:+.6e}")

# Also test DC starting at input i = 1000 (constant 0.5 until 1696, then 2.0) -> clean g(k) BEFORE step too!
print("\n=== MYSTERY 1B: PeakOnly DC=0.5 for i<1792, then DC=2.0 for i>=1792 (step at output i=2144 = blk 8, k=96) ===")
xdc2 = array('f', [0.0]*(4*N))
for i in range(N):
    xdc2[4*i] = 0.5 if i < 1792 else 2.0
yu2 = oracle.run_box("LSM", xdc2, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                     overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
yo2 = oracle.run_box("LSM", xdc2, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                     overrides=ov_pk)[0::4]
st2 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
yp2 = st2.process_interleaved(xdc2, in_ch=4, block_size=256)[0::4]
for blk in [7, 8, 9]:
    i0 = blk*256
    me = max(abs(yo2[i]-yp2[i]) for i in range(i0, i0+256))
    print(f"DC2 blk {blk}: max_err={me:.6e}")
print("DC2 blk 8 (2048..2303) g_or = yo/yu vs g_pr = yp/yu (every 8 samples):")
for k in range(0, 256, 8):
    i = 2048 + k
    print(f"  k={k:3d}: yu={yu2[i]:.4f} g_or={yo2[i]/yu2[i]:.6f} g_pr={yp2[i]/yu2[i]:.6f} diff={yo2[i]/yu2[i]-yp2[i]/yu2[i]:+.6e}")

# === MYSTERY 1C: Pure 6000 Hz (pure Band 4, W4(6000)=1.0) ramped up ===
print("\n=== MYSTERY 1C: PeakOnly 6000 Hz (pure Band 4) ramped up ===")
x6k = array('f', [0.0]*(4*N))
for i in range(N):
    env = min(1.0, i / 500.0)
    x6k[4*i] = env * 1.4 * math.sin(2*math.pi*6000.0*i/fs)
yo6 = oracle.run_box("LSM", x6k, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                     overrides=ov_pk)[0::4]
st6 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
yp6 = st6.process_interleaved(x6k, in_ch=4, block_size=256)[0::4]
for blk in range(1, 6):
    i0, i1 = blk*256, (blk+1)*256
    me = max(abs(yo6[i]-yp6[i]) for i in range(i0, i1))
    print(f"6000Hz blk {blk}: max_err={me:.6e}")

# === MYSTERY 2: Sat521 slow ~45ms decay — WHICH parameter controls it?! ===
print("\n=== MYSTERY 2: Sat521 slow decay — sweep parameters! ===")
N2 = 16384
xs = array('f', [0.0]*(4*N2))
for i in range(N2):
    xs[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
yus = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                     overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]

# List all velocity-related parameter IDs from params
print("Velocity/Release params in AID37_general LSM:")
for p in params:
    nm = p.get("name", "")
    if any(k in nm.lower() for k in ["vel", "rel", "att", "mask", "peak", "band"]):
        if p["id"] < 1062000:
            print(f"  {p['id']}: {nm} = {p.get('value')}")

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
    print(f"  {label:28s}: " + "  ".join(vals))

run_sat("default", [])
# Sweep ReleaseTime (check exact PID from printout above, also test common ones)
for p in params:
    nm = p.get("name", "")
    if "Release" in nm or "Attack" in nm:
        if "Ch0" in nm or ("Ch1" not in nm and "Ch2" not in nm and "Ch3" not in nm and "Mask" not in nm and "Temp" not in nm and "Curr" not in nm):
            v0 = p.get("value", 0.0)
            if v0 > 0:
                run_sat(f"{nm}={v0*0.2:.4g}", [("LSM", p["id"], v0*0.2)])
                run_sat(f"{nm}={v0*5.0:.4g}", [("LSM", p["id"], v0*5.0)])
