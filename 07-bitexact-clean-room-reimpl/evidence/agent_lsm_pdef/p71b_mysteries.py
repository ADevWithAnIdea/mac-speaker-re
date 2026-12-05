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

# Part 1: List all params matching vel/rel/att/peak/band/lim
print("=== LSM params ===")
for pid, info in sorted(params.items()):
    nm = info.get("name", "") if isinstance(info, dict) else str(info)
    val = info.get("value", info) if isinstance(info, dict) else info
    if any(k in nm.lower() for k in ["vel", "rel", "att", "peak", "band", "disp", "mask", "ramp"]):
        if not any(ch in nm for ch in ["Ch1", "Ch2", "Ch3"]):
            print(f"  {pid}: {nm} = {val}")

# Part 2: Sat521 slow decay — sweep release/attack/other params!
print("\n=== MYSTERY 2: Sat521 slow decay — sweep parameters! ===")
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
    print(f"  {label:32s}: " + "  ".join(vals))

run_sat("default", [])
for pid, info in sorted(params.items()):
    if not isinstance(info, dict): continue
    nm = info.get("name", "")
    v0 = info.get("value", 0.0)
    if not isinstance(v0, (int, float)) or v0 <= 0: continue
    if any(k in nm for k in ["Release", "Attack", "Time", "MaxVelocityAttenuation"]):
        if not any(ch in nm for ch in ["Ch1", "Ch2", "Ch3", "Temp", "Thermal", "Curr", "Mask", "FastPeak"]):
            run_sat(f"{nm}={v0*0.2:.4g}", [("LSM", pid, v0*0.2)])
            run_sat(f"{nm}={v0*5.0:.4g}", [("LSM", pid, v0*5.0)])

# Part 3: Test PeakOnly single tone at EVERY band center (50 Hz [B0], 250 Hz [B1], 450 Hz [B1/B2], 600 Hz [B2], 1200 Hz [B3], 6000 Hz [B4])!
print("\n=== MYSTERY 1D: PeakOnly single tone ramped up across ALL bands! ===")
ov_pk = [
    ("LSM", PID_EN_TEMP, 0.0), ("LSM", PID_EN_DISP, 0.0),
    ("LSM", PID_EN_VEL, 0.0), ("LSM", PID_EN_PEAK, 1.0),
    ("LSM", PID_EN_CURR, 0.0), ("LSM", PID_FAST_PK, 0.0),
    ("LSM", PID_COMP_RES, 0.0),
]
N = 4096
for freq in [80.0, 220.0, 350.0, 450.0, 600.0, 900.0, 1500.0, 3000.0, 6000.0]:
    xt = array('f', [0.0]*(4*N))
    for i in range(N):
        env = min(1.0, i / 500.0)
        xt[4*i] = env * 1.4 * math.sin(2*math.pi*freq*i/fs)
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_pk)[0::4]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
    yp = st.process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    e2 = max(abs(yo[i]-yp[i]) for i in range(512, 768))
    e3 = max(abs(yo[i]-yp[i]) for i in range(768, 1024))
    e8 = max(abs(yo[i]-yp[i]) for i in range(2048, 2304))
    num = sum(r*r for r in yo)
    den = sum((r-p)*(r-p) for r,p in zip(yo, yp))
    snr = 10*math.log10(num/den) if den > 0 else 999
    print(f"  f={freq:6.1f} Hz: SNR={snr:6.2f} dB | blk2_err={e2:.4e}  blk3_err={e3:.4e}  blk8_err={e8:.4e}")
