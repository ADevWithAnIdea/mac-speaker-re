import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = float(params[12289]["val"]); bl = float(params[12292]["val"])
mms = float(params[12293]["val"]) * 1e-3; rms = float(params[12294]["val"]); kms = float(params[12295]["val"])
vfs0 = float(params[1058816]["val"]); vlim0 = float(params[1058825]["val"])

def hv_bilin(f):
    g0 = bl / (rdc * mms); d1 = (rms + bl*bl/rdc) / mms; w0sq = kms / mms
    K = 2.0 * fs; K2 = K*K; a0 = K2 + d1*K + w0sq
    b0 = (g0*K)/a0; b2 = -b0; a1 = 2*(w0sq-K2)/a0; a2 = (K2-d1*K+w0sq)/a0
    w = 2*math.pi*f/fs
    num = complex(b0 + b2*math.cos(2*w), -b2*math.sin(2*w))
    den = complex(1 + a1*math.cos(w) + a2*math.cos(2*w), -a1*math.sin(w) - a2*math.sin(2*w))
    return abs(num/den)

ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 2000.0), ("LSM", 1048594, 2000.0),
]

print("=== 1. Sweep input amplitude (1.02x .. 5.0x Vlim0) at 4000 Hz, 600 Hz, 521 Hz, 150 Hz! ===")
N = 16384
for f_hz in (4000.0, 600.0, 521.0, 150.0):
    a_thresh = vlim0 / (vfs0 * hv_bilin(f_hz))
    print(f"\n  --- f = {f_hz} Hz (a_thresh_bilin = {a_thresh:.6f}) ---")
    for mult in (0.90, 0.94, 0.97, 0.99, 1.01, 1.05, 1.20, 2.00, 4.00):
        amp = mult * a_thresh
        if amp > 0.99: continue
        xt = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            xt[i*4] = amp * min(1.0, i / 4096.0) * math.sin(2.0 * math.pi * f_hz * i / fs)
        r = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v)
        s0, s1 = 10240, 15360
        re = sum(r[i*4] * math.cos(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
        im = sum(r[i*4] * math.sin(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
        a_out = math.hypot(re, im)
        g = a_out / amp
        v_ratio = a_out / a_thresh
        print(f"    mult={mult:4.2f}: g={g:.7f}, v_out/Vlim0={v_ratio:.7f}")

print("\n=== 2. Check VelOnly single impulse (1.0 at 2048): Oracle vs Stage10b! ===")
xi = array.array("f", [0.0] * (4096 * 4))
xi[2048 * 4] = 1.0
r_or = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v)
r_pr = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v).process_interleaved(xi, 4, 512)
print(oracle.fmt_cmp("VelOnly imp=1.0", oracle.compare_f32(r_or, r_pr)))
print(f"  y_or[2400]={r_or[2400*4]:.8f}, y_pr[2400]={r_pr[2400*4]:.8f}")
# Check what happens for imp = 0.70, 0.75, 0.77, 0.78, 0.80, 1.00!
for amp in (0.70, 0.74, 0.76, 0.77, 0.78, 0.80, 1.00):
    xa = array.array("f", [0.0] * (4096 * 4))
    xa[2048 * 4] = amp
    r = oracle.run_box("LSM", xa, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v)
    print(f"  imp={amp:.2f} (v_ir_pk/Vlim0={amp*0.058791/vlim0:.5f}): y[2400]={r[2400*4]:.8f} (g={r[2400*4]/amp:.7f})")
