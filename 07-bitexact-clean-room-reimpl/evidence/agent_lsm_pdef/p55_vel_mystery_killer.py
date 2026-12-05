import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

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

N = 16384
def measure_vratio(f_hz, mult=2.0, extra=None):
    a_th = vlim0 / (vfs0 * hv_bilin(f_hz))
    amp = mult * a_th
    xt = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        xt[i*4] = amp * min(1.0, i / 4096.0) * math.sin(2.0 * math.pi * f_hz * i / fs)
    r = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                       overrides=ov_v + (extra or []))
    s0, s1 = 10240, 15360
    re = sum(r[i*4] * math.cos(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    im = sum(r[i*4] * math.sin(2*math.pi*f_hz*i/fs) for i in range(s0, s1)) * 2 / (s1 - s0)
    a_out = math.hypot(re, im)
    return a_out / amp, a_out / a_th

print("=== 1. Fine frequency sweep of v_out/Vlim0 at mult=2.0 ===")
for f_hz in (80, 100, 150, 200, 250, 300, 350, 400, 450, 500, 521, 550, 600, 650, 700, 750, 800, 900, 1000, 1200, 1500, 2000, 4000):
    if 2.0 * vlim0 / (vfs0 * hv_bilin(f_hz)) > 0.99: continue
    g, vr = measure_vratio(f_hz, 2.0)
    print(f"  f={f_hz:5d} Hz: g={g:.6f}, v_out/Vlim0={vr:.7f}, 1/vr={1.0/vr:.7f}")

print("\n=== 2. Exact onset threshold mult_onset(f) via binary search! ===")
for f_hz in (150.0, 450.0, 521.0, 600.0, 4000.0):
    lo, hi = 0.80, 1.05
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        g, _ = measure_vratio(f_hz, mid)
        if g < 0.9999:
            hi = mid
        else:
            lo = mid
    print(f"  f={f_hz:6.1f} Hz: mult_onset = {0.5*(lo+hi):.6f}")

print("\n=== 3. KNOCKOUT TEST: Does shifting BandCenter or Kms/Rms/Mms change 150 Hz (0.8571) & 4000 Hz (0.9139)? ===")
for label, extra in [
    ("default bands [160,400,600,900,2000]", []),
    ("shift Band0=300, Band1=600", [("LSM", 1058833, 300.0), ("LSM", 1058834, 600.0)]),
    ("shift Band3=1500, Band4=3000", [("LSM", 1058836, 1500.0), ("LSM", 1058837, 3000.0)]),
    ("double Rms (lower Q!)", [("LSM", 12294, rms * 2.0)]),
    ("half Rms (higher Q!)", [("LSM", 12294, rms * 0.5)]),
]:
    _, vr150 = measure_vratio(150.0, 2.0, extra)
    _, vr521 = measure_vratio(521.0, 2.0, extra)
    _, vr4k  = measure_vratio(4000.0, 2.0, extra)
    print(f"  {label:38s}: vr(150)={vr150:.6f}, vr(521)={vr521:.6f}, vr(4000)={vr4k:.6f}")
