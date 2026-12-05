import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

def fbits(x):
    return struct.unpack("I", struct.pack("f", x))[0]

def compute_lsm_biquad_f32(Rdc, Bl, Mms_g, Rms, Kms, f_des, Q_des, max_dc_boost, max_res_cut=7.0, fs=48000.0):
    Mms = Mms_g * 1e-3
    w0 = math.sqrt(Kms / Mms)
    f0 = w0 / (2.0 * math.pi)
    Q0 = math.sqrt(Kms * Mms) / (Rms + (Bl * Bl) / Rdc)
    # Clamping by MaxDCBoost: H(0) = (f0 / fp)^2 <= 10^(max_dc_boost / 20) => fp >= f0 * 10^(-max_dc_boost / 40)
    fp = max(f_des, f0 * (10.0 ** (-max_dc_boost / 40.0)))
    # Clamping by MaxResonanceCut: Qp / Q0 >= 10^(-max_res_cut / 20) => Qp >= Q0 * 10^(-max_res_cut / 20) ?
    Qp = max(Q_des, Q0 * (10.0 ** (-max_res_cut / 20.0)))
    wp = 2.0 * math.pi * fp
    K = 2.0 * fs
    K2 = K * K
    A0 = K2 + (wp / Qp) * K + wp * wp
    b0 = f32((K2 + (w0 / Q0) * K + w0 * w0) / A0)
    b1 = f32((2.0 * (w0 * w0 - K2)) / A0)
    b2 = f32((K2 - (w0 / Q0) * K + w0 * w0) / A0)
    a1 = f32((2.0 * (wp * wp - K2)) / A0)
    a2 = f32((K2 - (wp / Qp) * K + wp * wp) / A0)
    return b0, b1, b2, a1, a2

# Default AID37_general Tuning 0 params:
p = oracle.get_box_params("AID37_general", "LSM")
Rdc = float(p[15361]["val"])
Bl  = float(p[15364]["val"])
Mms_g = float(p[15365]["val"])
Rms = float(p[15366]["val"])
Kms = float(p[15367]["val"])
f_des = float(p[15385]["val"])
Q_des = float(p[15386]["val"])
max_boost = float(p[15387]["val"])
max_cut = float(p[15388]["val"])

coeffs = compute_lsm_biquad_f32(Rdc, Bl, Mms_g, Rms, Kms, f_des, Q_des, max_boost, max_cut)
expected = [0x3f7d9dd7, 0xbff9c4c0, 0x3f7715b1, 0xbff9ce5d, 0x3f74a04d]
names = ["b0", "b1", "b2", "a1", "a2"]
for nm, c, e in zip(names, coeffs, expected):
    got = fbits(c)
    print(f"  {nm}: got={got:08x} exp={e:08x} diff={got - e:+d}")

# Now test parameter sweeps against oracle at bs=1 (direct scalar TDF-II impulse!)
import ctypes
_libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_libm.fmaf.restype = ctypes.c_float
fmaf = _libm.fmaf

imp = array.array("f", [0.0] * (512 * 2))
imp[0] = 1.0

for f_d, q_d, mb in [(300.0, 1.4, 1.2), (300.0, 1.4, 20.0), (1000.0, 1.4, 20.0), (3000.0, 0.707, 20.0), (6000.0, 2.0, 20.0)]:
    out = oracle.run_box("LSM", imp, in_ch=2, mvsc=1.0, block_size=1, protection="off", pilot="off",
                         overrides=[("LSM", 15385, f_d), ("LSM", 15386, q_d), ("LSM", 15387, mb)])
    ref = out[352*4::4]  # ch0 after 352 delay (160 samples)
    b0, b1, b2, a1, a2 = compute_lsm_biquad_f32(Rdc, Bl, Mms_g, Rms, Kms, f_d, q_d, mb, max_cut)
    z1 = f32(0.0); z2 = f32(0.0)
    pred = array.array("f", [0.0]) * len(ref)
    for i in range(len(ref)):
        xi = f32(1.0) if i == 0 else f32(0.0)
        y = fmaf(b0, xi, z1)
        z1 = fmaf(f32(-a1), y, fmaf(b1, xi, z2))
        z2 = fmaf(b2, xi, f32(f32(-a2) * y))
        pred[i] = f32(y + 0.0)
    res = oracle.compare_f32(ref, pred)
    print(f"  sweep f={f_d:6.1f} Q={q_d:5.3f} mb={mb:4.1f}: {oracle.fmt_cmp('bs=1', res)}")
