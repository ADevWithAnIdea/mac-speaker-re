"""Step 13: Verify Saturator core (sat_only_os0) to 0 ULP on synthetic signals AND system_sounds!"""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

def f2h(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

def butter_biquad_sections(order: int, fc: float, fs: float, btype: str):
    """Standard prewarped bilinear Butterworth biquads (b0, b1, b2, a1, a2)."""
    K = math.tan(math.pi * fc / fs)
    K2 = K * K
    sections = []
    for k in range(order // 2):
        # Pole angle
        theta = math.pi * (2 * k + 1) / (2 * order)
        c = 2.0 * math.sin(theta)  # 1/Q = 2*sin(theta)
        norm = 1.0 / (1.0 + c * K + K2)
        if btype == "lp":
            b0 = K2 * norm
            b1 = 2.0 * b0
            b2 = b0
        elif btype == "hp":
            b0 = 1.0 * norm
            b1 = -2.0 * b0
            b2 = b0
        a1 = 2.0 * (K2 - 1.0) * norm
        a2 = (1.0 - c * K + K2) * norm
        sections.append((b0, b1, b2, a1, a2))
    return sections

def run_biquad_f64(secs, x):
    y = list(x)
    for b0, b1, b2, a1, a2 in secs:
        s1 = 0.0; s2 = 0.0
        out = [0.0] * len(y)
        for i, xi in enumerate(y):
            yi = b0 * xi + s1
            s1 = b1 * xi - a1 * yi + s2
            s2 = b2 * xi - a2 * yi
            out[i] = yi
        y = out
    return y

# Print exact b0_total of Butter4 HPF 7k + Butter2 LPF 13k!
secs = butter_biquad_sections(4, 7000.0, 48000.0, "hp") + butter_biquad_sections(2, 13000.0, 48000.0, "lp")
b0_tot = 1.0
for s in secs:
    b0_tot *= s[0]
print(f"Butter4 HPF 7k + Butter2 LPF 13k: b0_tot = {b0_tot:.10f}, 20*log10(b0_tot) = {20*math.log10(b0_tot):+.6f} dB")

# Check P=1381 prediction!
D = 0.0
r = math.exp(-1.0 / 4800.0)
for n in range(1381):
    D = r * D + (1.0 - r) * (-120.0)
D_after_imp = r * D + (1.0 - r) * (20.0 * math.log10(b0_tot))
print(f"Predicted at P=1381: D={D_after_imp:.6f}, S_dB={0.5*(D_after_imp+30):.6f} (measured: -0.000587!)")

# Test interaction between Max saturation (peak) and Detector S_dB!
print("\n=== 1. INTERACTION: MAX_SATURATION (PEAK) vs DETECTOR S_dB ===")
# Feed 2500 samples of DC=1.0 (so detector is at -5 dB!), then 512 samples of DC=2.0 with MS=1.0!
# Does total S_dB = -5 + (MS - peak_dB) [MULTIPLICATIVE] or min(-5, MS - peak_dB) [MIN]?
N = 3072
s = array.array("f", [0.0] * (N * 2))
for i in range(2560):
    s[i*2] = 1.0; s[i*2+1] = 1.0
for i in range(2560, N):
    s[i*2] = 2.0; s[i*2+1] = 2.0
for ms in [1.0, 4.0, 6.0, 20.0]:
    ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, ms)]
    o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov)
    c1 = 1.0117267370223999
    c3_max = 0.1534217
    c3 = (c1*2.0 - o[2600*2]) / (2.0**3)
    s_db = 10.0 * math.log10(c3 / c3_max)
    # Note: peak=2.0 (+6.0206 dB). MS - peak_dB = ms - 6.0206
    print(f"  MS={ms:4.1f} (MS - peak_dB = {ms-6.0206:+6.2f}): measured S_dB = {s_db:+8.5f}")

# Test exact c1 and cubic formula on Block 0 (where S=1.0) with many x values!
print("\n=== 2. CHECK EXACT CUBIC FORMULA TO 0 ULP (S = 1.0) ===")
# Wait: what is c1 = 0x3f818043 = 1.0117267370223999?
# Check if y(x) = g*x - (4/27)*(g*x)^3 or x*(c1 - c3*x^2) or what!
xs = [0.001 * k for k in range(-1000, 1001, 5)]
sig = array.array("f", [0.0] * (len(xs) * 2))
for i, x in enumerate(xs):
    sig[i*2] = x; sig[i*2+1] = x
ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
# Use single block bs=len(xs) so detector S=1.0 (Wait: ramp has low freq, wait bs=401 -> 401 < 1381 so S=1.0!)
ref = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=len(xs), overrides=ov)
c1_f32 = f32(1.0117267370223999)
c3_f32 = f32((4.0 / 27.0) * (c1_f32 ** 3))
print(f"  c1_f32 = {c1_f32:.10f} ({f2h(c1_f32)}), c3_f32 = {c3_f32:.10f} ({f2h(c3_f32)})")
# Try several float32 evaluation orders!
for name, fn in [
    ("f32: u=c1*x; u - (4/27)*u*u*u", lambda x: f32(f32(c1_f32*x) - f32(f32(f32(4.0/27.0)*f32(c1_f32*x))*f32(f32(c1_f32*x)*f32(c1_f32*x))))),
    ("f32: u=c1*x; u*(1 - (4/27)*u*u)", lambda x: f32(f32(c1_f32*x) * f32(1.0 - f32(f32(4.0/27.0)*f32(f32(c1_f32*x)*f32(c1_f32*x)))))),
    ("f32: x*(c1 - c3*x*x)", lambda x: f32(x * f32(c1_f32 - f32(c3_f32 * f32(x*x))))),
    ("f32: c1*x - c3*x*x*x", lambda x: f32(f32(c1_f32*x) - f32(f32(c3_f32*x)*f32(x*x)))),
    ("f32: fma(-c3*x*x, x, c1*x)", lambda x: f32(-float(f32(c3_f32*f32(x*x)))*float(x) + float(f32(c1_f32*x)))),
    ("f64: c1*x - (4/27)*(c1*x)^3", lambda x: f32(float(c1_f32)*x - (4.0/27.0)*(float(c1_f32)*x)**3)),
    ("f32: u=c1*x; u*(1 - 0.14814815*u*u) fma", lambda x: f32(float(f32(c1_f32*x)) * float(f32(-float(f32(4.0/27.0))*float(f32(f32(c1_f32*x)*f32(c1_f32*x))) + 1.0)))),
]:
    pred = array.array("f", [0.0] * len(ref))
    for i, x in enumerate(xs):
        y = fn(f32(x))
        pred[i*2] = y; pred[i*2+1] = y
    print("  " + oracle.fmt_cmp(name, oracle.compare_f32(ref, pred)))

# Also test on system_sounds_v100_Poff (ControlFreakLF, sat_only_os0, bs=512)!
print("\n=== 3. TEST FULL SATURATOR MODEL ON system_sounds_v100 (ControlFreakLF, sat_only_os0) ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_ss = 65536
lf_sub = oracle.interleave([chs_in[0][:N_ss], chs_in[1][:N_ss]])
ov_lf = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
ref_lf = oracle.run_box("ControlFreakLF", lf_sub, in_ch=2, block_size=512, overrides=ov_lf)

# Simulate detector + saturator on lf_sub
L_in = list(chs_in[0][:N_ss])
R_in = list(chs_in[1][:N_ss])
L_bp = run_biquad_f64(secs, L_in)
R_bp = run_biquad_f64(secs, R_in)

D = 0.0
bs = 512
r_blk = math.exp(-bs / 4800.0)
pred_lf = array.array("f", [0.0] * (N_ss * 2))
max_sat_lin = 10.0 ** (1.0 / 20.0)
for pos in range(0, N_ss, bs):
    e_full = 0.0
    e_bp = 0.0
    pk = 0.0
    for k in range(pos, pos + bs):
        xl, xr = L_in[k], R_in[k]
        bl, br = L_bp[k], R_bp[k]
        e_full += xl*xl + xr*xr
        e_bp += bl*bl + br*br
        pk = max(pk, abs(xl), abs(xr))
    if e_full > 0.0 and e_bp > 0.0:
        d_blk = max(-120.0, 10.0 * math.log10(e_bp / e_full))
    else:
        d_blk = -120.0
    D = r_blk * D + (1.0 - r_blk) * d_blk
    s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
    S = 10.0 ** (s_db / 20.0)
    if pk > max_sat_lin:
        S *= max_sat_lin / pk
    c3 = (4.0 / 27.0) * (c1_f32 ** 3) * (S * S)
    for k in range(pos, pos + bs):
        xl, xr = L_in[k], R_in[k]
        pred_lf[k*2] = f32(c1_f32 * xl - c3 * xl * xl * xl)
        pred_lf[k*2+1] = f32(c1_f32 * xr - c3 * xr * xr * xr)

print("  " + oracle.fmt_cmp("system_sounds LF sat_only_os0 (first 65536)", oracle.compare_f32(ref_lf, pred_lf)))
# Print worst blocks to see any remaining discrepancy!
for pos in range(0, N_ss, bs):
    max_e = max(abs(ref_lf[k*2] - pred_lf[k*2]) for k in range(pos, pos + bs))
    if max_e > 1e-6:
        print(f"    blk pos={pos:5d}: max_err={max_e:.3e}")
        if pos > 20000:
            break
