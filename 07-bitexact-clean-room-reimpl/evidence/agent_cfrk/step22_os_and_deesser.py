"""Step 22: Crack Oversampling (os=1), DeEsser (de=12), and Saturator exact linear multiply."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

print("=== 1. TEST WHETHER os=1 IS TRUE 2x/4x OVERSAMPLING OR 1x FIR ===")
# Feed 10 kHz sine (amp=0.8) through sat=1, flavor=1, de=0, os=0 vs os=1!
# At 48 kHz: 3*10 kHz = 30 kHz -> aliases to 18 kHz if 1x, vanishes if >=2x!
# Also feed 14 kHz sine (amp=0.8): 3*14 = 42 kHz -> aliases to 6 kHz if 1x, vanishes if >=2x!
N = 4096
for f_in in [10000.0, 14000.0]:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.8 * math.sin(2 * math.pi * f_in * i / 48000.0)
        s[i*2] = v; s[i*2+1] = v
    for os_m in [0, 1]:
        ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, os_m), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0)]
        o = oracle.run_box("ControlFreakHF", s, in_ch=2, block_size=512, overrides=ov)
        # Measure DFT at f_in and alias |48000 - 3*f_in| over steady region [1024..3072]
        f_alias = abs(48000.0 - 3.0 * f_in)
        def dft_mag(freq):
            re = im = 0.0
            for i in range(1024, 3072):
                ang = 2 * math.pi * freq * i / 48000.0
                re += o[i*2] * math.cos(ang)
                im -= o[i*2] * math.sin(ang)
            return math.hypot(re, im) / 1024.0
        m_f = dft_mag(f_in)
        m_a = dft_mag(f_alias)
        print(f"  f_in={f_in:6.0f} Hz os={os_m}: |X(f_in)|={20*math.log10(m_f+1e-30):+7.2f} dB, |X(alias {f_alias:.0f}Hz)|={20*math.log10(m_a+1e-30):+7.2f} dB")

print("\n=== 2. EXTRACT PURE os=1 IMPULSE RESPONSE WITH flavor=0 (IDENTITY!) ===")
imp = array.array("f", [0.0] * (512 * 2))
imp[100 * 2] = 1.0
ov_os_id = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
o_os = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov_os_id)
h = [o_os[i*2] for i in range(100, 149)]
print("  h[0..48] for flavor=0, os=1 (len=49):")
for k in range(25):
    sym_diff = h[k] - h[48 - k]
    print(f"    h[{k:2d}]={h[k]:+.10f} ({hex(f2u(h[k]))})  h[{48-k:2d}]={h[48-k]:+.10f}  diff={sym_diff:+.3e}")
print(f"  sum(h) = {sum(h):.12f}")

# Check if os=1 with flavor=0 is 100% LTI (compare with vDSP_conv / scalar conv on random noise)
# AND check if os=1 with flavor=1 on loud impulse (amp=1.0) equals:
#   Hypothesis A: upsample 2x (FIR_up) -> saturate at 2x -> downsample 2x (FIR_dn)
#   Hypothesis B: FIR_49 -> saturate at 1x (no, Test 1 above will already prove A vs B!)
# Let's check exact frequency response of h[0..48] (DFT magnitude in dB)
print("  Frequency response |H_os1(f)| (dB):")
for f in [0, 5000, 10000, 14000, 15000, 16000, 16500, 17000, 18000, 19000, 20000, 22000, 24000]:
    z = sum(h[k] * cmath.exp(-1j * 2 * math.pi * f * k / 48000.0) for k in range(49))
    print(f"    f={f:5d} Hz: {20*math.log10(abs(z)+1e-30):+8.3f} dB")

print("\n=== 3. EXTRACT DE-ESSER PRE-EMPHASIS & DE-EMPHASIS RESPONSE ===")
# Genius trick: For y = H_de( c1*u - c3*u^3 ) where u = H_pre(x):
# Feed a single sine x(n) = A * cos(w*n) (quiet enough that c3*u^3 is small, loud enough to measure!):
#   u(n) = A * |H_pre(f)| * cos(w*n + phi)
#   u(n)^3 = (3/4)*A^3*|H_pre|^3*cos(...) + (1/4)*A^3*|H_pre|^3*cos(3*w*n + 3*phi)
# Look at the FUNDAMENTAL amplitude loss:
#   Y(f) = H_de(f) * (c1 * H_pre(f) * A - (3/4) * c3 * |H_pre(f)|^2 * H_pre(f) * A^3)
# Since H_de(f) * H_pre(f) = 1:
#   Y(f) / (c1 * A) = 1 - (3/4) * (c3 / c1) * |H_pre(f)|^2 * A^2 !!
# SO MEASURING FUNDAMENTAL COMPRESSION AT FREQUENCY f DIRECTLY MEASURES |H_pre(f)|^2 !!
print("  Measuring |H_pre(f)| in dB via fundamental compression (os=0, flavor=1, de=12, MS=20):")
N_de = 2048
for f in [500, 1000, 2000, 4000, 6000, 8000, 9000, 10000, 11000, 12000, 14000, 16000, 20000]:
    # Run at two amplitudes: A_lo = 0.001 (pure linear) and A_hi = 0.1 (cubic term ~1e-3..1e-1, keeps u < 0.5)
    # Use a single block of 512 frames (after 512 warmup? Wait: keep bs=2048 so S=1.0! Wait: 2048 > 1381 for LF, so add 10kHz or check S!)
    # Even simpler: use bs=512, only 1 block of 512 frames (so detector NEVER activates, S=1.0 ALWAYS!!), and take DFT over frames 256..512!
    M = 512
    def run_amp(A):
        s = array.array("f", [0.0] * (M * 2))
        for i in range(M):
            v = A * math.cos(2 * math.pi * f * i / 48000.0)
            s[i*2] = v; s[i*2+1] = v
        ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 12), ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0)]
        o = oracle.run_box("ControlFreakHF", s, in_ch=2, block_size=512, overrides=ov)
        # DFT on Hann-windowed [256..512]
        re = im = 0.0
        for i in range(256, 512):
            w = 0.5 * (1.0 - math.cos(2*math.pi*(i-256)/256.0))
            ang = 2 * math.pi * f * i / 48000.0
            re += w * o[i*2] * math.cos(ang)
            im -= w * o[i*2] * math.sin(ang)
        return math.hypot(re, im) / A
    g_lo = run_amp(0.001)
    g_hi = run_amp(0.08)
    # 1 - g_hi/g_lo = (3/4)*(c3/c1)*|H_pre(f)|^2 * (0.08^2 - 0.001^2)
    c1 = 1.011726737; c3 = 0.1534217
    drop = 1.0 - g_hi / g_lo
    hpre2 = drop / (0.75 * (c3 / c1) * (0.08**2 - 0.001**2))
    hpre_db = 10.0 * math.log10(max(hpre2, 1e-12))
    print(f"    f={f:5d} Hz: drop={drop:.6f} -> |H_pre(f)| = {hpre_db:+7.3f} dB")

print("\n=== 4. CHECK WHETHER DE-ESSER IS INSIDE OR OUTSIDE OVERSAMPLING (os=1, de=12) ===")
# Compare (os=1, de=12, flavor=0) impulse response vs (os=1, de=0, flavor=0) impulse response!
# If DeEsser is OUTSIDE OS, H_de * H_os * H_pre == H_os (to ~1e-7)!
# If DeEsser is INSIDE OS (at 2x rate!), wait: even then H_de * H_pre == 1 at 2x rate, so at flavor=0 both ~cancel!
# Instead test on a LOUD 18 kHz sine (amp=0.5): if DeEsser is OUTSIDE OS, it boosts 18kHz BEFORE the 17kHz OS LPF,
# wait no, LPF cuts 18kHz before saturator either way; better: check 10 kHz sine with (de=12, os=1) vs (de=12, os=0)!
# Even better: check the tiny ~1e-8 residual tail of (flavor=0, de=12, os=1) vs (flavor=0, de=12, os=0)!
ov_os_de = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 12), ("ControlFreakHF", 10, 0)]
o_os_de = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov_os_de)
print("  flavor=0 os=1 de=12 vs de=0:", oracle.fmt_cmp("os1_de", oracle.compare_f32(o_os, o_os_de)))
# Check first nonzero lag of (o_os_de - o_os)
diffs_osde = [(i - 100, o_os_de[i*2] - o_os[i*2]) for i in range(512) if o_os_de[i*2] != o_os[i*2]]
print(f"  diffs count={len(diffs_osde)}, first 10 lags: {[(l, f'{d:+.3e}') for l, d in diffs_osde[:10]]}")
