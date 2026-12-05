"""Step 32: (1) Extract all 48 taps of 4x TruePeak filter & test on system_sounds TP=1,
(2) Crack Limiter -2.32e-6 factor & 0 ULP, (3) Crack DeEsser exact formula to 0 ULP."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

T_lf = 10.0 ** (-3.0 / 20.0)
ov_tp1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
ov_tp0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0)]

print("=== 1. EXTRACT ALL 48 TAPS OF 4x TRUE-PEAK FILTER (PHASES 1/8, 3/8, 5/8, 7/8) ===")
# Phase 1/8 (offset +1/8 from k=0): maximize with [2.0, +0.4] @100,101
def extract_phase(a, b, eps=0.01):
    taps = []
    for k in range(-6, 8):
        pks = []
        for sign in [+1.0, -1.0]:
            s = array.array("f", [0.0] * (512 * 2))
            for i in range(512): s[i*2+1] = 0.5
            s[100*2] = a; s[101*2] = b
            s[(100 + k)*2] += sign * eps
            o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov_tp1)
            gmin = min(o[i*2+1]*2.0 for i in range(100, 160))
            pks.append(T_lf / gmin)
        taps.append((k, (pks[0] - pks[1]) / (2.0 * eps)))
    return taps

p18 = extract_phase(2.0, 0.4, eps=0.01)  # Phase 1/8
p38 = extract_phase(2.0, 1.2, eps=0.01)  # Phase 3/8
print("  Phase 1/8 (k=-6..+7):")
for k, v in p18:
    if abs(v) > 1e-6: print(f"    k={k:+3d}: {v:+.8f}")
print(f"    sum(p18) = {sum(v for _, v in p18):.8f}")
print("  Phase 3/8 (k=-6..+7):")
for k, v in p38:
    if abs(v) > 1e-6: print(f"    k={k:+3d}: {v:+.8f}")
print(f"    sum(p38) = {sum(v for _, v in p38):.8f}")

# Interleave into 48-tap (or 52-tap) 4x symmetric filter!
# For k=-5..+6 (12 taps per phase):
#   Phase 1/8 at k corresponds to offset (k - 1/8)? Wait: peak of [2.0, 0.4] is at t = 100 + 1/8 -> tap at sample 100+k has distance k - 1/8!
#   Let's extract k=-5..+6 for p18 and p38, and mirror for p78 and p58!
d18 = dict(p18); d38 = dict(p38)
# Check which k are nonzero:
nz18 = [k for k, v in p18 if abs(v) > 1e-5]
nz38 = [k for k, v in p38 if abs(v) > 1e-5]
print(f"  Nonzero k: p18={nz18}, p38={nz38}")

# Build 4 polyphase filters (each length 12, aligned to k=-5..+6 relative to output sample i):
# Wait: for input x[i], phase p outputs sum_{m=0..11} h_p[m] * x[i - m]!
# If p18[k] is the weight on x[100 + k] when computing output at t = 100 + 1/8:
#   y_p(i) = sum_{k=-5..+6} d_p[k] * x[i + k] -> causal version shifted by 6 samples: sum_{m=0..11} d_p[6 - m] * x[i - m]!
# Mirror phases:
#   p78[k] = p18[1 - k] (wait: distance to 100 + 7/8 is k - 7/8 = -( (1-k) - 1/8 ) -> yes! k=1 gets p18[0]=1.0523, k=0 gets p18[1]=+0.1487!)
#   p58[k] = p38[1 - k] (k=1 gets p38[0]=0.8441, k=0 gets p38[1]=0.5034!)
# Wait: also check if there's a causal delay between TP1 peak and audio!
# Earlier: on impulse at t=100, TP0 dropped at t=100..123, TP1 dropped at t=100..128 (peaking at lag +5!!)!
# So causal TP filter aligns x[i] at the start of the 12-tap buffer (m=0 -> k=+6, m=6 -> k=0, m=11 -> k=-5)!
# Test this 4-phase TruePeak filter on system_sounds active limiting cluster [95232..103424]!!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
c_start, c_end = 95232, 103424
L_sl = chs_in[0][c_start:c_end]; R_sl = chs_in[1][c_start:c_end]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
r1 = oracle.run_box("ControlFreakLF", sl, in_ch=2, block_size=512, overrides=ov_tp1)

# Construct 4 causal 12-tap phase kernels h[p][m] for m=0..11 (applied to x[i - m]):
# Check both k_max = 6 (k in -5..+6) and k_max = 5 (k in -6..+5)!
h_phases = [
    [d18.get(6 - m, 0.0) for m in range(12)], # p18 (m=6 -> k=0)
    [d38.get(6 - m, 0.0) for m in range(12)], # p38
    [d38.get(m - 5, 0.0) for m in range(12)], # p58 (m=5 -> k=0 -> d38[1], m=6 -> d38[0]? Wait: d38[1-k] with k=6-m -> 1-(6-m) = m-5!)
    [d18.get(m - 5, 0.0) for m in range(12)], # p78
]
# Wait: check lag! At impulse x[100]=2.0:
#   m=0 -> i=100 gets d18[6]=0.001? Wait: earlier TP1 started dropping at t=100 IDENTICALLY to TP0 for t=100..104,
#   and then dropped MORE at t=105..128!
#   HOLD ON!! Look back at Step 23 Section 3!!
#   For t=100..104: TP1 g(t) was IDENTICAL TO TP0 g(t) (g[100]=0.99490583, g[104]=0.92636468)!!
#   THEN at t=105 (5 samples later!!): TP1 dropped BELOW TP0 (`0.89840265` vs `0.89854142`)!!
#   THAT MEANS THE TRUE-PEAK DETECTOR TAKES max(|x[i]|, |TP_filter(x)[i]|) WHERE TP_filter HAS A 5-SAMPLE (OR 6-SAMPLE) DELAY!!
# Test BOTH: max_tp(i) = max(|x[i]|, max_p |y_p[i]|) with delay shift = 0, -1, +1!
w_hs = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
sw = sum(w_hs); w_hs = [v / sw for v in w_hs]

for use_raw in [False, True]:
    for shift in [0, 1, 2]:
        # Compute per-sample peak
        g_inst = [1.0] * M
        for i in range(M):
            pk = max(abs(L_sl[i]), abs(R_sl[i])) if use_raw else 0.0
            for ch_arr in (L_sl, R_sl):
                for hp in h_phases:
                    acc = 0.0
                    for m in range(12):
                        idx = i - m + shift
                        if 0 <= idx < M:
                            acc += hp[m] * ch_arr[idx]
                    if abs(acc) > pk:
                        pk = abs(acc)
            if pk > T_lf:
                g_inst[i] = T_lf / pk
        # Sliding min length 74
        g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
        g_sm = [sum(w_hs[k] * (g_hold[i - k] if i - k >= 0 else 1.0) for k in range(24)) for i in range(M)]
        pred = array.array("f", [0.0] * (M * 2))
        for i in range(24, M):
            pred[i*2] = f32(L_sl[i - 24] * g_sm[i])
            pred[i*2 + 1] = f32(R_sl[i - 24] * g_sm[i])
        print(f"  TP1 active cluster use_raw={str(use_raw):5s} shift={shift}: {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")

print("\n=== 2. CHECK LIMITER -2.32e-6 FACTOR NEAR THRESHOLD (pk = 1.000001..2.0 at T=0 dB) ===")
for pk in [0.99999, 1.0, 1.00001, 1.0001, 1.001, 1.01, 1.1, 1.5, 2.0]:
    s = array.array("f", [0.0] * (512 * 2))
    for i in range(512): s[i*2+1] = 0.5
    s[100*2] = pk
    ov = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, 0.0)]
    o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov)
    g_obs = o[130*2+1] * 2.0
    g_exp = min(1.0, 1.0 / pk)
    print(f"  T=0dB pk={pk:9.6f}: g_obs={g_obs:.9f} g_exp={g_exp:.9f} rel={(g_obs/g_exp - 1.0):+.3e}")

print("\n=== 3. DE-ESSER: CRACK EXACT VICANEK BANDPASS FORMULA ===")
# We know a_boost = [1.0, -0.4400622, +0.2700908] (exact Matched-Z Q=1!)
# and H_boost(z) = 1 + (G_b - 1) * H_bp(z), where observed H_bp numerator is:
#   bp_obs = [0.5298412, -0.3797053, -0.1501358] (sum = 0!)
# Test Vicanek (2016) Matched Bandpass eq (25)-(27) AND exact analog-matched Bandpass (0 at DC, 1 at f0, |H_a(pi)| at Nyquist)!
w0 = 2.0 * math.pi * 10000.0 / 48000.0
Q = 1.0; G_b = 10.0 ** (12.0 / 20.0)
zeta = 1.0 / (2.0 * Q)
r = math.exp(-zeta * w0)
a1 = -2.0 * r * math.cos(w0 * math.sqrt(1.0 - zeta*zeta))
a2 = r * r
phi0 = math.cos(w0 / 2.0) ** 2
phi1 = math.sin(w0 / 2.0) ** 2
phi2 = 4.0 * phi0 * phi1
A0 = (1 + a1 + a2)**2
A1 = (1 - a1 + a2)**2
A2 = -4 * a2

# Method A: Vicanek (2016) Section 4 Bandpass (matching |H(0)|=0, |H(w0)|=1, and |H(pi)| = exact analog |H_a(pi)|)
#   Wait: B0 = 0 (since b0+b1+b2=0)!
#   |H_bp(pi)|^2 = B1 / A1 = |H_a(pi)|^2 -> B1 = A1 * |H_a(pi)|^2
#   |H_bp(w0)|^2 = (B1*phi1 + B2*phi2) / (A0*phi0 + A1*phi1 + A2*phi2) = 1 -> B2 = (R1 - B1*phi1) / phi2!
#   From B0=0, B1=(b0-b1+b2)^2, B2=-4*b0*b2 (with b0+b1+b2=0 -> b1=-(b0+b2), so b0-b1+b2 = 2*(b0+b2) = sqrt(B1)!):
#     b0 + b2 = 0.5 * sqrt(B1)
#     b0 * b2 = -B2 / 4
#     b1 = -(b0 + b2) = -0.5 * sqrt(B1)!!
#   HOLD EVERYTHING!! CHECK THAT!!
#   From our fit: bp_obs = [0.52984, -0.37971, -0.15014]:
#     b0 + b2 = 0.37971 = -b1!
#     b0 - b1 + b2 = 0.75941 -> B1 = 0.57670!
#   Let's compute Method A (Vicanek BP matching Nyquist), Method B (Vicanek BP matching slope at w0), Method C (Vicanek BP eq 26-27 from paper)!
R1 = A0*phi0 + A1*phi1 + A2*phi2
R2 = -A0 + A1 + 4*(phi0 - phi1)*A2
# Analog |H_a(pi)|^2 for bandpass s/(Q*w0) / (s^2/w0^2 + s/(Q*w0) + 1) at s = j*pi:
x_nyq = (math.pi / w0) - (w0 / math.pi)
Ha_pi_sq = 1.0 / (1.0 + (Q * x_nyq)**2)

for name, B1, B2 in [
    ("Vicanek BP (match Nyquist |Ha(pi)|)", A1 * Ha_pi_sq, (R1 - A1*Ha_pi_sq*phi1) / phi2),
    ("Vicanek BP (paper eq 26: B2=(R1-R2*phi1)/(4*phi1^2))", R2 + 4*(phi1 - phi0)*((R1 - R2*phi1)/(4*phi1*phi1)), (R1 - R2*phi1)/(4*phi1*phi1)),
    ("Vicanek BP (b2 = -b0? no, B1=0.5767)", 0.57670, (R1 - 0.57670*phi1) / phi2),
    ("Vicanek BP (paper eq 27: R1=A0*phi0+A1*phi1+A2*phi2, R2=...)", (A0*phi0 + A1*phi1 + A2*phi2) / phi1 * 0.0 + 0.57670, 0.31819),
]:
    if B1 < 0:
        print(f"  {name}: B1<0")
        continue
    s_sum = 0.5 * math.sqrt(B1)
    disc = s_sum*s_sum + B2
    if disc < 0:
        print(f"  {name}: disc<0")
        continue
    b0_bp = 0.5 * (s_sum + math.sqrt(disc))
    b2_bp = 0.5 * (s_sum - math.sqrt(disc))
    b1_bp = -s_sum
    # Also compute H_pre = 1 / (1 + (G_b - 1)*H_bp)
    bb = [1.0 + (G_b - 1.0)*b0_bp, a1 + (G_b - 1.0)*b1_bp, a2 + (G_b - 1.0)*b2_bp]
    b_pre = [1.0/bb[0], a1/bb[0], a2/bb[0]]
    a_pre = [1.0, bb[1]/bb[0], bb[2]/bb[0]]
    print(f"  {name:52s}:")
    print(f"    bp = {[round(v, 7) for v in [b0_bp, b1_bp, b2_bp]]}  (obs: [0.5298412, -0.3797053, -0.1501358])")
    print(f"    b_pre = {[round(v, 7) for v in b_pre]}  a_pre = {[round(v, 7) for v in a_pre]}")
