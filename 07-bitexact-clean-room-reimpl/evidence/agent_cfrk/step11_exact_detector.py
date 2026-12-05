"""Step 11: Measure exact bandpass |H(f)|, exact D(n) update equation on pure zeros, and parameter dependence."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def run_sat(sig, bs=64, max_sat=20.0, flavor=1, extra=None, box="ControlFreakLF"):
    ov = [
        (box, 14, 0),
        (box, 16, 1),
        (box, 1, 0),
        (box, 19, 0),
        (box, 10, flavor),
        (box, 17, max_sat),
    ]
    if extra:
        ov.extend(extra)
    return oracle.run_box(box, sig, in_ch=2, block_size=bs, overrides=ov)

q = array.array("f", [2.0**-14, 0.0] + [0.0]*1022)
c1 = run_sat(q, bs=512)[0] / (2.0**-14)
c3_max = c1 - run_sat(array.array("f", [1.0, 1.0]*16), bs=16)[0]

def s_db_from_y(x, y):
    c3 = (c1*x - y) / (x**3)
    return 10.0 * math.log10(max(c3 / c3_max, 1e-12))

print("=== 1. PURE ZEROS FOLLOWED BY SINGLE PROBE x=1.0 AT n=1536 ACROSS bs=1..512 ===")
# Zero transient! Reveals exact smoother equation!
for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
    M = 2048
    s = array.array("f", [0.0] * (M * 2))
    s[1536 * 2] = 1.0
    s[1536 * 2 + 1] = 1.0
    o = run_sat(s, bs=bs)
    sdb = s_db_from_y(1.0, o[1536 * 2])
    print(f"  bs={bs:3d}: S_dB(1536 after 1536 zeros) = {sdb:+10.6f}")

print("\n=== 2. PURE ZEROS: EXACT ONSET & SETTLE AT bs=1 ===")
# Put a single probe x=1.0 at frame P (fresh run for each P around onset & settle!)
for P in [1375, 1378, 1379, 1380, 1381, 1382, 1385, 1400, 1500, 1600, 1700, 1800, 1900, 1945, 1946, 1947, 1948, 1949, 1950]:
    s = array.array("f", [0.0] * ((P + 1) * 2))
    s[P * 2] = 1.0
    s[P * 2 + 1] = 1.0
    o = run_sat(s, bs=1)
    sdb = s_db_from_y(1.0, o[P * 2])
    # Also compute -120 * (1 - exp(-P/4800))
    d_est = -120.0 * (1.0 - math.exp(-P / 4800.0))
    print(f"  P={P:4d}: S_dB={sdb:+10.6f} | -120*(1-exp(-P/4800))={d_est:+9.5f} -> 0.5*(D+30)={0.5*(d_est+30):+9.5f}")

print("\n=== 3. DOES DETECTOR DEPEND ON DeEsser freq (id=18) OR Q (id=20)? ===")
N = 32000
s10k = array.array("f", [0.0] * (N * 2))
for i in range(N):
    v = 0.9 * (1.0 + 0.03 * math.cos(2 * math.pi * 10000.0 * i / 48000.0))
    s10k[i*2] = v; s10k[i*2+1] = v
for dfreq, dq in [(10000, 1.0), (5000, 1.0), (2000, 1.0), (10000, 5.0)]:
    o = run_sat(s10k, bs=64, extra=[("ControlFreakLF", 18, dfreq), ("ControlFreakLF", 20, dq)])
    sdb = s_db_from_y(s10k[(N-64)*2], o[(N-64)*2])
    print(f"  de_freq={dfreq:5d}, de_Q={dq:3.1f}: S_dB={sdb:+9.5f}")

print("\n=== 4. MAP EXACT |H(f)| IN dB ACROSS 200..23500 Hz ===")
# For each freq f, choose amplitude a so S_dB lands cleanly inside (-4.5, -0.5) dB!
# Then D = -30 + 2*S_dB, and since input AC/DC RMS ratio is a/sqrt(2), |H(f)|_dB = D - 20*log10(a/sqrt(2))!
test_pts = [
    (500, 1.0), (1000, 1.0), (1500, 1.0), (2000, 1.0), (2500, 1.0),
    (3000, 0.5), (4000, 0.2), (5000, 0.1), (6000, 0.06), (7000, 0.04),
    (8000, 0.03), (9000, 0.03), (9500, 0.03), (10000, 0.03), (11000, 0.03),
    (12000, 0.03), (14000, 0.04), (16000, 0.06), (18000, 0.12), (20000, 0.3),
    (21000, 0.6), (22000, 1.0), (23000, 1.0),
]
for f, a in test_pts:
    s = array.array("f", [0.0] * (N * 2))
    scale = 0.8 / (1.0 + a)
    for i in range(N):
        v = scale * (1.0 + a * math.cos(2 * math.pi * f * i / 48000.0))
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=64)
    sdb = s_db_from_y(s[(N-64)*2], o[(N-64)*2])
    # Fullband RMS = sqrt(1 + a^2/2), AC RMS = a/sqrt(2)
    ac_over_full_db = 10.0 * math.log10((a*a / 2.0) / (1.0 + a*a / 2.0))
    ac_over_dc_db = 20.0 * math.log10(a / math.sqrt(2.0))
    if -4.95 < sdb < -0.05:
        D = -30.0 + 2.0 * sdb
        H_vs_full = D - ac_over_full_db
        H_vs_dc = D - ac_over_dc_db
        print(f"  f={f:5d} Hz a={a:4.2f}: S_dB={sdb:+8.4f} -> D={D:+8.4f} | H_full={H_vs_full:+8.4f} dB  H_dc={H_vs_dc:+8.4f} dB")
    else:
        print(f"  f={f:5d} Hz a={a:4.2f}: S_dB={sdb:+8.4f} (clamped)")
