import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

ov_pk = [
    ("LSM", 1048583, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 0.0), ("LSM", 1048580, 1.0),
    ("LSM", 1048584, 0.0), ("LSM", 1048590, 0.0),
    ("LSM", 1048587, 0.0),
]

N = 4096
# 1) Check PeakOnly 2-tone (450+900 Hz) at start=0 vs start=256!
print("=== 1. PeakOnly 2-tone (450+900 Hz) start=0 vs start=256 ===")
for start_i in [0, 256]:
    xp2 = array('f', [0.0]*(4*N))
    for i in range(start_i, N):
        env = min(1.0, (i - start_i) / 500.0)
        xp2[4*i] = env * (0.9 * math.sin(2*math.pi*450.0*(i-start_i)/fs)
                        + 0.7 * math.sin(2*math.pi*900.0*(i-start_i)/fs))
    yo = oracle.run_box("LSM", xp2, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(xp2, in_ch=4, block_size=256)[0::4]
    num = sum(r*r for r in yo)
    den = sum((r-p)*(r-p) for r,p in zip(yo, yp))
    b0 = start_i // 256
    e_blks = [max(abs(yo[i]-yp[i]) for i in range((b0+db)*256, (b0+db+1)*256)) for db in range(1, 6)]
    print(f"  start={start_i:3d}: SNR={10*math.log10(num/den):.2f} dB, max_abs={max(abs(r-p) for r,p in zip(yo,yp)):.5e} | blk+1..+5=" + " ".join(f"{e:.3e}" for e in e_blks))

# 2) Check why Oracle start=0 differed from Oracle start=256 on 80 Hz!
# Test start = 0, 1, 32, 64, 96, 128, 160, 192, 224, 255, 256
# Wait: compare Oracle(start=0)[352:] vs Oracle(start=256)[352+256:]!
print("\n=== 2. Oracle startup transient on 80 Hz (start=0 vs start=256) ===")
def make_80(s):
    x = array('f', [0.0]*(4*N))
    for i in range(s, N):
        env = min(1.0, (i - s) / 500.0)
        x[4*i] = env * 1.4 * math.sin(2*math.pi*80.0*(i - s)/fs)
    return x

yo0 = oracle.run_box("LSM", make_80(0), in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
yo1 = oracle.run_box("LSM", make_80(256), in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
yu0 = oracle.run_box("LSM", make_80(0), in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
print("yo0[512+k] - yo1[768+k] (every 8 samples in blk 2):")
for k in range(0, 176, 8):
    d = yo0[512+k] - yo1[768+k]
    g0 = yo0[512+k]/yu0[512+k] if abs(yu0[512+k]) > 0.05 else 0
    g1 = yo1[768+k]/yu0[512+k] if abs(yu0[512+k]) > 0.05 else 0
    print(f"  k={k:3d}: yu={yu0[512+k]:+.5f} g_start0={g0:.6f} g_start256={g1:.6f} diff_y={d:+.6e}")

# 3) Check 400 Hz Burst blk 8, 9, 10 — WHY was blk 9 error 3.18e-2?!
# Print peak and band decomposition on blk 8, 9 of 400 Hz Burst!
print("\n=== 3. 400 Hz Burst — why did blk 9 have 3.18e-2 error? ===")
xt = array('f', [0.0]*(4*N))
for i in range(N):
    amp = 1.5 if 1888 <= i < 1952 else 0.5
    xt[4*i] = amp * math.sin(2*math.pi*400.0*i/fs)
yu = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(xt, in_ch=4, block_size=256)[0::4]
for b in [7, 8, 9, 10, 11]:
    i0 = b*256
    pk_u = max(abs(yu[i]) for i in range(i0, i0+256))
    pk_o = max(abs(yo[i]) for i in range(i0, i0+256))
    pk_p = max(abs(yp[i]) for i in range(i0, i0+256))
    # ratio at last peak of block
    pi = max(range(i0+160, i0+256), key=lambda i: abs(yu[i]))
    print(f"  blk {b}: pk_u={pk_u:.5f} pk_o={pk_o:.5f} pk_p={pk_p:.5f} | @end g_or={yo[pi]/yu[pi]:.6f} g_pr={yp[pi]/yu[pi]:.6f}")

# 4) Test 2-tone PeakOnly with PURE Band 0 (80 Hz) + PURE Band 4 (6000 Hz) at start=512 (zero startup artifact, zero crossover overlap!)
print("\n=== 4. PURE 2-BAND WATERFILL TEST: 80 Hz (B0) + 6000 Hz (B4), start=512 ===")
def demod2(sig, f1, f2, i0, i1):
    A = [[0.0]*4 for _ in range(4)]
    b = [0.0]*4
    for i in range(i0, i1):
        w1 = 2*math.pi*f1*i/fs
        w2 = 2*math.pi*f2*i/fs
        row = (math.sin(w1), math.cos(w1), math.sin(w2), math.cos(w2))
        y = sig[i]
        for r in range(4):
            b[r] += row[r]*y
            for c in range(4): A[r][c] += row[r]*row[c]
    for r in range(4):
        piv = A[r][r]
        for c in range(r, 4): A[r][c] /= piv
        b[r] /= piv
        for r2 in range(4):
            if r2 != r:
                f = A[r2][r]
                for c in range(r, 4): A[r2][c] -= f*A[r][c]
                b[r2] -= f*b[r]
    return math.hypot(b[0], b[1]), math.hypot(b[2], b[3])

for a1, a2 in [(0.9, 0.7), (0.8, 0.8), (1.1, 0.5), (0.5, 1.1)]:
    xt = array('f', [0.0]*(4*N))
    for i in range(512, N):
        env = min(1.0, (i - 512) / 500.0)
        xt[4*i] = env * (a1 * math.sin(2*math.pi*80.0*(i-512)/fs) + a2 * math.sin(2*math.pi*6000.0*(i-512)/fs))
    yu = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    num = sum(r*r for r in yo)
    den = sum((r-p)*(r-p) for r,p in zip(yo, yp))
    snr = 10*math.log10(num/den) if den > 0 else 999
    ma = max(abs(r-p) for r,p in zip(yo, yp))
    # demod on blk 6 (steady)
    i0, i1 = 6*256, 7*256
    u1, u2 = demod2(yu, 80.0, 6000.0, i0+160, i1)
    o1, o2 = demod2(yo, 80.0, 6000.0, i0+160, i1)
    p1, p2 = demod2(yp, 80.0, 6000.0, i0+160, i1)
    print(f"  80@{a1}+6000@{a2}: SNR={snr:6.2f} dB max_abs={ma:.4e} | blk6 g_or=({o1/u1:.6f},{o2/u2:.6f}) g_pr=({p1/u1:.6f},{p2/u2:.6f})")
