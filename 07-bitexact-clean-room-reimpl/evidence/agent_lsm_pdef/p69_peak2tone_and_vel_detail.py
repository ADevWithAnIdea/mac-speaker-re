import sys, os, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

PID_EN_PEAK = 1048580
PID_EN_DISP = 1048581
PID_EN_VEL  = 1048582
PID_EN_TEMP = 1048583
PID_EN_CURR = 1048584
PID_COMP_RES = 1048587
PID_FAST_PK = 1048590
PID_MAX_VEL_ATT = 1058838

def snr_db(ref, pred):
    num = sum(r*r for r in ref)
    den = sum((r-p)*(r-p) for r, p in zip(ref, pred))
    if den == 0.0: return float('inf'), 0.0
    return 10.0 * math.log10(num / den), max(abs(r-p) for r, p in zip(ref, pred))

params = oracle.get_box_params("AID37_general", "LSM")

def run_pair(x4, ov, n_frames):
    # Oracle
    y_or = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256,
                          protection="default", pilot="off", overrides=ov)
    # Stage10b
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov)
    y_pr = st.process_interleaved(x4, in_ch=4, block_size=256)
    return y_or[0::4], y_pr[0::4]

# 1) Inspect PeakOnly 2-tone (450 + 900 Hz) block by block!
print("=== 1. PeakOnly 2-tone (450 + 900 Hz) ===")
N = 8192
x4 = array('f', [0.0]*(4*N))
for i in range(N):
    env = min(1.0, i / 500.0)
    s = env * (0.90 * math.sin(2*math.pi*450.0*i/48000.0) + 0.70 * math.sin(2*math.pi*900.0*i/48000.0))
    x4[4*i] = s

ov_pk = [
    ("LSM", PID_EN_TEMP, 0.0), ("LSM", PID_EN_DISP, 0.0),
    ("LSM", PID_EN_VEL, 0.0), ("LSM", PID_EN_PEAK, 1.0),
    ("LSM", PID_EN_CURR, 0.0), ("LSM", PID_FAST_PK, 0.0),
    ("LSM", PID_COMP_RES, 0.0),
]
# Also get unlim (Poff)
y_unlim = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256,
                         protection="off", pilot="off",
                         overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
y_or, y_pr = run_pair(x4, ov_pk, N)
s_db, ma = snr_db(y_or, y_pr)
print(f"Overall: SNR={s_db:.2f} dB, max_abs={ma:.6e}")

# Per-block errors + 2-tone Demodulation (450 Hz and 900 Hz)
def fit_2tone(sig, f1, f2, i0, i1):
    # Least squares for a1*sin + b1*cos + a2*sin + b2*cos
    # Use simple DFT inner products over window [i0:i1]
    # Better: solve 4x4 normal equations!
    basis = []
    for i in range(i0, i1):
        w1 = 2*math.pi*f1*i/48000.0
        w2 = 2*math.pi*f2*i/48000.0
        basis.append((math.sin(w1), math.cos(w1), math.sin(w2), math.cos(w2)))
    A = [[0.0]*4 for _ in range(4)]
    b = [0.0]*4
    for k, row in enumerate(basis):
        y = sig[i0+k]
        for r in range(4):
            b[r] += row[r]*y
            for c in range(4):
                A[r][c] += row[r]*row[c]
    # Gaussian elimination
    for r in range(4):
        piv = A[r][r]
        for c in range(r, 4): A[r][c] /= piv
        b[r] /= piv
        for r2 in range(4):
            if r2 != r:
                f = A[r2][r]
                for c in range(r, 4): A[r2][c] -= f*A[r][c]
                b[r2] -= f*b[r]
    amp1 = math.hypot(b[0], b[1])
    amp2 = math.hypot(b[2], b[3])
    return amp1, amp2

for blk in range(12):
    i0, i1 = blk*256, (blk+1)*256
    me = max(abs(y_or[i]-y_pr[i]) for i in range(i0, i1))
    mi = max(range(i0, i1), key=lambda i: abs(y_or[i]-y_pr[i]))
    u1, u2 = fit_2tone(y_unlim, 450.0, 900.0, i0+160, i1)
    o1, o2 = fit_2tone(y_or, 450.0, 900.0, i0+160, i1)
    p1, p2 = fit_2tone(y_pr, 450.0, 900.0, i0+160, i1)
    go1 = o1/u1 if u1 > 1e-3 else 1.0
    go2 = o2/u2 if u2 > 1e-3 else 1.0
    gp1 = p1/u1 if u1 > 1e-3 else 1.0
    gp2 = p2/u2 if u2 > 1e-3 else 1.0
    print(f"blk {blk:2d} [{i0:4d}..{i1-1:4d}]: max_err={me:.5e} @i={mi:4d}(k={mi-i0:3d}) | g_or=({go1:.6f},{go2:.6f}) g_pr=({gp1:.6f},{gp2:.6f})")

# Also inspect blk 2 sample-by-sample error!
print("\nPeakOnly 2-tone blk 2 (512..767) sample diffs (every 16 samples):")
for k in range(0, 256, 16):
    i = 512 + k
    print(f"  k={k:3d} i={i}: unlim={y_unlim[i]:+.6f} or={y_or[i]:+.6f} pr={y_pr[i]:+.6f} err={y_or[i]-y_pr[i]:+.6e}")

# Also inspect blk 1 (256..511) where y_unlim first becomes non-zero (delay = 352)!
print("\nPeakOnly 2-tone blk 1 (352..511) around onset:")
for k in range(96, 256, 16):
    i = 256 + k
    print(f"  k={k:3d} i={i}: unlim={y_unlim[i]:+.6f} or={y_or[i]:+.6f} pr={y_pr[i]:+.6f} err={y_or[i]-y_pr[i]:+.6e}")

# 2) Inspect VelOnly 521+600 (CR=0 and CR=1) and VelOnly saturated 521 Hz!
print("\n=== 2. VelOnly 521+600 (CR=0) ===")
x4v = array('f', [0.0]*(4*N))
for i in range(N):
    x4v[4*i] = 0.20*math.sin(2*math.pi*521.0*i/48000.0) + 0.10*math.sin(2*math.pi*600.0*i/48000.0)
ov_v0 = [
    ("LSM", PID_EN_TEMP, 0.0), ("LSM", PID_EN_DISP, 0.0),
    ("LSM", PID_EN_VEL, 1.0), ("LSM", PID_EN_PEAK, 0.0),
    ("LSM", PID_EN_CURR, 0.0), ("LSM", PID_COMP_RES, 0.0),
]
y_un0 = oracle.run_box("LSM", x4v, in_ch=4, mvsc=1.0, block_size=256,
                       protection="off", pilot="off",
                       overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
yo0, yp0 = run_pair(x4v, ov_v0, N)
print("CR=0 SNR=%.2f dB max_abs=%.6e" % snr_db(yo0, yp0))
for blk in range(1, 10):
    i0, i1 = blk*256, (blk+1)*256
    me = max(abs(yo0[i]-yp0[i]) for i in range(i0, i1))
    u1, u2 = fit_2tone(y_un0, 521.0, 600.0, i0+160, i1)
    o1, o2 = fit_2tone(yo0, 521.0, 600.0, i0+160, i1)
    p1, p2 = fit_2tone(yp0, 521.0, 600.0, i0+160, i1)
    print(f"  blk {blk:2d}: max_err={me:.5e} | g_or=({o1/u1:.6f},{o2/u2:.6f}) g_pr=({p1/u1:.6f},{p2/u2:.6f})")

print("\n=== 3. VelOnly saturated 521 Hz @ 0.45 ===")
x4s = array('f', [0.0]*(4*N))
for i in range(N):
    x4s[4*i] = 0.45*math.sin(2*math.pi*521.0*i/48000.0)
y_uns = oracle.run_box("LSM", x4s, in_ch=4, mvsc=1.0, block_size=256,
                       protection="off", pilot="off",
                       overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
yos, yps = run_pair(x4s, ov_v0, N)
print("Sat521 full SNR=%.2f dB, steady[4096:7680] SNR=%.2f dB max_abs=%.6e" % (
    snr_db(yos, yps)[0], *snr_db(yos[4096:7680], yps[4096:7680])))
for blk in [1, 2, 3, 4, 8, 16, 20, 24]:
    i0, i1 = blk*256, (blk+1)*256
    me = max(abs(yos[i]-yps[i]) for i in range(i0, i1))
    # ratio at peak of unlim in [i0+160..i1]
    pk = max(range(i0+160, i1), key=lambda i: abs(y_uns[i]))
    print(f"  blk {blk:2d}: max_err={me:.5e} | @pk i={pk} g_or={yos[pk]/y_uns[pk]:.6f} g_pr={yps[pk]/y_uns[pk]:.6f}")
