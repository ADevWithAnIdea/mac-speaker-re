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

# Part A: PeakOnly 2-tone blk 2 — inspect exact u_band[1], u_band[2] and g(k) inside blk 2!
# Even cleaner: test PeakOnly with a pure 450 Hz tone whose peak crosses 1.0 in blk 2!
print("=== PART A: PeakOnly single 450 Hz tone ramped up (where does attack ramp start & what shape?) ===")
N = 4096
x1 = array('f', [0.0]*(4*N))
for i in range(N):
    env = min(1.0, i / 500.0)
    x1[4*i] = env * 1.4 * math.sin(2*math.pi*450.0*i/fs)

ov_pk = [
    ("LSM", PID_EN_TEMP, 0.0), ("LSM", PID_EN_DISP, 0.0),
    ("LSM", PID_EN_VEL, 0.0), ("LSM", PID_EN_PEAK, 1.0),
    ("LSM", PID_EN_CURR, 0.0), ("LSM", PID_FAST_PK, 0.0),
    ("LSM", PID_COMP_RES, 0.0),
]
y_u = oracle.run_box("LSM", x1, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                     overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
y_o = oracle.run_box("LSM", x1, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                     overrides=ov_pk)[0::4]
st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
y_p = st.process_interleaved(x1, in_ch=4, block_size=256)[0::4]

for blk in range(1, 6):
    i0, i1 = blk*256, (blk+1)*256
    me = max(abs(y_o[i]-y_p[i]) for i in range(i0, i1))
    pk_u = max(abs(y_u[i]) for i in range(i0, i1))
    pk_o = max(abs(y_o[i]) for i in range(i0, i1))
    print(f"450Hz blk {blk}: pk_u={pk_u:.6f} pk_o={pk_o:.6f} max_err={me:.6e}")

print("450Hz blk 2 ratio g_or = y_o/y_u vs g_pr = y_p/y_u (where |y_u|>0.2):")
for k in range(0, 256, 8):
    i = 512 + k
    if abs(y_u[i]) > 0.15:
        go = y_o[i]/y_u[i]
        gp = y_p[i]/y_u[i]
        print(f"  k={k:3d} i={i}: y_u={y_u[i]:+.5f} g_or={go:.6f} g_pr={gp:.6f} diff={go-gp:+.6e}")

# Part A2: Check PeakOnly 2-tone with DIFFERENT tone ratios (450 + 900 Hz, 450 + 2000 Hz, 450 + 6000 Hz)
# so they are in cleanly separated bands (Band 1 = 450, Band 3 = 2000, Band 4 = 6000)!
print("\n=== PART A2: PeakOnly 2-tone in CLEANLY SEPARATED BANDS (450 Hz [B1] + 6000 Hz [B4]) ===")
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

for a1, a2 in [(0.9, 0.7), (1.2, 0.3), (0.8, 0.8)]:
    xt = array('f', [0.0]*(4*N))
    for i in range(N):
        env = min(1.0, i / 500.0)
        xt[4*i] = env * (a1 * math.sin(2*math.pi*450.0*i/fs) + a2 * math.sin(2*math.pi*6000.0*i/fs))
    yu = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                        overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_pk)[0::4]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk)
    yp = st.process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    num = sum(r*r for r in yo)
    den = sum((r-p)*(r-p) for r,p in zip(yo, yp))
    snr = 10*math.log10(num/den) if den > 0 else 999
    print(f"450@{a1}+6000@{a2}: SNR={snr:.2f} dB, max_abs={max(abs(r-p) for r,p in zip(yo,yp)):.5e}")
    for blk in [2, 3, 4, 8]:
        i0, i1 = blk*256, (blk+1)*256
        u1, u2 = demod2(yu, 450.0, 6000.0, i0+160, i1)
        o1, o2 = demod2(yo, 450.0, 6000.0, i0+160, i1)
        p1, p2 = demod2(yp, 450.0, 6000.0, i0+160, i1)
        print(f"  blk {blk}: g_or=({o1/u1:.6f},{o2/u2:.6f}) g_pr=({p1/u1:.6f},{p2/u2:.6f}) | o1*a1={o1:.5f} o2*a2={o2:.5f}")

# Part B: Sat521 with MaxVelocityAttenuation = 6, 12, 20 dB (and also check Band 1 + Band 2 gains by adding a tiny probe tone at 250 Hz in Band 1!)
print("\n=== PART B: Sat521 with tiny 250 Hz probe tone in Band 1 (amplitudes = 0.01) to read g[Band 1] directly! ===")
N2 = 8192
xs = array('f', [0.0]*(4*N2))
for i in range(N2):
    xs[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs) + 0.01 * math.sin(2*math.pi*250.0*i/fs)

for att in [6.0, 12.0, 20.0]:
    ov_v = [
        ("LSM", PID_EN_TEMP, 0.0), ("LSM", PID_EN_DISP, 0.0),
        ("LSM", PID_EN_VEL, 1.0), ("LSM", PID_EN_PEAK, 0.0),
        ("LSM", PID_EN_CURR, 0.0), ("LSM", PID_COMP_RES, 0.0),
        ("LSM", PID_MAX_VEL_ATT, att),
    ]
    yu = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off",
                        overrides=[("LSM", PID_COMP_RES, 0.0)])[0::4]
    yo = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_v)[0::4]
    print(f"MaxVelAtten = {att:.1f} dB (10^(-att/20) = {10**(-att/20):.6f}):")
    for blk in [1, 2, 3, 4, 6, 8, 12, 16, 24]:
        i0, i1 = blk*256, (blk+1)*256
        u1, u2 = demod2(yu, 250.0, 521.0, i0+160, i1)
        o1, o2 = demod2(yo, 250.0, 521.0, i0+160, i1)
        print(f"  blk {blk:2d}: g_or(250Hz[B1])={o1/u1:.6f}  g_or(521Hz[B2])={o2/u2:.6f}")
