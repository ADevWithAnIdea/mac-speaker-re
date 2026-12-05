import sys, math, random
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0

# Ultra-clean linear E_mask meter: ME = [0, 35, 70, 120], VL = [0.05, 0.40, 0.75]
# Exact 0.01 m/s per dB across E_mask in [0, 70] dB!
ov_meter = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),
    ("LSM", 1058825, 0.05),
    ("LSM", 1058826, 0.40),
    ("LSM", 1058827, 0.75),
    ("LSM", 1058828, 0.0),
    ("LSM", 1058829, 35.0),
    ("LSM", 1058830, 70.0),
    ("LSM", 1058831, 120.0),
]

def amp_521(y0, i0, i1):
    re = im = 0.0
    M = i1 - i0
    for k in range(M):
        i = i0 + k
        w = 0.5*(1.0 - math.cos(2*math.pi*k/M))
        ph = 2*math.pi*521.0*i/fs
        re += w * y0[i] * math.cos(ph)
        im += w * y0[i] * math.sin(ph)
    return 2.0 * math.hypot(re, im) / (0.5 * M)

# Calibrate strictly with ch2 = 0 (E_mask = -20 dB < ME0 = 0 -> guaranteed V_lim = VL0!)
N_cal = 12288
x_cal = array('f', [0.0]*(4*N_cal))
for i in range(N_cal): x_cal[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
y0a = oracle.run_box("LSM", x_cal, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_meter)[0::4]
y0b = oracle.run_box("LSM", x_cal, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                     overrides=ov_meter+[("LSM", 1058825, 0.40)])[0::4]
a05 = amp_521(y0a, N_cal-4096, N_cal)
a40 = amp_521(y0b, N_cal-4096, N_cal)
amp_per_vl = (a40 - a05) / 0.35
print(f"Calibration: a(0.05)={a05:.6f}, a(0.40)={a40:.6f}, ratio={a40/a05:.4f} (expect 8.0), amp_per_vl={amp_per_vl:.6f}")

N = 24576
rng = random.Random(12345)
wn_raw = [rng.gauss(0.0, 1.0) for _ in range(N)]
rms_wn = math.sqrt(sum(v*v for v in wn_raw) / N)
wn30 = [v / rms_wn * 10.0**(-30.0/20.0) for v in wn_raw]  # -30 dBFS WN -> E_mask ~ 62 dB!

def run_emask(ch2_sig, extra_ov=None):
    x = array('f', [0.0]*(4*len(ch2_sig)))
    for i, s in enumerate(ch2_sig):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = s
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + (extra_ov or []))[0::4]
    a = amp_521(y0, len(ch2_sig)-4096, len(ch2_sig))
    vl = a / amp_per_vl
    return (vl - 0.05) * 100.0

# 1. Exact frequency weighting W_mask(f) on 500-Hz bands of WN @ -30 dBFS!
print("\n=== 1. Frequency weighting W_mask(f): [f..f+500 Hz] on WN @ -30 dBFS ===")
for f0 in [1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 12000]:
    e = run_emask(wn30, [("LSM", 1060869, float(f0)), ("LSM", 1060870, float(f0+500))])
    print(f"  [{f0:5d}..{f0+500:5d} Hz]: E_mask = {e:6.2f} dB")

# 2. Exact bandwidth scaling [5000..5000+BW] on WN @ -30 dBFS!
print("\n=== 2. Bandwidth scaling [5000..5000+BW] on WN @ -30 dBFS ===")
for bw in [100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7000]:
    e = run_emask(wn30, [("LSM", 1060869, 5000.0), ("LSM", 1060870, 5000.0 + bw)])
    print(f"  [5000..{5000+bw:5d} Hz] (BW={bw:4d} Hz): E_mask = {e:6.2f} dB")

# 3. Clean Step ODE: -60 dBFS -> -30 dBFS -> -60 dBFS (32.6 <-> 62.6 dB, 100% in linear [0..70] dB!)
print("\n=== 3. Exact Step ODE (-60 -> -30 -> -60 dBFS, linear [32.6..62.6 dB]) ===")
Nstep = 65536
rng2 = random.Random(999)
wn_s = [rng2.gauss(0.0, 1.0) for _ in range(Nstep)]
r_s = math.sqrt(sum(v*v for v in wn_s) / Nstep)
wn_s = [v / r_s for v in wn_s]

def run_step(label, db_lo, db_hi, extra_ov):
    x = array('f', [0.0]*(4*Nstep))
    g_lo = 10.0**(db_lo/20.0)
    g_hi = 10.0**(db_hi/20.0)
    for i in range(Nstep):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = (g_hi if 16384 <= i < 40960 else g_lo) * wn_s[i]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + extra_ov)[0::4]
    def em_blk(b):
        i0 = b*256
        a = amp_521(y0, i0+64, i0+256)
        return (a/amp_per_vl - 0.05) * 100.0
    atk_pts = [f"+{db}:{em_blk(64+db):.2f}" for db in [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 80]]
    rel_pts = [f"+{db}:{em_blk(160+db):.2f}" for db in [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 88]]
    print(f"  {label}:")
    print(f"    ATK: " + " ".join(atk_pts))
    print(f"    REL: " + " ".join(rel_pts))

run_step("30dB step default (Atk=0.075, Rel=0.30, Fast=15, Range=75)", -60, -30, [])
run_step("30dB step MaskAttack=0.20", -60, -30, [("LSM", 1060871, 0.20)])
run_step("30dB step MaskAttack=0.02", -60, -30, [("LSM", 1060871, 0.02)])
run_step("30dB step MaskAttackFast=5", -60, -30, [("LSM", 1060891, 5.0)])
run_step("30dB step MaskAttackFast=50", -60, -30, [("LSM", 1060891, 50.0)])
run_step("30dB step MaskAttackRange=25", -60, -30, [("LSM", 1060892, 25.0)])
run_step("30dB step MaskRelease=0.10", -60, -30, [("LSM", 1060872, 0.10)])
run_step("10dB step default (-40 -> -30)", -40, -30, [])
run_step("50dB step default (-80 -> -30)", -80, -30, [])
