import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

ov_v0 = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
]
ov_v_unlim_att = ov_v0 + [("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]

def snr_db(ref, pred):
    num = sum(r*r for r in ref)
    den = sum((r-p)*(r-p) for r, p in zip(ref, pred))
    return (10.0*math.log10(num/den) if den > 0 else 999.0), max(abs(r-p) for r, p in zip(ref, pred))

# 1. Inspect VelOnly saturated 521 Hz @ 0.45 (start=0 vs start=512)
print("=== 1. VelOnly saturated 521 Hz @ 0.45: start=0 vs start=512 ===")
N = 8192
for st_i in [0, 512]:
    x = array('f', [0.0]*(4*N))
    for i in range(st_i, N):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*(i - st_i)/fs)
    yu = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
    yo = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v0)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v0).process_interleaved(x, in_ch=4, block_size=256)[0::4]
    s_full, ma_full = snr_db(yo, yp)
    s_ss, ma_ss = snr_db(yo[4096:7680], yp[4096:7680])
    print(f"  start={st_i:3d}: full SNR={s_full:.2f} dB (max={ma_full:.4e}), steady[4096:7680] SNR={s_ss:.2f} dB (max={ma_ss:.4e})")
    b0 = st_i // 256
    for db in [1, 2, 3, 4, 8, 16, 24]:
        b = b0 + db
        i0, i1 = b*256, (b+1)*256
        me = max(abs(yo[i]-yp[i]) for i in range(i0, i1))
        pk = max(range(i0+160, i1), key=lambda i: abs(yu[i]))
        print(f"    blk {b:2d} (+{db:2d}): max_err={me:.5e}  g_or={yo[pk]/yu[pk]:.6f}  g_pr={yp[pk]/yu[pk]:.6f}")

# 2. Inspect VelOnly UNSATURATED 521 Hz @ 0.15 (start=512, MaxVelAtten=40 dB) AND 450 Hz (exact bin 3!) AND 600 Hz (exact bin 4!)
print("\n=== 2. VelOnly UNSATURATED single-bin tones (start=512, MaxVelAtten=40, IgnoreLow=0, IgnoreHigh=0) ===")
for freq, amp in [(150.0, 0.8), (450.0, 0.15), (521.0, 0.15), (600.0, 0.15), (900.0, 0.25), (4000.0, 0.80)]:
    x = array('f', [0.0]*(4*N))
    for i in range(512, N):
        env = min(1.0, (i - 512) / 500.0)
        x[4*i] = env * amp * math.sin(2*math.pi*freq*(i - 512)/fs)
    yu = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])[0::4]
    yo = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v_unlim_att)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v_unlim_att).process_interleaved(x, in_ch=4, block_size=256)[0::4]
    s_full, ma_full = snr_db(yo, yp)
    s_ss, ma_ss = snr_db(yo[4096:7680], yp[4096:7680])
    # Measure exact steady-state gain ratio g_or vs g_pr at blk 20
    pk = max(range(20*256+160, 21*256), key=lambda i: abs(yu[i]))
    go = yo[pk]/yu[pk]; gp = yp[pk]/yu[pk]
    print(f"  f={freq:6.1f} Hz (@{amp:.2f}): full={s_full:6.2f} dB, steady={s_ss:6.2f} dB (max={ma_ss:.3e}) | blk20 g_or={go:.6f} g_pr={gp:.6f} (ratio={go/gp:.6f})")

# 3. Direct test of H_v(z) frequency response! Measure exact |H_v_oracle(f)| = V_lim / (g_or * amp * V_fs) across f = 80..6000 Hz!
# Use large amp (x_norm >> 1, so L_soft = V_lim to 1e-8!) and check continuous bilinear H_v(e^{jw}) vs s-domain H_v(jw) vs pre-roll!
print("\n=== 3. Exact |H_v_oracle(f)| vs bilinear H_v(e^{jw}) vs analog H_v(jw) vs pre-roll (f=150..6000 Hz, x_norm >> 1) ===")
# Get Ch0 TS params from bank 12 (12288)
rdc = params[12289]["val"]
bl  = params[12292]["val"]
mms = params[12293]["val"] * 1e-3
rms = params[12294]["val"]
kms = params[12295]["val"]
vfs = params[1058816]["val"]
vlim0 = params[1058825]["val"]
print(f"  Ch0 TS: Rdc={rdc:.6f}, Bl={bl:.6f}, Mms={mms*1e3:.6f}g, Rms={rms:.6f}, Kms={kms:.4f}, Vfs={vfs:.4f}, Vlim0={vlim0:.8f}")

# Bilinear H_v(z) coeffs
g0 = bl / (rdc * mms)
d1 = (rms + bl*bl/rdc) / mms
w0_sq = kms / mms
K = 2.0 * fs
a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0
a2 = (K*K - d1*K + w0_sq)/a0
bv0 = (g0 * K) / a0

def hv_bilinear_mag(f):
    w = 2.0*math.pi*f/fs
    # z^-1 = e^{-jw}
    nr = bv0 * (1.0 - math.cos(2*w))
    ni = bv0 * (math.sin(2*w))
    dr = 1.0 + a1*math.cos(w) + a2*math.cos(2*w)
    di = -a1*math.sin(w) - a2*math.sin(2*w)
    return math.hypot(nr, ni) / math.hypot(dr, di)

def hv_analog_mag(f):
    w = 2.0*math.pi*f
    # H_v(jw) = (g0 * jw) / (w0_sq - w^2 + j*d1*w)
    return (g0 * w) / math.hypot(w0_sq - w*w, d1 * w)

# Measure g_or at blk 20..24 (take peak of |yu| and |yo| so zero phase bias) for exact-bin freqs!
for freq, amp in [(150.0, 1.5), (450.0, 0.5), (600.0, 0.5), (900.0, 0.8), (1950.0, 1.5), (3000.0, 2.0), (4000.0, 2.5), (6000.0, 4.0)]:
    x = array('f', [0.0]*(4*N))
    for i in range(512, N):
        env = min(1.0, (i - 512) / 500.0)
        x[4*i] = env * amp * math.sin(2*math.pi*freq*(i - 512)/fs)
    yo = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v_unlim_att)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_v_unlim_att).process_interleaved(x, in_ch=4, block_size=256)[0::4]
    # Note: in steady state, g_or holds 0.99*g_wf or releases between 0.99*g_wf and 1.00*g_wf!
    # Look at peak of yo in blk 20 (steady)
    pk_o = max(abs(yo[i]) for i in range(20*256+160, 21*256))
    pk_p = max(abs(yp[i]) for i in range(20*256+160, 21*256))
    # Estimate effective |H_v_oracle| = vlim0 / (pk_o * vfs) (ignoring 0.99 factor -> check ratio!)
    hv_or = vlim0 / (pk_o * vfs)
    hv_pr = vlim0 / (pk_p * vfs)
    hv_bi = hv_bilinear_mag(freq)
    hv_an = hv_analog_mag(freq)
    print(f"  f={freq:6.1f} Hz: pk_o={pk_o:.6f} pk_p={pk_p:.6f} | hv_or/bi={hv_or/hv_bi:.6f}  hv_or/an={hv_or/hv_an:.6f}  hv_pr/bi={hv_pr/hv_bi:.6f}")
