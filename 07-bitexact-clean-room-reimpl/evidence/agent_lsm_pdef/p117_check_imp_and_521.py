import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms_m = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
vlim0 = params[1058825]["val"]
g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0

# 1. Print what ps=0, P=160 gives on imp=1951..2048!
ks = [1, 3, 4, 6, 13]
W = [[0.0]*161 for _ in range(5)]
for k in range(161):
    if k <= ks[0]: W[0][k] = 1.0
    elif k >= ks[4]: W[4][k] = 1.0
    else:
        for b in range(4):
            if ks[b] <= k <= ks[b+1]:
                t = (k - ks[b]) / float(ks[b+1] - ks[b])
                W[b][k] = 0.5*(1.0 + math.cos(math.pi*t))
                W[b+1][k] = 0.5*(1.0 - math.cos(math.pi*t))
                break
H = []
for b in range(5):
    hb = []
    for lag in range(-159, 161):
        s = W[b][0] + W[b][160]*(-1.0 if (lag & 1) else 1.0)
        for k in range(1, 160):
            s += 2.0*W[b][k]*math.cos(2.0*math.pi*k*lag/320.0)
        hb.append(s/320.0)
    H.append(hb)

def ub_imp(b, t_out, i_imp):
    lag_out = t_out - (i_imp + 352)
    lag_u = -lag_out
    if -159 <= lag_u <= 160: return 2.0 * H[b][lag_u + 159]
    return 0.0

# WAIT A SECOND! On imp=2000 (b9+48), what is the ACTUAL time of the peak of v_band[4] when H_v starts at b9+0?!
print("=== On imp=2000 (b9+48), print max |v_band[4]| on [0..415], [48..415], [160..415] ===")
for imp in [1951, 1952, 1984, 1996, 2000, 2048, 2112]:
    tb = 9*256; z1=z2=0.0
    v4 = []
    for r in range(0, 448):
        vv = ub_imp(4, tb+r, imp)*vfs
        y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
        v4.append(y)
    p0 = max(abs(x) for x in v4[0:448])
    p48 = max(abs(x) for x in v4[48:448])
    p160 = max(abs(x) for x in v4[160:448])
    print(f"  imp={imp} (b9+{imp+352-2304:+3d}): max[0:]={p0:.4f} (g={vlim0/p0:.3f})  max[48:]={p48:.4f} (g={min(1,vlim0/p48):.3f})  max[160:]={p160:.4f} (g={min(1,vlim0/p160):.3f})")

# 2. Check PeakOnly & VelOnly FULL 5-BAND simulation on 521 Hz (saturated & amp=0.5) with ps=0, P=160, we=416!
# Use stage10b's exact 320-tap filterbank + ps=0, P=160, we=416 + NO g_prev_wf!
ov_v = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]
# Wait: ALSO check Oracle on 521 Hz with DEFAULT 1058839=1, 1058840=1, 1058838=11, FastRel=200ms!
# Check the EXACT SNR of ps=0, P=160, we=416 on 4000 Hz, 1950 Hz, 450 Hz, 600 Hz, 521 Hz!
N = 8192
ov_def = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
]
# Check why 521 Hz amp=0.5 had 0.0415 0.0383 0.0407 0.0384 in p114: measure EACH BAND gain g[0..4] on 521 Hz!
# Actually even simpler: run 521 Hz (amp=0.5) with ov_v, and ALSO with 1058839=1, 1058840=1!
for name, ov in [("all bands active (39=0,40=0)", ov_v), ("ignore low+high (39=1,40=1)", [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 1.0), ("LSM", 1058840, 1.0),
    ("LSM", 1048577, 5.0),
])]:
    x = array('f', [0.0]*(4*4096))
    for i in range(4096): x[4*i] = 0.5 * math.sin(2.0*math.pi*521.0*i/fs)
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    gs = []
    for blk in range(4, 15):
        num = den = 0.0
        for k in range(200, 255):
            t = blk*256+k
            u = 0.5 * math.sin(2.0*math.pi*521.0*(t - 352)/fs)
            num += y[t]*u; den += u*u
        gs.append(num/den)
    print(f"\n521 Hz ({name}):")
    print("  b4..14: " + " ".join(f"{v:.5f}" for v in gs))
