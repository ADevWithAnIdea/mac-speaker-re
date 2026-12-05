import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
for pid in [1048577, 1048592, 1048593, 1048594]:
    print(pid, params[pid])

fs = 48000.0
N = 4096
# 1. Sweep 1048592 on steady 521 Hz and steady 4000 Hz!
ov_base = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 60.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ("LSM", 1048577, 5.0),
]
print("\n=== Sweep SpeakerResponseLookAhead (1048592) on steady 4000 Hz & 521 Hz ===")
for freq, amp in [(4000.0, 1.0), (521.0, 0.5)]:
    x = array('f', [0.0]*(4*N))
    for i in range(N): x[4*i] = amp * math.sin(2.0*math.pi*freq*i/fs)
    vals = []
    for la in [0.0, 1.0, 16.0, 32.0, 33.0, 48.0, 64.0, 96.0, 128.0]:
        y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                           overrides=ov_base + [("LSM", 1048592, la)])[0::4]
        # measure RMS on blk 12
        rms = math.sqrt(sum(y[i]*y[i] for i in range(12*256, 13*256))/256.0) / (amp/math.sqrt(2.0))
        vals.append(f"la={la:g}:{rms:.5f}")
    print(f"  f={freq:6.1f}: " + "  ".join(vals))

# 2. Check our own H_v(u_band[4]) on mk_hf(1968) vs mk_hf(1954) vs mk_hf(2000) — DOES b9's zero-init H_v ALSO have a hole at r=+16..+24?!
rdc = params[12289]["val"]; bl = params[12292]["val"]; mms = params[12293]["val"]*1e-3
rms_m = params[12294]["val"]; kms = params[12295]["val"]; vfs = params[1058816]["val"]
vlim0 = params[1058825]["val"]
g0 = bl/(rdc*mms); d1 = (rms_m + bl*bl/rdc)/mms; w0_sq = kms/mms
K = 2.0*fs; a0 = K*K + d1*K + w0_sq
a1 = 2.0*(w0_sq - K*K)/a0; a2 = (K*K - d1*K + w0_sq)/a0; bv0 = (g0*K)/a0

# Build exact 320-tap h_band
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

print("\n=== Check peak |v_band[4]| of mk_hf(imp) inside [win_start..win_end] for various win_start! ===")
for imp in [1951, 1952, 1954, 1956, 1960, 1968, 1976, 1984, 1992, 1996, 2000]:
    # compute u_band[4][t_out] for t_out in [2200..2800]
    x_in = [0.0]*N
    for k in range(-4, 5):
        win = 0.5*(1.0 + math.cos(math.pi*k/4.0))
        x_in[imp+k] = 8.0 * win * math.cos(2.0*math.pi*6000.0*k/fs)
    # u_band[4] at t_out = sum_{lag_u=-159..160} x_in[t_out - 352 + lag_u] * H[4][lag_u+159]
    # Test starting H_v at t_start = 2304 (b9+0), 2336 (b9+32), 2352 (b9+48)
    peaks = []
    for ts in [2304, 2336, 2352]:
        z1=z2=0.0; pk = 0.0
        for t_out in range(ts, ts+416):
            u4 = 0.0
            base_idx = t_out - 352
            for lag_u in range(-159, 161):
                ii = base_idx + lag_u
                if imp-4 <= ii <= imp+4:
                    u4 += x_in[ii] * H[4][lag_u+159]
            vv = u4 * vfs
            y = bv0*vv + z1; z1 = -a1*y + z2; z2 = -bv0*vv - a2*y
            if abs(y) > pk: pk = abs(y)
        peaks.append(vlim0/pk if pk > vlim0 else 1.0)
    print(f"  imp={imp} (b9+{imp+352-2304:+3d}): g_pred(ts=b9+0)={peaks[0]:.5f}  (ts=b9+32)={peaks[1]:.5f}  (ts=b9+48)={peaks[2]:.5f}")
