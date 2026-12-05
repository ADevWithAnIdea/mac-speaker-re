"""Probe 169: Directly solve Oracle's EXACT 5-band VelOnly waterfill/gain-allocation law!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; BS = 256; N = 4096; pb = 1034 * 1024
ov_v0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_00 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
PROBES = [150.0, 450.0, 600.0, 900.0, 1950.0]

def get_5g_oracle(x_base, ov, blk=12, eps=1e-5):
    yr0 = oracle.run_box("LSM", x_base, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    gs = []
    for pf in PROBES:
        xb = array.array("f", x_base)
        xo = array.array("f", [0.0]*(4*N))
        w = 2.0 * math.pi * pf / fs
        for i in range(N):
            v = eps * math.sin(w * i)
            xb[4*i+0] += v; xo[4*i+0] = v
        yr = oracle.run_box("LSM", xb, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        yu = oracle.run_box("LSM", xo, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_00)[0::4]
        nr = den = 0.0; base = blk * BS
        for k in range(180, 256):
            u = yu[base+k]; nr += (yr[base+k] - yr0[base+k])*u; den += u*u
        gs.append(nr / den)
    return gs

# Compute exact H_v(f) magnitude (m/s per FS unit)
mb = 12288
rdc = params[mb+1]["val"]; bl = params[mb+4]["val"]; mms = params[mb+5]["val"]*1e-3
rms = params[mb+6]["val"]; kms = params[mb+7]["val"]; vfs = params[pb]["val"]
vlim = params[pb+9]["val"]
def hv_mag(freq):
    w = 2*math.pi*freq
    denom = rdc * complex(rms, w*mms - kms/w) + bl*bl
    return abs(bl / denom) * vfs

# Also compute exact 5-band W_b(f) from p167 (320-pt raised cosine)!
def wb_exact(freq):
    df = fs / 320.0
    ks = [int(round(params[pb+17+b]["val"] / df)) for b in range(5)]
    W = [[0.0]*161 for _ in range(5)]
    for k in range(161):
        if k <= ks[0]: W[0][k] = 1.0
        elif k >= ks[4]: W[4][k] = 1.0
        else:
            for b in range(4):
                if ks[b] <= k <= ks[b+1]:
                    t = (k - ks[b]) / float(ks[b+1] - ks[b])
                    c = 0.5 * (1.0 + math.cos(math.pi * t))
                    W[b][k] = c; W[b+1][k] = 1.0 - c
                    break
    # DTFT of 319-tap symmetric FIR h_b[lag] (lag = -159..159)
    res = []
    for b in range(5):
        # h_b[lag] = (1/320) * (W[b][0] + 2*sum_{k=1..159} W[b][k]*cos(2*pi*k*lag/320) + W[b][160]*cos(pi*lag))
        val = 0.0
        w = 2.0 * math.pi * freq / fs
        for lag in range(-159, 160):
            h = W[b][0] + W[b][160] * (1.0 if lag % 2 == 0 else -1.0)
            for k in range(1, 160):
                h += 2.0 * W[b][k] * math.cos(2.0 * math.pi * k * lag / 320.0)
            h /= 320.0
            val += h * math.cos(w * lag)
        res.append(val)
    return res

print(f"v_lim = {vlim:.6f} m/s")
print("\n=== 1. Sweep amp at 200Hz (default VelIgnoreLow=1) AND 1000Hz (default VelIgnoreHigh=1)! ===")
for freq, amps in [(200.0, [0.35, 0.45, 0.55, 0.65, 0.80, 1.00]), (1000.0, [0.15, 0.25, 0.35, 0.55, 0.80])]:
    ws = wb_exact(freq)
    hv = hv_mag(freq)
    print(f"\n  --- f={freq:.0f}Hz  |Hv|={hv:.5f}  W=[{', '.join(f'{w:+.4f}' for w in ws)}] ---")
    for amp in amps:
        x = array.array("f", [0.0]*(4*N))
        for i in range(512, N): x[4*i+0] = amp * math.sin(2*math.pi*freq*(i-512)/fs)
        gs = get_5g_oracle(x, ov_v0)
        vt = amp * hv
        v_sum = sum(gs[b]*ws[b]*vt for b in range(5))
        v_123 = sum(gs[b]*ws[b]*vt for b in (1,2,3))
        print(f"    amp={amp:.2f} (v_tot={vt:.4f}, L/v={vlim/vt:.4f}): g=[{', '.join(f'{g:.4f}' for g in gs)}] | v_all={v_sum:.5f} v_123={v_123:.5f}")

print("\n=== 2. Check 2-tone (150Hz@0.80 [pure B0] + 600Hz@0.05 [pure B2]) with VelIgnoreLow=1 vs 0! ===")
# PURE B0 + PURE B2! Zero filterbank leakage!
# 150Hz@0.80 -> v_0 = 0.80 * hv(150) = 0.088 m/s (2x v_lim!)
# 600Hz@0.05 -> v_2 = 0.05 * hv(600) = 0.030 m/s (< v_lim!)
# If Oracle EXCLUDES v_0: B2 MUST stay 1.000! If Oracle INCLUDES v_0: B2 MUST be cut!!
for amp0 in [0.0, 0.40, 0.80, 1.20]:
    for amp2 in [0.03, 0.06, 0.12]:
        x = array.array("f", [0.0]*(4*N))
        for i in range(512, N):
            x[4*i+0] = amp0 * math.sin(2*math.pi*150.0*(i-512)/fs) + amp2 * math.sin(2*math.pi*600.0*(i-512)/fs)
        gs = get_5g_oracle(x, ov_v0)
        v0 = amp0 * hv_mag(150.0); v2 = amp2 * hv_mag(600.0)
        print(f"  150@{amp0:.2f}(v0={v0:.4f}) + 600@{amp2:.2f}(v2={v2:.4f}): g=[{', '.join(f'{g:.4f}' for g in gs)}]  v0+g2*v2={v0+gs[2]*v2:.5f}  g2*v2={gs[2]*v2:.5f}")
