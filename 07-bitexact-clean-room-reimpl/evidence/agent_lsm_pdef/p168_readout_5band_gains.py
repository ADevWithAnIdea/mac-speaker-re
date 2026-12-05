"""Probe 168: Read out Oracle's EXACT 5-band gains g_ref[0..4] vs g_pred[0..4] using tiny orthogonal band-center probes!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; BS = 256; pb = 1034 * 1024
ov_v0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_v1 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)]
ov_00 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_01 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,1.0)]

# Exact band-center frequencies where W_b(f) == 1 and W_{j!=b}(f) == 0!
# From p167: k=1(150Hz), k=3(450Hz), k=4(600Hz), k=6(900Hz), k=13(1950Hz)
# Check: use exact non-colliding probe freqs or measure via difference y(sig + eps*p) - y(sig)!!
# DIFFERENTIAL PROBE: y(sig + eps*sin(f_b)) - y(sig) divided by eps*sin(f_b) gives EXACT g_b[t] with ZERO interference from sig!!
PROBES = [150.0, 450.0, 600.0, 900.0, 1950.0]

def measure_5g(x_base, ov, ov0, blk_list, eps=1e-4):
    N = len(x_base) // 4
    yr0 = oracle.run_box("LSM", x_base, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    yp0 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(x_base, in_ch=4, block_size=256)[0::4]
    # Add ALL 5 probes at once (they are mutually orthogonal over 320 samples, or measure cleanly via 5-freq projection on diff!)
    xp = array.array("f", x_base)
    p_sig = [array.array("f", [0.0]*N) for _ in range(5)]
    for b_idx, pf in enumerate(PROBES):
        w = 2.0 * math.pi * pf / fs
        for i in range(N):
            v = eps * math.sin(w * i)
            p_sig[b_idx][i] = v
            xp[4*i+0] += v
    yr1 = oracle.run_box("LSM", xp, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    yp1 = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(xp, in_ch=4, block_size=256)[0::4]
    # Unlim diff (for exact phase with CR=0 or CR=1!)
    x_only = array.array("f", [0.0]*(4*N))
    for i in range(N): x_only[4*i+0] = xp[4*i+0] - x_base[4*i+0]
    y_u = oracle.run_box("LSM", x_only, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov0)[0::4]

    # For each requested block, solve 5x5 least squares (or orthogonal projection over last 160 samples? No, 320 samples = exact period!)
    # Even simpler: 5 separate calls? No, 5 freqs are exact multiples of 150 Hz, so over 320 samples (or 160? no, 150Hz has 1 cycle in 320 samples)
    # Wait: just measure on [blk*256 .. blk*256+320] or do 1 call per band? 5 calls on N=4096 takes 0.05 seconds!
    out_r = {blk: [] for blk in blk_list}
    out_p = {blk: [] for blk in blk_list}
    for b_idx, pf in enumerate(PROBES):
        xb = array.array("f", x_base)
        xo = array.array("f", [0.0]*(4*N))
        w = 2.0 * math.pi * pf / fs
        for i in range(N):
            v = eps * math.sin(w * i)
            xb[4*i+0] += v; xo[4*i+0] = v
        yr = oracle.run_box("LSM", xb, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
        yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov).process_interleaved(xb, in_ch=4, block_size=256)[0::4]
        yu = oracle.run_box("LSM", xo, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov0)[0::4]
        for blk in blk_list:
            nr = np_ = den = 0.0; base = blk * BS
            for k in range(180, 256):
                u = yu[base+k]
                nr += (yr[base+k] - yr0[base+k]) * u
                np_ += (yp[base+k] - yp0[base+k]) * u
                den += u * u
            out_r[blk].append(nr / den if den > 1e-18 else 1.0)
            out_p[blk].append(np_ / den if den > 1e-18 else 1.0)
    return out_r, out_p

print("=== 1. Exact 5-band gains g[0..4] on VelOnly single tones (CR=0, steady b=12)! ===")
N = 4096
for label, freq, amp, extra in [
    ("200Hz@0.65 (default)", 200.0, 0.65, []),
    ("350Hz@0.50 (default)", 350.0, 0.50, []),
    ("350Hz@0.20 (IgnLo=0)", 350.0, 0.20, [("LSM", pb+23, 0.0)]),
    ("375Hz@0.90 (60dB,1e-3)", 375.0, 0.90, [("LSM", pb+22, 60.0), ("LSM", pb+9, 0.001)]),
    ("521Hz@0.45 (CR=0)",    521.0, 0.45, []),
    ("800Hz@0.50 (CR=0)",    800.0, 0.50, []),
    ("1000Hz@0.55 (CR=0)",  1000.0, 0.55, []),
]:
    x = array.array("f", [0.0]*(4*N))
    for i in range(512, N): x[4*i+0] = amp * math.sin(2*math.pi*freq*(i-512)/fs)
    gr, gp = measure_5g(x, ov_v0 + extra, ov_00 + extra, [3, 12], eps=1e-5)
    print(f"  {label:24s} b=12:")
    print("    ref :", "  ".join(f"B{b}={v:.5f}" for b, v in enumerate(gr[12])))
    print("    pred:", "  ".join(f"B{b}={v:.5f}" for b, v in enumerate(gp[12])))
    if freq == 521.0:
        print(f"  {label:24s} b=3 (onset!):")
        print("    ref :", "  ".join(f"B{b}={v:.5f}" for b, v in enumerate(gr[3])))
        print("    pred:", "  ".join(f"B{b}={v:.5f}" for b, v in enumerate(gp[3])))

print("\n=== 2. Exact 5-band gains on 521Hz@0.45 CR=1 (b=3 onset & b=12 steady)! ===")
x5 = array.array("f", [0.0]*(4*N))
for i in range(512, N): x5[4*i+0] = 0.45 * math.sin(2*math.pi*521.0*(i-512)/fs)
gr, gp = measure_5g(x5, ov_v1, ov_01, [3, 4, 12], eps=1e-5)
for blk in [3, 4, 12]:
    print(f"  521Hz CR=1 b={blk:2d}:")
    print("    ref :", "  ".join(f"B{b}={v:.5f}" for b, v in enumerate(gr[blk])))
    print("    pred:", "  ".join(f"B{b}={v:.5f}" for b, v in enumerate(gp[blk])))

print("\n=== 3. Exact 5-band gains on music_synth_v100 b=742 (ch2/3=0) & system_sounds_v100 b=22 (ch2/3=0)! ===")
for cap, blk in [("system_sounds_v100_Pdef", 22), ("music_synth_v100_Pdef", 742)]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    # Slice around blk (enough warmup: 20 blocks before blk -> 25 blocks total!)
    b0 = max(0, blk - 20); b1 = blk + 5
    sl = array.array("f", in_cf[b0*BS*4 : b1*BS*4])
    for i in range(0, len(sl), 4): sl[i+2] = 0.0; sl[i+3] = 0.0
    gr, gp = measure_5g(sl, ov_v1, ov_01, [blk - b0], eps=1e-5)
    print(f"  {cap} b={blk} (local {blk-b0}):")
    print("    ref :", "  ".join(f"B{b}={v:.5f}" for b, v in enumerate(gr[blk-b0])))
    print("    pred:", "  ".join(f"B{b}={v:.5f}" for b, v in enumerate(gp[blk-b0])))
