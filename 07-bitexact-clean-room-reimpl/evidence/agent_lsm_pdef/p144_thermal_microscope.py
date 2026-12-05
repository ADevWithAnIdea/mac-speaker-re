import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0

print("=== ALL Thermal-related LSM params in AID37_general ===")
for k in sorted(params):
    name = params[k]["name"]
    if any(w in name for w in ["Temp", "Therm", "Rth", "Tau", "Amb", "Coil", "Slow", "Heat", "Cool", "Power", "Rdc", "Parasit", "Volts", "Link"]):
        hi = k >> 10
        if hi in (1024, 12, 14, 15, 1034, 1036):
            print(f"  {k:7d} (hi={hi:4d}): {name:42s} = {params[k]['val']}")

ov_t = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]

def trace_thermal(title, ch, freq, amp, dur_heat_s, dur_cool_s, extra_ov=None):
    nh = int(dur_heat_s * fs); nc = int(dur_cool_s * fs)
    N = ((nh + nc) // 256) * 256
    x4 = array('f', [0.0]*(4*N))
    for i in range(N):
        a = amp if i < nh else 0.002 # tiny probe during cool to read g_temp!
        x4[4*i + ch] = a * math.sin(2.0*math.pi*freq*i/fs)
    ov = ov_t + (extra_ov or [])
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[ch::4]
    # Compute g[blk] per block!
    gs = []
    first_cut = None
    for blk in range(2, N // 256):
        t0 = blk*256
        a = amp if (t0 - 352) < nh - 256 else (0.002 if (t0 - 352) > nh + 256 else None)
        if a is None: gs.append((blk, None)); continue
        num = den = 0.0
        for k in range(200, 255):
            t = t0 + k
            u = a * math.sin(2.0*math.pi*freq*(t - 352)/fs)
            num += y[t]*u; den += u*u
        g = num/den
        if first_cut is None and g < 0.99999:
            first_cut = (blk, blk*256.0/fs, g)
        gs.append((blk, g))
    print(f"\n=== {title} ===")
    print(f"  first_cut: {first_cut}")
    # Print every time g changes by > 0.0005 (or every 40 blocks during heating/cooling)
    prev_g = 1.0; last_p = -999
    for blk, g in gs:
        if g is None: continue
        t_s = blk*256.0/fs
        if abs(g - prev_g) > 0.002 or (first_cut and blk >= first_cut[0] - 2 and blk <= first_cut[0] + 15) or (blk - last_p >= 60):
            if g < 0.99999 or (first_cut and blk >= first_cut[0] - 2):
                gdb = 20.0*math.log10(max(g, 1e-6))
                print(f"    b{blk:4d} (t={t_s:6.3f}s): g={g:.6f} ({gdb:+6.3f} dB)  dg={g-prev_g:+.6f}")
                last_p = blk
        prev_g = g

# 1. Tweeter ch2 @ 4kHz: 3 levels (0.20, 0.25, 0.40) + check 1000 Hz vs 4000 Hz!
trace_thermal("Tweeter ch2 4kHz @ 0.25 (3s heat + 2s cool)", 2, 4000.0, 0.25, 3.0, 2.0)
trace_thermal("Tweeter ch2 4kHz @ 0.40 (2s heat + 1s cool)", 2, 4000.0, 0.40, 2.0, 1.0)
trace_thermal("Tweeter ch2 1kHz @ 0.25 (3s heat + 0.2s cool)", 2, 1000.0, 0.25, 3.0, 0.2)

# 2. Woofer ch0 @ 1kHz vs 521 Hz (resonance!) @ 0.85!
trace_thermal("Woofer ch0 1kHz @ 0.85 (6s heat + 2s cool)", 0, 1000.0, 0.85, 6.0, 2.0)
trace_thermal("Woofer ch0 521Hz @ 0.85 (6s heat + 0.2s cool)", 0, 521.0, 0.85, 6.0, 0.2)
