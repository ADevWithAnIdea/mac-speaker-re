import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

p = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0; dt = 256.0 / fs
ov_t = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]

def find_cuts(ch, freq, amp, dur_s, extra_ov=None):
    N = (int(dur_s * fs) // 256) * 256
    x4 = array('f', [0.0]*(4*N))
    for i in range(N): x4[4*i + ch] = amp * math.sin(2.0*math.pi*freq*i/fs)
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t + (extra_ov or []))[ch::4]
    b_soft = None; b_hard = None; g_soft = None; g_eq = None
    prev_g = 1.0
    for blk in range(2, N // 256):
        num=den=0.0
        for k in range(200, 255):
            t=blk*256+k; u=amp*math.sin(2.0*math.pi*freq*(t-352)/fs)
            num+=y[t]*u; den+=u*u
        g = num/den
        if b_soft is None and g < 0.9999: b_soft = blk; g_soft = g
        if b_hard is None and g < prev_g - 0.05: b_hard = blk
        if b_hard is not None and blk == b_hard + 6: g_eq = g
        prev_g = g
    return b_soft, g_soft, b_hard, g_eq

# 1. Sweep TemperatureSoftLimit, TemperatureHardLimit, TemperatureHeadroom, ParasiticResistance, Bl on Woofer ch0!
print("=== Woofer ch0 (521 Hz @ 0.85, 2.0s) parameter sensitivity ===")
for name, ex in [
    ("DEFAULT (521 Hz)",          []),
    ("Bl = 0 (no back-EMF!)",     [("LSM", 12292, 0.0)]),
    ("Rpar = 0",                  [("LSM", 1058817, 0.0)]),
    ("Rpar = 2.0",                [("LSM", 1058817, 2.0)]),
    ("T_headroom = 0",            [("LSM", 1058842, 0.0)]),
    ("T_headroom = 10",           [("LSM", 1058842, 10.0)]),
    ("T_soft = 100",              [("LSM", 1058820, 100.0)]),
    ("T_hard = 150",              [("LSM", 1058819, 150.0)]),
    ("Rth_mag = 0 (1-node RC!)",  [("LSM", 18437, 0.0)]),
    ("Tau_mag = 1000",            [("LSM", 18438, 1000.0)]),
    ("TempCoeff = 0.00393",       [("LSM", 18434, 0.00393)]),
    ("TempRateFactor = 1.0",      [("LSM", 1048603, 1.0)]),
]:
    bs, gs, bh, geq = find_cuts(0, 521.0, 0.85, 2.0, ex)
    print(f"  {name:28s}: b_soft={str(bs):>4s} (g={gs if gs else 1:.5f})  b_hard={str(bh):>4s}  g_eq={geq if geq else 1:.5f}")

# 2. Check Tweeter ch2 (4 kHz @ 0.25) with Rth_mag = 0 (exact 1-node RC!) AND T_headroom = 0, 5, 10 AND T_soft = 100, 120!
print("\n=== Tweeter ch2 (4 kHz @ 0.25, 2.0s) exact 1-node & headroom probe ===")
for name, ex in [
    ("DEFAULT",                   []),
    ("Bl = 0 (hi=13 -> 13316)",   [("LSM", 13316, 0.0)]),
    ("Rpar = 0",                  [("LSM", 1060865, 0.0)]),
    ("Rpar = 2.0",                [("LSM", 1060865, 2.0)]),
    ("Rth_mag = 0 (1-node!)",     [("LSM", 19461, 0.0)]),
    ("T_headroom = 0",            [("LSM", 1060890, 0.0)]),
    ("T_headroom = 10",           [("LSM", 1060890, 10.0)]),
    ("T_soft = 100, Rth_mag=0",   [("LSM", 1060868, 100.0), ("LSM", 19461, 0.0)]),
    ("T_soft = 120, Rth_mag=0",   [("LSM", 1060868, 120.0), ("LSM", 19461, 0.0)]),
    ("T_soft = 140, T_hard=160, Rth_mag=0", [("LSM", 1060868, 140.0), ("LSM", 1060867, 160.0), ("LSM", 19461, 0.0)]),
]:
    bs, gs, bh, geq = find_cuts(2, 4000.0, 0.25, 2.0, ex)
    print(f"  {name:36s}: b_soft={str(bs):>4s} (g={gs if gs else 1:.5f})  b_hard={str(bh):>4s}  g_eq={geq if geq else 1:.5f}")
