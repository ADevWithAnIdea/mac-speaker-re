"""Probe 148: Exact thermal model + controller equations on hi=6/hi=7."""
import sys, math
from array import array

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
BS = 256
DT = BS / SR

praw = oracle.get_box_params("AID37_general", "LSM")
pv = {k: v["val"] for k, v in praw.items()}

print("=== LR2 Inductance parameters in hi=0, hi=6, hi=7 ===")
for hi in [0, 1, 6, 7]:
    en = pv.get((hi << 10) | 13)
    ug = pv.get((hi << 10) | 14)
    rle2 = pv.get((hi << 10) | 15)
    le = pv.get((hi << 10) | 16)
    le2 = pv.get((hi << 10) | 17)
    print(f"  hi={hi}: EnableLR2={en} UseGenLR2={ug} RLe2={rle2} Le={le} Le2={le2}")

ov_t = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]
ov_off = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
]

def run_temp(x4, extra_ov=None):
    ex = extra_ov or []
    y = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_t + ex)
    y0 = oracle.run_box("LSM", x4, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_off + ex)
    return y, y0

def make_sine(freq, amp, ch, dur_s, cool_s=0.0):
    n1 = int(round(dur_s * SR / BS)) * BS
    n2 = int(round(cool_s * SR / BS)) * BS
    N = n1 + n2
    x4 = array("f", [0.0] * (4 * N))
    w = 2.0 * math.pi * freq / SR
    for i in range(n1):
        x4[4 * i + ch] = amp * math.sin(w * i)
    for i in range(n1, N):
        x4[4 * i + ch] = 0.01 * math.sin(w * i)
    return x4, n1, N

def block_gains(y, y0, ch, N):
    yc = y[ch::4]
    y0c = y0[ch::4]
    nblk = N // BS
    g = [1.0] * nblk
    for b in range(nblk):
        num = den = 0.0
        base = b * BS
        for k in range(160, 256):
            u = y0c[base + k]
            num += yc[base + k] * u
            den += u * u
        if den > 1e-10:
            g[b] = num / den
    return g

def rms_slice(arr, s0, s1):
    s = 0.0
    for i in range(s0, s1):
        v = arr[i]
        s += v * v
    return math.sqrt(s / (s1 - s0))

print("\n=== 1. Check LR2 Inductance override on Wf 10kHz ===")
x10, _, N10 = make_sine(10000.0, 0.85, 0, 1.5)
for label, ex in [
    ("default (Bl=0)", [("LSM", 6148, 0.0)]),
    ("EnableLR2=0 (6157=0)", [("LSM", 6148, 0.0), ("LSM", 6157, 0.0)]),
    ("UseGenLR2=0 (6158=0)", [("LSM", 6148, 0.0), ("LSM", 6158, 0.0)]),
    ("hi=0 Le=1e-7 (16=1e-7)", [("LSM", 6148, 0.0), ("LSM", 16, 1e-7)]),
    ("hi=6 Le=1e-7 (6160=1e-7)", [("LSM", 6148, 0.0), ("LSM", 6160, 1e-7)]),
]:
    y, y0 = run_temp(x10, ex)
    g = block_gains(y, y0, 0, N10)
    b0 = next((b for b in range(2, len(g)) if g[b] < 0.9999), -1)
    print(f"  {label:28s}: b_soft={b0}")

print("\n=== 2. Exact Foster 2-node T_vc at EVERY gain transition (with LR2!) ===")
def Z_speaker(freq, hi_sp):
    rdc = pv[(hi_sp << 10) | 1]
    bl  = pv[(hi_sp << 10) | 4]
    mms = pv[(hi_sp << 10) | 5] * 1e-3
    rms = pv[(hi_sp << 10) | 6]
    kms = pv[(hi_sp << 10) | 7]
    w = 2.0 * math.pi * freq
    Zm = complex(rms, w * mms - kms / w)
    Ze = complex(rdc, 0.0) + (bl * bl) / Zm
    en_lr2 = pv[(hi_sp << 10) | 13]
    if en_lr2 > 0.5:
        h_lr2 = hi_sp
        rle2 = pv[(h_lr2 << 10) | 15]
        le   = pv[(h_lr2 << 10) | 16]
        le2  = pv[(h_lr2 << 10) | 17]
        # LR2 model: jw*Le + (jw*Le2 || RLe2)
        jwL2 = complex(0.0, w * le2)
        Ze += complex(0.0, w * le) + (jwL2 * rle2) / (jwL2 + rle2)
    return Ze

def sim_foster(name, freq, amp, ch, dur_s, cool_s=2.0, extra_ov=None):
    x4, n1, N = make_sine(freq, amp, ch, dur_s, cool_s)
    y, y0 = run_temp(x4, extra_ov)
    g = block_gains(y, y0, ch, N)
    yc = y[ch::4]
    y0c = y0[ch::4]
    is_tw = (ch >= 2)
    hi_sp = 7 if is_tw else 6
    hi_th = 19 if is_tw else 18
    vgain = pv[(1034 + ch) * 1024]
    rth_vc  = pv[(hi_th << 10) | 3]
    tau_vc  = pv[(hi_th << 10) | 4]
    rth_mag = pv[(hi_th << 10) | 5]
    tau_mag = pv[(hi_th << 10) | 6]
    t_amb   = pv[(hi_th << 10) | 7]
    ry0 = rms_slice(y0c, 2048, 4096)
    Ze = Z_speaker(freq, hi_sp)
    re_inv_ze = (1.0 / Ze).real
    V_rms = ry0 * vgain
    P_unit = (V_rms ** 2) * re_inv_ze
    a_vc = math.exp(-DT / tau_vc)
    a_mag = math.exp(-DT / tau_mag)
    dT_vc = 0.0
    dT_mag = 0.0
    n_heat = n1 // BS
    print(f"\n--- {name} (V_rms={V_rms:.4f}V, Ze={Ze.real:.3f}{Ze.imag:+.3f}j, P_unit={P_unit:.4f}W) ---")
    prev_g = 1.0
    for b in range(len(g)):
        in_rms = rms_slice(yc, b * BS, (b + 1) * BS)
        P_b = ((in_rms * vgain) ** 2) * re_inv_ze
        dT_vc = a_vc * dT_vc + (1.0 - a_vc) * rth_vc * P_b
        dT_mag = a_mag * dT_mag + (1.0 - a_mag) * rth_mag * P_b
        T_vc = t_amb + dT_vc + dT_mag
        if abs(g[b] - prev_g) > 0.002 or (b >= n_heat and b % 100 == 0 and g[b] < 0.999) or b == n_heat:
            T_eq_vc = t_amb + dT_mag + rth_vc * (g[b] * g[b] * P_unit)
            T_eq_tot = t_amb + (rth_vc + rth_mag) * (g[b] * g[b] * P_unit)
            print(f"  b={b:4d} (t={b*DT:5.3f}s): g={g[b]:.6f} (dg={g[b]-prev_g:+.5f})  T_vc={T_vc:7.3f} (dTv={dT_vc:6.3f}, dTm={dT_mag:6.3f})  Teq_vc={T_eq_vc:7.3f} Teq_tot={T_eq_tot:7.3f}")
        prev_g = g[b]

sim_foster("Tw 4k@0.25",   4000.0, 0.25, 2, 3.0, 2.0)
sim_foster("Tw 4k@0.40",   4000.0, 0.40, 2, 2.5, 2.0)
sim_foster("Wf 1k@0.85",   1000.0, 0.85, 0, 4.0, 2.0)
sim_foster("Wf 521@0.85",   521.0, 0.85, 0, 4.5, 2.0)
