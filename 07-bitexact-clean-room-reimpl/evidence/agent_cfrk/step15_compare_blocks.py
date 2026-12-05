"""Step 15: Compare model D vs oracle D on system_sounds blocks 0..15, and nail exact cubic + smoother."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def butter_biquad_sections(order: int, fc: float, fs: float, btype: str):
    K = math.tan(math.pi * fc / fs)
    K2 = K * K
    sections = []
    for k in range(order // 2):
        theta = math.pi * (2 * k + 1) / (2 * order)
        c = 2.0 * math.sin(theta)
        norm = 1.0 / (1.0 + c * K + K2)
        if btype == "lp":
            b0 = K2 * norm; b1 = 2.0 * b0; b2 = b0
        else:
            b0 = 1.0 * norm; b1 = -2.0 * b0; b2 = b0
        a1 = 2.0 * (K2 - 1.0) * norm
        a2 = (1.0 - c * K + K2) * norm
        sections.append((b0, b1, b2, a1, a2))
    return sections

def run_biquad_f64(secs, x):
    y = list(x)
    for b0, b1, b2, a1, a2 in secs:
        s1 = 0.0; s2 = 0.0
        out = [0.0] * len(y)
        for i, xi in enumerate(y):
            yi = b0 * xi + s1
            s1 = b1 * xi - a1 * yi + s2
            s2 = b2 * xi - a2 * yi
            out[i] = yi
        y = out
    return y

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_ss = 16384
lf_sub = oracle.interleave([chs_in[0][:N_ss], chs_in[1][:N_ss]])
ov_lf = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
ref_lf = oracle.run_box("ControlFreakLF", lf_sub, in_ch=2, block_size=512, overrides=ov_lf)

secs = butter_biquad_sections(4, 7000.0, 48000.0, "hp") + butter_biquad_sections(2, 13000.0, 48000.0, "lp")
L_in = list(chs_in[0][:N_ss])
R_in = list(chs_in[1][:N_ss])
L_bp = run_biquad_f64(secs, L_in)
R_bp = run_biquad_f64(secs, R_in)

c1 = 1.0117267370223999
c3_max = 0.1534217000
bs = 512
r_blk = math.exp(-bs / 4800.0)
D_mod = 0.0

print("blk | e_full      | e_bp        | d_blk_mod | D_mod    | D_obs    | err_D")
for blk in range(16):
    pos = blk * bs
    e_full = sum(L_in[k]**2 + R_in[k]**2 for k in range(pos, pos+bs))
    e_bp = sum(L_bp[k]**2 + R_bp[k]**2 for k in range(pos, pos+bs))
    d_blk = max(-120.0, 10.0 * math.log10(e_bp / e_full)) if (e_full > 0 and e_bp > 0) else -120.0
    D_mod = r_blk * D_mod + (1.0 - r_blk) * d_blk
    bi = max(range(pos, pos+bs), key=lambda k: abs(L_in[k]))
    x = L_in[bi]; y = ref_lf[bi*2]
    if abs(x) > 0.05:
        c3_obs = (c1*x - y) / (x**3)
        sdb_obs = 10.0 * math.log10(max(c3_obs / c3_max, 1e-12))
        D_obs = -30.0 + 2.0 * sdb_obs
    else:
        D_obs = float("nan")
    print(f"{blk:3d} | {e_full:11.3e} | {e_bp:11.3e} | {d_blk:+9.4f} | {D_mod:+8.4f} | {D_obs:+8.4f} | {D_mod - D_obs:+8.4f}")

# Check Step 13 Section 2 bug!
print("\n=== CHECK STEP 13 SEC 2 (WHY 0.086?) ===")
xs = [0.001 * k for k in range(-1000, 1001, 5)]
sig = array.array("f", [0.0] * (len(xs) * 2))
for i, x in enumerate(xs):
    sig[i*2] = x; sig[i*2+1] = x
ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
ref = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=len(xs), overrides=ov)
c1_f32 = f32(1.0117267370223999)
c3_f32 = f32((4.0/27.0) * (c1_f32**3))
worst = max(range(len(xs)), key=lambda i: abs(ref[i*2] - f32(c1_f32*xs[i] - c3_f32*xs[i]**3)))
print(f"  len(xs)={len(xs)}, worst idx={worst}, x={xs[worst]}, ref={ref[worst*2]}, pred={f32(c1_f32*xs[worst] - c3_f32*xs[worst]**3)}")
for i in range(max(0, worst-2), min(len(xs), worst+3)):
    print(f"    i={i}: x={xs[i]:+.3f} ref={ref[i*2]:+.9f} pred={f32(c1_f32*xs[i] - c3_f32*xs[i]**3):+.9f}")
