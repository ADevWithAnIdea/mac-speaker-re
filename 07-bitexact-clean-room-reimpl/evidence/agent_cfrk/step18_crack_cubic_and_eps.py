"""Step 18: (1) Crack exact cubic formula to 0 ULP, (2) Crack exact eps & Block 0..8 offset on system_sounds."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

print("=== 1. DIAGNOSE EXACT CUBIC FORMULA ON ref2 (512 frames, [-1, +0.996]) ===")
xs2 = [(i - 256) / 256.0 for i in range(512)]
s2 = array.array("f", [0.0] * (512 * 2))
for i, x in enumerate(xs2):
    s2[i*2] = x; s2[i*2+1] = x
ref2 = oracle.run_box("ControlFreakLF", s2, in_ch=2, block_size=512, overrides=ov)

c1 = f32(1.0117267370223999)
c3 = f32(0.153421656844)
pred = array.array("f", [0.0] * len(ref2))
for i, x in enumerate(xs2):
    y = f32(c1 * x - c3 * x**3)
    pred[i*2] = y; pred[i*2+1] = y
print("  Simple f64->f32:", oracle.fmt_cmp("f64", oracle.compare_f32(ref2, pred)))

# Print residuals y - (c1*x - c3*x^3) across x to see if there is an x^5 term or exact ULP pattern!
for i in range(0, 512, 32):
    x = xs2[i]
    y = ref2[i*2]
    p = f32(c1 * x - c3 * x**3)
    u_r = struct.unpack("<I", struct.pack("<f", y))[0]
    u_p = struct.unpack("<I", struct.pack("<f", p))[0]
    print(f"  i={i:3d} x={x:+8.4f}: ref={y:+12.9f} ({hex(u_r)}) pred={p:+12.9f} ({hex(u_p)}) ulp={u_r-u_p:+d}")

# Wait: check y / x at tiny x = 2^-20, 2^-15, 2^-10, 2^-5 to get EXACT float32 bits of c1!
s_tiny = array.array("f", [0.0] * (512 * 2))
for k in range(1, 25):
    s_tiny[k*2] = 2.0 ** (-k)
o_tiny = oracle.run_box("ControlFreakLF", s_tiny, in_ch=2, block_size=512, overrides=ov)
print("\n  Exact c1 bits from powers of 2:")
for k in [20, 16, 12, 10, 8, 6, 4]:
    x = 2.0 ** (-k)
    y = o_tiny[k*2]
    ratio = y / x
    print(f"    2^-{k:2d}: y/x = {ratio:.12f} ({hex(struct.unpack('<I', struct.pack('<f', ratio))[0])})")

print("\n=== 2. FIND EXACT eps THRESHOLD (FINE SWEEP A = 1e-8 .. 1e-7) ===")
N = 24000
for mult in [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]:
    A = mult * 1e-8
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N - 64):
        v = A * math.cos(2 * math.pi * 10000.0 * i / 48000.0)
        s[i*2] = v; s[i*2+1] = v
    for i in range(N - 64, N):
        s[i*2] = 1.0; s[i*2+1] = 1.0
    o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=64, overrides=ov)
    c3_obs = 1.011726737 - o[(N-1)*2]
    sdb = 10.0 * math.log10(max(c3_obs / 0.1534217, 1e-12))
    print(f"  A={A:.2e} (A^2/2={A*A/2:.3e}): S_dB={sdb:+9.5f}")

print("\n=== 3. TEST system_sounds STARTING FROM BLOCK 2 (SKIP SILENT BLOCKS 0..1) ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_ss = 16384
# Run starting at frame 1024 (block 2)!
lf_from2 = oracle.interleave([chs_in[0][1024:N_ss], chs_in[1][1024:N_ss]])
ov_lf = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
ref_from2 = oracle.run_box("ControlFreakLF", lf_from2, in_ch=2, block_size=512, overrides=ov_lf)

def butter_biquad_sections(order, fc, fs, btype):
    K = math.tan(math.pi * fc / fs); K2 = K*K; secs = []
    for k in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*k + 1) / (2*order))
        norm = 1.0 / (1.0 + c*K + K2)
        b0 = (K2 if btype == "lp" else 1.0) * norm
        b1 = (2.0 if btype == "lp" else -2.0) * b0
        secs.append((b0, b1, b0, 2.0*(K2 - 1.0)*norm, (1.0 - c*K + K2)*norm))
    return secs

def run_biquad_f64(secs, x):
    y = list(x)
    for b0, b1, b2, a1, a2 in secs:
        s1 = s2 = 0.0; out = [0.0]*len(y)
        for i, xi in enumerate(y):
            yi = b0*xi + s1; s1 = b1*xi - a1*yi + s2; s2 = b2*xi - a2*yi; out[i] = yi
        y = out
    return y

secs = butter_biquad_sections(4, 7000.0, 48000.0, "hp") + butter_biquad_sections(2, 13000.0, 48000.0, "lp")
L2 = list(chs_in[0][1024:N_ss]); R2 = list(chs_in[1][1024:N_ss])
L2_bp = run_biquad_f64(secs, L2); R2_bp = run_biquad_f64(secs, R2)
D_mod = 0.0; r_blk = math.exp(-512.0 / 4800.0)
for blk in range(14):
    pos = blk * 512
    e_full = sum(L2[k]**2 + R2[k]**2 for k in range(pos, pos+512))
    e_bp = sum(L2_bp[k]**2 + R2_bp[k]**2 for k in range(pos, pos+512))
    d_blk = max(-120.0, 10.0 * math.log10(e_bp / e_full))
    D_mod = r_blk * D_mod + (1.0 - r_blk) * d_blk
    bi = max(range(pos, pos+512), key=lambda k: abs(L2[k]))
    x = L2[bi]; y = ref_from2[bi*2]
    if abs(x) > 0.05:
        c3_obs = (1.011726737*x - y) / (x**3)
        sdb = 10.0 * math.log10(max(c3_obs / 0.1534217, 1e-12))
        D_obs = -30.0 + 2.0 * sdb
        print(f"  from2 blk {blk:2d}: D_mod={D_mod:+8.4f}  D_obs={D_obs:+8.4f}  err={D_mod-D_obs:+8.4f}")
