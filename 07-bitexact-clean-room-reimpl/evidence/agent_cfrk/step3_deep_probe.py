"""Step 3: Deep probe of Saturator dynamics, Oversampling, DeEsser, and Limiter."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2h(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

print("=== 1. SATURATOR MYSTERY AT f=1536 (step 0.01->0.8 at f=600) ===")
N = 4096
sig = array.array("f", [0.0] * (N * 2))
for i in range(N):
    val = 0.01 if i < 600 else 0.8
    sig[i*2] = val
    sig[i*2+1] = val

ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 17, 1.0)]
s1 = oracle.run_box("ControlFreakLF", sig[:2048*2], in_ch=2, block_size=1, overrides=ov)
s64 = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=64, overrides=ov)
s256 = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=256, overrides=ov)
s512 = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=512, overrides=ov)

print("Transitions in s512 (where value changes by >1e-7):")
prev = s512[0]
for i in range(1, N):
    v = s512[i*2]
    if abs(v - prev) > 1e-7:
        print(f"  s512 f={i:4d}: {prev:.9f} -> {v:.9f}")
        prev = v
        if i > 2600:
            break

print("Transitions in s256 (first 15 after f=600):")
cnt = 0
prev = s256[600*2]
for i in range(601, N):
    v = s256[i*2]
    if abs(v - prev) > 1e-7:
        print(f"  s256 f={i:4d}: {prev:.9f} -> {v:.9f}")
        prev = v
        cnt += 1
        if cnt >= 15:
            break

print("Transitions in s64 (first 15 after f=600):")
cnt = 0
prev = s64[600*2]
for i in range(601, N):
    v = s64[i*2]
    if abs(v - prev) > 1e-7:
        print(f"  s64  f={i:4d}: {prev:.9f} -> {v:.9f}")
        prev = v
        cnt += 1
        if cnt >= 15:
            break

print("Transitions in s1 (first 15 after f=600):")
cnt = 0
prev = s1[600*2]
for i in range(601, 2048):
    v = s1[i*2]
    if abs(v - prev) > 1e-7:
        print(f"  s1   f={i:4d}: {prev:.9f} -> {v:.9f}")
        prev = v
        cnt += 1
        if cnt >= 15:
            break

print("\n=== 2. CHECK SATURATOR STEREO LINKING & ZERO-CROSSING / DC BLOCKER ===")
# Test stereo L=0.8, R=0.01 vs L=0.8, R=0.8 and alternating +0.8/-0.8 (Nyquist) vs 1 kHz sine!
sig_lr = array.array("f", [0.0] * (N * 2))
for i in range(N):
    sig_lr[i*2] = 0.8 if i >= 600 else 0.01
    sig_lr[i*2+1] = 0.01
slr = oracle.run_box("ControlFreakLF", sig_lr, in_ch=2, block_size=256, overrides=ov)
print(f"  L=0.8,R=0.01: f=600 L={slr[600*2]:.9f} R={slr[600*2+1]:.9f} | f=1600 L={slr[1600*2]:.9f} R={slr[1600*2+1]:.9f} | f=3000 L={slr[3000*2]:.9f} R={slr[3000*2+1]:.9f}")

# Test 1 kHz sine amp=0.8 with bs=512 vs bs=256
sig_sin = array.array("f", [0.0] * (N * 2))
for i in range(N):
    v = 0.8 * math.sin(2 * math.pi * 1000.0 * i / 48000.0)
    sig_sin[i*2] = v
    sig_sin[i*2+1] = v
ss512 = oracle.run_box("ControlFreakLF", sig_sin, in_ch=2, block_size=512, overrides=ov)
ss256 = oracle.run_box("ControlFreakLF", sig_sin, in_ch=2, block_size=256, overrides=ov)
print("  1kHz sine amp=0.8 sat_only_os0 512 vs 256:", oracle.fmt_cmp("sin", oracle.compare_f32(ss512, ss256)))

# Test 1 kHz sine amp=0.5 with bs=512 vs bs=256
sig_sin5 = array.array("f", [0.0] * (N * 2))
for i in range(N):
    v = 0.5 * math.sin(2 * math.pi * 1000.0 * i / 48000.0)
    sig_sin5[i*2] = v
    sig_sin5[i*2+1] = v
ss5_512 = oracle.run_box("ControlFreakLF", sig_sin5, in_ch=2, block_size=512, overrides=ov)
ss5_256 = oracle.run_box("ControlFreakLF", sig_sin5, in_ch=2, block_size=256, overrides=ov)
print("  1kHz sine amp=0.5 sat_only_os0 512 vs 256:", oracle.fmt_cmp("sin0.5", oracle.compare_f32(ss5_512, ss5_256)))

print("\n=== 3. LIMITER QUIET DC +1 ULP PATTERN ACROSS BLOCK SIZES ===")
dc = array.array("f", [0.01] * (2048 * 2))
ov_lim = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
for bs in [1, 4, 8, 256, 512]:
    o = oracle.run_box("ControlFreakLF", dc[:1024*2] if bs==1 else dc, in_ch=2, block_size=bs, overrides=ov_lim)
    nf = len(o) // 2
    hi = [i for i in range(24, nf) if o[i*2] > 0.01]
    lo = [i for i in range(24, nf) if o[i*2] < 0.01]
    ex = [i for i in range(24, nf) if o[i*2] == array.array("f", [0.01])[0]]
    print(f"  bs={bs:3d}: exact={len(ex)}, hi(+1ulp)={len(hi)} first_hi={hi[:8]} last_hi={hi[-8:] if hi else []}, lo={len(lo)}")

print("\n=== 4. ORDER OF OPERATIONS: LIMITER vs SATURATOR ===")
# Feed DC 1.0 (0 dBFS) with Threshold=-6 dB (0.501187) and sat=1, os=0, de=0, max_sat=6
# Compare:
#   (a) lim=1, sat=1
#   (b) lim=1, sat=0 -> feed output into lim=0, sat=1
#   (c) lim=0, sat=1 -> feed output into lim=1, sat=0
dc1 = array.array("f", [1.0] * (512 * 2))
box = "ControlFreakHF"
ov_base = [(box, 1, 0), (box, 19, 0)]
out_both = oracle.run_box(box, dc1, in_ch=2, block_size=512, overrides=ov_base + [(box, 14, 1), (box, 16, 1)])
out_lim = oracle.run_box(box, dc1, in_ch=2, block_size=512, overrides=ov_base + [(box, 14, 1), (box, 16, 0)])
out_lim_then_sat = oracle.run_box(box, out_lim, in_ch=2, block_size=512, overrides=ov_base + [(box, 14, 0), (box, 16, 1)])
out_sat = oracle.run_box(box, dc1, in_ch=2, block_size=512, overrides=ov_base + [(box, 14, 0), (box, 16, 1)])
out_sat_then_lim = oracle.run_box(box, out_sat, in_ch=2, block_size=512, overrides=ov_base + [(box, 14, 1), (box, 16, 0)])
print("  both vs (lim -> sat):", oracle.fmt_cmp("lim->sat", oracle.compare_f32(out_both, out_lim_then_sat)))
print("  both vs (sat -> lim):", oracle.fmt_cmp("sat->lim", oracle.compare_f32(out_both, out_sat_then_lim)))
print(f"  steady f=400: both={out_both[400*2]:.9f}, lim->sat={out_lim_then_sat[400*2]:.9f}, sat->lim={out_sat_then_lim[400*2]:.9f}")
