import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000

def f2h(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

def make_stereo_const(n_frames, val_L, val_R=None):
    if val_R is None:
        val_R = val_L
    buf = array.array("f", [0.0]) * (2 * n_frames)
    for i in range(n_frames):
        buf[2*i] = val_L
        buf[2*i+1] = val_R
    return buf

def make_stereo_sine(n_frames, freq, amp_L, amp_R=None, phase=0.0):
    if amp_R is None:
        amp_R = amp_L
    buf = array.array("f", [0.0]) * (2 * n_frames)
    for i in range(n_frames):
        s = math.sin(2.0 * math.pi * freq * i / SR + phase)
        buf[2*i] = amp_L * s
        buf[2*i+1] = amp_R * s
    return buf

# 1. Check mvsc invariance
x = make_stereo_sine(4096, 1000.0, 0.1)
y100 = oracle.run_box("Norm", x, mvsc=1.0, block_size=512)
for v in [0.25, 0.5, 0.75]:
    yv = oracle.run_box("Norm", x, mvsc=v, block_size=512)
    print(f"mvsc={v} vs 1.0:", oracle.fmt_cmp("Norm", oracle.compare_f32(y100, yv)))

# 2. Check pure scalar multiplier on stereo signal with different L and R
# Use non-zero values to divide cleanly: L = 1e-4, R = 2e-4 (quiet DC, below HPF!)
x_dc = make_stereo_const(2048, 1e-4, -3e-4)
y_dc = oracle.run_box("Norm", x_dc, block_size=512)
print("\nQuiet DC (1e-4, -3e-4) bs=512:")
for i in [0, 143, 144, 145, 146, 200, 511, 512, 513, 1023, 1024]:
    gL = y_dc[2*i] / 1e-4
    gR = y_dc[2*i+1] / (-3e-4)
    print(f"  n={i:4d}: yL={y_dc[2*i]:+.8e} gL={gL:.9f} ({f2h(gL)}) gR={gR:.9f} ({f2h(gR)}) diff={gL-gR:+.3e}")

# 3. Check gain trajectory on a step from 1e-4 to 0.5 (1 kHz sine on L, 1.3 kHz on R or 1 kHz on both)
# Even better: put a tiny DC carrier? No, DC gets filtered by HPF, while audio path passes DC!
# WAIT A SECOND! Audio path has NO HPF! So if we feed x_L = 1e-5 + A*sin(w*t) or test exact ratio y/x_delayed:
# Actually for a 1 kHz sine with amplitude A, we can inspect gain g[n] = y[n] / x[n - 144] wherever |x[n-144]| > 0.01!
# Even simpler: put L = A*sin(1000Hz) and R = 1e-4 (constant DC) -> wait, stereo sidechain sees L + R,
# and R has constant nonzero value so g[n] = y_R[n] / 1e-4 for EVERY SINGLE SAMPLE n >= 144!
print("\n=== Probing exact per-sample g[n] via DC probe on R (1e-5) + 1 kHz sine on L ===")
n_frames = 4096
amp = 0.5 # -6 dBFS peak, -9 dBFS RMS on L
x_probe = array.array("f", [0.0]) * (2 * n_frames)
dc = 1.0 / 65536.0 # exact power of 2! so division has ZERO rounding error!
for i in range(n_frames):
    x_probe[2*i] = amp * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= 512 else 0.0
    x_probe[2*i+1] = dc

for bs in [16, 64, 128, 256, 512]:
    y = oracle.run_box("Norm", x_probe, block_size=bs)
    g = [y[2*i+1] / dc for i in range(n_frames)]
    # Find where g changes!
    changes = []
    for i in range(145, 2048):
        if g[i] != g[i-1]:
            changes.append((i, g[i-1], g[i], g[i]-g[i-1]))
    print(f"\nbs={bs}: total changes in [145..2047] = {len(changes)}")
    print(f"  g[144]={g[144]:.9f} ({f2h(g[144])}), g[511]={g[511]:.9f}, g[512]={g[512]:.9f}, g[1024]={g[1024]:.9f}, g[2047]={g[2047]:.9f}, g[4095]={g[4095]:.9f}")
    # Print first 20 changes and second diffs
    for idx in range(min(25, len(changes))):
        i, gp, gc, dg = changes[idx]
        d2 = (dg - (changes[idx-1][3] if idx > 0 and changes[idx-1][0] == i-1 else 0.0))
        print(f"    n={i:4d}: g={gc:.9f} ({f2h(gc)}) dg={dg:+.9e} d2={d2:+.3e}")
