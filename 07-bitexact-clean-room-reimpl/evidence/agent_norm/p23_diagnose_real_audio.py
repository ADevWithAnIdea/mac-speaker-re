import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0 / 3.0) - a * a + 0.5 * a * a * a
    elif a < 2.0: t = 2.0 - a; return (t * t * t) / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_curve(L):
    k0 = math.floor((L + 12.0) / 5.5)
    return sum(pwl_gain(-12.0 + k * 5.5) * bspline3((L - (-12.0 + k * 5.5)) / 5.5) for k in range(k0 - 1, k0 + 3))

def inv_curve(gdb):
    lo, hi = -45.0, 20.0
    if gdb >= 8.0 - 1e-12: return -45.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def diagnose_clip(clip):
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    ref = oracle.read_f32(cap_dir / "01_Norm.f32")
    pred = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 512)
    n = len(xin) // 2
    n_blk = n // 512
    print(f"\n================ {clip} (n_frames={n}, {n/SR:.2f}s, {n_blk} blks of 512) ================")
    # For each 512-sample block, estimate g_ref and g_pred from samples where |x[i-144]| is largest!
    rows = []
    for b in range(n_blk):
        i0 = b * 512
        # Pick sample in last 256 samples of block (where 200 Hz smoother settled!) with max |x[i-144]|
        best_i = -1
        best_x = 0.0
        for i in range(max(144, i0 + 256), min(n, i0 + 512)):
            ax = abs(xin[2 * (i - 144)])
            if ax > best_x:
                best_x = ax
                best_i = i
        if best_x > 1e-4:
            xval = xin[2 * (best_i - 144)]
            gr = ref[2 * best_i] / xval
            gp = pred[2 * best_i] / xval
            if gr > 0.05 and gp > 0.05:
                gdbr = 20.0 * math.log10(gr)
                gdbp = 20.0 * math.log10(gp)
                Lr = inv_curve(gdbr)
                Lp = inv_curve(gdbp)
                # RMS of input in block
                rms = math.sqrt(sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(i0, i0+512)) / 512.0)
                in_db = 20.0 * math.log10(max(rms, 1e-9))
                rows.append((b, b*512/SR, in_db, Lr, Lp, Lr - Lp, gdbr - gdbp))
    # Print summary every ~0.25s AND top 10 worst blocks!
    step = max(1, len(rows) // 35)
    print(f"  {'blk':>4s} {'t(s)':>6s} {'in_dB':>7s} | {'L_ref':>8s} {'L_mod':>8s} {'dL(dB)':>8s} {'dg(dB)':>8s}")
    for r in rows[::step]:
        b, t, idb, Lr, Lp, dL, dg = r
        print(f"  {b:4d} {t:6.2f} {idb:7.2f} | {Lr:8.3f} {Lp:8.3f} {dL:+8.3f} {dg:+8.4f}")
    # Also print where |dL| is largest
    worst = sorted(rows, key=lambda r: abs(r[6]), reverse=True)[:5]
    print("  Top 5 worst gain-error blocks:")
    for b, t, idb, Lr, Lp, dL, dg in worst:
        print(f"    blk {b:4d} (t={t:5.2f}s, in={idb:6.1f}dB): L_ref={Lr:7.3f} L_mod={Lp:7.3f} dL={dL:+7.3f} dg={dg:+7.4f} dB")

for clip in ("step_transients", "stepped_pink", "system_sounds", "speech", "music_synth"):
    diagnose_clip(clip)
