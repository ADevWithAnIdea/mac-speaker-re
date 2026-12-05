"""Step 29: Crack Limiter (lim_only) to 0 ULP — TruePeak=1, Block 0/1 +1 ULP, and full system_sounds active limiting."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

print("=== 1. FIND ACTIVE LIMITING REGIONS IN FULL system_sounds_v100 (613,134 frames) ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_tot = len(chs_in[0])
T_lf = 10.0 ** (-3.0 / 20.0)
over = [i for i in range(N_tot) if max(abs(chs_in[0][i]), abs(chs_in[1][i])) > T_lf]
print(f"  LF frames > -3 dB ({T_lf:.6f}): count={len(over)}, first={over[:5] if over else []}, last={over[-5:] if over else []}")
# Find contiguous clusters of over-threshold frames
if over:
    clusters = []
    s0 = over[0]; prev = over[0]
    for idx in over[1:]:
        if idx > prev + 500:
            clusters.append((s0, prev))
            s0 = idx
        prev = idx
    clusters.append((s0, prev))
    print(f"  Active limiting clusters ({len(clusters)}): {clusters[:10]}")

# Run full LF through lim_only TP=0 and TP=1, compare!
lf_full = oracle.interleave([chs_in[0], chs_in[1]])
ov_tp0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0)]
ov_tp1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
ref_lf_tp0 = oracle.run_box("ControlFreakLF", lf_full, in_ch=2, block_size=512, overrides=ov_tp0)
ref_lf_tp1 = oracle.run_box("ControlFreakLF", lf_full, in_ch=2, block_size=512, overrides=ov_tp1)
print("  Full system_sounds LF lim_only TP=0 vs TP=1:", oracle.fmt_cmp("tp0vtp1", oracle.compare_f32(ref_lf_tp0, ref_lf_tp1)))

# Extract window around the FIRST active cluster for fast testing!
if over:
    c_start = max(0, (over[0] // 512 - 2) * 512)
    c_end = min(N_tot, c_start + 8192)
    print(f"  Testing active cluster slice [{c_start}..{c_end}]...")
    sl = lf_full[c_start*2 : c_end*2]
    r0 = oracle.run_box("ControlFreakLF", sl, in_ch=2, block_size=512, overrides=ov_tp0)
    r1 = oracle.run_box("ControlFreakLF", sl, in_ch=2, block_size=512, overrides=ov_tp1)
    print("  Active cluster TP=0 vs TP=1:", oracle.fmt_cmp("tp0vtp1", oracle.compare_f32(r0, r1)))
    # Test our TP=0 model on active cluster!
    w_hs = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
    sw = sum(w_hs); w_hs = [v / sw for v in w_hs]
    L_sl = chs_in[0][c_start:c_end]; R_sl = chs_in[1][c_start:c_end]
    M = len(L_sl)
    g_inst = [1.0] * M
    for i in range(M):
        pk = max(abs(L_sl[i]), abs(R_sl[i]))
        if pk > T_lf: g_inst[i] = T_lf / pk
    for hold_len in [71, 72, 73, 74]:
        g_hold = [min(g_inst[max(0, i - hold_len + 1) : i + 1]) for i in range(M)]
        g_sm = [sum(w_hs[k] * (g_hold[i - k] if i - k >= 0 else 1.0) for k in range(24)) for i in range(M)]
        pred = array.array("f", [0.0] * (M * 2))
        for i in range(24, M):
            pred[i*2] = f32(L_sl[i - 24] * g_sm[i])
            pred[i*2+1] = f32(R_sl[i - 24] * g_sm[i])
        print(f"  Active cluster TP=0 hold_len={hold_len}: {oracle.fmt_cmp('', oracle.compare_f32(r0, pred))}")

print("\n=== 2. CRACK BLOCK 0/1 +1 ULP PATTERN IN lim_only ON QUIET DC=0.01 ===")
dc = array.array("f", [0.01] * (2048 * 2))
o512 = oracle.run_box("ControlFreakLF", dc, in_ch=2, block_size=512, overrides=ov_tp0)
# Check exact pattern of +1 ULP in Block 0 (0..511), Block 1 (512..1023), Block 2 (1024..1535)
x0 = f32(0.01)
for blk in range(4):
    s = blk * 512
    pat = [1 if o512[i*2] > x0 else (-1 if o512[i*2] < x0 else 0) for i in range(s, s + 512)]
    # Run-length encode pat
    rle = []
    cur, cnt = pat[0], 1
    for v in pat[1:]:
        if v == cur: cnt += 1
        else: rle.append((cur, cnt)); cur, cnt = v, 1
    rle.append((cur, cnt))
    print(f"  Block {blk} ({s:4d}..{s+511:4d}): RLE (first 16) = {rle[:16]} (total runs={len(rle)})")

# Also check gain g(t) = o512[i*2] / 1.0 on DC = 0.5 (below threshold -3 dB = 0.7079, exact binary 0.5 = 2^-1!)
dc_half = array.array("f", [0.5] * (2048 * 2))
o_half = oracle.run_box("ControlFreakLF", dc_half, in_ch=2, block_size=512, overrides=ov_tp0)
print("  Exact g(t) = out / 0.5 (exact bits!) on DC=0.5:")
for i in [24, 25, 35, 36, 511, 512, 515, 516, 519, 520, 1023, 1024]:
    g = o_half[i*2] * 2.0
    print(f"    f={i:4d}: g={g:.10f} ({hex(f2u(g))})")

print("\n=== 3. CRACK TRUE-PEAK=1 FILTER (DC=2.0 LONG + ALL 4 PHASES OF 4x INTERPOLATOR) ===")
# (a) DC=2.0 up to t=2048
s_dc = array.array("f", [0.0] * (2048 * 2))
for i in range(2048): s_dc[i*2] = 2.0; s_dc[i*2+1] = 0.01
o_dc = oracle.run_box("ControlFreakLF", s_dc, in_ch=2, block_size=512, overrides=ov_tp1)
for t in [24, 50, 100, 200, 300, 500, 1000, 1500, 2000]:
    g = o_dc[t*2+1] / 0.01
    print(f"  TP1 DC=2.0 t={t:4d}: g={g:.8f} peak_det={T_lf/g:.8f} (ratio={T_lf/(g*2.0):.8f})")

# (b) Probe half-sample phase via [2.0, 2.0] at t=100, 101 + eps at 100+k!
print("  Half-sample phase taps via [2.0, 2.0] @100,101 + eps @100+k:")
for k in range(-6, 8):
    if k in (0, 1): continue
    pks = []
    for sign in [+1.0, -1.0]:
        s = array.array("f", [0.0] * (512 * 2))
        for i in range(512): s[i*2+1] = 0.01
        s[100*2] = 2.0; s[101*2] = 2.0
        s[(100 + k)*2] = sign * 0.05
        o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov_tp1)
        gmin = min(o[i*2+1]/0.01 for i in range(100, 160))
        pks.append(T_lf / gmin)
    tap = (pks[0] - pks[1]) / (2.0 * 0.05)
    print(f"    k={k:+3d}: tap={tap:+.7f}")
