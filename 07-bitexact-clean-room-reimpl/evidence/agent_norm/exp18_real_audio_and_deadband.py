import sys, math, struct, array, wave
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0: t = 2.0 - a; return t*t*t / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    return sum(pwl_gain(T + k * h, T, M, U, D) * bspline3((L - (T + k * h)) / h) for k in range(k0 - 1, k0 + 3))

def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# === 1. Exact deadband edges around exp = -18 (1 kHz L-only, hp=0, 6s) ===
print("=== 1. Exact deadband sweep around L_init = -18.0 (1 kHz L-only, hp=0, 6s) ===")
# Note: for 1 kHz L-only (hp=0), L_BS1770 = amp_db - 3.053
n_6s = 512 * 560
for amp_db in [-13.0, -13.5, -13.7, -13.8, -13.9, -14.0, -14.5, -15.0, -15.5, -15.6, -15.7, -15.8, -16.0, -16.5]:
    a = 10.0 ** (amp_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_6s)
    for i in range(n_6s): x[2*i] = a * math.sin(2*math.pi*1000*i/SR); x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 10, 0.0)])
    L_end = inv_bspline(20.0 * math.log10(y[2*(n_6s-1)+1] / dc))
    L_bs = amp_db - 3.053
    print(f"  amp={amp_db:+5.1f} (L_bs={L_bs:+7.3f}): L@6s={L_end:+9.5f} (dL={L_end - (-18.0):+8.5f})")

# === 2. Check Det1 release when amp=1.0 decays all the way to L=-25 ===
print("\n=== 2. Det1 release: amp=1.0 decaying to L=-25 (exp=-60, 12 kHz, 100ms pulse, 5.5s) ===")
n_55 = 512 * 520
x = array.array("f", [0.0]) * (2 * n_55)
for i in range(4800): x[2*i] = 1.0 * math.sin(2*math.pi*12000*i/SR)
for i in range(n_55): x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 28, -60.0)])
for b in [110, 150, 210, 270, 330, 390, 450, 500]:
    L = inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc))
    Lp = inv_bspline(20.0 * math.log10(y[2*((b-1)*512+511)+1] / dc))
    print(f"  b={b:3d} ({(b+1)*512/SR*1000:6.1f}ms): L={L:+9.5f} dL/blk={L-Lp:+.6f}")

# === 3. Inspect real audio captures (system_sounds, speech, music_synth) ===
print("\n=== 3. Real audio gain/loudness trajectories (bs=512 vs bs=256) ===")
def load_wav_f32(path):
    with wave.open(path, "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 48000
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        s16 = array.array("h"); s16.frombytes(raw)
        return array.array("f", (v / 32768.0 for v in s16))
    elif sw == 4:
        # could be int32 or float32 — check captures instead!
        return None
    return None

for clip in ["system_sounds", "speech", "music_synth"]:
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in)
    yref = oracle.read_f32(p_out)
    y512 = oracle.run_box("Norm", xin, block_size=512)
    y256 = oracle.run_box("Norm", xin, block_size=256)
    print(f"\n  {clip} ({len(xin)//2} frames = {len(xin)//2/SR:.2f}s):")
    print("    capture vs run_box(512):", oracle.fmt_cmp("512", oracle.compare_f32(yref, y512)))
    print("    run_box(512) vs (256):  ", oracle.fmt_cmp("512v256", oracle.compare_f32(y512, y256)))
    # Sample gain trajectory every 0.5 s
    n_f = len(xin) // 2
    traj = []
    for t_idx in range(0, n_f, SR // 2):
        # find loudest sample in [t_idx..t_idx+512] to divide cleanly
        best_i = -1; best_a = 1e-4
        for i in range(max(144, t_idx), min(n_f, t_idx + 1024)):
            a = abs(xin[2*(i-144)])
            if a > best_a: best_a = a; best_i = i
        if best_i >= 0:
            g = y512[2*best_i] / xin[2*(best_i-144)]
            gdb = 20.0 * math.log10(abs(g))
            traj.append(f"{t_idx/SR:.1f}s:{gdb:+.2f}dB(L={inv_bspline(gdb):.1f})")
    print("    traj:", " | ".join(traj[:12]))
