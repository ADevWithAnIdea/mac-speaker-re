import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000

print("=== 1. COMPARE OUR stage01_norm.c AGAINST ORACLE(default) vs ORACLE(p35=1,p34=1) ===")
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for clip in clips:
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    y_def = oracle.read_f32(cap_dir / "01_Norm.f32")
    y_vad = oracle.run_box("Norm", xin, 2, block_size=512, overrides=[("Norm", 35, 1.0), ("Norm", 34, 1.0)])
    y_prd = Stage01Norm.from_introspect("Norm").process_interleaved(xin, 2, 512)
    c_dv = oracle.compare_f32(y_def, y_vad)
    c_pd = oracle.compare_f32(y_def, y_prd)
    c_pv = oracle.compare_f32(y_vad, y_prd)
    print(f"  {clip:16s}: def_vs_vad={c_dv['snr_db']:6.2f} dB | prd_vs_def={c_pd['snr_db']:6.2f} dB | prd_vs_vad={c_pv['snr_db']:6.2f} dB")

print("\n=== 2. TEST param 45 (VAD release time) WITH p35=1, p34=1 ON -14 (10s) -> -18 (16s), p28=-25 ===")
def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(50):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

N = SR * 26
a14 = 10.0**(-14.0/20.0); a18 = 10.0**(-18.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a14 if i < SR*10 else a18
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x[2*i] = v; x[2*i+1] = v
for label, ov in [
    ("default (p35=0)         ", [("Norm", 28, -25.0)]),
    ("VAD=1, p45=5s           ", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)]),
    ("VAD=1, p45=10s (default)", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 10.0)]),
    ("VAD=1, p45=30s          ", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 30.0)]),
]:
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
    pts = []
    for ds in [0, 2, 4, 6, 8, 10, 12, 14]:
        b = int((10 + ds) * SR) // 512
        s0 = b*512 + 384; s1 = (b+1)*512
        gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if abs(x[2*(i-144)]) > 1e-5]
        gs.sort()
        pts.append(f"{inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12))):7.3f}")
    print(f"  {label}: " + " ".join(pts))

print("\n=== 3. ALSO CHECK WHAT DIFFERS BETWEEN def AND vad=1 ON music_synth & system_sounds ===")
for clip in ["music_synth", "system_sounds"]:
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    y_def = oracle.read_f32(cap_dir / "01_Norm.f32")
    y_vad = oracle.run_box("Norm", xin, 2, block_size=512, overrides=[("Norm", 35, 1.0), ("Norm", 34, 1.0)])
    n_blk = (len(xin)//2)//512
    print(f"\n  --- {clip} (def vs vad=1 every 64 blks) ---")
    for b in range(0, n_blk, 64):
        s0 = b*512 + 256; s1 = (b+1)*512
        gd = [y_def[2*i]/xin[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(xin[2*(i-144)]) > 1e-4]
        gv = [y_vad[2*i]/xin[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(xin[2*(i-144)]) > 1e-4]
        if len(gd) >= 10 and len(gv) >= 10:
            gd.sort(); gv.sort()
            Ld = inv_curve(20.0*math.log10(max(gd[len(gd)//2], 1e-12)))
            Lv = inv_curve(20.0*math.log10(max(gv[len(gv)//2], 1e-12)))
            print(f"    b={b:4d} ({b*512/SR:5.2f}s): def={Ld:7.3f}  vad1={Lv:7.3f}  diff={Ld-Lv:+6.3f}")
