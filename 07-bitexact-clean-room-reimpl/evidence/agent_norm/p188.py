import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = SCRATCH / "p186_b3.c"
so = SCRATCH / "libp186.dylib"
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_src), "-framework", "Accelerate", "-lm", "-o", str(so)], check=True)
lib = ctypes.CDLL(str(so))
lib.run_sim.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)
]

SR = 48000
DC = 1.0 / 65536.0
def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

def run_m(x, bs=512, eb1=0, r0=1.25, r1=3.25, cdf_mode=1):
    nf = len(x) // 2
    out = array.array("f", [0.0]) * (2 * nf)
    nb = (nf + 511) // 512
    tr = (ctypes.c_double * (4 * nb))()
    in_p = (ctypes.c_float * len(x)).from_buffer(x)
    out_p = (ctypes.c_float * len(out)).from_buffer(out)
    lib.run_sim(
        in_p, out_p, nf, bs,
        -18.0,
        26, 75, 4, 5,
        1.0 / (4096.0 / 48000.0),
        r0, r1, 5.0, 2.0,
        20.0, 1,
        eb1, 60, 0,
        0, cdf_mode, 0, 0, 5, tr
    )
    return out, tr

print("=== 1. Check 0 dBFS -> silence / -80 / -60 dBFS vs model ===")
nb_on, nb_off = 19, 47
nb2 = nb_on + nb_off
for name, db in [("silence(0)", None), ("-80dBFS", -80.0), ("-60dBFS", -60.0), ("-30dBFS", -30.0)]:
    x = array.array("f", [0.0] * (2 * nb2 * 512))
    amp2 = 0.0 if db is None else 10.0**(db/20.0)
    for i in range(nb2 * 512):
        amp = 1.0 if i < nb_on * 512 else amp2
        x[2*i] = amp * math.sin(2*math.pi*1000.0*i/SR)
        x[2*i+1] = DC
    yo = oracle.run_box("Norm", x, 2, block_size=512)
    for eb1 in (0, 1):
        yp, tr = run_m(x, 512, eb1=eb1)
        res = oracle.compare_f32(yo, yp)
        Lo65 = inv_bs(20*math.log10(max(yo[2*(65*512+511)+1]/DC, 1e-12)))
        Lp65 = inv_bs(20*math.log10(max(yp[2*(65*512+511)+1]/DC, 1e-12)))
        print(f"  0->{name:10s} eb1={eb1}: SNR={res['snr_db']:6.2f} dB max_abs={res['max_abs']:.2e}  L65: ora={Lo65:.5f} mod={Lp65:.5f} (diff={Lp65-Lo65:+.5f})")

print("\n=== 2. Check all 5 real tracks at bs=512 AND bs=256 (eb1=0 vs eb1=1) ===")
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
for bs in (512, 256):
    for eb1 in (0, 1):
        snrs = []
        parts = []
        for clip in clips:
            cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
            xin = oracle.read_f32(cap_dir / "00_in.f32")
            ref = oracle.read_f32(cap_dir / "01_Norm.f32") if bs == 512 else oracle.run_box("Norm", xin, 2, block_size=bs)
            pred, _ = run_m(xin, bs=bs, eb1=eb1)
            r = oracle.compare_f32(ref, pred)
            snrs.append(r["snr_db"])
            parts.append(f"{clip[:6]}={r['snr_db']:5.2f}")
        print(f"  bs={bs:3d} eb1={eb1}: mean={sum(snrs)/5:6.2f} dB | " + " ".join(parts))

print("\n=== 3. Diagnose stepped_pink b=90..150 and music_synth b=528..550 ===")
for clip, b_lo, b_hi in [("stepped_pink", 90, 145), ("music_synth", 528, 550), ("system_sounds", 825, 860)]:
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    ref = oracle.read_f32(cap_dir / "01_Norm.f32")
    pred, tr = run_m(xin, bs=512, eb1=0)
    print(f"\n--- {clip} b={b_lo}..{b_hi} ---")
    for b in range(b_lo, b_hi+1):
        # estimate gain ratio in block b at tail sample
        i0 = b*512 + 256
        i1 = b*512 + 512
        er = sum(ref[2*i]**2 + ref[2*i+1]**2 for i in range(i0, i1))
        ep = sum(pred[2*i]**2 + pred[2*i+1]**2 for i in range(i0, i1))
        ei = sum(xin[2*(i-144)]**2 + xin[2*(i-144)+1]**2 for i in range(i0, i1))
        if ei < 1e-12:
            if b % 10 == 0:
                print(f"  b={b:4d} SILENT  mod: d1={tr[4*b]:.3f} d2={tr[4*b+1]:.3f} d3={tr[4*b+2]:.3f} LI={tr[4*b+3]:.3f}")
            continue
        gdb_o = 10*math.log10(max(er/ei, 1e-18))
        gdb_p = 10*math.log10(max(ep/ei, 1e-18))
        Lo = inv_bs(gdb_o)
        Lp = inv_bs(gdb_p)
        if abs(Lp - Lo) > 0.02 or b in (b_lo, b_hi) or clip == "music_synth":
            print(f"  b={b:4d}: Lo={Lo:7.3f} Lp={Lp:7.3f} (err={Lp-Lo:+6.3f}) | d1={tr[4*b]:7.3f} d2={tr[4*b+1]:7.3f} d3={tr[4*b+2]:7.3f} LI={tr[4*b+3]:7.3f}")
