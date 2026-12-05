import sys, math, struct, plistlib
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
dt = 256.0 / fs  # 5.3333 ms per chunk

# 1. First fit the EXACT attack & release ODE on the clean deterministic 75-Hz comb step data from p86!
# Data from p86 (pre=34.57, hi=63.50, span=28.93 dB):
p86_atk = {
    (0.075, 15.0, 75.0): [(0,34.73),(1,35.37),(2,35.91),(3,36.95),(4,37.95),(6,40.45),(8,43.08),(12,47.96),(16,51.88),(24,57.64),(32,60.42),(48,62.69),(70,63.13)],
    (0.075,  1.0, 75.0): [(0,35.27),(1,36.96),(2,38.76),(3,41.04),(4,43.11),(6,47.13),(8,50.52),(12,55.40),(16,58.36),(24,61.80),(32,62.80),(48,63.37),(70,63.08)],
    (0.075,  5.0, 75.0): [(0,35.09),(1,36.18),(2,37.38),(3,39.15),(4,40.86),(6,44.51),(8,47.87),(12,53.12),(16,56.61),(24,60.89),(32,62.38),(48,63.28),(70,62.80)],
    (0.075, 15.0, 30.0): [(0,34.96),(1,35.74),(2,36.54),(3,37.92),(4,39.31),(6,42.57),(8,45.82),(12,51.32),(16,55.22),(24,60.16),(32,62.03),(48,63.21),(70,62.89)],
    (0.200, 15.0, 75.0): [(0,34.66),(1,35.25),(2,35.74),(3,36.73),(4,37.71),(6,40.21),(8,42.90),(12,47.96),(16,52.06),(24,57.97),(32,60.72),(48,62.81),(70,63.13)],
}

# Wait! Look closely at (0.075, 15, 75) vs (0.200, 15, 75):
# At d=0..8, 0.200 is SLOWER (35.25 vs 35.37, 37.71 vs 37.95).
# At d=16..32, 0.200 is FASTER (52.06 vs 51.88, 57.97 vs 57.64)!
# WAIT A SECOND! How can a LARGER MaskAttack be SLOWER at d=0..8 and FASTER at d=16..32?!
# Because there are TWO stages (e.g., a fast attack envelope + a slow envelope, or nonlinear tau(delta) where delta = E_in - E_env)!
# Wait: test a simple nonlinear 1-pole in dB:
#   delta = E_in - E_env > 0
#   Model 1: tau = MaskAttack * (1 + (Fast - 1) * clamp(1 - delta/Range, 0, 1))? No, when Fast increases 1->5->15->50, attack gets SLOWER!
#   Wait: check tau_eff at d=1..32 for each config by computing instantaneous slope dE/dt / (63.3 - E)!
print("=== Instantaneous effective tau = (63.3 - E) / (dE/dt) on p86 attack curves ===")
for key, pts in p86_atk.items():
    taus = []
    for j in range(len(pts)-2):
        b0, e0 = pts[j]
        b1, e1 = pts[j+1]
        if e1 > e0 + 0.1 and b0 >= 2:
            dedt = (e1 - e0) / ((b1 - b0) * dt)
            rem = 63.3 - 0.5*(e0 + e1)
            if rem > 2.0:
                taus.append(f"d={b0}({rem:.0f}dB):{rem/dedt*1000:.0f}ms")
    print(f"  Atk={key[0]:.3f} Fast={key[1]:4.1f} Rng={key[2]:4.1f}: " + "  ".join(taus))

# 2. Now let's check our TweeterResponse + 640-pt FFT gm_bin model DIRECTLY on ALL 3 real captures
#    by comparing our predicted E_mask(t) (using a simple 1-pole ODE) against Oracle E_mask(t) at EVERY 4th block!
pl = plistlib.load(open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb"))
tr0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
tg0 = pl["ChannelData"][0]["TweeterGain"]
H2_640 = []
for k in range(321):
    f = k * 75.0
    re = sum(tr0[n]*math.cos(2*math.pi*f*n/fs) for n in range(1024))
    im = sum(tr0[n]*math.sin(2*math.pi*f*n/fs) for n in range(1024))
    H2_640.append(re*re + im*im)

# Wait: instead of slow Python 640-pt DFT, compute 256-pt FFT? No, let's compile a tiny 40-line C helper in scratch
# using vDSP to compute 640-pt (or 512-pt) Hann DFT + gm_bin at EVERY 256-sample chunk in 2 milliseconds!
# Actually, let's check: does 512-pt vDSP FFT with |H_tw(k * 48000/512)|^2 match 640-pt DFT to 0.1 dB on real audio?
# Let's write a tiny C test or just use C with direct cos/sin for 94 bins (or vDSP_DFT_zrop_CreateSetup with N=640!!).
# YES!! Apple Accelerate vDSP_DFT_zrop_CreateSetup supports N = 640 = 5 * 2^7 NATIVELY!!
print("\nTesting vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD)...")
import subprocess, ctypes
c_src = r'''
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
void analyze_640(const float *x, int n_samples, const float *h2_321, float tg,
                 int k_lo, int k_hi, double *out_gm, double *out_am, double *out_med, int n_chunks) {
    vDSP_DFT_Setup dft = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    float hann[640];
    double w_norm = 0.0;
    for (int i = 0; i < 640; i++) {
        hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / 640.0f));
        w_norm += (double)hann[i] * (double)hann[i];
    }
    const double p_ref2 = 4e-10; /* (20e-6)^2 */
    /* vDSP_DFT_zrop outputs 2x standard DFT on real bins -> |X_vdsp|^2 = 4 * |X_std|^2 */
    const double scale = ((double)tg * (double)tg) / (4.0 * 320.0 * w_norm * p_ref2);
    float in_re[320], in_im[320], out_re[320], out_im[320];
    double dbs[320];
    for (int c = 0; c < n_chunks; c++) {
        int end = (c + 1) * 256;
        for (int i = 0; i < 320; i++) {
            int i0 = end - 640 + 2*i;
            int i1 = i0 + 1;
            float s0 = (i0 >= 0 && i0 < n_samples) ? x[i0] * hann[2*i] : 0.0f;
            float s1 = (i1 >= 0 && i1 < n_samples) ? x[i1] * hann[2*i+1] : 0.0f;
            in_re[i] = s0;
            in_im[i] = s1;
        }
        vDSP_DFT_Execute(dft, in_re, in_im, out_re, out_im);
        double sum_db = 0.0, sum_p = 0.0;
        int cnt = 0;
        for (int k = k_lo; k <= k_hi; k++) {
            double re = out_re[k], im = out_im[k];
            double p = (re*re + im*im) * scale * (double)h2_321[k];
            double ldb = 10.0 * log10(p > 1e-18 ? p : 1e-18);
            dbs[cnt++] = ldb;
            sum_db += ldb;
            sum_p += p;
        }
        /* sort dbs for median */
        for (int a = 0; a < cnt; a++) {
            for (int b = a + 1; b < cnt; b++) {
                if (dbs[b] < dbs[a]) { double t = dbs[a]; dbs[a] = dbs[b]; dbs[b] = t; }
            }
        }
        out_gm[c] = sum_db / (double)cnt + 29.8;
        out_am[c] = 10.0 * log10((sum_p / (double)cnt) > 1e-18 ? (sum_p / (double)cnt) : 1e-18) + 29.8;
        out_med[c] = dbs[cnt / 2] + 29.8;
    }
    vDSP_DFT_DestroySetup(dft);
}
'''
so_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_lsm_pdef/libmask640.dylib"
c_path = so_path.replace(".dylib", ".c")
with open(c_path, "w") as f: f.write(c_src)
subprocess.check_call(["clang", "-O3", "-shared", "-fPIC", "-framework", "Accelerate", c_path, "-o", so_path])
lib = ctypes.CDLL(so_path)
print("vDSP_DFT_zrop(640) compiled OK!")

ov_meter = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),
    ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.40), ("LSM", 1058827, 0.75),
    ("LSM", 1058828, 0.0),  ("LSM", 1058829, 35.0), ("LSM", 1058830, 70.0), ("LSM", 1058831, 120.0),
]
def amp_521(y0, i0, i1):
    re = im = 0.0
    M = i1 - i0
    for k in range(M):
        i = i0 + k
        w = 0.5*(1.0 - math.cos(2*math.pi*k/M))
        ph = 2*math.pi*521.0*i/fs
        re += w * y0[i] * math.cos(ph)
        im += w * y0[i] * math.sin(ph)
    return 2.0 * math.hypot(re, im) / (0.5 * M)
amp_per_vl = 0.429961

h2_arr = (ctypes.c_float * 321)(*H2_640)

for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    n_tot = (min(len(in_cf)//4, 240000) // 256) * 256
    n_blk = n_tot // 256
    ch2 = (ctypes.c_float * n_tot)(*[in_cf[4*i + 2] for i in range(n_tot)])
    gm = (ctypes.c_double * n_blk)()
    am = (ctypes.c_double * n_blk)()
    med = (ctypes.c_double * n_blk)()
    lib.analyze_640(ch2, n_tot, h2_arr, ctypes.c_float(tg0), 40, 133, gm, am, med, n_blk)

    # Get Oracle ground truth E_mask at EVERY chunk!
    x = array('f', [0.0]*(4*n_tot))
    for i in range(n_tot):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = in_cf[4*i + 2]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_meter)[0::4]
    e_or = [(amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0 for b in range(n_blk)]

    # Test smoothing gm[b] with various attack/release parameters and compute RMSE vs e_or (where e_or > 1 dB or pred > 1 dB)!
    print(f"\n=== {cap} (n_blk={n_blk}) ===")
    for name, src in [("gm_bin", gm), ("med_bin", med)]:
        for offset in [-2.0, 0.0, +2.0, +4.0]:
            for tau_a in [0.06, 0.10, 0.15]:
                for tau_r in [0.20, 0.30, 0.40]:
                    aa = math.exp(-dt / tau_a)
                    ar = math.exp(-dt / tau_r)
                    env = -100.0
                    se = 0.0; cnt = 0
                    for b in range(4, n_blk):
                        v = src[b] + offset
                        if v < -100.0: v = -100.0
                        if v > env:
                            env = aa * env + (1.0 - aa) * v
                        else:
                            env = ar * env + (1.0 - ar) * v
                        pred = max(0.0, env)
                        ref = max(0.0, e_or[b])
                        if ref > 2.0 or pred > 2.0:
                            se += (pred - ref)**2
                            cnt += 1
                    rmse = math.sqrt(se / max(cnt, 1))
                    if rmse < 6.5:
                        print(f"  {name:7s} off={offset:+4.1f} ta={tau_a:.2f} tr={tau_r:.2f}: RMSE={rmse:5.2f} dB (n={cnt})")
