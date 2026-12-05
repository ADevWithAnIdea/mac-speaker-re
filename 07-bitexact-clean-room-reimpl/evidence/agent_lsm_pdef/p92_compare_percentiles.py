import sys, math, struct, plistlib, ctypes
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
dt = 256.0 / fs
pl = plistlib.load(open("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist", "rb"))
tr0 = struct.unpack("<1024f", pl["ChannelData"][0]["TweeterResponse"])
tg0 = pl["ChannelData"][0]["TweeterGain"]
H2_640 = []
for k in range(321):
    f = k * 75.0
    re = sum(tr0[n]*math.cos(2*math.pi*f*n/fs) for n in range(1024))
    im = sum(tr0[n]*math.sin(2*math.pi*f*n/fs) for n in range(1024))
    H2_640.append(re*re + im*im)

# Compile enhanced C analyzer returning sorted 94-bin dB SPLs (with actual 1024-tap TweeterResponse convolution too!)
import subprocess
c_src = r'''
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <string.h>

/* Convolve x with 1024-tap tr, then 640-pt Hann DFT every 256 samples -> return gm, p25, p40, p50, trim_gm(75%), am */
void analyze_conv_640(
    const float *x, int n_samples, const float *tr1024, float tg,
    int k_lo, int k_hi,
    double *out_gm, double *out_p25, double *out_p40, double *out_p50, double *out_tgm, double *out_am,
    int n_chunks
) {
    /* Time-domain convolution y_pa[i] = tg * sum_{m=0}^{1023} tr[m] * x[i - m] */
    float *y = (float *)calloc((size_t)n_samples, sizeof(float));
    /* Reverse tr for vDSP_conv or direct dot */
    for (int i = 0; i < n_samples; i++) {
        int m_max = (i < 1023) ? i : 1023;
        double acc = 0.0;
        for (int m = 0; m <= m_max; m++) acc += (double)tr1024[m] * (double)x[i - m];
        y[i] = (float)(acc * (double)tg);
    }

    vDSP_DFT_Setup dft = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    float hann[640];
    double w_norm = 0.0;
    for (int i = 0; i < 640; i++) {
        hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / 640.0f));
        w_norm += (double)hann[i] * (double)hann[i];
    }
    const double p_ref2 = 4e-10;
    const double scale = 1.0 / (4.0 * 320.0 * w_norm * p_ref2);
    float in_re[320], in_im[320], out_re[320], out_im[320];
    double dbs[320];
    for (int c = 0; c < n_chunks; c++) {
        int end = (c + 1) * 256;
        for (int i = 0; i < 320; i++) {
            int i0 = end - 640 + 2*i;
            int i1 = i0 + 1;
            in_re[i] = (i0 >= 0 && i0 < n_samples) ? y[i0] * hann[2*i] : 0.0f;
            in_im[i] = (i1 >= 0 && i1 < n_samples) ? y[i1] * hann[2*i+1] : 0.0f;
        }
        vDSP_DFT_Execute(dft, in_re, in_im, out_re, out_im);
        double sum_db = 0.0, sum_p = 0.0;
        int cnt = 0;
        for (int k = k_lo; k <= k_hi; k++) {
            double re = out_re[k], im = out_im[k];
            double p = (re*re + im*im) * scale;
            double ldb = 10.0 * log10(p > 1e-18 ? p : 1e-18);
            dbs[cnt++] = ldb;
            sum_db += ldb;
            sum_p += p;
        }
        for (int a = 0; a < cnt; a++) {
            for (int b = a + 1; b < cnt; b++) {
                if (dbs[b] < dbs[a]) { double t = dbs[a]; dbs[a] = dbs[b]; dbs[b] = t; }
            }
        }
        /* Trimmed geometric mean of bottom 75% bins (rejects top 25% tonal spikes!) */
        int n75 = (cnt * 3) / 4;
        double sum75 = 0.0;
        for (int a = 0; a < n75; a++) sum75 += dbs[a];
        out_gm[c]  = sum_db / (double)cnt + 29.8;
        out_p25[c] = dbs[cnt / 4] + 29.8;
        out_p40[c] = dbs[(cnt * 2) / 5] + 29.8;
        out_p50[c] = dbs[cnt / 2] + 29.8;
        out_tgm[c] = sum75 / (double)n75 + 29.8;
        out_am[c]  = 10.0 * log10((sum_p / (double)cnt) > 1e-18 ? (sum_p / (double)cnt) : 1e-18) + 29.8;
    }
    vDSP_DFT_DestroySetup(dft);
    free(y);
}
'''
so_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_lsm_pdef/libmask_conv.dylib"
c_path = so_path.replace(".dylib", ".c")
with open(c_path, "w") as f: f.write(c_src)
subprocess.check_call(["clang", "-O3", "-shared", "-fPIC", "-framework", "Accelerate", c_path, "-o", so_path])
lib = ctypes.CDLL(so_path)

ov_fast = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1048577, 1.0), ("LSM", 1058838, 40.0),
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
amp_per_vl = 0.430272

tr_arr = (ctypes.c_float * 1024)(*tr0)

# Collect Oracle ground truth + features on all 3 captures!
data = {}
for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    in_cf = oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32")
    n_tot = (min(len(in_cf)//4, 240000) // 256) * 256
    n_blk = n_tot // 256
    ch2 = (ctypes.c_float * n_tot)(*[in_cf[4*i + 2] for i in range(n_tot)])
    gm = (ctypes.c_double * n_blk)()
    p25 = (ctypes.c_double * n_blk)()
    p40 = (ctypes.c_double * n_blk)()
    p50 = (ctypes.c_double * n_blk)()
    tgm = (ctypes.c_double * n_blk)()
    am = (ctypes.c_double * n_blk)()
    lib.analyze_conv_640(ch2, n_tot, tr_arr, ctypes.c_float(tg0), 40, 133, gm, p25, p40, p50, tgm, am, n_blk)
    x = array('f', [0.0]*(4*n_tot))
    for i in range(n_tot):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        x[4*i + 2] = in_cf[4*i + 2]
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_fast)[0::4]
    e_or = [(amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0 for b in range(n_blk)]
    data[cap] = (n_blk, e_or, {"gm": gm, "p25": p25, "p40": p40, "p50": p50, "tgm": tgm, "am": am})

# Evaluate each feature + offset across ALL 3 captures JOINTLY!
print("=== TIME-DOMAIN 1024-TAP TweeterResponse CONV + 640-PT DFT: JOINT RMSE ACROSS ALL 3 CAPTURES ===")
ar = math.exp(-dt / 0.30)
for fname in ["gm", "p40", "p50", "tgm"]:
    for off in [0.0, 2.0, 4.0, 6.0]:
        for hyst in [0.0, 6.0, 9.5]:
            rmses = []
            for cap in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
                n_blk, e_or, feats = data[cap]
                src = feats[fname]
                env = -100.0; se = 0.0; cnt = 0
                for b in range(4, n_blk):
                    v = max(-100.0, src[b] + off)
                    if v > env:
                        u = min(1.0, (v - env) / 75.0)
                        rate = (1.0 / 0.075) + u * (1.0 / 0.015 - 1.0 / 0.075)
                        aa = math.exp(-dt * rate)
                        env = aa * env + (1.0 - aa) * v
                    else:
                        vt = min(env, v + hyst) if (hyst > 0 and v > 10.0) else v
                        env = ar * env + (1.0 - ar) * vt
                    pred = max(0.0, min(70.0, env))
                    ref = max(0.0, min(70.0, e_or[b]))
                    if ref > 2.0 or pred > 2.0:
                        se += (pred - ref)**2; cnt += 1
                rmses.append(math.sqrt(se / max(cnt, 1)))
            avg_r = sum(rmses) / 3.0
            if avg_r < 4.5:
                print(f"  {fname:4s} off={off:+4.1f} hyst={hyst:4.1f}: avg={avg_r:.2f} dB | sys={rmses[0]:.2f}  speech={rmses[1]:.2f}  music={rmses[2]:.2f}")
