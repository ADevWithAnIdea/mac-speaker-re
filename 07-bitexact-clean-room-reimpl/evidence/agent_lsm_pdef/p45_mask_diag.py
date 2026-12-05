import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

# Test what E_mask values the oracle ACTUALLY uses by comparing:
#   (a) Default (with masking) vs (b) NoMask (ME0..ME3 = 200 dB) vs (c) Stage10b with different masking formulas!
# Wait: we can measure the spectral flatness and energy of ch2 directly on system_sounds, speech, music_synth!

def analyze_capture(name, path_in):
    x = oracle.read_f32(path_in)
    n_frames = len(x) // 4
    # Compute 256-pt DFT power on ch2 at 256-sample hops for bins 16..53 (3..10 kHz)
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / 256.0)) for i in range(256)]
    vfs = 11.885022274370185
    # Precompute cos/sin for k=16..53
    ks = list(range(16, 54))
    cos_t = [[math.cos(2.0 * math.pi * k * n / 256.0) for n in range(256)] for k in ks]
    sin_t = [[math.sin(2.0 * math.pi * k * n / 256.0) for n in range(256)] for k in ks]
    scale_p = (vfs * vfs) / (96.0 * 128.0)  # standard DFT (not vDSP 2x scaled -> factor 1 instead of 4)
    c_atk = math.exp(-(256.0/48000.0) / 0.01)
    c_rel = math.exp(-(256.0/48000.0) / 0.06)
    bin_p = [0.0] * len(ks)
    gms, ams, sfms, p50s = [], [], [], []
    # sample every 16th block (for speed, wait we need smoothing every block - do first 1500 blocks ~ 8s)
    n_blks = min(n_frames // 256, 400)
    for b in range(n_blks):
        base = b * 256
        w = [x[(base + i) * 4 + 2] * hann[i] for i in range(256)]
        # quick check if silent
        e = sum(v*v for v in w)
        if e < 1e-16:
            for j in range(len(ks)):
                bin_p[j] *= c_rel
            continue
        for j, k in enumerate(ks):
            re = sum(w[i] * cos_t[j][i] for i in range(256))
            im = sum(w[i] * sin_t[j][i] for i in range(256))
            pk = (re*re + im*im) * scale_p
            c = c_atk if pk > bin_p[j] else c_rel
            bin_p[j] = c * bin_p[j] + (1.0 - c) * pk
        ps = [max(p, 1e-12) for p in bin_p]
        dbs = sorted(10.0 * math.log10(p) for p in ps)
        gm = sum(dbs) / len(dbs)
        am = 10.0 * math.log10(sum(ps) / len(ps))
        sfm = gm - am
        p50 = dbs[len(dbs)//2]
        if am + 90.41 > 20.0:
            gms.append(gm + 90.41)
            ams.append(am + 90.41)
            sfms.append(sfm)
            p50s.append(p50 + 90.41)
    if ams:
        print(f"{name:18s}: active_blks={len(ams):3d} | AM_e=[{min(ams):5.1f},{max(ams):5.1f}] | GM_e=[{min(gms):5.1f},{max(gms):5.1f}] | SFM=[{min(sfms):5.1f},{max(sfms):5.1f}] | GM+0.3*SFM_max={max(g+0.3*s for g,s in zip(gms,sfms)):5.1f}")
    else:
        print(f"{name:18s}: no active blks")

for nm in ["system_sounds_v100_Pdef", "speech_v100_Pdef", "music_synth_v100_Pdef"]:
    analyze_capture(nm, oracle.CAPTURES_DIR / nm / "09_ControlFreak.f32")
