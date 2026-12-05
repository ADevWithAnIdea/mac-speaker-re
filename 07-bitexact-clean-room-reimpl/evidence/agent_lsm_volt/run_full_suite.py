import array
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10a_lsm_poff import Stage10aLSMPoff
from stages.stage06_volt import Stage06VolumeTaper

HALF1 = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc")

print("=================================================================")
print("PART 1: 10a_LSM (Poff) EXHAUSTIVE 0-ULP VERIFICATION")
print("=================================================================")
lsm_params = oracle.get_box_params("AID37_general", "LSM")
lsm = Stage10aLSMPoff.from_lsm_params(lsm_params)

# 1A. Full system_sounds (613,134 frames x 4 ch = 2,452,536 floats)
in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v075_Poff" / "00_in.f32")
ref_sys = oracle.read_f32(HALF1 / "lsm_poff.f32")
lsm.reset()
pred_sys = lsm.process_interleaved(in_sys, block_size=512)
res = oracle.compare_f32(ref_sys, pred_sys)
print(oracle.fmt_cmp("1A. FULL system_sounds (4ch, bs=512)", res))
assert res["exact"], f"Failed 1A: {res}"

# 1B. Full speech_v075_Poff and music_synth_v075_Poff via oracle
for stim in ("speech_v075_Poff", "music_synth_v075_Poff"):
    in_s = oracle.read_f32(oracle.CAPTURES_DIR / stim / "00_in.f32")
    ref_s = oracle.run_box("LSM", in_s, in_ch=2, mvsc=0.75, block_size=512, protection="off", pilot="off")
    lsm.reset()
    pred_s = lsm.process_interleaved(in_s, block_size=512)
    res = oracle.compare_f32(ref_s, pred_s)
    print(oracle.fmt_cmp(f"1B. FULL {stim} (4ch, bs=512)", res))
    assert res["exact"], f"Failed 1B {stim}: {res}"

# 1C. Synthetic noise + chirp + DC + -0.0 + subnormals (2053 frames, non-multiple of 8!)
rng = random.Random(42)
n_syn = 2053
syn = array.array("f", [0.0]) * (n_syn * 2)
for i in range(n_syn):
    if i < 500:
        # White noise + chirp
        t = i / 48000.0
        syn[2 * i] = 0.4 * rng.uniform(-1.0, 1.0) + 0.3 * math.sin(2.0 * math.pi * (80.0 + 1500.0 * t) * t)
        syn[2 * i + 1] = 0.5 * math.cos(2.0 * math.pi * 486.0 * t) + 0.25 * rng.uniform(-1.0, 1.0)
    elif i < 1000:
        # DC step
        syn[2 * i] = 0.5
        syn[2 * i + 1] = -0.25
    elif i < 1500:
        # Silence with -0.0 and tiny subnormal impulse
        syn[2 * i] = 1e-42 if i == 1000 else -0.0
        syn[2 * i + 1] = -1e-42 if i == 1000 else -0.0
    else:
        # Impulse train
        syn[2 * i] = 0.9 if (i % 7 == 0) else 0.0
        syn[2 * i + 1] = -0.7 if (i % 11 == 0) else 0.0

for bs in (1, 3, 4, 5, 7, 8, 9, 12, 16, 256, 512):
    ref_syn = oracle.run_box("LSM", syn, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
    lsm.reset()
    pred_syn = lsm.process_interleaved(syn, block_size=bs)
    res = oracle.compare_f32(ref_syn, pred_syn)
    print(oracle.fmt_cmp(f"1C. synth(2053f) bs={bs:3d} (4ch)", res))
    assert res["exact"], f"Failed 1C bs={bs}: {res}"

# 1D. Non-multiple-of-8 tail lengths (1025, 1027, 1029, 1030, 1031) at bs=16 and bs=512
for nf in (1025, 1027, 1029, 1030, 1031):
    seg = in_sys[: nf * 2]
    for bs in (16, 512):
        ref_t = oracle.run_box("LSM", seg, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
        lsm.reset()
        pred_t = lsm.process_interleaved(seg, block_size=bs)
        res = oracle.compare_f32(ref_t, pred_t)
        assert res["exact"], f"Failed 1D nf={nf} bs={bs}: {res}"
print("1D. Non-mult-of-8 lengths [1025,1027,1029,1030,1031] x bs=[16,512]: ALL BYTE-EXACT (0 ULP)")

print("\n=================================================================")
print("PART 2: 06_AUVolumeTaper (volt) EXHAUSTIVE 0-ULP VERIFICATION")
print("=================================================================")
vparams = oracle.get_box_params_by_name("AID37_general", "AUVolumeTaper")
curve_db = [vparams[f"CustomCurve_{i}"] for i in range(17)]

# 2A. Full system_sounds (613,134 frames x 2 ch = 1,226,268 floats) for mvsc = 0.25, 0.37, 0.5, 0.75, 1.0
for v in (0.25, 0.37, 0.5, 0.75, 1.0):
    ref_v = oracle.read_f32(HALF1 / f"volt_{v}.f32")
    vt = Stage06VolumeTaper(curve_db)
    pred_v = vt.process_interleaved(in_sys, n_ch=2, mvsc=v, block_size=512, pregain_db=0.0)
    res = oracle.compare_f32(ref_v, pred_v)
    print(oracle.fmt_cmp(f"2A. FULL system_sounds mvsc={v:4.2f} (bs=512)", res))
    assert res["exact"], f"Failed 2A mvsc={v}: {res}"

# 2B. PreGain = -6.0 across bs = 1, 2, 3, 4, 5, 7, 8, 16, 512 on BOTH ones AND real audio (system_sounds 2048f)
ones2k = array.array("f", [1.0] * (2048 * 2))
sys2k = in_sys[1000 * 2 : 3048 * 2]  # active stereo audio segment
for bs in (1, 2, 3, 4, 5, 7, 8, 16, 512):
    for label, buf in (("ones2k", ones2k), ("sys2k", sys2k)):
        ref_pg = oracle.run_box("AUVolumeTaper", buf, in_ch=2, mvsc=1.0, block_size=bs,
                                overrides=[("AUVolumeTaper", 5, -6.0)])
        vt = Stage06VolumeTaper(curve_db)
        pred_pg = vt.process_interleaved(buf, n_ch=2, mvsc=1.0, block_size=bs, pregain_db=-6.0)
        res = oracle.compare_f32(ref_pg, pred_pg)
        if label == "sys2k":
            print(oracle.fmt_cmp(f"2B. PreGain=-6.0 {label} bs={bs:3d}", res))
        assert res["exact"], f"Failed 2B {label} bs={bs}: {res}"

# 2C. mvsc = 0.25, 0.37, 0.5, 0.75, 1.0 across bs = 1, 2, 3, 4, 5, 7, 8, 16, 512 on sys2k
for v in (0.25, 0.37, 0.5, 0.75, 1.0):
    for bs in (1, 2, 3, 4, 5, 7, 8, 16, 512):
        ref_m = oracle.run_box("AUVolumeTaper", sys2k, in_ch=2, mvsc=v, block_size=bs)
        vt = Stage06VolumeTaper(curve_db)
        pred_m = vt.process_interleaved(sys2k, n_ch=2, mvsc=v, block_size=bs, pregain_db=0.0)
        res = oracle.compare_f32(ref_m, pred_m)
        assert res["exact"], f"Failed 2C mvsc={v} bs={bs}: {res}"
    print(f"2C. mvsc={v:4.2f} x bs=[1,2,3,4,5,7,8,16,512] on sys2k: ALL BYTE-EXACT (0 ULP)")

print("\nALL TESTS PASSED WITH 0 DIFFS / 0 ULP / memcmp==0!")
