import array
import json
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    with open("/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json") as f:
        d = json.load(f)
    lsm = next(b for b in d["boxes"] if b["name"] == "LSM")
    pdict = {p["id"]: p for p in lsm["params"]}

    print("=== 1. Inspect all TS banks hi=3..17 ===")
    for hi in range(3, 18):
        b = hi * 1024
        rdc = pdict[b+1]["val"]; bl = pdict[b+4]["val"]; mms = pdict[b+5]["val"]
        rms = pdict[b+6]["val"]; kms = pdict[b+7]["val"]; use_c = pdict[b+24]["val"]
        en_l = pdict[b+13]["val"]; le = pdict[b+16]["val"]; le2 = pdict[b+17]["val"]; rle2 = pdict[b+15]["val"]
        ug_r = pdict[b+0]["val"]; ug_res = pdict[b+3]["val"]
        f0 = math.sqrt(kms / (mms * 1e-3)) / (2 * math.pi)
        print(f"  hi={hi:2d} (base={b:5d}): ugR={ug_r:.0f} ug1={ug_res:.0f} Rdc={rdc:.4f} Bl={bl:.4f} Mms={mms:.4f} Rms={rms:.4f} Kms={kms:7.1f} (f0={f0:6.1f}Hz) Comp={use_c:.0f} LR2={en_l:.0f}(Le={le:.1e},Le2={le2:.1e},R2={rle2:.3f})")

    print("\n=== 2. Perturb Kms (+50%) in EACH bank hi=3..17 to see WHICH bank drives ControlVelocity on ch0! ===")
    fs = 48000.0
    N = 4096
    x = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x[i*4] = 0.05 * math.sin(2*math.pi*521*i/fs)
    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0),
    ]
    ref = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
    for hi in range(3, 18):
        pid_kms = hi * 1024 + 7
        r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                           overrides=ov_vel + [("LSM", pid_kms, pdict[pid_kms]["val"] * 1.5)])
        c = oracle.compare_f32(ref, r)
        if not c["exact"]:
            print(f"  Bank hi={hi:2d} (pid {pid_kms}): ACTIVE! diffs={c['diffs']}, max_abs={c['max_abs']:.4e}")

    print("\n=== 3. Check EnableLR2Inductance (hi=3, pid 3085) on VelOnly 521 Hz & 3000 Hz! ===")
    for f in (521.0, 3000.0):
        xf = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            xf[i*4] = 0.4 * math.sin(2*math.pi*f*i/fs)
        r_lr1 = oracle.run_box("LSM", xf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                               overrides=ov_vel + [("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)])
        r_lr0 = oracle.run_box("LSM", xf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off",
                               overrides=ov_vel + [("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0), ("LSM", 3085, 0.0)])
        c = oracle.compare_f32(r_lr1, r_lr0)
        print(f"  f={f:6.1f} Hz EnableLR2=0 vs 1 (bank hi=3): diffs={c['diffs']}, max_abs={c['max_abs']:.4e}")

if __name__ == "__main__":
    main()
