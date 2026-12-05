import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
spkr2 = int(round(params[21504 + 2]["val"]))
T2 = 18432 + spkr2 * 1024

N = 700 * 256
w = 2.0 * math.pi * 4000.0 / SR

def run_profile(amp_of_blk, extra=None):
    x2 = array.array("f", [0.0]*N)
    for b in range(N // 256):
        a = amp_of_blk(b)
        s0 = b * 256
        for i in range(256):
            x2[s0 + i] = a * math.sin(w * (s0 + i))
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([z, z, x2, z])
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 1.0), ("LSM", T2+5, 0.0)]
    if extra: ovs.extend(extra)
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[2]
    gs = []
    for b in range(N // 256):
        a = amp_of_blk(b)
        s0 = b * 256
        ry = math.sqrt(sum(yo[i]*yo[i] for i in range(s0, s0+256)) / 256.0)
        gs.append(ry / (a / math.sqrt(2.0)))
    return gs

def show_drops(label, gs):
    drops = []
    for b in range(10, len(gs)-2):
        if gs[b] - gs[b-1] < -0.015:
            if not drops or b > drops[-1][1] + 5:
                drops.append([b, b, gs[b-1], gs[b]])
            else:
                drops[-1][1] = b; drops[-1][3] = gs[b]
    d_str = ", ".join(f"b{d[0]}..{d[1]}:{d[2]:.4f}->{d[3]:.4f}" for d in drops)
    print(f"{label:38s}: drops=[{d_str}] | g690={gs[690]:.4f}")

print("=== TEST 1: Bump amp 0.25 -> 0.28 at b_bump = 240, 280, 340, 420, 500 (forces re-cross of 140C early!) ===")
for b_bump in (240, 280, 340, 420, 500):
    gs = run_profile(lambda b, bb=b_bump: 0.25 if b < bb else 0.28)
    show_drops(f"bump 0.25->0.28 @ b={b_bump}", gs)

print("\n=== TEST 2: Cool down between 1st & 2nd crossing (0.25 b0..215, 0.005 b215..315, 0.25 b315..700)! ===")
gs_cool = run_profile(lambda b: 0.25 if (b < 215 or b >= 315) else 0.005)
show_drops("cool 100blks (b215..315) then 0.25", gs_cool)

print("\n=== TEST 3: Hold amp=0.25 until b215, then amp=0.23 (T drops slightly to 130C), then bump 0.30 at b500! ===")
gs_hold = run_profile(lambda b: 0.25 if b < 215 else (0.23 if b < 500 else 0.30))
show_drops("0.25 -> 0.23(130C) -> 0.30@b500", gs_hold)

print("\n=== TEST 4: Slow ramp (0.20 b0..400 -> 0.25 b400..700) — does 1st crossing at b=450 drop to 0.70 or 0.53?! ===")
gs_late = run_profile(lambda b: 0.20 if b < 400 else 0.25)
show_drops("0.20 b0..400 -> 0.25 b400..700", gs_late)

print("\n=== TEST 5: What about a 3rd crossing? Bump 0.25 -> 0.35 at b=600 (after b=571 2nd cut!) ===")
gs_3rd = run_profile(lambda b: 0.25 if b < 600 else 0.35)
show_drops("0.25 -> 0.35@b600 (after 2nd cut)", gs_3rd)
