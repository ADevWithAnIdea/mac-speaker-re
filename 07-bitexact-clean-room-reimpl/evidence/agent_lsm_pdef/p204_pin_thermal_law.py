import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
spkr2 = int(round(params[21504 + 2]["val"]))
T2 = 18432 + spkr2 * 1024

N = 1400 * 256
w = 2.0 * math.pi * 4000.0 / SR

def run_bump(b_bump, amp1=0.25, amp2=0.28, extra=None):
    x2 = array.array("f", [0.0]*N)
    for b in range(N // 256):
        a = amp1 if b < b_bump else amp2
        s0 = b * 256
        for i in range(256): x2[s0+i] = a * math.sin(w*(s0+i))
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([z, z, x2, z])
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 1.0), ("LSM", T2+5, 0.0), ("LSM", 1048578, 500000.0)]
    if extra: ovs.extend(extra)
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[2]
    gs = []
    for b in range(N // 256):
        a = amp1 if b < b_bump else amp2
        s0 = b * 256
        ry = math.sqrt(sum(yo[i]*yo[i] for i in range(s0, s0+256))/256.0)
        gs.append(ry / (a / math.sqrt(2.0)))
    # Measure g right before bump and 15 blocks after bump!
    return gs[b_bump-2], gs[b_bump+15], gs[b_bump+30]

print("=== 1. SlowRel=500s: bump 0.25->0.28 at b_bump = 240..1200 (check asymptotic floor!) ===")
for bb in (240, 280, 340, 420, 500, 600, 800, 1000, 1200):
    gb, ga15, ga30 = run_bump(bb)
    print(f"  b_bump={bb:4d} (dt={((bb-201)*256/SR):5.2f}s): g_before={gb:.4f} -> g_after15={ga15:.4f}  g_after30={ga30:.4f}  (amp2*g={0.28*ga15:.4f})")

print("\n=== 2. Check if tau_mag affects b_bump=500 even when Rth_mag=0! ===")
for tm in (5.0, 52.0, 500.0):
    gb, ga15, ga30 = run_bump(500, extra=[("LSM", T2+6, tm)])
    print(f"  tau_mag={tm:5.1f}s (Rth_mag=0): g_before={gb:.4f} -> g_after15={ga15:.4f}")

print("\n=== 3. Check 2-NODE REAL TWEETER (Rth_mag=200) & WOOFER: exact g[b] vs T_vc[b]! ===")
# Run standard 2-node Tw 4kHz@0.25 (3s heat + 3s cool) and print exact g[b] & T_vc[b]!
Ntw = 1125 * 256
x2 = array.array("f", [0.0]*Ntw)
for n in range(562*256): x2[n] = 0.25 * math.sin(w*n)
for n in range(562*256, Ntw): x2[n] = 0.005 * math.sin(w*n)
z = array.array("f", [0.0]*Ntw)
inp = oracle.interleave([z, z, x2, z])
ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 1.0)]
yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[2]
for b in [130, 140, 170, 190, 193, 195, 198, 202, 250, 300, 350, 390, 395, 396, 397, 398, 400, 450, 500, 560, 600, 700, 800, 900, 1000, 1100]:
    a = 0.25 if b < 562 else 0.005
    s0 = b*256
    ry = math.sqrt(sum(yo[i]*yo[i] for i in range(s0, s0+256))/256.0)
    print(f"  2-node Tw b={b:4d} (t={b*256/SR:5.2f}s): g={ry/(a/math.sqrt(2)):.5f}")
