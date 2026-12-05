import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_lf = "ControlFreakLF"
N = 4 * 512
T_eff = u2f(0x3f353bd4)
local_tp0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0)

data = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin").read_bytes()
x37 = list(struct.unpack("<12ff", data[37*52:38*52])[:12])

def get_pk_interval(x_vec):
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 - m] = f32(x_vec[m])
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    target = out[2*(2*512 + 256)]
    pk_est = T_eff / (target / 0.5)
    uc = f2u(pk_est)
    ms = []
    for u in range(uc - 15, uc + 16):
        local_tp0.reset()
        L0 = [0.0] * N
        L0[2*512 + 205] = u2f(u)
        for k in range(230, 250): L0[2*512 + k] = 0.5
        s0 = oracle.interleave([array.array("f", L0), array.array("f", L0)])
        if local_tp0.process_interleaved(s0, 2, 512)[2*(2*512 + 256)] == target:
            ms.append(u)
    return 0.5 * (u2f(ms[0]) + u2f(ms[-1])), ms, target

xA = [0.0]*12; xA[5] = x37[5]; xA[6] = x37[6]
xB = [x37[m] - xA[m] for m in range(12)]

print("=== Test 1: Linearity pk(xA + s * xB) for s = 0.0, 0.25, 0.5, 0.75, 1.0 ===")
pks = []
for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
    xv = [f32(xA[m] + s * xB[m]) for m in range(12)]
    pk, ms, tgt = get_pk_interval(xv)
    pks.append((s, pk, ms, tgt))
    print(f"  s={s:.2f}: pk={pk:.10f}  ms={[hex(u) for u in ms]}  out={hex(f2u(tgt))}")

# Check second differences (nonlinearity!)
for i in range(1, len(pks) - 1):
    d2 = pks[i+1][1] - 2*pks[i][1] + pks[i-1][1]
    print(f"  second diff at s={pks[i][0]:.2f}: {d2:+.3e}")

print("\n=== Test 2: Check WHY step130 zero m=3 changed err by -2.77e-7! ===")
# Check WHICH sample offset n in 194..220 had the peak for x37 vs x37 with m=3 zeroed!
# Wait: compare ALL 20 samples of g_sm plateau (off=250..270) AND check if x37's peak happened at n=205 OR n=206!!
def check_onset(name, x_vec):
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 - m] = f32(x_vec[m])
    for k in range(190, 250):
        if L[2*512 + k] == 0.0: L[2*512 + k] = 0.01
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    # Find first off where gain < 0.999
    first_off = next(o for o in range(190, 250) if out[2*(2*512+o)] / L[2*512+o-24] < 0.999)
    print(f"  {name:20s}: first gain<0.999 at off={first_off}")

check_onset("x37 FULL", x37)
xm3 = list(x37); xm3[3] = 0.0
check_onset("x37 zero m=3", xm3)
check_onset("xA only", xA)
