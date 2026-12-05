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

data = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin").read_bytes()

# Check t=37 AND t=110 at bs=1: linearity pk(xA + s*xB) for s=0, 0.25, 0.5, 0.75, 1.0!
local_tp0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0)
def get_pk_bs(x_vec, bs):
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 - m] = f32(x_vec[m])
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=bs, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    tgt = out[2*(2*512 + 256)]
    pk_est = T_eff / (tgt / 0.5)
    uc = f2u(pk_est)
    ms = []
    for u in range(uc - 15, uc + 16):
        local_tp0.reset()
        L0 = [0.0] * N; L0[2*512 + 205] = u2f(u)
        for k in range(230, 250): L0[2*512 + k] = 0.5
        s0 = oracle.interleave([array.array("f", L0), array.array("f", L0)])
        if local_tp0.process_interleaved(s0, 2, bs)[2*(2*512 + 256)] == tgt:
            ms.append(u)
    return 0.5 * (u2f(ms[0]) + u2f(ms[-1])), ms, tgt

for t in [37, 110]:
    xv = list(struct.unpack("<12ff", data[t*52:(t+1)*52])[:12])
    xA = [0.0]*12; xA[5] = xv[5]; xA[6] = xv[6]
    xB = [xv[m] - xA[m] for m in range(12)]
    for bs in [1, 512]:
        print(f"\n=== t={t}, bs={bs}: pk(xA + s*xB) ===")
        pks = []
        for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
            x = [f32(xA[m] + s * xB[m]) for m in range(12)]
            pk, ms, tgt = get_pk_bs(x, bs)
            pks.append(pk)
            print(f"  s={s:.2f}: pk={pk:.10f} ms={[hex(u) for u in ms]} out={hex(f2u(tgt))}")
        for i in range(1, 4):
            print(f"    d2[{i}] = {pks[i+1] - 2*pks[i] + pks[i-1]:+.3e}")
