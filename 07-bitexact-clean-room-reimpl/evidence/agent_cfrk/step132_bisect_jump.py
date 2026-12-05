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
xA = [0.0]*12; xA[5] = x37[5]; xA[6] = x37[6]
xB = [x37[m] - xA[m] for m in range(12)]

def get_pk(s):
    xv = [f32(xA[m] + s * xB[m]) for m in range(12)]
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 - m] = xv[m]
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
    pk0 = 1.4263140559
    slope = (1.4447877407 - pk0) / 0.75
    pk_lin = pk0 + s * slope
    pk_meas = 0.5 * (u2f(ms[0]) + u2f(ms[-1]))
    return pk_meas, pk_meas - pk_lin, ms

for i in range(0, 21):
    s = 0.75 + 0.25 * i / 20.0
    pk, err, ms = get_pk(s)
    print(f"  s={s:.4f}: pk={pk:.10f}  err_from_lin={err:+.3e}  ms={[hex(u) for u in ms]}")
