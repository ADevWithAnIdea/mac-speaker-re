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

p18_old = [-0.008985052, 0.016120173, -0.028804940, 0.051531751,
           -0.110726977, 1.052304268, 0.148649097, -0.064348511,
            0.035940055, -0.021273397, 0.011891911, 0.001849819]

data = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin").read_bytes()
x37 = list(struct.unpack("<12ff", data[37*52:38*52])[:12])
x110 = list(struct.unpack("<12ff", data[110*52:111*52])[:12])

def check_vec(label, xv):
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 - m] = xv[m]
    for k in range(245, 255): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    o1   = oracle.run_box(box_lf, sig, 2, block_size=1,   overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])[2*(2*512+272)]
    o512 = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])[2*(2*512+272)]
    # Also shift to 212 (d=7)
    L2 = [0.0] * N
    for m in range(12): L2[2*512 + 212 - m] = xv[m]
    for k in range(245, 255): L2[2*512 + k] = 0.5
    sig2 = oracle.interleave([array.array("f", L2), array.array("f", L2)])
    o212 = oracle.run_box(box_lf, sig2, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])[2*(2*512+272)]

    dd = abs(sum(p18_old[m] * xv[m] for m in range(12)))
    # Compare against TP=0(dd) at bs=1 and bs=512
    L0 = [0.0] * N; L0[2*512 + 205] = f32(dd)
    for k in range(245, 255): L0[2*512 + k] = 0.5
    s0 = oracle.interleave([array.array("f", L0), array.array("f", L0)])
    t1   = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0).process_interleaved(s0, 2, 1)[2*(2*512+272)]
    t512 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0).process_interleaved(s0, 2, 512)[2*(2*512+272)]
    print(f"  {label:24s}: bs1={f2u(o1)-f2u(t1):+2d}  512@205={f2u(o512)-f2u(t512):+2d}  512@212={f2u(o212)-f2u(t512):+2d} | o205-o212={f2u(o512)-f2u(o212):+2d}")

for name, xvec in [("x37", x37), ("x110", x110)]:
    print(f"\n=== Progressive tap peel-off on {name} ===")
    order = [5, 6, 4, 7, 3, 8, 2, 9, 1, 10, 0, 11]
    cur = [0.0] * 12
    for step_i, m in enumerate(order):
        cur[m] = xvec[m]
        check_vec(f"+m={m:2d} (n_nz={step_i+1:2d})", cur)
