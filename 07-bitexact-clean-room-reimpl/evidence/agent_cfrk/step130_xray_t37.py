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
vals = struct.unpack("<12ff", data[37*52:38*52])
x37, o37_batch = vals[:12], vals[12]

# Run x37 SOLO in block 2 on oracle TP=1!
def run_vec_solo(x_vec, scale=1.0):
    L = [0.0] * N
    for m in range(12): L[2*512 + 205 - m] = f32(x_vec[m] * scale)
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    return out[2*(2*512 + 256)]

o37_solo = run_vec_solo(x37, 1.0)
o37_x2   = run_vec_solo(x37, 2.0)
print(f"t=37: batch={o37_batch:.10f} ({hex(f2u(o37_batch))}) | solo={o37_solo:.10f} ({hex(f2u(o37_solo))}) | x2={o37_x2:.10f} ({hex(f2u(o37_x2))}) | 2*x2={2*o37_x2:.10f} ({hex(f2u(2*o37_x2))})")

# WAIT A SECOND! Check ALL 12 taps of x37 one by one: invert pk(x37) via local TP=0, AND check solo vs batch!
local_tp0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0)
def inv_pk(target_out):
    pk_est = T_eff / (target_out / 0.5)
    uc = f2u(pk_est)
    ms = []
    for u in range(uc - 15, uc + 16):
        local_tp0.reset()
        L = [0.0] * N
        L[2*512 + 205] = u2f(u)
        for k in range(230, 250): L[2*512 + k] = 0.5
        sig = oracle.interleave([array.array("f", L), array.array("f", L)])
        o = local_tp0.process_interleaved(sig, 2, 512)[2*(2*512 + 256)]
        if o == target_out: ms.append(u)
    return ms

print(f"inv_pk(o37_solo) = {[hex(u) for u in inv_pk(o37_solo)]} ({[u2f(u) for u in inv_pk(o37_solo)]})")
print(f"inv_pk(o37_x2)   = {[hex(u) for u in inv_pk(o37_x2)]} ({[u2f(u)/2.0 for u in inv_pk(o37_x2)]})")

# Compare against ALL 4 phases of our stage09_cfrk.c on x37!
L = [0.0] * N
for m in range(12): L[2*512 + 205 - m] = x37[m]
for k in range(230, 250): L[2*512 + k] = 0.5
sig = oracle.interleave([array.array("f", L), array.array("f", L)])
o_oracle = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
o_model  = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=1).process_interleaved(sig, 2, 512)
# Check EVERY frame of block 2 where o_oracle != o_model!
diffs = [(o, o_oracle[2*(2*512+o)], o_model[2*(2*512+o)]) for o in range(512) if o_oracle[2*(2*512+o)] != o_model[2*(2*512+o)]]
print(f"x37 solo block 2 diffs (model vs oracle): {len(diffs)}")
if diffs:
    print(f"  first 5: {[(o, hex(f2u(r)), hex(f2u(p)), f2u(p)-f2u(r)) for o,r,p in diffs[:5]]}")

# NOW CHECK: what if we zero out taps m=0..11 one at a time on x37?!
# That tells us the EXACT contribution of EACH tap m=0..11 in x37 to pk_oracle - pk_model!
p18_ols = [-0.0089850111, +0.0161201051, -0.0288048585, +0.0515317079,
           -0.1107271057, +1.0523042679, +0.1486492019, -0.0643485932,
           +0.0359400729, -0.0212733259, +0.0118919288, +0.0018498895]
print("\n=== Ablation on x37: zero each tap m=0..11 ===")
pk_full = u2f(inv_pk(o37_solo)[0])
dot_full = sum(p18_ols[m]*x37[m] for m in range(12))
print(f"  FULL: pk_oracle={pk_full:.10f}  dot_ols={dot_full:.10f}  err={dot_full - pk_full:+.3e}")
for m in range(12):
    xm = list(x37)
    xm[m] = 0.0
    om = run_vec_solo(xm, 1.0)
    pkm = u2f(inv_pk(om)[0])
    dotm = sum(p18_ols[k]*xm[k] for k in range(12))
    print(f"  zero m={m:2d} (x={x37[m]:+.5f}): err={dotm - pkm:+.3e}  (delta_err={(dotm-pkm)-(dot_full-pk_full):+.3e}, implied_dh={((dot_full-pk_full)-(dotm-pkm))/x37[m]:+.3e})")
