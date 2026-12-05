"""Step 17: Isolate every step of W -> h_same, h_cross synthesis using public AU parameter ablations!"""
import array
import cmath
import json
import math
import plistlib
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

# Load W from AID37 austrip
with open("/Users/user/gravity/audio_investigation/universal_analysis/plans/AID37_general.json") as f:
    plan = json.load(f)
with open(plan["strip_path"], "rb") as f:
    strip = plistlib.load(f)
ap = [e["aupreset"] for e in strip["strips"][0]["effects"] if e["displayname"] == "XTC"][0]
W = ap["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]

def load_w(key):
    raw = zlib.decompress(W[key], -15)
    return list(struct.unpack(f"<{len(raw)//4}f", raw))

W11r, W11i = load_w("W11real"), load_w("W11imag")
W12r, W12i = load_w("W12real"), load_w("W12imag")
print(f"W len={len(W11r)}: W11[0]=({W11r[0]}, {W11i[0]}), W12[0]=({W12r[0]}, {W12i[0]})")
print(f"W11[511]=({W11r[511]}, {W11i[511]}), W12[511]=({W12r[511]}, {W12i[511]})")

N = 12288
imp = array.array("f", [0.0]) * (N * 2); imp[10240 * 2] = 1.0

def get_ir(overrides):
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=overrides)
    L, R = oracle.deinterleave(o, 2)
    return list(L[10240:10240+100]), list(R[10240:10240+100])

# Reference IRs isolating each stage!
h_A_L, h_A_R = get_ir([("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)])  # BypassXover=1, Tukey=0, Mix=100%
h_Aopt_L, h_Aopt_R = get_ir([("XTC", 2, 1.0), ("XTC", 3, 1.0), ("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)])  # + BypassFIRopt=1
h_B_L, h_B_R = get_ir([("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)])  # Xover=ON, Tukey=0, Mix=100%
h_C_L, h_C_R = get_ir([("XTC", 18, 100.0), ("XTC", 20, 100.0)])  # Xover=ON, Tukey=0.1988, Mix=100%
h_D_L, h_D_R = get_ir([])  # Default (Mix=50%)

print("\nCheck BypassFIRopt effect on (BypassXover=1, Tukey=0, Mix=100%):")
print("  L max diff:", max(abs(a-b) for a,b in zip(h_A_L[:96], h_Aopt_L[:96])))
print("  R max diff:", max(abs(a-b) for a,b in zip(h_A_R[:96], h_Aopt_R[:96])))
print("  h_A_L[94..97]:", [f"{v:+.4e}" for v in h_A_L[94:98]])
print("  h_A_R[94..97]:", [f"{v:+.4e}" for v in h_A_R[94:98]])
print("  sum(h_A_L[:95])=", sum(h_A_L[:95]), "sum(h_A_R[:95])=", sum(h_A_R[:95]))
print("  sum(h_B_L[:95])=", sum(h_B_L[:95]), "sum(h_B_R[:95])=", sum(h_B_R[:95]))
print("  sum(h_C_L[:95])=", sum(h_C_L[:95]), "sum(h_C_R[:95])=", sum(h_C_R[:95]))
print("  sum(h_D_L[:95])=", sum(h_D_L[:95]), "sum(h_D_R[:95])=", sum(h_D_R[:95]))

# Exact f64 IRFFT of W11 and W12 (Nfft = 1024)
def irfft_1024(re, im, nyq=0.0):
    # X[0] = re[0], X[512] = nyq, X[k] = re[k] + j*im[k]
    out = [0.0] * 1024
    for n in range(1024):
        s = re[0] + nyq * (-1.0 if (n & 1) else 1.0)
        for k in range(1, 512):
            ang = 2.0 * math.pi * k * n / 1024.0
            s += 2.0 * (re[k] * math.cos(ang) - im[k] * math.sin(ang))
        out[n] = s / 1024.0
    return out

def roll(arr, shift):
    n = len(arr)
    s = shift % n
    return arr[-s:] + arr[:-s]

# Test Stage A: BypassXover=1, Tukey=0, Mix=100%
print("\n=== Stage A: BypassXover=1, Tukey=0, Mix=100% vs irfft(W11/W12) ===")
for nyq_11, nyq_12 in [(0.0, 0.0), (1.0, 0.0), (W11i[0], W12i[0])]:
    t11 = roll(irfft_1024(W11r, W11i, nyq_11), 10)[:96]
    t12 = roll(irfft_1024(W12r, W12i, nyq_12), 10)[:96]
    # Also test conj (negating im)!
    t11c = roll(irfft_1024(W11r, [-v for v in W11i], nyq_11), 10)[:96]
    t12c = roll(irfft_1024(W12r, [-v for v in W12i], nyq_12), 10)[:96]
    err11 = max(abs(t11[i] - h_A_L[i]) for i in range(95))
    err12 = max(abs(t12[i] - h_A_R[i]) for i in range(95))
    err11c = max(abs(t11c[i] - h_A_L[i]) for i in range(95))
    err12c = max(abs(t12c[i] - h_A_R[i]) for i in range(95))
    print(f"  nyq=({nyq_11},{nyq_12}): L_err={err11:.3e} R_err={err12:.3e} | conj: L_err={err11c:.3e} R_err={err12c:.3e}")

# Inspect diff (h_A_L - t11) and (h_A_R - t12) for nyq=(0,0) and (1,0)!
t11 = roll(irfft_1024(W11r, W11i, 0.0), 10)[:96]
t12 = roll(irfft_1024(W12r, W12i, 0.0), 10)[:96]
print("\nStage A: h_A_L vs t11 (nyq=0) first 12:")
for i in range(12):
    print(f"  i={i:2d}: oracleL={h_A_L[i]:+.8f} t11={t11[i]:+.8f} diffL={h_A_L[i]-t11[i]:+.3e} | oracleR={h_A_R[i]:+.8f} t12={t12[i]:+.8f} diffR={h_A_R[i]-t12[i]:+.3e}")
print("  mean diffL[0..94] =", sum(h_A_L[i]-t11[i] for i in range(95))/95, "mean diffR[0..94] =", sum(h_A_R[i]-t12[i] for i in range(95))/95)
print("  (1 - sum(t11[:95]))/95 =", (1.0 - sum(t11[:95]))/95, "  (0 - sum(t12[:95]))/95 =", (0.0 - sum(t12[:95]))/95)

# Check after DC correction on 0..94!
dcL = (1.0 - sum(t11[:95])) / 95.0
dcR = (0.0 - sum(t12[:95])) / 95.0
t11_dc = [t11[i] + dcL for i in range(95)]
t12_dc = [t12[i] + dcR for i in range(95)]
print("  AFTER DC corr on 0..94: max|L|=", max(abs(h_A_L[i]-t11_dc[i]) for i in range(95)), "max|R|=", max(abs(h_A_R[i]-t12_dc[i]) for i in range(95)))

# Check Stage B: Xover=ON, Tukey=0, Mix=100%
print("\n=== Stage B: Xover=ON (lp=9000/4, hp=800/4), Tukey=0, Mix=100% ===")
sr = 48000.0
lp_f, lp_o = 9000.0, 4.0
hp_f, hp_o = 800.0, 4.0

for xover_name, fn in [
    ("1/(1+(hp/f)^ho) * 1/(1+(f/lp)^lo)", lambda f: 0.0 if f==0 else (1.0/(1.0+(hp_f/f)**hp_o)) * (1.0/(1.0+(f/lp_f)**lp_o))),
    ("Butter2x (2*ho, 2*lo)", lambda f: 0.0 if f==0 else (1.0/(1.0+(hp_f/f)**(2*hp_o))) * (1.0/(1.0+(f/lp_f)**(2*lp_o)))),
    ("LR sqrt", lambda f: 0.0 if f==0 else 1.0/math.sqrt((1.0+(hp_f/f)**(2*hp_o))*(1.0+(f/lp_f)**(2*lp_o)))),
]:
    M = [fn(k * sr / 1024.0) for k in range(513)]
    # Effect: W11_eff = M * (W11 - 1) + 1 (or M*W11 + (1-M)*1), W12_eff = M * W12
    e11r = [M[k] * (W11r[k] - 1.0) + 1.0 for k in range(512)]
    e11i = [M[k] * W11i[k] for k in range(512)]
    e12r = [M[k] * W12r[k] for k in range(512)]
    e12i = [M[k] * W12i[k] for k in range(512)]
    for nyq_mode, nyq11, nyq12 in [("nyq=1-M[512],0", 1.0 - M[512], 0.0), ("nyq=0,0", 0.0, 0.0), ("nyq=1,0", 1.0, 0.0)]:
        b11 = roll(irfft_1024(e11r, e11i, nyq11), 10)[:95]
        b12 = roll(irfft_1024(e12r, e12i, nyq12), 10)[:95]
        # With DC corr
        d11 = (1.0 - sum(b11)) / 95.0
        d12 = (0.0 - sum(b12)) / 95.0
        errL = max(abs(h_B_L[i] - (b11[i] + d11)) for i in range(95))
        errR = max(abs(h_B_R[i] - (b12[i] + d12)) for i in range(95))
        errL_nodc = max(abs(h_B_L[i] - b11[i]) for i in range(95))
        errR_nodc = max(abs(h_B_R[i] - b12[i]) for i in range(95))
        print(f"  {xover_name[:28]:28s} {nyq_mode:15s}: nodc=({errL_nodc:.2e},{errR_nodc:.2e}) dc=({errL:.2e},{errR:.2e})")
