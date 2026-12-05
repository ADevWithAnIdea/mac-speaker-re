"""Step 18: Crack exact W -> h_same, h_cross synthesis to 0 ULP!"""
import array
import json
import math
import plistlib
import struct
import sys
import zlib

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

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

N = 12288
imp = array.array("f", [0.0]) * (N * 2); imp[10240 * 2] = 1.0
def get_ir(ov):
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
    L, R = oracle.deinterleave(o, 2)
    return list(L[10240:10240+96]), list(R[10240:10240+96])

def irfft_1024(re, im, nyq=0.0):
    out = [0.0] * 1024
    for n in range(1024):
        s = re[0] + nyq * (-1.0 if (n & 1) else 1.0)
        for k in range(1, 512):
            ang = 2.0 * math.pi * k * n / 1024.0
            s += 2.0 * (re[k] * math.cos(ang) - im[k] * math.sin(ang))
        out[n] = s / 1024.0
    return out

def roll(arr, shift):
    s = shift % len(arr)
    return arr[-s:] + arr[:-s]

# 1. Check DC and Nyquist sums of Stage A, Aopt (BypassFIRopt=1), B, C, D!
cases = [
    ("A (noXov,noTuk,Mix100)",         [("XTC",2,1.0), ("XTC",13,0.0), ("XTC",18,100.0), ("XTC",20,100.0)]),
    ("Aopt (+BypassFIRopt=1)",         [("XTC",2,1.0), ("XTC",3,1.0), ("XTC",13,0.0), ("XTC",18,100.0), ("XTC",20,100.0)]),
    ("B (Xov,noTuk,Mix100)",           [("XTC",13,0.0), ("XTC",18,100.0), ("XTC",20,100.0)]),
    ("Bopt (Xov,noTuk,Mix100,noOpt)",  [("XTC",3,1.0), ("XTC",13,0.0), ("XTC",18,100.0), ("XTC",20,100.0)]),
    ("C (Xov,Tuk,Mix100)",             [("XTC",18,100.0), ("XTC",20,100.0)]),
    ("D (Default: Xov,Tuk,Mix50)",     []),
    ("Dopt (Default + BypassFIRopt=1)",[("XTC",3,1.0)]),
    ("E (Mix0,Tuk=1.0)",               [("XTC",18,0.0), ("XTC",20,0.0), ("XTC",13,1.0)]),
    ("Eopt (Mix0,Tuk=1.0,BypassOpt=1)",[("XTC",3,1.0), ("XTC",18,0.0), ("XTC",20,0.0), ("XTC",13,1.0)]),
]

irs = {}
for name, ov in cases:
    hL, hR = get_ir(ov)
    irs[name] = (hL, hR)
    dcL = sum(hL[:95]); nyqL = sum(hL[i] * (-1 if i&1 else 1) for i in range(95))
    dcR = sum(hR[:95]); nyqR = sum(hR[i] * (-1 if i&1 else 1) for i in range(95))
    print(f"{name:34s}: dcL={dcL:+.8f} nyqL={nyqL:+.8f} | dcR={dcR:+.8f} nyqR={nyqR:+.8f}")

# 2. Check Stage A: compare h_A with irfft(W11/W12, nyq=0) after DC+Nyquist constraint on 0..94!
hAL, hAR = irs["A (noXov,noTuk,Mix100)"]
t11 = roll(irfft_1024(W11r, W11i, 0.0), 10)[:95]
t12 = roll(irfft_1024(W12r, W12i, 0.0), 10)[:95]

# Wait: what is h_A_L - t11 at even vs odd indices?!
evL = [hAL[i] - t11[i] for i in range(0, 95, 2)]
odL = [hAL[i] - t11[i] for i in range(1, 95, 2)]
evR = [hAR[i] - t12[i] for i in range(0, 95, 2)]
odR = [hAR[i] - t12[i] for i in range(1, 95, 2)]
print("\nStage A (hA - t11(nyq=0)):")
print(f"  evL: min={min(evL):+.9f} max={max(evL):+.9f} spread={max(evL)-min(evL):.3e}")
print(f"  odL: min={min(odL):+.9f} max={max(odL):+.9f} spread={max(odL)-min(odL):.3e}")
print(f"  evR: min={min(evR):+.9f} max={max(evR):+.9f} spread={max(evR)-min(evR):.3e}")
print(f"  odR: min={min(odR):+.9f} max={max(odR):+.9f} spread={max(odR)-min(odR):.3e}")

# Check what DC and Nyquist values of t11/t12 vs hAL/hAR are!
ev_sum11 = sum(t11[0::2]); od_sum11 = sum(t11[1::2])
ev_sum12 = sum(t12[0::2]); od_sum12 = sum(t12[1::2])
print(f"  t11: ev_sum={ev_sum11:+.9f} od_sum={od_sum11:+.9f} | expected corr for (dc=1,nyq=1): ev={(1.0-ev_sum11)/48:+.9f} od={(0.0-od_sum11)/47:+.9f}")
print(f"  t12: ev_sum={ev_sum12:+.9f} od_sum={od_sum12:+.9f} | expected corr for (dc=0,nyq=0): ev={(0.0-ev_sum12)/48:+.9f} od={(0.0-od_sum12)/47:+.9f}")

# WAIT: check what (evL - odL)/2 * 1024 is!
bL = (evL[0] - odL[0]) / 2.0
bR = (evR[0] - odR[0]) / 2.0
aL = (evL[0] + odL[0]) / 2.0
aR = (evR[0] + odR[0]) / 2.0
print(f"  aL={aL:+.9f} bL={bL:+.9f} (bL*1024={bL*1024:+.6f}) | aR={aR:+.9f} bR={bR:+.9f} (bR*1024={bR*1024:+.6f})")

# Check Stage Aopt (BypassFIRopt=1) vs t11!
hAoptL, hAoptR = irs["Aopt (+BypassFIRopt=1)"]
print("\nStage Aopt (BypassFIRopt=1) first 6 taps vs t11:")
for i in range(6):
    print(f"  i={i}: AoptL={hAoptL[i]:+.8f} AoptR={hAoptR[i]:+.8f} | A_L={hAL[i]:+.8f} A_R={hAR[i]:+.8f}")

# Check Stage D vs Dopt!
hDL, hDR = irs["D (Default: Xov,Tuk,Mix50)"]
hDoptL, hDoptR = irs["Dopt (Default + BypassFIRopt=1)"]
print("\nDefault vs Default+BypassFIRopt=1:")
print("  max|L|=", max(abs(a-b) for a,b in zip(hDL, hDoptL)), "max|R|=", max(abs(a-b) for a,b in zip(hDR, hDoptR)))

# Now test full synthesis of Stage C (Mix=100%) and Stage D (Default Mix=50%)!
sr = 48000.0
lp_f, lp_o = 9000.0, 4.0
hp_f, hp_o = 800.0, 4.0
M = [0.0 if k == 0 else (1.0 / (1.0 + (hp_f / (k*sr/1024.0))**hp_o)) * (1.0 / (1.0 + ((k*sr/1024.0) / lp_f)**lp_o)) for k in range(513)]

def tukey_sym(L, alpha):
    if alpha <= 0.0:
        return [1.0] * L
    per = alpha * (L - 1) / 2.0
    w = [1.0] * L
    for n in range(L):
        if n < per:
            w[n] = 0.5 * (1.0 - math.cos(math.pi * n / per))
        elif n > (L - 1) - per:
            w[n] = 0.5 * (1.0 - math.cos(math.pi * (L - 1 - n) / per))
    return w

alpha = 0.19882813096046448
win = tukey_sym(95, alpha)

# Check Stage D (Default) with nyq11 = 1.0 - M[512] vs 1.0 vs W11r[511] etc.!
print("\n=== Testing full synthesis of Default (Stage D, Mix=50%) ===")
for nyq_label, nyq11, nyq12 in [
    ("nyq_W=(0,0) -> (1-M[512],0)", 1.0 - M[512], 0.0),
    ("nyq_W=(1,0) -> (1,0)", 1.0, 0.0),
    ("nyq_W=(W511r)", M[512]*(W11r[511]-1.0)+1.0, M[512]*W12r[511]),
    ("nyq_W=(-W511r?)", M[512]*(-W11r[511]-1.0)+1.0, M[512]*(-W12r[511])),
]:
    e11r = [M[k] * (W11r[k] - 1.0) + 1.0 for k in range(512)]
    e11i = [M[k] * W11i[k] for k in range(512)]
    e12r = [M[k] * W12r[k] for k in range(512)]
    e12i = [M[k] * W12i[k] for k in range(512)]
    # Mix 50%:
    m11r = [0.5 * e11r[k] + 0.5 for k in range(512)]
    m11i = [0.5 * e11i[k] for k in range(512)]
    m12r = [0.5 * e12r[k] for k in range(512)]
    m12i = [0.5 * e12i[k] for k in range(512)]
    mnyq11 = 0.5 * nyq11 + 0.5
    mnyq12 = 0.5 * nyq12

    h11 = [roll(irfft_1024(m11r, m11i, mnyq11), 10)[i] * win[i] for i in range(95)]
    h12 = [roll(irfft_1024(m12r, m12i, mnyq12), 10)[i] * win[i] for i in range(95)]
    # DC correction on 0..94
    d11 = (1.0 - sum(h11)) / 95.0
    d12 = (0.0 - sum(h12)) / 95.0
    h11_dc = [v + d11 for v in h11]
    h12_dc = [v + d12 for v in h12]
    errL = max(abs(hDL[i] - h11_dc[i]) for i in range(95))
    errR = max(abs(hDR[i] - h12_dc[i]) for i in range(95))
    print(f"  {nyq_label:30s}: max|L|={errL:.3e}  max|R|={errR:.3e}")
