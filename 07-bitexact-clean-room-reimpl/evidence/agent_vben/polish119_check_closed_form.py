import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff


def main():
    ep = math.sqrt(10.0**(1.0/10.0) - 1.0)
    es = math.sqrt(10.0**(100.0/10.0) - 1.0)
    k1 = ep / es
    sk1p = math.sqrt(math.sqrt(1.0 - k1 * k1))
    u1 = (1.0 - sk1p) / (2.0 * (1.0 + sk1p))
    q1 = u1 + 2.0*(u1**5) + 15.0*(u1**9) + 150.0*(u1**13)
    q = q1**(1.0/7.0)
    num_k = 1.0 + sum(q**(m*(m+1)) for m in range(1, 9))
    den_k = 1.0 + sum(2.0*(q**(m*m)) for m in range(1, 9))
    k = 4.0 * math.sqrt(q) * ((num_k / den_k)**2)
    sk = math.sqrt(k)
    D = 10.0**(1.0/20.0)
    lam = math.log((D + 1.0) / (D - 1.0)) / 14.0
    s_num = sum(((-1)**m) * (q**(m*(m+1))) * math.sinh((2*m+1)*lam) for m in range(8))
    s_den = 1.0 + 2.0 * sum(((-1)**m) * (q**(m*m)) * math.cosh(2*m*lam) for m in range(1, 9))
    sigma0 = abs(2.0 * (q**0.25) * s_num / s_den)
    W = math.sqrt((1.0 + k*sigma0*sigma0) * (1.0 + sigma0*sigma0/k))
    wa = math.tan(math.pi * 2000.0 / 48000.0)
    w2 = wa * wa
    p0 = sigma0 / sk
    d0 = 1.0 + wa * p0

    b0_0_exact = wa / d0
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    b0_3_exact = 6.0 * p0 * sd[3][0]
    b1_3_exact = 6.0 * p0 * sd[3][1]

    print(f"s0.b0 = wa / (1 + wa*p0) = {b0_0_exact:.12f} -> f32={f32hex(b0_0_exact)} (peeled: 0x3e02f534, diff={ulp_diff(f32(b0_0_exact), struct.unpack('<f', struct.pack('<I', 0x3e02f534))[0]):+d})")
    print(f"s3.b0 = 6 * p0 * udc3    = {b0_3_exact:.12f} -> f32={f32hex(b0_3_exact)} (peeled: 0x3ebef949, diff={ulp_diff(f32(b0_3_exact), struct.unpack('<f', struct.pack('<I', 0x3ebef949))[0]):+d})")
    print(f"s3.b1 = 6 * p0 * udc3_b1 = {b1_3_exact:.12f} -> f32={f32hex(b1_3_exact)}")
    print(f"s2.b0 = udc2             = {sd[2][0]:.12f} -> f32={f32hex(sd[2][0])} (peeled: 0x3e08876a)")
    print(f"s1.b0 = udc1             = {sd[1][0]:.12f} -> f32={f32hex(sd[1][0])} (peeled: 0x3c9f48a3)")

    # Check if s0.b0 = 0x3e02f534 comes from (1 - a1_0) / (2 * p0)? Or 1/(K + p0) where K = 1/wa?
    K = 1.0 / wa
    print("\nCheck exact f64 formulas for s0.b0 = 0x3e02f534 vs 0x3e02f535:")
    for nm, val in [
        ("wa / (1 + wa*p0)",             wa / (1.0 + wa * p0)),
        ("1 / (1/wa + p0)",              1.0 / (K + p0)),
        ("1 / (cot(pi*fp/sr) + p0)",     1.0 / (1.0/math.tan(math.pi/24.0) + p0)),
        ("2*fs / (2*fs*K_pre + p0_pre)", 1.0 / (1.0/math.tan(math.pi*2000.0/48000.0) + p0)),
        ("f32(wa) / f32(1 + wa*p0)",     f32(f32(wa) / f32(1.0 + f32(wa)*f32(p0)))),
        ("f32(1) / f32(K + p0)",         f32(1.0 / f32(f32(K) + f32(p0)))),
        ("f32(b0_udc(0)) / f32(p0)",     f32(f32(sd[0][0]) / f32(p0))),
        ("0.5 * (1 - a1_0) / p0",        0.5 * (1.0 - sd[0][3]) / p0),
        ("2*sr / (2*sr + wa_pre*p0)",    (2.0*48000.0) / (2.0*48000.0 + 2.0*48000.0*wa*p0) * wa),
        # WAIT: what about prewarped s-domain bilinear: H(s) = 1 / (s + wp0_a) where wp0_a = 2*fs*wa*p0, s = 2*fs*(z-1)/(z+1)?
        # Then H(z) = (1 + z^-1) / (2*fs*(1 + wa*p0) + ...) -> b0 = 1 / (2*fs*(1+wa*p0)), scaled by 2*fs*wa = wa/(1+wa*p0)!
        # What about s = (z-1)/(z+1) after scaling poles by wa: H(s) = 1/(s/wa + p0) = wa / (s + wa*p0)?
        # Wait: what is b0_0_exact in ULPs near 0x3e02f534?
    ]:
        print(f"  {nm:30s}: {val:.12f} -> {f32hex(val)} (du={ulp_diff(f32(val), struct.unpack('<f', struct.pack('<I', 0x3e02f534))[0]):+d})")
    u34 = struct.unpack('<f', struct.pack('<I', 0x3e02f534))[0]
    u35 = struct.unpack('<f', struct.pack('<I', 0x3e02f535))[0]
    print(f"  0x3e02f534 = {u34:.12f}")
    print(f"  0x3e02f535 = {u35:.12f}")
    print(f"  b0_0_exact = {b0_0_exact:.12f}  (frac between 34 and 35 = {(b0_0_exact - u34)/(u35 - u34):.4f})")
    # Check 6 * p0 * sd[3][0] frac between 0x3ebef949 and 0x3ebef94a:
    v49 = struct.unpack('<f', struct.pack('<I', 0x3ebef949))[0]
    v4a = struct.unpack('<f', struct.pack('<I', 0x3ebef94a))[0]
    print(f"  0x3ebef949 = {v49:.12f}")
    print(f"  0x3ebef94a = {v4a:.12f}")
    print(f"  b0_3_exact = {b0_3_exact:.12f}  (frac between 49 and 4a = {(b0_3_exact - v49)/(v4a - v49):.4f})")


if __name__ == "__main__":
    main()
