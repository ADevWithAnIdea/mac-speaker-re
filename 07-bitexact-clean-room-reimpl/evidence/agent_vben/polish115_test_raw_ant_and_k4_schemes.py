import array
import itertools
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish93_hai_fullband_tf import run_vdsp, snr_db


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]
def ulp_of(x):
    ax = abs(x)
    return math.ldexp(1.0, math.floor(math.log2(ax)) - 23) if ax > 0 else 0.0
def cross_m(P):
    pm = P / math.ldexp(1.0, math.floor(math.log2(P)))
    return 2.0 / pm


def main():
    d60 = np.load(SCRATCH / "polish113_data.npz")
    d230 = np.load(SCRATCH / "polish114_data230.npz")
    yl0 = np.concatenate([d60["yl0"], d230["yl0"]])
    o0  = np.concatenate([d60["o0"],  d230["o0"]])
    o0_u = np.frombuffer(o0.tobytes(), dtype=np.uint32)
    N = len(yl0)
    print(f"Loaded {N} offline (yl0, o0) samples!")

    # Compute ALL natural Antoniou b0 quantities!
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    b1n = [s[1] / s[0] for s in sd]

    ep = math.sqrt(10**(1/10)-1); es = math.sqrt(10**(100/10)-1)
    k1 = ep/es; sk1p = math.sqrt(math.sqrt(1-k1*k1)); u1 = (1-sk1p)/(2*(1+sk1p))
    q1 = u1+2*u1**5+15*u1**9+150*u1**13; q = q1**(1/7)
    k = 4*math.sqrt(q)*(sum(q**(m*(m+1)) for m in range(8))/(1+2*sum(q**(m*m) for m in range(1,9))))**2
    sk = math.sqrt(k); D = 10**(1/20); lam = math.log((D+1)/(D-1))/14
    s0 = abs(2*q**0.25*sum(((-1)**m)*q**(m*(m+1))*math.sinh((2*m+1)*lam) for m in range(8))/(1+2*sum(((-1)**m)*q**(m*m)*math.cosh(2*m*lam) for m in range(1,9))))
    W = math.sqrt((1+k*s0*s0)*(1+s0*s0/k)); wa = math.tan(math.pi*2000/48000); w2 = wa*wa
    p0 = s0/sk; d0 = 1.0 + wa*p0

    print("\n=== Natural Antoniou quantities (mantissas & cliffs!) ===")
    qlist = []
    for i in range(1, 4):
        ang = i * math.pi / 7
        om = 2*q**0.25*sum(((-1)**m)*q**(m*(m+1))*math.sin((2*m+1)*ang) for m in range(8))/(1+2*sum(((-1)**m)*q**(m*m)*math.cos(2*m*ang) for m in range(1,9)))
        V = math.sqrt((1-k*om*om)*(1-om*om/k)); dp = 1+(s0*om)**2
        pr = (-s0*V/dp)/sk; pi_ = (om*W/dp)/sk; wz = (1/om)/sk
        c1 = -2*pr; c0 = pr*pr+pi_*pi_; wz2 = wz*wz; den0 = 1+wa*c1+w2*c0
        b0_raw = (1.0 + w2*wz2) / den0
        b0_udc = (c0 / wz2) * b0_raw
        qlist.append(((1-wa*c1+w2*c0)/den0, b0_raw, b0_udc, c0/wz2, 1/den0, wz2, c0, pr, pi_))
    qlist.sort(key=lambda t_: t_[0]) # s1, s2, s3

    for idx, t_ in enumerate(qlist, 1):
        _, b0_raw, b0_udc, gdc, invd, wz2, c0, pr, pi_ = t_
        print(f"  s{idx}: b0_raw={b0_raw:.8f} ({f32hex(b0_raw)}, m={b0_raw/math.ldexp(1,math.floor(math.log2(b0_raw))):.5f}) | b0_udc={b0_udc:.8f} | gdc={gdc:.8f} | invd={invd:.8f}")
    b0_0_udc = wa * p0 / d0
    b0_0_invd = 1.0 / d0
    H0 = p0 * math.prod(t_[3] for t_ in qlist)
    print(f"  s0: b0_udc={b0_0_udc:.8f} ({f32hex(b0_0_udc)}) | 1/d0={b0_0_invd:.8f} ({f32hex(b0_0_invd)}) | wa/d0={wa/d0:.8f} | H0={H0:.8e}")

    # Test ALL natural K=4 and K=5 chains on the 4,608 samples!
    # Also test: what if s0 has b0_0 = 1.0 and gain is on s1, s2, or s3?
    # What if s1, s2, s3 use b0_raw and H0 is on s0 (or s1, s2, s3, or separate)?
    # What if s0 uses (wa*p0/d0) and H0_quad = prod(c0/wz2) is on s1, s2, or s3?
    # What if b0_i = (1 + w2*wz^2)/den0 for s1,s2,s3 and b0_0 = g_tot / prod(b0_1..3)?
    # What if ALL sections are normalized to b0_i = 1 EXCEPT one, OR 3 sections have b0_raw and s0 has b0_0 = 1.0?
    # Wait: if s0 has b0_0 = 1.0, where did g_tot go? Into s1, s2, or s3!
    candidates = []
    braw = [qlist[0][1], qlist[1][1], qlist[2][1]]
    budc = [sd[0][0], sd[1][0], sd[2][0], sd[3][0]]
    binvd = [qlist[0][4], qlist[1][4], qlist[2][4]]

    # 1. s0 = 1.0, two of {s1,s2,s3} = braw, third = g_tot / prod(other two)!
    for k_rem in [0, 1, 2]: # index into [s1, s2, s3]
        b = [1.0, braw[0], braw[1], braw[2]]
        others = [braw[j] for j in range(3) if j != k_rem]
        b[1 + k_rem] = g_tot / (others[0] * others[1])
        candidates.append((f"s0=1_raw_rem_s{1+k_rem}", b))
    # 2. s0 = 1.0, two of {s1,s2,s3} = budc, third = g_tot / prod(other two)!
    for k_rem in [0, 1, 2]:
        b = [1.0, budc[1], budc[2], budc[3]]
        others = [budc[1+j] for j in range(3) if j != k_rem]
        b[1 + k_rem] = g_tot / (others[0] * others[1])
        candidates.append((f"s0=1_udc_rem_s{1+k_rem}", b))
    # 3. Full raw_ant: [b0_0_raw, braw1, braw2, braw3] with H0_quad on each of s0, s1, s2, s3!
    H0q = math.prod(t_[3] for t_ in qlist)
    for k_h in range(4):
        b = [b0_0_udc, braw[0], braw[1], braw[2]]
        b[k_h] *= H0q
        candidates.append((f"raw_ant_H0q_s{k_h}", b))
    # 4. Same with b0_0 = 1/d0 (and H0 = wa*p0 * H0q on s0..s3)
    for k_h in range(4):
        b = [b0_0_invd, braw[0], braw[1], braw[2]]
        b[k_h] *= (wa * p0 * H0q)
        candidates.append((f"raw_1d0_H0_s{k_h}", b))
    # 5. unity_DC
    candidates.append(("unity_DC", budc))
    # 6. What if b0_1 = 1.0 or b0_2 = 1.0 or b0_3 = 1.0 (one of the 2nd order sections has b0=1, others have braw or budc)?
    for k_one in [1, 2, 3]:
        for k_rem in [0, 1, 2, 3]:
            if k_rem == k_one: continue
            b = [b0_0_udc, braw[0], braw[1], braw[2]]
            b[k_one] = 1.0
            prod_o = math.prod(b[j] for j in range(4) if j != k_rem)
            b[k_rem] = g_tot / prod_o
            candidates.append((f"raw_s{k_one}=1_rem_s{k_rem}", b))
    # 7. What if b0_i = (1 + w2*wz^2) WITHOUT dividing by den0? No, a0=1 so numerator is divided by den0.
    # What if b0_i = w2*wz^2 / den0?
    # What if b0_i = (1 - a2) / 2 or (1 + a1 + a2)?
    # Check exact bit matches on ALL 4608 samples for each candidate x 24 perms x {pre6, post6, f6_p0..3}!
    best_hits = []
    for cname, b0s in candidates:
        for perm in itertools.permutations([0, 1, 2, 3]):
            ord_b = [b0s[i] for i in perm]
            variants = [("pre6", [6.0] + ord_b), ("post6", ord_b + [6.0])]
            for kf in range(4):
                o2 = list(ord_b); o2[kf] *= 6.0
                variants.append((f"f6_p{kf}", o2))
            for vname, cs in variants:
                v = yl0.copy()
                for c in cs:
                    v = np.float32(v * np.float32(c))
                vu = np.frombuffer(v.tobytes(), dtype=np.uint32)
                hits = int(np.sum(vu == o0_u))
                # Also check +-1 ULP match
                du = np.abs(vu.astype(np.int64) - o0_u.astype(np.int64))
                maxu = int(np.max(du))
                if hits > 2600:
                    best_hits.append((hits, maxu, cname, vname, perm, [f32hex(c) for c in cs]))

    best_hits.sort(reverse=True)
    print(f"\n=== Exact bit-matches on {N} offline samples (random baseline ~2000-2800) ===")
    for hits, maxu, cn, vn, perm, hs in best_hits[:25]:
        print(f"  hits={hits:4d}/{N} ({100*hits/N:5.2f}%) max_u={maxu} | {cn:20s} {vn:6s} perm={perm} | cs={hs}")

    # Also test Monitor=2 white noise SNR @ bs=1 and bs=512 for the top sawtooth-matching raw_ant variants!
    print("\n=== Monitor=2 White Noise SNR (4096 samples, bs=1 and bs=512) for raw_ant variants ===")
    rng = np.random.default_rng(123)
    xn = array.array("f", [f32(float(v)) for v in rng.uniform(-0.5, 0.5, 4096)])
    inter = array.array("f", [0.0] * 8192)
    for i in range(4096): inter[2*i] = xn[i]; inter[2*i+1] = xn[i]
    lp8 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    ora1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[("VirtBass",1,2.0)]), 2)[0], dtype=np.float64)
    ora512 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=512, overrides=[("VirtBass",1,2.0)]), 2)[0], dtype=np.float64)
    yl1 = run_vdsp(lp8, xn, 1); yl512 = run_vdsp(lp8, xn, 512)
    up1_6 = array.array("f", [0.0]*4096); up512_6 = array.array("f", [0.0]*4096)
    up1_1 = array.array("f", [0.0]*4096); up512_1 = array.array("f", [0.0]*4096)
    for i in range(0, 4096, 6):
        up1_6[i] = f32(6.0*yl1[i]); up512_6[i] = f32(6.0*yl512[i])
        up1_1[i] = yl1[i]; up512_1[i] = yl512[i]

    def mk_sos(b0s, perm):
        return [(f32(b0s[i]), f32(b0s[i]*b1n[i]), 0.0 if i==0 else f32(b0s[i]), f32(sd[i][3]), f32(sd[i][4])) for i in perm]

    test_cfgs = [
        ("s0=1_raw_rem_s1 (2,1,3,0) pre6", [1.0, g_tot/(braw[1]*braw[2]), braw[1], braw[2]], (2,1,3,0), False),
        ("s0=1_raw_rem_s1 (2,1,0,3) pre6", [1.0, g_tot/(braw[1]*braw[2]), braw[1], braw[2]], (2,1,0,3), False),
        ("s0=1_raw_rem_s1 (0,2,1,3) pre6", [1.0, g_tot/(braw[1]*braw[2]), braw[1], braw[2]], (0,2,1,3), False),
        ("s0=1_raw_rem_s1 (3,1,2,0) pre6", [1.0, g_tot/(braw[1]*braw[2]), braw[1], braw[2]], (3,1,2,0), False),
        ("raw_ant_H0q_s0 (2,3,1,0) pre6",  [b0_0_udc*H0q, braw[0], braw[1], braw[2]], (2,3,1,0), False),
        ("raw_ant_H0q_s0 (3,2,1,0) pre6",  [b0_0_udc*H0q, braw[0], braw[1], braw[2]], (3,2,1,0), False),
        ("raw_ant_H0q_s0 (2,3,1,0) f6_s0", [6*b0_0_udc*H0q, braw[0], braw[1], braw[2]], (2,3,1,0), True),
        ("raw_ant_H0q_s1 (2,3,1,0) f6_s0", [6*b0_0_udc, braw[0]*H0q, braw[1], braw[2]], (2,3,1,0), True),
        ("raw_ant_H0q_s0 (0,2,1,3) f6_s0", [6*b0_0_udc*H0q, braw[0], braw[1], braw[2]], (0,2,1,3), True),
        ("raw_ant_H0q_s0 (3,2,1,0) f6_s0", [6*b0_0_udc*H0q, braw[0], braw[1], braw[2]], (3,2,1,0), True),
    ]
    for nm, b0s, perm, is_f6 in test_cfgs:
        sos = mk_sos(b0s, perm)
        m1 = np.array(run_vdsp(sos, up1_1 if is_f6 else up1_6, 1), dtype=np.float64)
        m5 = np.array(run_vdsp(sos, up512_1 if is_f6 else up512_6, 512), dtype=np.float64)
        print(f"  {nm:32s}: bs1={snr_db(m1, ora1):7.2f} dB | bs512={snr_db(m5, ora512):7.2f} dB")


if __name__ == "__main__":
    main()
