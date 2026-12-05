import array
import ctypes
import itertools
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib4 = ctypes.CDLL(str(SCRATCH / "libsearch_4mul.dylib"))
lib4.search_4mul.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
]


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    # 1. Check RBJ b0_lp vs beta/gamma b0_lp at fc=60, 119.653, 230!
    print("=== 1. Check RBJ vs beta/gamma b0_lp at fc=60, 119.653, 230 ===")
    for fc in [60.0, 119.65323638916016, 230.0]:
        w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(fc)) / f32(48000.0))
        sn = libm.sinf(ctypes.c_float(w0)); cs = libm.cosf(ctypes.c_float(w0))
        d = f32(2.0 * libm.sinf(ctypes.c_float(f32(f32(math.pi) / 4.0))))
        alpha = f32(f32(0.5 * sn) * d)
        b0_bg = design_butt_lp_f32(fc, 2, 48000.0)[0][0]
        b0_rbj = f32(f32(f32(1.0 - cs) * 0.5) / f32(1.0 + alpha))
        b0_rbj2 = f32(f32(1.0 - cs) / f32(2.0 * f32(1.0 + alpha)))
        print(f"  fc={fc:7.2f}: bg={f32hex(b0_bg)} | rbj={f32hex(b0_rbj)} (du={ulp_diff(b0_rbj, b0_bg):+d}) | rbj2={f32hex(b0_rbj2)} (du={ulp_diff(b0_rbj2, b0_bg):+d})")

    # 2. Check m2[0] on 64 mantissas at fc=119.653, p3=8 (PROVEN 0 ULP LR8_LP!) for pre6, post6, fold6!
    print("\n=== 2. Check m2[0] at fc=119.653, p3=8 (PROVEN 0 ULP LR8_LP!) ===")
    lp8 = design_butt_lp_f32(119.65323638916016, 4, 48000.0) * 2
    rng = np.random.default_rng(101)
    amps = [f32((16 + k) / 16.0) for k in range(16)] + [f32(float(v)) for v in rng.uniform(0.5, 2.0, 48)]
    N = len(amps)
    yl0_8 = []
    h_ora_8 = []
    for a in amps:
        v = a
        for s in lp8: v = f32(v * s[0])
        yl0_8.append(v)
        inter = array.array("f", [0.0] * 32); inter[0] = a; inter[1] = a
        out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[("VirtBass",1,2.0)])
        h_ora_8.append(f2u(out[0]))

    for dg in range(-2, 3):
        g = u2f(0x37ace4e5 + dg)
        z_pre  = sum(1 for y, h in zip(yl0_8, h_ora_8) if f2u(f32(f32(6.0 * y) * g)) == h)
        z_post = sum(1 for y, h in zip(yl0_8, h_ora_8) if f2u(f32(f32(y * g) * 6.0)) == h)
        g6 = u2f(0x3901abac + dg)
        z_fold = sum(1 for y, h in zip(yl0_8, h_ora_8) if f2u(f32(y * g6)) == h)
        print(f"  dg={dg:+2d}: pre6={z_pre:2d}/{N}  post6={z_post:2d}/{N}  fold6={z_fold:2d}/{N}")

    # 3. Check raw_antoniou, inv_den, g_dc_only in search_4mul on fc=60, p3=4 (64 mantissas)!
    print("\n=== 3. Check raw_antoniou, inv_den, g_dc_only in search_4mul (+-5 ULP, fc=60, p3=4) ===")
    lp4 = design_butt_lp_f32(60.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    yl0 = (ctypes.c_float * N)(*[f32(f32(a * b0_lp) * b0_lp) for a in amps])
    up0 = (ctypes.c_float * N)(*[f32(6.0 * yl0[i]) for i in range(N)])
    h_ora_60 = []
    for a in amps:
        inter = array.array("f", [0.0] * 32); inter[0] = a; inter[1] = a
        out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[("VirtBass",1,2.0),("VirtBass",2,60.0),("VirtBass",3,4.0)])
        h_ora_60.append(f2u(out[0]))
    h_ora = (ctypes.c_uint32 * N)(*h_ora_60)

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ep = math.sqrt(10**(1/10)-1); es = math.sqrt(10**(100/10)-1)
    k1 = ep/es; sk1p = math.sqrt(math.sqrt(1-k1*k1)); u1 = (1-sk1p)/(2*(1+sk1p))
    q1 = u1+2*u1**5+15*u1**9+150*u1**13; q = q1**(1/7)
    k = 4*math.sqrt(q)*(sum(q**(m*(m+1)) for m in range(8))/(1+2*sum(q**(m*m) for m in range(1,9))))**2
    sk = math.sqrt(k); D = 10**(1/20); lam = math.log((D+1)/(D-1))/14
    s0 = abs(2*q**0.25*sum(((-1)**m)*q**(m*(m+1))*math.sinh((2*m+1)*lam) for m in range(8))/(1+2*sum(((-1)**m)*q**(m*m)*math.cosh(2*m*lam) for m in range(1,9))))
    W = math.sqrt((1+k*s0*s0)*(1+s0*s0/k)); wa = math.tan(math.pi*2000/48000); w2 = wa*wa
    qlist = []
    for i in range(1,4):
        ang = i*math.pi/7
        om = 2*q**0.25*sum(((-1)**m)*q**(m*(m+1))*math.sin((2*m+1)*ang) for m in range(8))/(1+2*sum(((-1)**m)*q**(m*m)*math.cos(2*m*ang) for m in range(1,9)))
        V = math.sqrt((1-k*om*om)*(1-om*om/k)); dp = 1+(s0*om)**2
        pr = (-s0*V/dp)/sk; pi_ = (om*W/dp)/sk; wz = (1/om)/sk
        c1 = -2*pr; c0 = pr*pr+pi_*pi_; wz2 = wz*wz; den0 = 1+wa*c1+w2*c0
        qlist.append(((1-wa*c1+w2*c0)/den0, (1+w2*wz2)/den0, 1/den0, c0/wz2))
    qlist.sort(key=lambda t_: t_[0]) # s1, s2, s3
    b0_raw  = [f2u(g_tot / math.prod(t_[1] for t_ in qlist))] + [f2u(t_[1]) for t_ in qlist]
    b0_invd = [f2u(g_tot / math.prod(t_[2] for t_ in qlist))] + [f2u(t_[2]) for t_ in qlist]
    b0_gdc  = [f2u(g_tot / math.prod(t_[3] for t_ in qlist))] + [f2u(t_[3]) for t_ in qlist]

    for sname, b0_s in [("raw_antoniou", b0_raw), ("inv_den", b0_invd), ("g_dc_only", b0_gdc)]:
        best = (-1, None, None, None)
        for perm in itertools.permutations([0, 1, 2, 3]):
            for mode in [0, 1]:
                b4 = (ctypes.c_uint32 * 4)(*[b0_s[i] for i in perm])
                bc = ctypes.c_int(); bd = (ctypes.c_int * 4)()
                lib4.search_4mul(yl0, up0, h_ora, N, b4, 5, mode, 2.061058555e-5, ctypes.byref(bc), bd)
                if bc.value > best[0]:
                    best = (bc.value, perm, "pre6" if mode == 0 else "post6", list(bd))
        print(f"  {sname:14s}: best={best[0]:2d}/{N} perm={best[1]} mode={best[2]} d={best[3]}")


if __name__ == "__main__":
    main()
