import array
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex
from polish93_hai_fullband_tf import run_vdsp


def main():
    sr = 48000.0
    N = 16384
    L = 12288
    lp4 = design_butt_lp_f32(230.0, 2, sr) * 2
    t = np.arange(N, dtype=np.float64) / sr

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)

    # Build raw_antoniou too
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
        qlist.append(((1-wa*c1+w2*c0)/den0, (1+w2*wz2)/den0, 2*(w2*wz2-1)/den0, 2*(w2*c0-1)/den0))
    qlist.sort(key=lambda t_: t_[0]) # s1, s2, s3
    h0_raw = g_tot / math.prod(t_[1] for t_ in qlist)

    models = [
        ("on_s0 (2,3,1,0)",     design_elliptic_ai_f32()),
        ("unity_DC (2,3,1,0)",  [tuple(f32(v) for v in sd[i]) for i in (2, 3, 1, 0)]),
        ("unity_DC (3,2,1,0)",  [tuple(f32(v) for v in sd[i]) for i in (3, 2, 1, 0)]),
        ("unity_DC (0,1,2,3)",  [tuple(f32(v) for v in sd[i]) for i in (0, 1, 2, 3)]),
        ("raw_ant (2,3,1,0)",   [(f32(qlist[1][1]), f32(qlist[1][2]), f32(qlist[1][1]), f32(qlist[1][3]), f32(qlist[1][0])),
                                 (f32(qlist[2][1]), f32(qlist[2][2]), f32(qlist[2][1]), f32(qlist[2][3]), f32(qlist[2][0])),
                                 (f32(qlist[0][1]), f32(qlist[0][2]), f32(qlist[0][1]), f32(qlist[0][3]), f32(qlist[0][0])),
                                 (f32(h0_raw), f32(h0_raw), 0.0, f32(sd[0][3]), 0.0)]),
        ("eq_g (2,3,1,0)",      [(f32(g_tot**0.25), f32(g_tot**0.25*sd[i][1]/sd[i][0]), 0.0 if i==0 else f32(g_tot**0.25), f32(sd[i][3]), f32(sd[i][4])) for i in (2, 3, 1, 0)]),
    ]
    sos_f64_exact = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sd], dtype=np.float64)

    # Test 2 razor-clean stopband notch bins (s3 @ 3792.97 Hz, s2 @ 4558.59 Hz) + 2 passband-edge bins (1992 Hz, 1652 Hz)!
    probes = [
        ("s3 notch (3792.97 Hz)", 3792.96875, 3792.96875, 10000.0),
        ("s2 notch (4558.59 Hz)", 3441.40625, 4558.59375, 10000.0),
        ("s3+notch (3789.06 Hz)", 3789.06250, 3789.06250, 10000.0),
        ("s2+notch (4562.50 Hz)", 3437.50000, 4562.50000, 10000.0),
    ]
    for pname, f_drv, f_bin, amp in probes:
        k_n = int(round(f_bin / (sr / L)))
        x = array.array("f", [f32(amp * math.sin(2.0 * math.pi * f_drv * ti)) for ti in t])
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]
        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float64)
        yl = run_vdsp(lp4, x, 1)
        up = array.array("f", [0.0] * N)
        for i in range(0, N, 6): up[i] = f32(6.0 * yl[i])
        e_vec = np.exp(-2j * np.pi * k_n * np.arange(L) / L) / L
        c_ora = complex(np.dot(ora[4096:], e_vec))
        y64 = sosfilt(sos_f64_exact, np.array(up, dtype=np.float64))
        c_64 = complex(np.dot(y64[4096:], e_vec))
        print(f"\n=== {pname} | ORACLE = {c_ora:+.6e} (|.|={abs(c_ora):.6e}) ===")
        print(f"  {'f64 exact':20s}: {c_64:+.6e} (|.|={abs(c_64):.6e}) |err|={abs(c_64-c_ora):.3e}")
        for nm, sos in models:
            mod = np.array(run_vdsp(sos, up, 1), dtype=np.float64)
            cm = complex(np.dot(mod[4096:], e_vec))
            print(f"  {nm:20s}: {cm:+.6e} (|.|={abs(cm):.6e}) |err|={abs(cm-c_ora):.3e}")


if __name__ == "__main__":
    main()
