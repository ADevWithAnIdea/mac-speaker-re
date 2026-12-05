import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]
def add_ulp(x, d): return hex_to_f32(f32_to_hex(x) + d)


def run_vdsp(sos, x_arr, bs):
    n = len(x_arr)
    flat = array.array("d", [float(f32(v)) for s in sos for v in s])
    out = array.array("f", [0.0] * n)
    lib_v.run_vdsp_biquadm1(
        (ctypes.c_double * len(flat)).from_buffer(flat), len(sos),
        (ctypes.c_float * n).from_buffer(x_arr),
        (ctypes.c_float * n).from_buffer(out), n, bs
    )
    return np.array(out, dtype=np.float32)


def main():
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    # 1. Check product of f32(b0_i) for unity_DC and Antoniou!
    b0s = [f32(s[0]) for s in sd]
    prod_udc = b0s[0] * b0s[1] * b0s[2] * b0s[3]
    print(f"prod(f32(b0_i)) = {prod_udc:.12e} ({f32hex(prod_udc)}) vs Oracle h[0]=2.061058551113e-05")
    # Also check f32(b0_i) where b0_i = (1+a1_f+a2_f)/(2+b1_f)
    b0s_f32norm = []
    for i, s in enumerate(sd):
        a1f, a2f = f32(s[3]), f32(s[4])
        b1f = f32(s[1]/s[0])
        if i == 0:
            b0s_f32norm.append(f32(f32(1.0 + a1f) * 0.5))
        else:
            b0s_f32norm.append(f32(f32(f32(1.0 + a1f) + a2f) / f32(2.0 + b1f)))
    p2 = math.prod(b0s_f32norm)
    print(f"prod(f32_dc_norm b0_i) = {p2:.12e} ({f32hex(p2)})")

    # 2. Check std of h[0] on 40 mantissas for 1, 2, 3, 4 multiplies!
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    rng = np.random.default_rng(777)
    amps = [f32(float(v)) for v in rng.uniform(0.5, 2.0, 40)]
    g_tot = f32(math.prod(s[0] for s in sd))
    for nm, sos in [
        ("on_s0 (1 mul)", [(1.0, f32(sd[2][1]/sd[2][0]), 1.0, f32(sd[2][3]), f32(sd[2][4])),
                           (1.0, f32(sd[3][1]/sd[3][0]), 1.0, f32(sd[3][3]), f32(sd[3][4])),
                           (1.0, f32(sd[1][1]/sd[1][0]), 1.0, f32(sd[1][3]), f32(sd[1][4])),
                           (g_tot, g_tot, 0.0, f32(sd[0][3]), 0.0)]),
        ("unity_DC (4 mul)", [tuple(f32(v) for v in sd[i]) for i in (2, 3, 1, 0)]),
        ("eq_g (4 mul)", [(f32(g_tot**0.25), f32(g_tot**0.25 * sd[i][1]/sd[i][0]), 0.0 if i==0 else f32(g_tot**0.25), f32(sd[i][3]), f32(sd[i][4])) for i in (2, 3, 1, 0)]),
    ]:
        hs = []
        for a in amps:
            yl0 = f32(f32(a * b0_lp) * b0_lp)
            up = array.array("f", [0.0] * 16); up[0] = f32(6.0 * yl0)
            m = run_vdsp(sos, up, 8)
            hs.append(m[:6].astype(np.float64) / (6.0 * float(yl0)))
        hm = np.mean(hs, axis=0)
        hsd = np.std(hs, axis=0)
        print(f"  {nm:18s}: h[0]={hm[0]:.12e} std(h0)={hsd[0]:.2e} std(h1)={hsd[1]:.2e} std(h2)={hsd[2]:.2e} std(h3)={hsd[3]:.2e}")
    print("  Oracle (bs=8)     : h[0]=2.061058551113e-05 std(h0)=9.40e-13 std(h1)=3.11e-12 std(h2)=5.98e-12 std(h3)=1.46e-11")

    # 3. Compare Jacobian of h[1..5]/h[0] w.r.t. -1 ULP on each coeff against target delta!
    target = np.array([
        3.115326581922 - 3.115326702595,
        6.847060296846 - 6.847060613536,
        14.086594865361 - 14.086595654526,
        26.172758707653 - 26.172760331604,
        45.046921201483 - 45.046922966946,
    ])
    print(f"\nTarget delta(h[1..5]/h[0]) = {target}")

    base_sos = [
        [1.0, f32(sd[2][1]/sd[2][0]), 1.0, f32(sd[2][3]), f32(sd[2][4])],
        [1.0, f32(sd[3][1]/sd[3][0]), 1.0, f32(sd[3][3]), f32(sd[3][4])],
        [1.0, f32(sd[1][1]/sd[1][0]), 1.0, f32(sd[1][3]), f32(sd[1][4])],
        [g_tot, g_tot, 0.0, f32(sd[0][3]), 0.0],
    ]
    def get_r(sos):
        sd_np = np.array([[s[0], s[1], s[2], 1.0, s[3], s[4]] for s in sos], dtype=np.float64)
        imp = np.zeros(6, dtype=np.float64); imp[0] = 1.0
        h = sosfilt(sd_np, imp)
        return h[1:] / h[0]

    r0 = get_r(base_sos)
    sec_names = ["s2", "s3", "s1", "s0"]
    c_names = ["b0", "b1", "b2", "a1", "a2"]
    for si in range(4):
        for ci in (1, 3, 4):
            if base_sos[si][ci] == 0.0 or (si == 3 and ci == 1):
                continue
            for d in (-1, +1):
                cand = [list(s) for s in base_sos]
                cand[si][ci] = add_ulp(base_sos[si][ci], d)
                dr = get_r(cand) - r0
                err = np.linalg.norm(dr - target)
                if err < 1.5e-6:
                    print(f"  {sec_names[si]}.{c_names[ci]} d={d:+d}: dr={dr} | err={err:.3e}")

    # 4. WAIT: What about unity_DC where b1 = f32(b0 * b1n) rounds b1/b0 by +-0.5 ULP?!
    print("\n=== 4. Check effective b1/b0 of unity_DC and eq_g (f32 quantized!) ===")
    for nm, sos in [
        ("unity_DC (Antoniou)", [tuple(f32(v) for v in sd[i]) for i in (2, 3, 1, 0)]),
        ("eq_g (Antoniou)", [(f32(g_tot**0.25), f32(g_tot**0.25 * sd[i][1]/sd[i][0]), 0.0 if i==0 else f32(g_tot**0.25), f32(sd[i][3]), f32(sd[i][4])) for i in (2, 3, 1, 0)]),
    ]:
        dr = get_r(sos) - r0
        print(f"  {nm:22s}: dr={dr} | err={np.linalg.norm(dr - target):.3e}")


if __name__ == "__main__":
    main()
