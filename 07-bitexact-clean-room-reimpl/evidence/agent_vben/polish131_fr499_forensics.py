import array
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp


def tdf2_trace(sos, x, use_fma=True, fz_z=0.0):
    # Pure python exact float32 TDF-II (using ctypes/libm fmaf!)
    import ctypes
    libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    libm.fmaf.restype = ctypes.c_float
    def fma(a, b, c):
        if use_fma: return libm.fmaf(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c))
        return f32(f32(a * b) + c)
    cur = list(x)
    traces = []
    for (b0, b1, b2, a1, a2) in sos:
        z1 = 0.0; z2 = 0.0
        nxt = []
        zs = []
        for xi in cur:
            out = fma(b0, xi, z1)
            z1 = fma(-a1, out, fma(b1, xi, z2))
            z2 = fma(b2, xi, f32(-a2 * out))
            if fz_z > 0.0:
                if abs(z1) < fz_z: z1 = 0.0
                if abs(z2) < fz_z: z2 = 0.0
            nxt.append(out)
            zs.append((z1, z2))
        traces.append((nxt, zs))
        cur = nxt
    return cur, traces


def main():
    N = 520
    x = array.array("f", [0.0] * (2 * N))
    x[0] = 1e-32; x[1] = 1e-32
    ov = {1: 2.0, 2: 230.0, 3: 4.0}
    ora = oracle.deinterleave(oracle.run_box("VirtBass", x, block_size=1, overrides=[("VirtBass",k,v) for k,v in ov.items()]), 2)[0]

    mono = [0.0] * N; mono[0] = f32(1e-32)
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    ai48 = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, 48000.0)

    yl, tr_lp = tdf2_trace(lp4, mono, use_fma=True)
    up = [yl[i] if i % 6 == 0 else 0.0 for i in range(N)]
    ya, tr_ai = tdf2_trace(ai48, up, use_fma=True)

    print("Check python tdf2_trace vs ora:", oracle.fmt_cmp("", oracle.compare_f32(ora, array.array("f", ya))))

    # Print z1, z2 of EVERY section at fr = 496..500!
    print("\n=== z1, z2 of lp4 and ai48 at fr = 496..500 ===")
    for k in range(2):
        print(f"  lp4 sec {k}:")
        for f in range(495, 501):
            z1, z2 = tr_lp[k][1][f]
            print(f"    fr={f}: y={tr_lp[k][0][f]:+.6e} z1={z1:+.6e} z2={z2:+.6e}")
    for k in range(4):
        print(f"  ai48 sec {k}:")
        for f in range(495, 501):
            z1, z2 = tr_ai[k][1][f]
            print(f"    fr={f}: y={tr_ai[k][0][f]:+.6e} z1={z1:+.6e} z2={z2:+.6e}")

    # Test various tiny FTZ thresholds on z1, z2 (and on y!)
    print("\n=== Test FTZ thresholds on z1, z2 ===")
    for th in [1e-37, 1e-38, 1.17549435e-38, 1e-39, 1e-40, 1e-42]:
        yl_t, _ = tdf2_trace(lp4, mono, use_fma=True, fz_z=th)
        up_t = [yl_t[i] if i % 6 == 0 else 0.0 for i in range(N)]
        ya_t, _ = tdf2_trace(ai48, up_t, use_fma=True, fz_z=th)
        print(f"  fz_z={th:.2e}: {oracle.fmt_cmp('', oracle.compare_f32(ora, array.array('f', ya_t)))}")

    # Test anti-denormal DC offset added to input of biquad (e.g. 1e-20, 1e-30, 1e-35, 1e-40)?
    # No, all-zero input gave 0.0f!
    # WAIT A SECOND!! What if `vDSP_biquadm` is NOT used for lp4/ai48 at ALL — what if `vDSP_biquad` (single-ch) OR
    # `fmaf(-a2, out, b2*xi)` vs `fmaf(b2, xi, -a2*out)` OR `double` internal state OR `b2*xi - a2*out`?!
    # TEST `z2 = fmaf(-a2, out, b2*xi)` AND `z1 = fmaf(b1, xi, fmaf(-a1, out, z2))`!!
    import ctypes
    libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    libm.fmaf.restype = ctypes.c_float
    def fma(a, b, c): return libm.fmaf(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c))

    def tdf2_var(sos, x, mode):
        cur = list(x)
        for (b0, b1, b2, a1, a2) in sos:
            z1 = 0.0; z2 = 0.0; nxt = []
            for xi in cur:
                out = fma(b0, xi, z1)
                if mode == 0:
                    z1 = fma(-a1, out, fma(b1, xi, z2))
                    z2 = fma(-a2, out, f32(b2 * xi))
                elif mode == 1:
                    z1 = fma(b1, xi, fma(-a1, out, z2))
                    z2 = fma(b2, xi, f32(-a2 * out))
                elif mode == 2:
                    z1 = fma(b1, xi, fma(-a1, out, z2))
                    z2 = fma(-a2, out, f32(b2 * xi))
                elif mode == 3:
                    # DF-I or f64 state?
                    z1 = f32(f32(b1 * xi) + f32(f32(-a1 * out) + z2))
                    z2 = f32(f32(b2 * xi) + f32(-a2 * out))
                nxt.append(out)
            cur = nxt
        return cur

    print("\n=== Test FMA ordering variants at bs=1 ===")
    for mode, nm in [(0, "z2=fma(-a2,out,b2*x)"), (1, "z1=fma(b1,x,fma(-a1,out,z2))"), (2, "both swapped"), (3, "no-FMA")]:
        y1 = tdf2_var(lp4, mono, mode)
        u1 = [y1[i] if i % 6 == 0 else 0.0 for i in range(N)]
        y2 = tdf2_var(ai48, u1, mode)
        print(f"  {nm:30s}: {oracle.fmt_cmp('', oracle.compare_f32(ora, array.array('f', y2)))}")


if __name__ == "__main__":
    main()
