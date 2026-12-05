import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm
from stages.stage02_virtbass import (
    design_butt_lp_f32, design_butt_hp_f32, design_elliptic_ai_f32
)

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
lib = ctypes.CDLL(str(SCRATCH / "libalc_crack78.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
_i32p = ctypes.POINTER(ctypes.c_int)
lib.run_m3_variant.argtypes = [
    _f32p, ctypes.c_size_t, _i32p, ctypes.c_size_t,
    _f64p, ctypes.c_int, _f64p, ctypes.c_int, _f64p, ctypes.c_int,
    ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.c_int, ctypes.c_float,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _f32p,
]
lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def f32hex(x):
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def hex_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", h))[0]


def pack_f64(sos):
    flat = []
    for s in sos:
        for v in s:
            flat.append(float(f32(v)))
    return (ctypes.c_double * len(flat))(*flat), len(sos)


def snr_db(a, b):
    e = np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if e == 0 else 10.0 * math.log10(np.sum(b.astype(np.float64) ** 2) / e)


def main():
    # 1. Check standard C/math formulas for b_att around 0x3da81c33!
    print("=== 1. Check clean-room formulas for b_att (target ~0x3da81c33) ===")
    sr8 = 8000.0
    cands_att = [
        ("expf(-2.5f)",                         libm.expf(ctypes.c_float(-2.5))),
        ("f32(exp(-2.5))",                      f32(math.exp(-2.5))),
        ("expf(-1/(0.00005f*8000f))",           libm.expf(ctypes.c_float(f32(-1.0 / f32(f32(0.00005) * f32(8000.0)))))),
        ("expf(-1000f/(0.05f*8000f))",          libm.expf(ctypes.c_float(f32(-1000.0 / f32(f32(0.05) * f32(8000.0)))))),
        ("powf(0.1f, 1/(0.000115129*8000))",    libm.powf(ctypes.c_float(0.1), ctypes.c_float(f32(2.5 / math.log(10.0))))),
        ("exp2f(-2.5f * log2(e))",              libm.exp2f(ctypes.c_float(f32(-2.5 * f32(math.log2(math.e)))))),
        ("f32(exp(-2.50000018))",               f32(math.exp(-2.50000018))),
        ("powf(e_f, -2.5f)",                    libm.powf(ctypes.c_float(f32(math.e)), ctypes.c_float(-2.5))),
        ("expf(-2.5f * 1.0)",                   libm.expf(ctypes.c_float(f32(-1.0 / f32(0.4))))),
        ("expf(-0.000125f / 0.00005f)",         libm.expf(ctypes.c_float(f32(f32(-1.0 / 8000.0) / f32(0.00005))))),
        ("expf(-2*pi*fc_att/8000) fc=3183.1",   libm.expf(ctypes.c_float(f32(-2.0 * math.pi * 3183.09886 / 8000.0)))),
        ("f32(exp(-ln(10)*...)) t60=0.000138",  f32(math.exp(-2.5))),
        ("expf(-log(9)/(0.00011*8000))",        libm.expf(ctypes.c_float(f32(-math.log(9.0) / (0.0001098612288 * 8000.0))))),
        ("expf(-2.50000024f)",                  libm.expf(ctypes.c_float(hex_to_f32(0xc0200001)))),
        ("powf(0.01f, 1/(0.00023*8000))",       libm.powf(ctypes.c_float(0.01), ctypes.c_float(f32(1.0 / (0.0002302585 * 8000.0))))),
        ("powf(0.5f, 1/(0.00003466*8000))",     libm.powf(ctypes.c_float(0.5), ctypes.c_float(f32(2.5 / math.log(2.0))))),
    ]
    # Also check: what if tau_att is parameterized in ms or Hz or dB/s?!
    # Wait: 2.5 = 20000 / 8000 -> tau = 0.05 ms! What if -1 / (0.00005 * 8000) with 1/sr8?
    # Wait: what is exp(-ln(100)/(...)) or (2*pi*...)? Check expf(-0.001f / (0.00005f * 8.0f)) etc.
    for nm, val in cands_att:
        print(f"  {nm:35s} = {val:.10e} ({f32hex(val)})")

    # Also test: what is exact b_att AND a_att AND b_rel AND a_rel on ALL 8 60Hz cases + bass_sines + stepped_pink?
    # Build 2-sec test signals WITH release (so hold expires AND release runs!):
    # 1) 60 Hz burst: 0.2s on (amp=0.299) + 0.8s off (or low amp=0.05) -> tests attack, hold, AND release!
    # 2) Real bass_sines clip (first 144,000 frames = 3.0s) and music_synth clip (first 96,000 frames = 2.0s)!
    sr = 48000.0
    fc = 119.65323638916016
    f_hi = 374.98126220703125
    lp8_c, lp8_m = pack_f64(design_butt_lp_f32(fc, 4, sr) * 2)
    pre_c, pre_m = pack_f64(design_butt_hp_f32(fc, 3, sr8) * 2 + design_butt_lp_f32(f_hi, 3, sr8))
    post_c, post_m = pack_f64(design_butt_lp_f32(f_hi, 3, sr8))
    ai_c, ai_m = pack_f64(design_elliptic_ai_f32())

    # Prepare signals:
    # A) 60 Hz burst (N=96000 = 2.0s): 0..0.2s amp=0.35, 0.2..2.0s amp=0.08 (hold expires at 0.7s, then release!)
    N_b = 96000
    tb = np.arange(N_b, dtype=np.float64) / sr
    xb = array.array("f", [f32((0.35 if i < 9600 else 0.08) * math.sin(2.0 * math.pi * 60.0 * tb[i])) for i in range(N_b)])

    # B) 60 Hz amp=0.299 (0.5s, bs=512) and amp=0.202 (0.5s, bs=512) and amp=0.200 (0.5s, bs=1)
    N_s = 24000
    ts = np.arange(N_s, dtype=np.float64) / sr
    x299 = array.array("f", [f32(0.299 * math.sin(2.0 * math.pi * 60.0 * ts[i])) for i in range(N_s)])
    x202 = array.array("f", [f32(0.202 * math.sin(2.0 * math.pi * 60.0 * ts[i])) for i in range(N_s)])
    x200 = array.array("f", [f32(0.200 * math.sin(2.0 * math.pi * 60.0 * ts[i])) for i in range(N_s)])

    # C) Real bass_sines (first 144,000 frames = 3.0s)
    bs_path = oracle.CAPTURES_DIR / "bass_sines_v100_Poff" / "01_Norm.f32"
    raw = array.array("f")
    with open(bs_path, "rb") as f:
        raw.frombytes(f.read(144000 * 2 * 4))
    # mono = 0.5*(L+R)
    x_bs = array.array("f", [f32(0.5 * f32(raw[2*i] + raw[2*i+1])) for i in range(144000)])

    test_specs = [
        ("299/512", x299, None, 512),
        ("202/512", x202, None, 512),
        ("200/1",   x200, None, 1),
        ("burst/512", xb, None, 512),
        ("bass3s/512", x_bs, raw, 512),
    ]

    prepared = []
    for name, x_m, inter_in, bs in test_specs:
        N = len(x_m)
        if inter_in is None:
            inter = array.array("f", [0.0] * (2 * N))
            for i in range(N): inter[2*i] = x_m[i]; inter[2*i+1] = x_m[i]
        else:
            inter = inter_in
        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
            ("VirtBass", 1, 3.0),
        ]), 2)[0], dtype=np.float32)
        yl = array.array("f", [0.0] * N)
        lib_v.run_vdsp_biquadm1(lp8_c, lp8_m, (ctypes.c_float * N).from_buffer(x_m), (ctypes.c_float * N).from_buffer(yl), N, bs)
        y8 = array.array("f", [yl[i] for i in range(0, N, 6)])
        chunks = []
        ph, pos = 0, 0
        while pos < N:
            ch = min(bs, N - pos)
            cnt = 0
            for _ in range(ch):
                if ph == 0: cnt += 1
                ph += 1
                if ph == 6: ph = 0
            chunks.append(cnt)
            pos += ch
        prepared.append((name, N, bs, y8, (ctypes.c_int * len(chunks))(*chunks), len(chunks), ora))

    def eval_all(aa, ba, ar, br, f1=3, f2=3, c2m=0, s1z=0, hold_n=4001):
        res = []
        for name, N, bs, y8, ch_arr, nch, ora in prepared:
            out = array.array("f", [0.0] * N)
            lib.run_m3_variant(
                (ctypes.c_float * len(y8)).from_buffer(y8), len(y8),
                ch_arr, nch, pre_c, pre_m, post_c, post_m, ai_c, ai_m,
                N, bs, aa, ba, ar, br, hold_n, 0.9, f1, f2, c2m, s1z, 0,
                (ctypes.c_float * N).from_buffer(out),
            )
            res.append(snr_db(np.frombuffer(out, dtype=np.float32), ora))
        return res

    hdr = " ".join(f"{p[0]:>10s}" for p in prepared)
    print(f"\nSignals: {hdr}")

    # 2. Fine sweep of b_att around 0x3da81c2e (-6..+2) with a_att = 1 - b_att vs independent a_att!
    print("\n=== 2. Fine sweep b_att (fm=3: fmaf(b, s, a*x)) ===")
    br_0 = libm.expf(ctypes.c_float(f32(-1.0 / f32(0.5 * sr8))))
    ar_0 = f32(1.0 - br_0)
    base_ba = 0x3da81c2e
    for db in range(-6, 3):
        ba = hex_to_f32(base_ba + db)
        aa = f32(1.0 - ba)
        r = eval_all(aa, ba, ar_0, br_0)
        print(f"  b_att=0x{base_ba+db:08x} (db={db:+2d}) a_att={f32hex(aa)} | " + " ".join(f"{v:10.2f}" for v in r))

    # 3. With b_att=0x3da81c2b, sweep a_att around 1-b_att!
    print("\n=== 3. With b_att=0x3da81c2b, sweep a_att (+-3 ULPs) ===")
    ba_best = hex_to_f32(0x3da81c2b)
    aa_base = struct.unpack("<I", struct.pack("<f", f32(1.0 - ba_best)))[0]
    for da in range(-3, 4):
        aa = hex_to_f32(aa_base + da)
        r = eval_all(aa, ba_best, ar_0, br_0)
        print(f"  a_att=0x{aa_base+da:08x} (da={da:+2d}) | " + " ".join(f"{v:10.2f}" for v in r))

    # 4. With best b_att/a_att, sweep b_rel around expf(-1/4000) = 0x3f7fef9e!
    print("\n=== 4. Sweep b_rel around expf(-1/4000) with a_rel = 1 - b_rel ===")
    print(f"  expf(-1/4000) = {br_0:.10e} ({f32hex(br_0)}), f32(exp(-1/4000)) = {f32(math.exp(-1/4000)):.10e} ({f32hex(f32(math.exp(-1/4000)))})")
    base_br = struct.unpack("<I", struct.pack("<f", br_0))[0]
    aa_best = f32(1.0 - ba_best)
    for dr in range(-5, 6):
        br = hex_to_f32(base_br + dr)
        ar = f32(1.0 - br)
        r = eval_all(aa_best, ba_best, ar, br)
        print(f"  b_rel=0x{base_br+dr:08x} (dr={dr:+2d}) a_rel={f32hex(ar)} | " + " ".join(f"{v:10.2f}" for v in r))

    # 5. Also check s1_rel_zero, c2_mode, hold_n (4000, 4001), and mixed fmode1/fmode2!
    print("\n=== 5. Check s1_rel_zero, c2_mode, hold_n, and a_rel=f32(1-exp(-1/4000)) vs 1-br ===")
    for label, kw in [
        ("base (c2=0, s1z=0, H=4001)", dict(c2m=0, s1z=0, hold_n=4001)),
        ("c2=1 (s1_new > s2)",         dict(c2m=1, s1z=0, hold_n=4001)),
        ("c2=2 (always att)",          dict(c2m=2, s1z=0, hold_n=4001)),
        ("s1z=1 (s1 *= b_rel)",        dict(c2m=0, s1z=1, hold_n=4001)),
        ("H=4000",                     dict(c2m=0, s1z=0, hold_n=4000)),
        ("H=4002",                     dict(c2m=0, s1z=0, hold_n=4002)),
    ]:
        r = eval_all(aa_best, ba_best, ar_0, br_0, **kw)
        print(f"  {label:28s} | " + " ".join(f"{v:10.2f}" for v in r))


if __name__ == "__main__":
    main()
