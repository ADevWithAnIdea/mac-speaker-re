import array, ctypes, math, struct, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC = 1.0 / 65536.0
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def ulp(a, b):
    return abs(struct.unpack("i", struct.pack("f", a))[0] - struct.unpack("i", struct.pack("f", b))[0])

so_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm/p78_helper.dylib"
lib = ctypes.CDLL(so_path)
lib.run_b1_variant.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float)
]

n = 4096; bs = 256
x = array.array("f", [0.0] * (2 * n))
xL = (ctypes.c_float * n)()
for i in range(n):
    v = f32(math.sin(2.0 * math.pi * 1000.0 * i / SR))
    x[2 * i] = v; x[2 * i + 1] = DC; xL[i] = v

k200 = math.tan(math.pi * 200.0 / SR)
b0 = f32(k200 / (1.0 + k200)); a1 = f32((k200 - 1.0) / (1.0 + k200))

for sc_hp in [0, 1]:
    yr = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 10, float(sc_hp))])
    u_ref = [None]
    for b in range(1, n // bs):
        vals = [(yr[2*i+1]/DC + a1*(yr[2*(i-1)+1]/DC)) / (2.0 * b0) for i in range(b*bs+156, (b+1)*bs)]
        u_ref.append(f32(sum(vals)/len(vals)))
    u_out = (ctypes.c_float * (n // bs))()
    sc_names = ["vDSP_bq(f32c)", "vDSP_bq(f64c)", "vDSP_bqm(f32c)", "vDSP_bqm(f64c)", "scal_DF1_f32", "scal_TDF2_f32", "scal_DF2_f32"]
    pf_names = ["a*p+b*x", "fmaf", "p+b*(x-p)", "expf_a", "f64_pf", "b_f64"]
    best = []
    for sc_m in range(7):
        for pf_m in range(6):
            lib.run_b1_variant(xL, n, bs, sc_hp, sc_m, pf_m, 1, 0, u_out)
            ulps = [ulp(u_ref[b], u_out[b]) for b in range(1, n // bs)]
            best.append((max(ulps), sum(ulps)/len(ulps), sc_names[sc_m], pf_names[pf_m], ulps))
    best.sort()
    print(f"\n=== sc_hp={sc_hp} TOP 6 ===")
    for mx, av, sn, pn, ulps in best[:6]:
        print(f"  max={mx:2d} avg={av:4.1f} | {sn:15s} {pn:10s} | ulps={ulps}")
