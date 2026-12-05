"""Step 19: Pin down saturator cubic + detector to 0 ULP on system_sounds."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

print("=== 1. EXACT CUBIC EVALUATION TO 0 ULP ===")
xs2 = [(i - 256) / 256.0 for i in range(512)]
s2 = array.array("f", [0.0] * (512 * 2))
for i, x in enumerate(xs2):
    s2[i*2] = x; s2[i*2+1] = x
ref2 = oracle.run_box("ControlFreakLF", s2, in_ch=2, block_size=512, overrides=ov)

# Also test S = 10^(-5/20) steady state on DC-primed signal!
# Wait: first crack S=1.0 on ref2!
c1_u = f2u(1.0117267370223999)
c3_u = f2u(0.153421656844)
# Also test y(x) = g * (1.5*u - 0.5*u^3) with u = k*x, or y(x) = c1*x - c3*x^3, or y(x) = f(k*x)
# Search nearby f32 c1 and c3 across all plausible f32/FMA/f64 evaluation orders
best = (999999, None)
for dc1 in range(-2, 3):
    a = u2f(c1_u + dc1)
    for dc3 in range(-4, 5):
        b = u2f(c3_u + dc3)
        evals = [
            ("a*x - b*x*x*x (f32)", lambda x, a=a, b=b: f32(f32(a*x) - f32(f32(b*x)*f32(x*x)))),
            ("a*x - b*(x*x*x) (f32)", lambda x, a=a, b=b: f32(f32(a*x) - f32(b*f32(x*f32(x*x))))),
            ("x*(a - b*(x*x)) (f32)", lambda x, a=a, b=b: f32(x * f32(a - f32(b*f32(x*x))))),
            ("fma(-b*x*x, x, a*x)", lambda x, a=a, b=b: f32(-float(f32(b*f32(x*x)))*float(x) + float(f32(a*x)))),
            ("fma(-b, x*x*x, a*x)", lambda x, a=a, b=b: f32(-float(b)*float(f32(x*f32(x*x))) + float(f32(a*x)))),
            ("x*fma(-b, x*x, a)", lambda x, a=a, b=b: f32(x * f32(-float(b)*float(f32(x*x)) + float(a)))),
            ("fma(a, x, -b*x*x*x)", lambda x, a=a, b=b: f32(float(a)*float(x) - float(f32(f32(b*x)*f32(x*x))))),
            ("fma(a, x, -(b*(x*x*x)))", lambda x, a=a, b=b: f32(float(a)*float(x) - float(f32(b*f32(x*f32(x*x)))))),
            ("f64(a*x - b*x^3)", lambda x, a=a, b=b: f32(float(a)*float(x) - float(b)*float(x)**3)),
        ]
        for ename, fn in evals:
            diffs = 0
            for i, x in enumerate(xs2):
                if f2u(fn(f32(x))) != f2u(ref2[i*2]):
                    diffs += 1
            if diffs < best[0]:
                best = (diffs, (dc1, dc3, hex(f2u(a)), hex(f2u(b)), ename))
print(f"  Best direct cubic on 512 pts: diffs={best[0]}/512, {best[1]}")

# Also test u = k*x; y = 1.5*u - 0.5*u^3 (or y = u*(1.5 - 0.5*u^2)) and u = c1*x; y = u - (4/27)*u^3!
k0_u = f2u(1.0117267370223999 / 1.5)
best_u = (999999, None)
for dk in range(-5, 6):
    k = u2f(k0_u + dk)
    evals_u = [
        ("u=k*x; 1.5*u - 0.5*u*u*u", lambda x, k=k: f32(f32(1.5*f32(k*x)) - f32(0.5*f32(f32(k*x)*f32(f32(k*x)*f32(k*x)))))),
        ("u=k*x; fma(-0.5*u*u, u, 1.5*u)", lambda x, k=k: f32(-float(f32(0.5*f32(f32(k*x)*f32(k*x))))*float(f32(k*x)) + float(f32(1.5*f32(k*x))))),
        ("u=k*x; u*fma(-0.5, u*u, 1.5)", lambda x, k=k: f32(f32(k*x)*f32(-0.5*float(f32(f32(k*x)*f32(k*x))) + 1.5))),
        ("u=k*x; u*(1.5 - 0.5*u*u)", lambda x, k=k: f32(f32(k*x)*f32(1.5 - f32(0.5*f32(f32(k*x)*f32(k*x)))))),
        ("u=k*x; fma(1.5, u, -0.5*u*u*u)", lambda x, k=k: f32(1.5*float(f32(k*x)) - float(f32(0.5*f32(f32(k*x)*f32(f32(k*x)*f32(k*x))))))),
    ]
    for ename, fn in evals_u:
        diffs = sum(1 for i, x in enumerate(xs2) if f2u(fn(f32(x))) != f2u(ref2[i*2]))
        if diffs < best_u[0]:
            best_u = (diffs, (dk, hex(f2u(k)), k, ename))
print(f"  Best u=k*x cubic on 512 pts: diffs={best_u[0]}/512, {best_u[1]}")

# Also test y = (1/S) * (c1*(S*x) - (4/27)*(c1*(S*x))^3) when S != 1 (say S=10^(-5/20)) AND when S=1!
# Wait: what if flavor=1 is y = x * (a - b*x^2) with a, b computed as g_out * ... where g_out = 1.011726737?
# Wait: what if flavor=1 is a 3-term or 2-term Horner polynomial, OR (3*u - u^3)/2 with u = k*x, OR sin-like?
# Check residual of best direct cubic!
dc1, dc3, ha, hb, ename = best[1]
a = u2f(c1_u + dc1); b = u2f(c3_u + dc3)
print(f"  Inspecting diffs of best ({a:.10f}, {b:.10f}, {ename}):")
diff_pts = []
for i, x in enumerate(xs2):
    p = f32(x * f32(-float(b)*float(f32(x*x)) + float(a))) if "x*fma" in ename else f32(float(a)*float(x) - float(b)*float(x)**3)
    r = ref2[i*2]
    if f2u(p) != f2u(r):
        diff_pts.append((i, x, r, p, f2u(r)-f2u(p)))
print(f"  count={len(diff_pts)}, first 10={[(i, round(x,4), u) for i,x,r,p,u in diff_pts[:10]]}")

# Check also with vDSP / float32 x = x * g_pre -> f(x) -> * g_post!
# Wait: if pre-gain is G and post-gain is 1/G (or G_post != 1/G):
# Try y = g_post * (u - c * u^3) with u = g_pre * x!
# Note if g_pre = 1.0, g_post = 1.011726737? Then c3 = g_post * c -> c = 0.1534217 / 1.011726737 = 0.1516434 (not 4/27!)
# If g_pre = 1.011726737, g_post = 1.0, c = 4/27 = 0.14814815 -> c3 = 0.15342158 (within 2 ULP!)
# Wait: WHY is 1.011726737 so specific?! Check:
#   - 1 / (1 - 4/27 * ...)?
#   - 10^(0.1 / 20) = 1.01157945
#   - 1 / 0.9884092?
#   - What about flavor=1 with MS=0, 1, 6, 20 on x=1e-4? Does c1 stay 0x3f818043 ALWAYS?
print("\n=== 2. TEST system_sounds FULL 65536 WITH eps=1e-12 & CHECK EXACT r_blk ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_ss = 65536
lf_sub = oracle.interleave([chs_in[0][:N_ss], chs_in[1][:N_ss]])
ov_lf = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
ref_lf = oracle.run_box("ControlFreakLF", lf_sub, in_ch=2, block_size=512, overrides=ov_lf)

def butter_biquad_sections(order, fc, fs, btype):
    K = math.tan(math.pi * fc / fs); K2 = K*K; secs = []
    for k in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*k + 1) / (2*order))
        norm = 1.0 / (1.0 + c*K + K2)
        b0 = (K2 if btype == "lp" else 1.0) * norm
        b1 = (2.0 if btype == "lp" else -2.0) * b0
        secs.append((b0, b1, b0, 2.0*(K2 - 1.0)*norm, (1.0 - c*K + K2)*norm))
    return secs

def run_biquad_f64(secs, x):
    y = list(x)
    for b0, b1, b2, a1, a2 in secs:
        s1 = s2 = 0.0; out = [0.0]*len(y)
        for i, xi in enumerate(y):
            yi = b0*xi + s1; s1 = b1*xi - a1*yi + s2; s2 = b2*xi - a2*yi; out[i] = yi
        y = out
    return y

secs = butter_biquad_sections(4, 7000.0, 48000.0, "hp") + butter_biquad_sections(2, 13000.0, 48000.0, "lp")
L_in = list(chs_in[0][:N_ss]); R_in = list(chs_in[1][:N_ss])
L_bp = run_biquad_f64(secs, L_in); R_bp = run_biquad_f64(secs, R_in)

for denom_mode, eps in [("per_samp_2ch", 1e-12), ("per_frame", 1e-12), ("per_samp_2ch", 1e-11), ("sum", 1e-12), ("sum", 1e-9), ("per_samp_2ch_max", 1e-12)]:
    D = 0.0
    r_blk = math.exp(-512.0 / 4800.0)
    pred = array.array("f", [0.0] * (N_ss * 2))
    c1f = u2f(c1_u); c3f = u2f(c3_u)
    for pos in range(0, N_ss, 512):
        e_full = sum(L_in[k]**2 + R_in[k]**2 for k in range(pos, pos+512))
        e_bp = sum(L_bp[k]**2 + R_bp[k]**2 for k in range(pos, pos+512))
        if denom_mode == "per_samp_2ch":
            rat = (e_bp / 1024.0) / (e_full / 1024.0 + eps)
        elif denom_mode == "per_samp_2ch_max":
            rat = (e_bp / 1024.0) / max(e_full / 1024.0, eps)
        elif denom_mode == "per_frame":
            rat = (e_bp / 512.0) / (e_full / 512.0 + eps)
        else:
            rat = e_bp / (e_full + eps)
        d_blk = max(-120.0, 10.0 * math.log10(max(rat, 1e-12)))
        D = r_blk * D + (1.0 - r_blk) * d_blk
        s_db = max(-5.0, min(0.0, 0.5 * (D + 30.0)))
        S = 10.0 ** (s_db / 20.0)
        c3 = c3f * S * S
        for k in range(pos, pos+512):
            xl, xr = L_in[k], R_in[k]
            pred[k*2] = f32(c1f * xl - c3 * xl * xl * xl)
            pred[k*2+1] = f32(c1f * xr - c3 * xr * xr * xr)
    print(f"  mode={denom_mode:16s} eps={eps:.0e}: {oracle.fmt_cmp('', oracle.compare_f32(ref_lf, pred))}")
