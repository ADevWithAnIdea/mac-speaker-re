import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f32(x):
    return struct.unpack('<f', struct.pack('<f', float(x)))[0]

def fhex(x):
    return f"0x{struct.unpack('<I', struct.pack('<f', float(x)))[0]:08x}"

def ulp_diff(a, b):
    ia = struct.unpack('<i', struct.pack('<f', float(a)))[0]
    ib = struct.unpack('<i', struct.pack('<f', float(b)))[0]
    if ia < 0: ia = 0x80000000 - ia
    if ib < 0: ib = 0x80000000 - ib
    return abs(ia - ib)

N = 4096
x = array.array('f', [0.0] * (N * 4))
x[50 * 4] = 2.0
for i in range(1000, 1500):
    x[i * 4] = f32(1.5 * math.sin(2.0 * math.pi * 100.0 * i / 48000.0))

ov = [("LSM", 1048580, 1.0), ("LSM", 1048590, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
y_or = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512,
                      protection="default", pilot="off", overrides=ov)
y0 = [y_or[i * 4] for i in range(N)]
u_del = [0.0] * 352 + [x[i * 4] for i in range(N - 352)]

lim_d = 1.0 - 10.0**(-36.0 / 20.0)
lim_f = f32(lim_d)
lim_f2 = f32(1.0 - f32(10.0**(-36.0 / 20.0)))
print(f"lim_d={lim_d:.10f}, lim_f={fhex(lim_f)}, lim_f2={fhex(lim_f2)}")
idx0 = 50 + 352
print(f"Impulse at {idx0}: y_or = {y0[idx0]:.10f} ({fhex(y0[idx0])})")

# Print first 15 samples where y0 != u_del around 1000+352
cnt = 0
for i in range(1000 + 352, 1500 + 352):
    u = u_del[i]
    y = y0[i]
    if u != y:
        g_emp = y / u if abs(u) > 1e-12 else 1.0
        print(f"  i={i:4d} u={u:+.9f} ({fhex(u)}) y={y:+.9f} ({fhex(y)}) g={g_emp:.10f}")
        cnt += 1
        if cnt >= 15:
            break

# Also check exact release ratios between consecutive samples after peak!
print("\nRelease tail after peak at i=1352..1500:")
prev_g = None
for i in range(1360, 1410):
    u = u_del[i]
    y = y0[i]
    if abs(u) > 0.01:
        g = y / u
        if prev_g is not None and g < 0.999999 and prev_g < 0.999999 and g > prev_g:
            a_est = (1.0 - g) / (1.0 - prev_g)
            print(f"  i={i:4d} g={g:.10f} alpha_est={a_est:.10f}")
        prev_g = g

alpha_d = math.exp(-1.0 / (2.0 * 48.0))
alpha_f = f32(alpha_d)
print(f"alpha_d={alpha_d:.12f}, alpha_f={alpha_f:.12f}")

def run_fp(mode):
    y = [0.0] * N
    g_d = 1.0
    g_f = f32(1.0)
    for i in range(N):
        s = u_del[i]
        as_f = abs(s)
        if mode == "f32_copysign":
            if f32(as_f * g_f) > lim_f:
                g_f = f32(lim_f / as_f)
                y[i] = math.copysign(lim_f, s)
            else:
                y[i] = f32(s * g_f) if g_f < 1.0 else s
            if g_f < 1.0:
                if g_f >= f32(0.99): g_f = f32(1.0)
                else: g_f = f32(f32(alpha_f * g_f) + f32(1.0 - alpha_f))
        elif mode == "f64":
            as_d = abs(float(s))
            if as_d * g_d > lim_d:
                g_d = lim_d / as_d
            y[i] = f32(float(s) * g_d) if g_d < 1.0 else s
            if g_d < 1.0:
                if g_d >= 0.99: g_d = 1.0
                else: g_d = alpha_d * g_d + (1.0 - alpha_d)
        elif mode == "f64_after":
            as_d = abs(float(s))
            if g_d < 1.0:
                g_d = alpha_d * g_d + (1.0 - alpha_d)
                if g_d >= 0.99: g_d = 1.0
            if as_d * g_d > lim_d:
                g_d = lim_d / as_d
            y[i] = f32(float(s) * g_d) if g_d < 1.0 else s
        elif mode == "f64_1m":
            as_d = abs(float(s))
            if as_d * g_d > lim_d:
                g_d = lim_d / as_d
            y[i] = f32(float(s) * g_d) if g_d < 1.0 else s
            if g_d < 1.0:
                if g_d >= 0.99: g_d = 1.0
                else: g_d = 1.0 - alpha_d * (1.0 - g_d)
        elif mode == "f32_1m_copysign":
            if f32(as_f * g_f) > lim_f:
                g_f = f32(lim_f / as_f)
                y[i] = math.copysign(lim_f, s)
            else:
                y[i] = f32(s * g_f) if g_f < 1.0 else s
            if g_f < 1.0:
                if g_f >= f32(0.99): g_f = f32(1.0)
                else: g_f = f32(1.0 - f32(alpha_f * f32(1.0 - g_f)))
        elif mode == "f32_fma_copysign":
            if f32(as_f * g_f) > lim_f:
                g_f = f32(lim_f / as_f)
                y[i] = math.copysign(lim_f, s)
            else:
                y[i] = f32(s * g_f) if g_f < 1.0 else s
            if g_f < 1.0:
                if g_f >= f32(0.99): g_f = f32(1.0)
                else: g_f = f32(alpha_f * g_f + f32(1.0 - alpha_f))
        elif mode == "f64_limf":
            as_d = abs(float(s))
            if as_d * g_d > float(lim_f):
                g_d = float(lim_f) / as_d
            y[i] = f32(float(s) * g_d) if g_d < 1.0 else s
            if g_d < 1.0:
                if g_d >= 0.99: g_d = 1.0
                else: g_d = alpha_d * g_d + (1.0 - alpha_d)
        elif mode == "f32_inv_env":
            # Track peak envelope env instead of gain g!
            pass
    diffs = [i for i in range(N) if fhex(y[i]) != fhex(y0[i])]
    max_u = max((ulp_diff(y[i], y0[i]) for i in diffs), default=0)
    first = diffs[0] if diffs else -1
    extra = f" (or={fhex(y0[first])} pr={fhex(y[first])})" if first >= 0 else ""
    print(f"  {mode:18s}: diffs={len(diffs):4d}, max_ulp={max_u}, first={first}{extra}")

print("\nVariant comparison:")
for m in ["f32_copysign", "f64", "f64_after", "f64_1m", "f32_1m_copysign", "f32_fma_copysign", "f64_limf"]:
    run_fp(m)
