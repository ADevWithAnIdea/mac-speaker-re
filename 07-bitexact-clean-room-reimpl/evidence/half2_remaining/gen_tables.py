import math

# High-precision integer Machin for 1/pi (400 fractional bits)
S = 1 << 400
def atan_inv(n):
    t = S // n; r = t; n2 = n * n; k = 1
    while t:
        t //= n2; k += 2
        if (k // 2) % 2: r -= t // k
        else: r += t // k
    return r

pi_s = 4 * (4 * atan_inv(5) - atan_inv(239))
inv_pi_s = (S * S) // pi_s

def int_to_double_exact(val, exp2):
    if val == 0: return 0.0
    neg = val < 0
    av = -val if neg else val
    bl = av.bit_length()
    sh = bl - 53
    if sh > 0:
        half = 1 << (sh - 1)
        q = av >> sh
        rem = av & ((1 << sh) - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        d = float(q) * (2.0 ** (exp2 + sh))
    else:
        d = float(av) * (2.0 ** exp2)
    return -d if neg else d

def fmt_array(name, vals, per_line=4):
    lines = [f"static const double {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(v.hex() for v in vals[i:i+per_line])
        comma = "," if i + per_line < len(vals) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)

invc = [1.0 / (1.0 + j / 128.0) for j in range(128)]
logt = [math.log(1.0 + j / 128.0) for j in range(128)]
log2t = [math.log2(1.0 + j / 128.0) for j in range(128)]
exp2t = [2.0 ** (j / 128.0) for j in range(128)]

invpi_hi, invpi_lo = [], []
for idx in range(53):
    k = 2 * idx
    M = 1 << 401
    val = (inv_pi_s << k) & (M - 1)
    if val >= (M >> 1): val -= M
    neg = val < 0
    av = -val if neg else val
    bl = av.bit_length()
    sh = bl - 29
    half = 1 << (sh - 1)
    q = av >> sh
    rem = av & ((1 << sh) - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    hi_int = (q << sh)
    if neg: hi_int = -hi_int
    lo_int = val - hi_int
    invpi_hi.append(int_to_double_exact(hi_int, -400 - k))
    invpi_lo.append(int_to_double_exact(lo_int, -400 - k))

out = []
out.append(fmt_array("CR_INVC_128", invc))
out.append("")
out.append(fmt_array("CR_LOG_T_128", logt))
out.append("")
out.append(fmt_array("CR_LOG2_T_128", log2t))
out.append("")
out.append(fmt_array("CR_EXP2_T_128", exp2t))
out.append("")
out.append(fmt_array("CR_INVPI_HI_53", invpi_hi))
out.append("")
out.append(fmt_array("CR_INVPI_LO_53", invpi_lo))

with open("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half2_remaining/all_tables.inc", "w") as f:
    f.write("\n".join(out) + "\n")
print("Wrote all_tables.inc successfully!")
