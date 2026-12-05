import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from exp33_model_v2 import eval_bspline_curve, SR, B1_BS, A1_BS, B_HP80, A_HP80
from exp34_diagnose_v2_and_test_v3 import DATA, inv_bspline

dc = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = k200 / (1.0 + k200); a1_200 = (k200 - 1.0) / (1.0 + k200)

# Extract L_ora for system_sounds with qual=2 vs qual=3!
xin, y3, p64, L_q3 = DATA["system_sounds"]
n_f = len(xin) // 2
x_dc = array.array("f", xin)
for i in range(n_f): x_dc[2*i+1] += dc
y2 = oracle.run_box("Norm", xin, block_size=512, overrides=[("Norm", 3, 2.0)])
y2_dc = oracle.run_box("Norm", x_dc, block_size=512, overrides=[("Norm", 3, 2.0)])

n_blk = n_f // 512
L_q2 = []
for b in range(n_blk):
    def get_g(n):
        if n < 144: return 10.0 ** (eval_bspline_curve(-18.0)/20.0)
        xl = xin[2*(n-144)]; xr = xin[2*(n-144)+1]
        if abs(xl) >= abs(xr) and abs(xl) > 5e-4: return y2[2*n] / xl
        if abs(xr) > 5e-4: return y2[2*n+1] / xr
        return (y2_dc[2*n+1] - y2[2*n+1]) / dc
    us = [(get_g(b*512+off) + a1_200*get_g(b*512+off-1))/(2.0*b0_200) for off in range(504, 512) if b*512+off >= 145]
    us.sort()
    L_q2.append(inv_bspline(20.0 * math.log10(max(us[len(us)//2], 1e-9))) if us else -18.0)

print("=== system_sounds: EVERY significant jump in L_q2 (naked Det3!) vs L_q3 ===")
prev2 = -18.0
for b in range(n_blk):
    p512 = sum(p64[b*8 : (b+1)*8]) / 8.0
    L_blk = 10.0 * math.log10(max(p512, 1e-18)) - 0.691
    d2 = L_q2[b] - prev2
    if abs(d2) > 0.08 or b in (0, 60, 120, 168, 170, 176, 187, 190, 240, 285, 288, 304, 312, 460, 520, 700, 900, 1100, 1190):
        print(f"  b={b:4d} (m8={b%8}, {(b+1)*512/SR:5.2f}s): L_blk={L_blk:+6.1f} | L_q2={L_q2[b]:+8.3f} (d2={d2:+7.3f}) | L_q3={L_q3[b]:+8.3f}")
    prev2 = L_q2[b]
