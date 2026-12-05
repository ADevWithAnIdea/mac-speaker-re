import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SR = 48000
dc = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = k200 / (1.0 + k200); a1_200 = (k200 - 1.0) / (1.0 + k200)

lib10 = ctypes.CDLL("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/libstage10a.dylib")
class LsmBiquad(ctypes.Structure):
    _fields_ = [
        ("b0", ctypes.c_float), ("b1", ctypes.c_float), ("b2", ctypes.c_float),
        ("a1", ctypes.c_float), ("a2", ctypes.c_float),
        ("H", ctypes.c_float * 8), ("C1", ctypes.c_float * 8), ("C2", ctypes.c_float * 8),
        ("z1", ctypes.c_float), ("z2", ctypes.c_float),
    ]
lib10.lsm_biquad_init.argtypes = [ctypes.POINTER(LsmBiquad)] + [ctypes.c_float]*5
lib10.lsm_biquad_process_block.argtypes = [ctypes.POINTER(LsmBiquad), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0: t = 2.0 - a; return t*t*t / 6.0
    return 0.0
def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)
def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    return sum(pwl_gain(T + k * h, T, M, U, D) * bspline3((L - (T + k * h)) / h) for k in range(k0 - 1, k0 + 3))
def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

B1_BS = [1.53512485958697, -2.69169618940638, 1.19839281085285]
A1_BS = [1.0, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
B_HP80 = [n80, -2.0*n80, n80]
A_HP80 = [1.0, 2.0*(k80*k80 - 1.0)*n80, (1.0 - math.sqrt(2.0)*k80 + k80*k80)*n80]

def precompute_clip(clip):
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in); yref = oracle.read_f32(p_out)
    n_f = len(xin) // 2
    x_dc = array.array("f", xin)
    for i in range(n_f): x_dc[2*i+1] += dc
    y_dc = oracle.run_box("Norm", x_dc, block_size=512)
    sc1L = LsmBiquad(); sc1R = LsmBiquad(); sc2L = LsmBiquad(); sc2R = LsmBiquad()
    for bq in (sc1L, sc1R):
        lib10.lsm_biquad_init(ctypes.byref(bq), *[mp.f32(v) for v in (B1_BS[0], B1_BS[1], B1_BS[2], A1_BS[1], A1_BS[2])])
    for bq in (sc2L, sc2R):
        lib10.lsm_biquad_init(ctypes.byref(bq), *[mp.f32(v) for v in (B_HP80[0], B_HP80[1], B_HP80[2], A_HP80[1], A_HP80[2])])
    n_blk = n_f // 512
    p64_list = []; L_ora = []
    for b in range(n_blk):
        xL = (ctypes.c_float * 512)(*(xin[2*(b*512+i)] for i in range(512)))
        xR = (ctypes.c_float * 512)(*(xin[2*(b*512+i)+1] for i in range(512)))
        tL = (ctypes.c_float * 512)(); tR = (ctypes.c_float * 512)()
        wL = (ctypes.c_float * 512)(); wR = (ctypes.c_float * 512)()
        lib10.lsm_biquad_process_block(ctypes.byref(sc1L), xL, tL, 512)
        lib10.lsm_biquad_process_block(ctypes.byref(sc1R), xR, tR, 512)
        lib10.lsm_biquad_process_block(ctypes.byref(sc2L), tL, wL, 512)
        lib10.lsm_biquad_process_block(ctypes.byref(sc2R), tR, wR, 512)
        for sb in range(8):
            p64_list.append(sum(wL[sb*64+i]*wL[sb*64+i] + wR[sb*64+i]*wR[sb*64+i] for i in range(64)) / 64.0)
        def get_g(n):
            if n < 144: return 10.0 ** (eval_bspline_curve(-18.0)/20.0)
            xl = xin[2*(n-144)]; xr = xin[2*(n-144)+1]
            if abs(xl) >= abs(xr) and abs(xl) > 5e-4: return yref[2*n] / xl
            if abs(xr) > 5e-4: return yref[2*n+1] / xr
            return (y_dc[2*n+1] - yref[2*n+1]) / dc
        us = [(get_g(b*512+off) + a1_200*get_g(b*512+off-1))/(2.0*b0_200) for off in range(504, 512) if b*512+off >= 145]
        us.sort()
        L_ora.append(inv_bspline(20.0 * math.log10(max(us[len(us)//2], 1e-9))) if us else -18.0)
    return xin, yref, p64_list, L_ora

CLIPS = ["speech", "music_synth", "system_sounds", "step_transients", "stepped_pink"]
DATA = {c: precompute_clip(c) for c in CLIPS}

# Test two clean ideas for Det3:
# (a) Median-fed Det3 (immune to 100ms chimes!)
# (b) Raw-4096 with 2-pass relative gate or percentile (e.g. 50th/60th percentile of active blocks in sliding window!)
def sim_v5(p64_list, det3_src="med", dw=1, tau3=2.25, init_w=12.0, td1=8.0, td1_min=0.25, use_fill=False):
    n_blk = len(p64_list) // 8
    exp_reset = -18.0
    alpha64 = math.exp(-64.0 / (SR * 0.030))
    alpha512 = math.exp(-512.0 / (SR * 0.030))

    p_fast = 0.0; L_det1 = exp_reset; det1_hold = 376; det1_tau = td1
    med_win = [0.0] * 98; med_pos = 0; p_med = 0.0; L_det2 = exp_reset

    w_win = [0.0] * dw; w_pos = 0; w_cnt = 0
    dec3 = math.exp(-4096.0 / (SR * tau3))
    p_init = 10.0 ** ((exp_reset + 0.691) / 10.0)
    p_sum = init_w * p_init; w_sum = init_w
    L_det3 = exp_reset
    acc4096 = 0.0; cnt4096 = 0
    sil_cnt = 0; act_cnt = 0; was_sil = False

    L_out = []
    for b in range(n_blk):
        p512 = 0.0
        for sb in range(8):
            p64 = p64_list[b*8 + sb]
            p512 += p64
            p_fast = alpha64 * p_fast + (1.0 - alpha64) * p64
            L_f6 = 10.0 * math.log10(max(p_fast, 1e-12)) - 7.941
            if L_f6 >= L_det1:
                L_det1 = L_f6; det1_hold = 38; det1_tau = td1
            else:
                if det1_hold > 0: det1_hold -= 1
                else:
                    if L_f6 > -110.0:
                        a_t = math.exp(-64.0 / (SR * 0.625))
                        det1_tau = a_t * det1_tau + (1.0 - a_t) * td1_min
                    c_rel = 1.0 - math.exp(-64.0 / (SR * det1_tau))
                    L_det1 = L_det1 + c_rel * (max(L_f6, -120.0) - L_det1)
        p512 /= 8.0
        L_blk = 10.0 * math.log10(max(p512, 1e-18)) - 0.691

        if L_blk < -65.0:
            sil_cnt += 1; act_cnt = 0
            if sil_cnt >= 26: was_sil = True
        else:
            act_cnt += 1
            if was_sil and act_cnt == 3:
                if L_blk < L_det3 - 6.0:
                    drop = min(1.5, max(0.0, (L_det3 - L_blk) * 0.5))
                    L_det3 -= drop
                    L_det1 = min(L_det1, L_det3)
                    L_det2 = min(L_det2, L_det3)
                    p_new = 10.0 ** ((L_det3 + 0.691) / 10.0)
                    w_sum = min(w_sum, init_w)
                    p_sum = w_sum * p_new
                was_sil = False
            if act_cnt >= 3: sil_cnt = 0

        med_win[med_pos] = p512
        med_pos = (med_pos + 1) % len(med_win)
        s_med = sorted(med_win)
        p_m_in = s_med[len(s_med) // 2]
        p_med = alpha512 * p_med + (1.0 - alpha512) * p_m_in
        L_m3 = 10.0 * math.log10(max(p_med, 1e-12)) - 4.941
        if L_m3 >= L_det2: L_det2 = L_m3
        elif b >= 46:
            c2 = 1.0 - math.exp(-512.0 / (SR * 2.35))
            L_det2 = L_det2 + c2 * (max(L_m3, -120.0) - L_det2)

        acc4096 += (p_med if det3_src == "med" else p512)
        cnt4096 += 1
        if cnt4096 == 8:
            p4096 = acc4096 / 8.0
            acc4096 = 0.0; cnt4096 = 0
            w_win[w_pos] = p4096; w_pos = (w_pos + 1) % dw; w_cnt += 1
            p_m = sum(w_win) / dw
            L_m = 10.0 * math.log10(max(p_m, 1e-18)) - 0.691
            if (not use_fill or w_cnt >= dw) and L_m > -70.0 and L_m > L_det3 - 35.0:
                p_sum = p_sum * dec3 + p_m
                w_sum = w_sum * dec3 + 1.0
                L_I = 10.0 * math.log10(max(p_sum / w_sum, 1e-18)) - 0.691
                if w_cnt >= 12 and L_I - 1.25 > L_det3: L_det3 = L_I - 1.25
                elif L_I + 0.75 < L_det3: L_det3 = L_I + 0.75
        L_out.append(max(L_det1, L_det2, L_det3))
    return L_out

rows = []
for src in ["raw", "med"]:
    for dw in [1, 4, 8]:
        for tau3 in [1.5, 2.25, 3.0]:
            for td1 in [4.0, 15.0, 40.0]:
                parts = []; tot = 0.0
                for c in CLIPS:
                    _, _, p64, Lora = DATA[c]
                    Lp = sim_v5(p64, det3_src=src, dw=dw, tau3=tau3, td1=td1)
                    mae = sum(abs(a - b) for a, b in zip(Lp, Lora)) / len(Lora)
                    tot += mae
                    parts.append(f"{c[:5]}:{mae:.3f}")
                rows.append((tot / 5.0, f"src={src} dw={dw} tau3={tau3:4.2f} td1={td1:4.1f} | avg={tot/5:.3f} | " + " ".join(parts)))
rows.sort()
for _, s in rows[:15]:
    print(" ", s)
