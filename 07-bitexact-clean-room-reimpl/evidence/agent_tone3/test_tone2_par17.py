import sys, os, json, array, ctypes, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle
from stages.stage08_tone3 import _LIB, _Tone3SlotC

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'

# Combine best dyn15 + parallel-LP1 dyn17 (SetTargets blk512 + tau_p=25ms) on FULL Tone2 across mvsc=0.25..1.00!
c_code = r'''
#include <math.h>
#include <stdlib.h>

static const double PId = 3.14159265358979323846;
typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static inline double bq_step(Bq *f, double x) {
    double y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}
static void make_bp(Bq *f, double f0, double Q, double fs) {
    double K = tan(PId * f0 / fs), d = 1.0 + K / Q + K * K;
    f->b0 = (K / Q) / d; f->b1 = 0.0; f->b2 = -f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d; f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
}
static void make_lp2(Bq *f, double fc, double Q, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K / Q + K * K;
    f->b0 = (K * K) / d; f->b1 = 2.0 * f->b0; f->b2 = f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d; f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
}
static double soft_knee(double u, double W) {
    if (W <= 0.0) return u > 0.0 ? u : 0.0;
    if (u <= -0.5 * W) return 0.0;
    if (u >=  0.5 * W) return u;
    double t = u + 0.5 * W;
    return (t * t) / (2.0 * W);
}

void run_dyn15_v2(float *L, float *R, size_t n_frames, size_t bs, double fs,
                  double f0, double Q, double g_db_max, double ratio, double thresh_db,
                  double att_ms, double rel_ms, int ar_en) {
    Bq bp_sc, bp_L, bp_R, lp_g;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    double g_off = (bs >= 8) ? 0.1178 : (bs >= 4 ? 0.0347 : 0.0);
    make_lp2(&lp_g, 18.5, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * g_off;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * g_off;

    double slope = 1.0 - 1.0 / ratio, max_cut = fabs(g_db_max);
    int is_down = (g_db_max < 0.0);

    if (ar_en) {
        double dt = (double)bs / fs;
        double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
        double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
        double env = 0.0;
        for (size_t pos = 0; pos < n_frames; pos += bs) {
            size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;
            double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - thresh_db, 4.0);
            double clamped = max_cut - soft_knee(max_cut - cut, 2.0);
            double g_db = (is_down ? -clamped : clamped) + g_off;
            for (size_t k = 0; k < m; k++) {
                double gd = bq_step(&lp_g, g_db);
                double gl = pow(10.0, gd / 20.0);
                double xL = L[pos+k], xR = R[pos+k];
                L[pos+k] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                R[pos+k] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            }
        }
    } else {
        double a_det = exp(-1.0 / (fs * 0.0003));
        double pwr = 0.0;
        for (size_t i = 0; i < n_frames; i++) {
            double xL = L[i], xR = R[i];
            double sc = bq_step(&bp_sc, xL + xR);
            pwr = a_det * pwr + (1.0 - a_det) * (sc * sc);
            double lvl_db = 10.0 * log10(pwr + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - thresh_db, 4.0);
            double clamped = max_cut - soft_knee(max_cut - cut, 2.0);
            double g_db = (is_down ? -clamped : clamped) + g_off;
            double gd = bq_step(&lp_g, g_db);
            double gl = pow(10.0, gd / 20.0);
            L[i] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
            R[i] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
        }
    }
}

void run_dyn17_v2(float *L, float *R, size_t n_frames, size_t bs, double fs,
                  double f0, double g_db_max, double ratio, double thresh_db,
                  double att_ms, double rel_ms, int ar_en) {
    Bq sc_lp, lp_g;
    make_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    double max_boost = (g_db_max > 0.0) ? g_db_max : 0.0;
    double g_off = 0.05;
    double init_g = max_boost + g_off;
    make_lp2(&lp_g, 18.5, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * init_g;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * init_g;

    double K = 2.0 * tan(PId * f0 / fs);
    double G_init = pow(10.0, init_g / 20.0);
    double Kp_init = K / G_init;
    double cur_b0 = Kp_init / (1.0 + Kp_init);
    double cur_a1 = (Kp_init - 1.0) / (1.0 + Kp_init);
    double tgt_b0 = cur_b0, tgt_a1 = cur_a1;
    double a_p = exp(-1.0 / (fs * 0.022));

    double slope = 1.0 - 1.0 / ratio;
    double zL = 0.0, zR = 0.0;

    if (ar_en) {
        double dt = (double)bs / fs;
        double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
        double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
        double env = 0.0;
        for (size_t pos = 0; pos < n_frames; pos += bs) {
            size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&sc_lp, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;
            double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
            double boost = slope * soft_knee(thresh_db - lvl_db, 4.0);
            double clamped = max_boost - soft_knee(max_boost - boost, 2.0);
            double g_db = clamped + g_off;
            for (size_t k = 0; k < m; k++) {
                double gd = bq_step(&lp_g, g_db);
                double G = pow(10.0, gd / 20.0);
                if (k == 0) {
                    double Kp = K / G;
                    tgt_b0 = Kp / (1.0 + Kp);
                    tgt_a1 = (Kp - 1.0) / (1.0 + Kp);
                }
                cur_b0 = a_p * cur_b0 + (1.0 - a_p) * tgt_b0;
                cur_a1 = a_p * cur_a1 + (1.0 - a_p) * tgt_a1;
                double xL = L[pos+k], xR = R[pos+k];
                double lpL = cur_b0 * xL + zL; zL = cur_b0 * xL - cur_a1 * lpL;
                double lpR = cur_b0 * xR + zR; zR = cur_b0 * xR - cur_a1 * lpR;
                L[pos+k] = (float)(xL + (G - 1.0) * lpL);
                R[pos+k] = (float)(xR + (G - 1.0) * lpR);
            }
        }
    } else {
        double a_det = exp(-1.0 / (fs * 0.0003));
        double pwr = 0.0;
        for (size_t i = 0; i < n_frames; i++) {
            double xL = L[i], xR = R[i];
            double sc = bq_step(&sc_lp, xL + xR);
            pwr = a_det * pwr + (1.0 - a_det) * (sc * sc);
            double lvl_db = 10.0 * log10(pwr + 1e-30) - 3.010299956639812;
            double boost = slope * soft_knee(thresh_db - lvl_db, 4.0);
            double clamped = max_boost - soft_knee(max_boost - boost, 2.0);
            double g_db = clamped + g_off;
            double gd = bq_step(&lp_g, g_db);
            double G = pow(10.0, gd / 20.0);
            if ((i % bs) == 0) {
                double Kp = K / G;
                tgt_b0 = Kp / (1.0 + Kp);
                tgt_a1 = (Kp - 1.0) / (1.0 + Kp);
            }
            cur_b0 = a_p * cur_b0 + (1.0 - a_p) * tgt_b0;
            cur_a1 = a_p * cur_a1 + (1.0 - a_p) * tgt_a1;
            double lpL = cur_b0 * xL + zL; zL = cur_b0 * xL - cur_a1 * lpL;
            double lpR = cur_b0 * xR + zR; zR = cur_b0 * xR - cur_a1 * lpR;
            L[i] = (float)(xL + (G - 1.0) * lpL);
            R[i] = (float)(xR + (G - 1.0) * lpR);
        }
    }
}
'''
open(f'{sc}/dyn_v2.c', 'w').write(c_code)
os.system(f'clang -O2 -shared -fPIC -o {sc}/libdyn_v2.dylib {sc}/dyn_v2.c -lm')
lib_d = ctypes.CDLL(f'{sc}/libdyn_v2.dylib')
lib_d.run_dyn15_v2.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
                               ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib_d.run_dyn17_v2.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
                               ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib2 = ctypes.CDLL(f'{sc}/libbqm2_wrap.dylib')
lib2.run_bqm2_from_4ch.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone2')
params = {int(p['id']): float(p['val']) for p in box['params']}
aux_recs = []
for i in range(10):
    b = 516 + i * 10
    if int(round(params[b+1])) & 2:
        aux_recs.append({
            'target': int(round(params[b+0])), 'A': params[b+2], 'B': params[b+3],
            'B_gain': params[b+4], 'B_freq': params[b+5],
            'M_en': int(round(params[b+6])), 'M': params[b+7], 'M_gain': params[b+8], 'M_freq': params[b+9],
        })
def morph(s, g_A, f_A, v):
    rec = next((r for r in aux_recs if r['target'] == s), None)
    if rec is None: return g_A, f_A
    A, B, g_B, f_B = rec['A'], rec['B'], rec['B_gain'], rec['B_freq']
    if v <= A: return g_A, f_A
    if v >= B: return g_B, f_B
    if rec['M_en']:
        M, g_M, f_M = rec['M'], rec['M_gain'], rec['M_freq']
        if v <= M: t = (v-A)/(M-A); return g_A+t*(g_M-g_A), f_A*((f_M/f_A)**t)
        t = (v-M)/(B-M); return g_M+t*(g_B-g_M), f_M*((f_B/f_M)**t)
    t = (v-A)/(B-A); return g_A+t*(g_B-g_A), f_A*((f_B/f_A)**t)

print("=== Full Tone2 (parallel LP1 dyn17 + all static first + exact per-slot AR!) ===")
for vtag, v in [("v025", 0.25), ("v050", 0.50), ("v075", 0.75), ("v100", 1.00)]:
    cap = f'/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_{vtag}_Poff'
    x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
    y_ref = oracle.read_f32(f'{cap}/05_Tone2.f32')
    nf = len(x2) // 2
    L = array.array('f', x2[0::2]); R = array.array('f', x2[1::2])
    pL = (ctypes.c_float * nf).from_buffer(L); pR = (ctypes.c_float * nf).from_buffer(R)
    tmpL = array.array('f', [0.0]*nf); tmpR = array.array('f', [0.0]*nf)
    ptL = (ctypes.c_float * nf).from_buffer(tmpL); ptR = (ctypes.c_float * nf).from_buffer(tmpR)
    active = [s for s in range(50) if int(round(params[14+s*10])) & 2]
    stat = [s for s in active if int(round(params[14+s*10+1])) not in (15, 17)]
    dyns = [s for s in active if int(round(params[14+s*10+1])) in (15, 17)]
    c_slots = (_Tone3SlotC * len(stat))()
    for idx, s in enumerate(stat):
        base = 14 + s*10; g, f0 = morph(s, params[base+2], params[base+3], v)
        c_slots[idx].state = 3; c_slots[idx].type = int(round(params[base+1]))
        c_slots[idx].gain_db = g; c_slots[idx].f0 = f0
        c_slots[idx].f1_q = params[base+4]; c_slots[idx].f2_order = params[base+5]
        c_slots[idx].f3 = params[base+6]; c_slots[idx].ch_mask = int(round(params[base+7]))
    coeffs = (ctypes.c_double * (128*20))()
    nsec = _LIB.tone3_build_coeffs(c_slots, len(stat), 10, 1, 48000.0, coeffs, 128)
    lib2.run_bqm2_from_4ch(coeffs, nsec, pL, pR, ptL, ptR, nf)
    L[:] = tmpL; R[:] = tmpR
    for k, s in enumerate(dyns):
        base = 14 + s*10; tp = int(round(params[base+1]))
        g, f0 = morph(s, params[base+2], params[base+3], v)
        att = params[616 + 3*k]; rel = params[617 + 3*k]; ar_en = int(round(params[618 + 3*k]))
        if tp == 15:
            lib_d.run_dyn15_v2(pL, pR, nf, 512, 48000.0, f0, params[base+4], g, params[base+5], params[base+6], att, rel, ar_en)
        else:
            lib_d.run_dyn17_v2(pL, pR, nf, 512, 48000.0, f0, g, params[base+5], params[base+6], att, rel, ar_en)
    out = array.array('f', [0.0]*len(x2)); out[0::2] = L; out[1::2] = R
    cmp = oracle.compare_f32(y_ref, out)
    print(f"  {vtag} (mvsc={v:.2f}): SNR={cmp['snr_db']:6.2f} dB  max_abs={cmp['max_abs']:.4f}")
