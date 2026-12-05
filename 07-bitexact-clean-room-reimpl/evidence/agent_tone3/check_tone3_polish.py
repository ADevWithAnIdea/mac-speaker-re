import sys, os, array, ctypes, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle
from stages.stage08_tone3 import Stage08Tone3, load_tone3_params, _Tone3SlotC

# Test double-precision H1/H2/A1/A2 vs current float32 sqrtf(H) in design_peaking on Tone3 system_sounds AND Tone2 static!
sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
src = open('/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage08_tone3.c').read()

# Variant 1: pure double A1, A2, H1, H2 (still f32 poles with 0.05f*g)
old_pk = src[src.index('static void design_peaking'):src.index('/* Type 2:')]
new_pk = r'''static void design_peaking(float f0, float Q, float gain_db, int alg_ver, float fs,
                           BiquadSec *dst, int *count, int cap) {
    if (gain_db == 0.0f) {
        append_sec(dst, count, cap, 1.0, 0.0, 0.0, 0.0, 0.0);
        return;
    }
    int inv = (gain_db < 0.0f);
    float g = fabsf(gain_db);
    float G = powf(10.0f, 0.05f * g);
    float A = sqrtf(G);
    float w0f = 2.0f * PIf * (f0 / fs);
    float sig = (w0f / (2.0f * Q)) / ((alg_ver == 0) ? G : A);
    float disc_p = w0f * w0f - sig * sig;
    float a1 = (disc_p >= 0.0f) ? (-2.0f * expf(-sig) * cosf(sqrtf(disc_p)))
                                : (-2.0f * expf(-sig) * coshf(sqrtf(-disc_p)));
    float a2 = expf(-2.0f * sig);

    double w0 = 2.0 * PId * (double)f0 / (double)fs;
    double w1 = PId / 3.0, w2 = 2.0 * PId / 3.0;
    double Gd = pow(10.0, 0.05 * (double)g), Ad = sqrt(Gd);
    double Qpd = (alg_ver == 0) ? ((double)Q * Gd) : ((double)Q * Ad);
    double r1 = 1.0 + 0.5*(double)a1 - 0.5*(double)a2, i1 = 0.86602540378443864676*((double)a1 + (double)a2);
    double r2 = 1.0 - 0.5*(double)a1 - 0.5*(double)a2, i2 = 0.86602540378443864676*((double)a1 - (double)a2);
    double A1d = r1*r1 + i1*i1, A2d = r2*r2 + i2*i2;
    double d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
    double n1 = (alg_ver == 0) ? (w0*w1/(double)Q) : (w0*w1*Ad/(double)Q);
    double k1 = w0*w1/Qpd;
    double n2 = (alg_ver == 0) ? (w0*w2/(double)Q) : (w0*w2*Ad/(double)Q);
    double k2 = w0*w2/Qpd;
    double H1 = (d1*d1 + n1*n1) / (d1*d1 + k1*k1);
    double H2 = (d2*d2 + n2*n2) / (d2*d2 + k2*k2);

    double s0d = 1.0 + (double)a1 + (double)a2;
    double M0d = s0d * s0d, M1d = A1d * H1, M2d = A2d * H2;
    double B1d = M0d - 2.0*M1d + 2.0*M2d;
    double B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
    if (B1d < 0.0) { append_sec(dst, count, cap, 1.0, 0.0, 0.0, 0.0, 0.0); return; }
    double sB1d = sqrt(B1d);
    double Wd = 0.5*(s0d + sB1d), b1d = 0.5*(s0d - sB1d);
    double disc = Wd*Wd + B2d;
    if (disc < 0.0) { append_sec(dst, count, cap, 1.0, 0.0, 0.0, 0.0, 0.0); return; }
    double b0d = 0.5*(Wd + sqrt(disc)), b2d = Wd - b0d;
    if (inv) append_sec(dst, count, cap, 1.0/b0d, (double)a1/b0d, (double)a2/b0d, b1d/b0d, b2d/b0d);
    else     append_sec(dst, count, cap, b0d, b1d, b2d, (double)a1, (double)a2);
}

'''
open(f'{sc}/tone3_f64pk.c', 'w').write(src.replace(old_pk, new_pk))
os.system(f'clang -O2 -ffp-contract=off -shared -fPIC -framework Accelerate -o {sc}/libtone3_f64pk.dylib {sc}/tone3_f64pk.c -lm')
lib_new = ctypes.CDLL(f'{sc}/libtone3_f64pk.dylib')
lib_new.tone3_build_coeffs.argtypes = [ctypes.POINTER(_Tone3SlotC), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
lib_new.tone3_build_coeffs.restype = ctypes.c_int
lib_new.tone3_process_4ch.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]

cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
in2 = oracle.read_f32(f'{cap}/07_Comp.f32')
ref4 = oracle.read_f32(f'{cap}/08_Tone3.f32')
nf = len(in2) // 2
in_l = array.array('f', in2[0::2]); in_r = array.array('f', in2[1::2])
in_buf = array.array('f'); in_buf.extend(in_l); in_buf.extend(in_r); in_buf.extend(in_l); in_buf.extend(in_r)
out_buf = array.array('f', [0.0]*(4*nf))

params, bases = load_tone3_params()
c_slots = (_Tone3SlotC * len(bases))()
for i, bid in enumerate(bases):
    c_slots[i].state = int(round(params[bid]))
    c_slots[i].type = int(round(params[bid+1]))
    c_slots[i].gain_db = params[bid+2]
    c_slots[i].f0 = params[bid+3]
    c_slots[i].f1_q = params[bid+4]
    c_slots[i].f2_order = params[bid+5]
    c_slots[i].f3 = params[bid+6]
    c_slots[i].ch_mask = int(round(params[bid+7]))

coeffs = (ctypes.c_double * (128*20))()
nsec = lib_new.tone3_build_coeffs(c_slots, len(bases), 10, 1, 48000.0, coeffs, 128)
lib_new.tone3_process_4ch(coeffs, nsec, (ctypes.c_float*(4*nf)).from_buffer(in_buf), (ctypes.c_float*(4*nf)).from_buffer(out_buf), nf, 512, 3, 0, 0.0, 0.0)

print("=== Tone3 with f64 H1/H2/A1/A2 + 0.05f*g poles vs current stage08_tone3.c ===")
st_cur = Stage08Tone3()
cur_p = st_cur.process_planar([in_l, in_r, in_l, in_r], block_size=512)
for c in range(4):
    ref_c = array.array('f', ref4[c::4])
    new_c = out_buf[c*nf:(c+1)*nf]
    c1 = oracle.compare_f32(ref_c, cur_p[c])
    c2 = oracle.compare_f32(ref_c, new_c)
    print(f"  ch{c}: cur={c1['snr_db']:6.2f} dB (max={c1['max_abs']:.3e}) | f64pk={c2['snr_db']:6.2f} dB (max={c2['max_abs']:.3e})")
