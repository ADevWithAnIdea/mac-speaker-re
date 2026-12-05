/* Exhaustive clean-room bit-exactness (0 ULP / memcmp == 0) verification suite
 * comparing portable `cr_vDSP_biquadm` against macOS Accelerate `vDSP_biquadm`.
 *
 * Links `-framework Accelerate` ONLY as a black-box oracle.
 *
 * Compile & run:
 *   clang -O2 -Wall -Wextra -Werror -framework Accelerate \
 *     vdsp_biquadm.c test_vdsp_biquadm.c -lm -o test_vdsp_biquadm && ./test_vdsp_biquadm
 */

#include "vdsp_biquadm.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_tests_run = 0;
static int g_tests_pass = 0;
static int g_tests_fail = 0;

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static void record_result(const char *label, int diffs) {
    g_tests_run++;
    if (diffs == 0) {
        g_tests_pass++;
    } else {
        g_tests_fail++;
        printf("  [FAIL] %s: %d bit-diffs\n", label, diffs);
    }
}

/* Exact 08_Tone3 (AID37_general) 23-section x 4-channel vDSP_biquadm table */
static const double TONE3_COEFFS_23X4[23 * 4 * 5] = {
    0.9981501942244051, -1.9802399974619806, 0.98341057864583059, -1.9802571098044293, 0.98157788521268419,
    0.9981501942244051, -1.9802399974619806, 0.98341057864583059, -1.9802571098044293, 0.98157788521268419,
    1.019570985816034, -1.9238165200650321, 0.92524580032413239, -1.9229929447174072, 0.9439932107925415,
    1.019570985816034, -1.9238165200650321, 0.92524580032413239, -1.9229929447174072, 0.9439932107925415,
    0.023541033267974854, 0.047082066535949707, 0.023541033267974854, -1.6871356964111328, 0.78129982948303223,
    0.023541033267974854, 0.047082066535949707, 0.023541033267974854, -1.6871356964111328, 0.78129982948303223,
    0.96669703249125372, -1.8017100399661057, 0.88547945133494332, -1.8039053405078462, 0.85437178436793759,
    0.96669703249125372, -1.8017100399661057, 0.88547945133494332, -1.8039053405078462, 0.85437178436793759,
    0.020388126373291016, 0.040776252746582031, 0.020388126373291016, -1.461173415184021, 0.54272592067718506,
    0.020388126373291016, 0.040776252746582031, 0.020388126373291016, -1.461173415184021, 0.54272592067718506,
    0.86683595180511475, -1.7336719036102295, 0.86683595180511475, -1.6864150762557983, 0.78092873096466064,
    0.86683595180511475, -1.7336719036102295, 0.86683595180511475, -1.6864150762557983, 0.78092873096466064,
    0.96669703249125372, -1.8017100399661057, 0.88547945133494332, -1.8039053405078462, 0.85437178436793759,
    0.96669703249125372, -1.8017100399661057, 0.88547945133494332, -1.8039053405078462, 0.85437178436793759,
    0.75056791305541992, -1.5011358261108398, 0.75056791305541992, -1.4602174758911133, 0.54205411672592163,
    0.75056791305541992, -1.5011358261108398, 0.75056791305541992, -1.4602174758911133, 0.54205411672592163,
    0.99188038824990155, -1.932373437731292, 0.95687148744621264, -1.9325703678095241, 0.94894880577434626,
    0.99188038824990155, -1.932373437731292, 0.95687148744621264, -1.9325703678095241, 0.94894880577434626,
    0.68785989284515381, 0, 0, 0, 0,
    0.68785989284515381, 0, 0, 0, 0,
    0.99007816697355278, -1.8082115302146609, 0.90379399806826266, -1.8087565305437157, 0.89441716537087024,
    0.99007816697355278, -1.8082115302146609, 0.90379399806826266, -1.8087565305437157, 0.89441716537087024,
    1.0751531683811486, -0.91131152236816659, 0, -0.8361583539870181, 0,
    1.0751531683811486, -0.91131152236816659, 0, -0.8361583539870181, 0,
    0.98201179570606034, -1.6942651404958942, 0.85159327081584613, -1.6958147511906652, 0.83515467721667724,
    0.98201179570606034, -1.6942651404958942, 0.85159327081584613, -1.6958147511906652, 0.83515467721667724,
    1.0756219152933004, -0.92323279453232343, 0, -0.8476108792390229, 0,
    1.0756219152933004, -0.92323279453232343, 0, -0.8476108792390229, 0,
    1.0948018980669467, -1.9908565745650113, 0.90600835771738619, -1.8100093673201176, 0.81996304853943935,
    1.0948018980669467, -1.9908565745650113, 0.90600835771738619, -1.8100093673201176, 0.81996304853943935,
    1.0442329649573017, -1.2827200838061628, 0.76426624692350709, -1.2765175104141235, 0.80229663848876953,
    1.0442329649573017, -1.2827200838061628, 0.76426624692350709, -1.2765175104141235, 0.80229663848876953,
    1.0973197863523219, -2.0994419733701402, 1.0126187624157501, -1.9087309887078445, 0.91922756410577633,
    1.0973197863523219, -2.0994419733701402, 1.0126187624157501, -1.9087309887078445, 0.91922756410577633,
    1.1219005386766208, 0.020396901461584571, 0.56753725844945069, 0.055416230112314224, 0.6544184684753418,
    1.1219005386766208, 0.020396901461584571, 0.56753725844945069, 0.055416230112314224, 0.6544184684753418,
    0.99242034137126467, -0.8954930268741933, 0, -0.90307268550292885, 0,
    0.99242034137126467, -0.8954930268741933, 0, -0.90307268550292885, 0,
    0.99007816697355278, -1.8082115302146609, 0.90379399806826266, -1.8087565305437157, 0.89441716537087024,
    0.99007816697355278, -1.8082115302146609, 0.90379399806826266, -1.8087565305437157, 0.89441716537087024,
    0.90841291510584865, -1.3974265014569891, 0.53819309244914748, -1.5600092282801936, 0.60918873437820076,
    0.90841291510584865, -1.3974265014569891, 0.53819309244914748, -1.5600092282801936, 0.60918873437820076,
    0.98201179570606034, -1.6942651404958942, 0.85159327081584613, -1.6958147511906652, 0.83515467721667724,
    0.98201179570606034, -1.6942651404958942, 0.85159327081584613, -1.6958147511906652, 0.83515467721667724,
    0.90385366938554601, -1.5612187771997958, 0.71230894084845087, -1.742857815603666, 0.79780164863786707,
    0.90385366938554601, -1.5612187771997958, 0.71230894084845087, -1.742857815603666, 0.79780164863786707,
    1.0377755785908287, -1.6258027828976704, 0.83542564037633027, -1.6222093105316162, 0.86960774660110474,
    1.0377755785908287, -1.6258027828976704, 0.83542564037633027, -1.6222093105316162, 0.86960774660110474,
    1.0310954040125648, -0.80066524627411129, 0, -0.76956984226154634, 0,
    1.0310954040125648, -0.80066524627411129, 0, -0.76956984226154634, 0,
    0.85733973766142912, -0.73438310375747529, 0.48900864943291916, -0.78328915415341538, 0.39525443749028843,
    0.85733973766142912, -0.73438310375747529, 0.48900864943291916, -0.78328915415341538, 0.39525443749028843,
    1.0040248617634076, -1.9810927929612743, 0.97776059677480154, -1.9810426235198975, 0.98173528909683228,
    0.98404770655014051, -1.9097665412388318, 0.93960172322983948, -1.9103112519943919, 0.92419414053553994,
    1.0040248617634076, -1.9810927929612743, 0.97776059677480154, -1.9810426235198975, 0.98173528909683228,
    1.0040248617634076, -1.9810927929612743, 0.97776059677480154, -1.9810426235198975, 0.98173528909683228,
    0.98968868498690632, -1.9540569560485046, 0.9695360937354125, -1.9542329640101646, 0.95940078668397877,
    1.0040248617634076, -1.9810927929612743, 0.97776059677480154, -1.9810426235198975, 0.98173528909683228,
    0.98968868498690632, -1.9540569560485046, 0.9695360937354125, -1.9542329640101646, 0.95940078668397877,
    0.98968868498690632, -1.9540569560485046, 0.9695360937354125, -1.9542329640101646, 0.95940078668397877,
    0.99699719956800958, -1.9285524809982142, 0.94426007239714704, -1.9286466536495452, 0.94135144461648768,
    0.98968868498690632, -1.9540569560485046, 0.9695360937354125, -1.9542329640101646, 0.95940078668397877,
    0.99699719956800958, -1.9285524809982142, 0.94426007239714704, -1.9286466536495452, 0.94135144461648768,
    0.99699719956800958, -1.9285524809982142, 0.94426007239714704, -1.9286466536495452, 0.94135144461648768,
    0.79432821273803711, 0, 0, 0, 0,
    0.99699719956800958, -1.9285524809982142, 0.94426007239714704, -1.9286466536495452, 0.94135144461648768,
    0.98906406424242388, -1.8617227352314019, 0.96085131166749282, -1.8619640163640123, 0.95015665704252728,
    0.98906406424242388, -1.8617227352314019, 0.96085131166749282, -1.8619640163640123, 0.95015665704252728,
    0.99553849894020174, -1.9349362801905128, 0.96221114499925187, -1.9350307070321942, 0.95784407078113498,
    0.79432821273803711, 0, 0, 0, 0,
    0.79432821273803711, 0, 0, 0, 0,
    0.79432821273803711, 0, 0, 0, 0,
    0.99152868920929238, -1.9349629756988789, 0.95849112095782307, -1.935160394416406, 0.95021722888464266,
    0.99553849894020174, -1.9349362801905128, 0.96221114499925187, -1.9350307070321942, 0.95784407078113498,
    0.99553849894020174, -1.9349362801905128, 0.96221114499925187, -1.9350307070321942, 0.95784407078113498,
    0.99553849894020174, -1.9349362801905128, 0.96221114499925187, -1.9350307070321942, 0.95784407078113498,
    1.0055193440051351, -1.9568403124708393, 0.95349522669782094, -1.9566962718963623, 0.958870530128479,
    0.99152868920929238, -1.9349629756988789, 0.95849112095782307, -1.935160394416406, 0.95021722888464266,
    0.98260816608851786, -0.69568805000783474, 0.79425004675487476, -0.69789459893839789, 0.77906476177395578,
    0.98260816608851786, -0.69568805000783474, 0.79425004675487476, -0.69789459893839789, 0.77906476177395578,
    1, 0, 0, 0, 0,
    1.0055193440051351, -1.9568403124708393, 0.95349522669782094, -1.9566962718963623, 0.958870530128479,
    0.97505106959605736, -1.3612625647116965, 0.83432872437473771, -1.3637075743016898, 0.81182480356078834,
    0.97505106959605736, -1.3612625647116965, 0.83432872437473771, -1.3637075743016898, 0.81182480356078834,
    1, 0, 0, 0, 0,
    1, 0, 0, 0, 0,
    0.99152868920929238, -1.9349629756988789, 0.95849112095782307, -1.935160394416406, 0.95021722888464266,
    0.99152868920929238, -1.9349629756988789, 0.95849112095782307, -1.935160394416406, 0.95021722888464266,
    1, 0, 0, 0, 0,
    1, 0, 0, 0, 0,
    1.0055193440051351, -1.9568403124708393, 0.95349522669782094, -1.9566962718963623, 0.958870530128479,
    1.0055193440051351, -1.9568403124708393, 0.95349522669782094, -1.9566962718963623, 0.958870530128479,
};

/* Exact 02_VirtBass (AID37_general) 8-section x 2-channel dry HP+AP table */
static const double VIRTBASS_COEFFS_8X2[8 * 2 * 5] = {
    0.99398118257522583, -1.9879623651504517, 0.99398118257522583, -1.9878404140472412, 0.98808425664901733,
    0.99398118257522583, -1.9879623651504517, 0.99398118257522583, -1.9878404140472412, 0.98808425664901733,
    0.98567616939544678, -1.9713523387908936, 0.98567616939544678, -1.9712313413619995, 0.97147327661514282,
    0.98567616939544678, -1.9713523387908936, 0.98567616939544678, -1.9712313413619995, 0.97147327661514282,
    0.99398118257522583, -1.9879623651504517, 0.99398118257522583, -1.9878404140472412, 0.98808425664901733,
    0.99398118257522583, -1.9879623651504517, 0.99398118257522583, -1.9878404140472412, 0.98808425664901733,
    0.98567616939544678, -1.9713523387908936, 0.98567616939544678, -1.9712313413619995, 0.97147327661514282,
    0.98567616939544678, -1.9713523387908936, 0.98567616939544678, -1.9712313413619995, 0.97147327661514282,
    0.98445975780487061, -1.9842163324356079, 1, -1.9842163324356079, 0.98445975780487061,
    0.98445975780487061, -1.9842163324356079, 1, -1.9842163324356079, 0.98445975780487061,
    0, -0.98445886373519897, 1, -0.98445886373519897, 0,
    0, -0.98445886373519897, 1, -0.98445886373519897, 0,
    0.952109694480896, -1.9497585296630859, 1, -1.9497585296630859, 0.952109694480896,
    0.952109694480896, -1.9497585296630859, 1, -1.9497585296630859, 0.952109694480896,
    0, -0.95208150148391724, 1, -0.95208150148391724, 0,
    0, -0.95208150148391724, 1, -0.95208150148391724, 0,
};

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

static void fill_coeffs(double *coeffs, size_t n_sec, size_t n_ch, uint32_t seed) {
    uint32_t st = seed;
    for (size_t s = 0; s < n_sec; s++) {
        for (size_t c = 0; c < n_ch; c++) {
            st = st * 1664525u + 1013904223u;
            double r1 = (double)(st & 0xffffu) / 65536.0;
            st = st * 1664525u + 1013904223u;
            double r2 = (double)(st & 0xffffu) / 65536.0;
            double f0 = 35.0 + 12000.0 * r1 * r1;
            double fs = 48000.0;
            double w0 = 2.0 * M_PI * f0 / fs;
            double Q = 0.7 + 16.0 * r2;
            double A = 0.4 + 2.0 * ((double)((s * 3 + c * 7 + (st >> 16)) % 100) / 100.0);
            double alpha = sin(w0) / (2.0 * Q);
            double a0 = 1.0 + alpha / A;
            double *dst = coeffs + (s * n_ch + c) * 5;
            dst[0] = (1.0 + alpha * A) / a0;
            dst[1] = (-2.0 * cos(w0)) / a0;
            dst[2] = (1.0 - alpha * A) / a0;
            dst[3] = (-2.0 * cos(w0)) / a0;
            dst[4] = (1.0 - alpha / A) / a0;
        }
    }
}

/* Load interleaved stereo float32 audio file; returns number of frames loaded. */
static size_t load_stereo_f32(const char *path, float **out_L, float **out_R, size_t max_frames) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return 0; }
    size_t n_frames = (size_t)sz / (2 * sizeof(float));
    if (max_frames > 0 && n_frames > max_frames) n_frames = max_frames;
    float *ilv = (float *)malloc(n_frames * 2 * sizeof(float));
    float *L = (float *)malloc(n_frames * sizeof(float));
    float *R = (float *)malloc(n_frames * sizeof(float));
    if (!ilv || !L || !R) {
        free(ilv); free(L); free(R); fclose(fp); return 0;
    }
    size_t got = fread(ilv, sizeof(float), n_frames * 2, fp);
    fclose(fp);
    n_frames = got / 2;
    for (size_t i = 0; i < n_frames; i++) {
        L[i] = ilv[i * 2];
        R[i] = ilv[i * 2 + 1];
    }
    free(ilv);
    *out_L = L;
    *out_R = R;
    return n_frames;
}

static int compare_planar(float *const *a, float *const *b, size_t C, size_t N) {
    int diffs = 0;
    for (size_t c = 0; c < C; c++) {
        if (memcmp(a[c], b[c], N * sizeof(float)) != 0) {
            for (size_t i = 0; i < N; i++) {
                if (f2u(a[c][i]) != f2u(b[c][i])) diffs++;
            }
        }
    }
    return diffs;
}

static int run_and_compare_planar(const double *coeffs, size_t S, size_t C,
                                  float *const *in_ch, size_t N, size_t bs) {
    vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, S, C);
    cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(coeffs, S, C);
    float *ro[16], *co[16];
    for (size_t c = 0; c < C; c++) {
        ro[c] = (float *)malloc(N * sizeof(float));
        co[c] = (float *)malloc(N * sizeof(float));
    }
    for (size_t off = 0; off < N; off += bs) {
        size_t m = (off + bs <= N) ? bs : (N - off);
        const float *ins[16];
        float *rp[16], *cp[16];
        for (size_t c = 0; c < C; c++) {
            ins[c] = in_ch[c] + off;
            rp[c] = ro[c] + off;
            cp[c] = co[c] + off;
        }
        vDSP_biquadm(vs, ins, 1, rp, 1, m);
        cr_vDSP_biquadm(cs, ins, 1, cp, 1, m);
    }
    int diffs = compare_planar(ro, co, C, N);
    for (size_t c = 0; c < C; c++) { free(ro[c]); free(co[c]); }
    vDSP_biquadm_DestroySetup(vs);
    cr_vDSP_biquadm_DestroySetup(cs);
    return diffs;
}

int main(void) {
    /* Load real system_sounds audio (if present) */
    const char *sys_path_in   = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/00_in.f32";
    const char *sys_path_comp = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/07_Comp.f32";
    float *sys_L = NULL, *sys_R = NULL;
    float *comp_L = NULL, *comp_R = NULL;
    size_t sys_n = load_stereo_f32(sys_path_in, &sys_L, &sys_R, 0);
    size_t comp_n = load_stereo_f32(sys_path_comp, &comp_L, &comp_R, 0);
    printf("Loaded real audio: system_sounds 00_in=%zu frames, 07_Comp=%zu frames\n", sys_n, comp_n);

    /* Build 8-channel audio buffers (2048 frames): both impulse and real audio */
    const size_t N_SWEEP = 1024;
    float imp_buf[8][1024], real_buf[8][1024];
    float *imp_ptrs[8], *real_ptrs[8];
    for (size_t c = 0; c < 8; c++) {
        memset(imp_buf[c], 0, sizeof(imp_buf[c]));
        imp_buf[c][c] = 1.0f; /* staggered impulses across channels */
        if (sys_n >= N_SWEEP + 50000) {
            const float *src = (c & 1) ? sys_R : sys_L;
            memcpy(real_buf[c], src + 50000 + c * 137, N_SWEEP * sizeof(float));
        } else {
            gen_audio(real_buf[c], N_SWEEP, (uint32_t)(12345 + c * 997));
        }
        imp_ptrs[c] = imp_buf[c];
        real_ptrs[c] = real_buf[c];
    }

    /* 1. Core sweep: C in {1,2,3,4,5,6,7,8} x S in {1,2,4,8,23} x bs in {1,2,3,4,7,8,16,256,512}
     *    on BOTH impulses and real system_sounds audio! */
    printf("\n[1] Sweeping C=1..8 x S={1,2,4,8,23} x bs={1,2,3,4,7,8,16,256,512} (impulse + real audio)...\n");
    {
        const size_t secs[] = {1, 2, 4, 8, 23};
        const size_t bss[]  = {1, 2, 3, 4, 7, 8, 16, 256, 512};
        double coeffs[23 * 8 * 5];
        int sub_run = 0, sub_pass = 0;
        for (size_t C = 1; C <= 8; C++) {
            for (size_t si = 0; si < 5; si++) {
                size_t S = secs[si];
                fill_coeffs(coeffs, S, C, (uint32_t)(C * 1000 + S));
                for (size_t bi = 0; bi < 9; bi++) {
                    size_t bs = bss[bi];
                    char lbl[128];
                    snprintf(lbl, sizeof(lbl), "imp C=%zu S=%zu bs=%zu", C, S, bs);
                    int d1 = run_and_compare_planar(coeffs, S, C, imp_ptrs, N_SWEEP, bs);
                    record_result(lbl, d1);
                    sub_run++; if (d1 == 0) sub_pass++;

                    snprintf(lbl, sizeof(lbl), "real C=%zu S=%zu bs=%zu", C, S, bs);
                    int d2 = run_and_compare_planar(coeffs, S, C, real_ptrs, N_SWEEP, bs);
                    record_result(lbl, d2);
                    sub_run++; if (d2 == 0) sub_pass++;
                }
            }
        }
        printf("    %d / %d PASS (0 ULP)\n", sub_pass, sub_run);
    }

    /* 2. Exact Half-1 Tone3 (4-ch x 23-sec) and VirtBass (2-ch x 8-sec) cascades */
    printf("\n[2] Exact 08_Tone3 (4ch x 23sec) & 02_VirtBass (2ch x 8sec) cascades (impulse + real system_sounds)...\n");
    {
        const size_t bss[] = {1, 2, 3, 4, 7, 8, 16, 256, 512};
        int sub_run = 0, sub_pass = 0;

        /* 2a. Tone3 on impulse (4096 frames) and real 07_Comp (8192 active frames) */
        const size_t N_T3_IMP = 4096;
        float *t3_imp[4];
        for (int c = 0; c < 4; c++) {
            t3_imp[c] = (float *)calloc(N_T3_IMP, sizeof(float));
            t3_imp[c][0] = 1.0f;
        }
        const size_t N_T3_REAL = (comp_n > 60000) ? 16384 : 4096;
        float *t3_real[4];
        for (int c = 0; c < 4; c++) {
            t3_real[c] = (float *)malloc(N_T3_REAL * sizeof(float));
            if (comp_n > 60000) {
                memcpy(t3_real[c], ((c & 1) ? comp_R : comp_L) + 40000, N_T3_REAL * sizeof(float));
            } else {
                gen_audio(t3_real[c], N_T3_REAL, 9001 + (uint32_t)c);
            }
        }
        for (size_t bi = 0; bi < 9; bi++) {
            size_t bs = bss[bi];
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "Tone3_23x4 imp bs=%zu", bs);
            int d1 = run_and_compare_planar(TONE3_COEFFS_23X4, 23, 4, t3_imp, N_T3_IMP, bs);
            record_result(lbl, d1);
            sub_run++; if (d1 == 0) sub_pass++;

            snprintf(lbl, sizeof(lbl), "Tone3_23x4 real bs=%zu", bs);
            int d2 = run_and_compare_planar(TONE3_COEFFS_23X4, 23, 4, t3_real, N_T3_REAL, bs);
            record_result(lbl, d2);
            sub_run++; if (d2 == 0) sub_pass++;
        }
        /* Also full-length real system_sounds through Tone3 at bs=512 */
        if (comp_n > 0) {
            float *t3_full[4] = {comp_L, comp_R, comp_L, comp_R};
            int df = run_and_compare_planar(TONE3_COEFFS_23X4, 23, 4, t3_full, comp_n, 512);
            record_result("Tone3_23x4 FULL system_sounds bs=512", df);
            sub_run++; if (df == 0) sub_pass++;
        }
        for (int c = 0; c < 4; c++) { free(t3_imp[c]); free(t3_real[c]); }

        /* 2b. VirtBass on impulse (4096 frames) and real 00_in */
        const size_t N_VB_IMP = 4096;
        float *vb_imp[2];
        for (int c = 0; c < 2; c++) {
            vb_imp[c] = (float *)calloc(N_VB_IMP, sizeof(float));
            vb_imp[c][0] = 1.0f;
        }
        const size_t N_VB_REAL = (sys_n > 60000) ? 16384 : 4096;
        float *vb_real[2];
        for (int c = 0; c < 2; c++) {
            vb_real[c] = (float *)malloc(N_VB_REAL * sizeof(float));
            if (sys_n > 60000) {
                memcpy(vb_real[c], ((c & 1) ? sys_R : sys_L) + 40000, N_VB_REAL * sizeof(float));
            } else {
                gen_audio(vb_real[c], N_VB_REAL, 8001 + (uint32_t)c);
            }
        }
        for (size_t bi = 0; bi < 9; bi++) {
            size_t bs = bss[bi];
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "VirtBass_8x2 imp bs=%zu", bs);
            int d1 = run_and_compare_planar(VIRTBASS_COEFFS_8X2, 8, 2, vb_imp, N_VB_IMP, bs);
            record_result(lbl, d1);
            sub_run++; if (d1 == 0) sub_pass++;

            snprintf(lbl, sizeof(lbl), "VirtBass_8x2 real bs=%zu", bs);
            int d2 = run_and_compare_planar(VIRTBASS_COEFFS_8X2, 8, 2, vb_real, N_VB_REAL, bs);
            record_result(lbl, d2);
            sub_run++; if (d2 == 0) sub_pass++;
        }
        if (sys_n > 0) {
            float *vb_full[2] = {sys_L, sys_R};
            int df = run_and_compare_planar(VIRTBASS_COEFFS_8X2, 8, 2, vb_full, sys_n, 512);
            record_result("VirtBass_8x2 FULL system_sounds bs=512", df);
            sub_run++; if (df == 0) sub_pass++;
        }
        for (int c = 0; c < 2; c++) { free(vb_imp[c]); free(vb_real[c]); }
        printf("    %d / %d PASS (0 ULP)\n", sub_pass, sub_run);
    }

    /* 3. Random variable chunk sizes per call (C=1..8, S=8) */
    printf("\n[3] Random variable chunk sizes per call (C=1..8, S=8)...\n");
    {
        const size_t chunks[] = {1, 7, 4, 3, 9, 2, 13, 8, 5, 1, 16, 6, 11, 2, 1, 31, 4, 15, 2, 3, 19, 1};
        const size_t n_ch_arr = sizeof(chunks) / sizeof(chunks[0]);
        double coeffs[8 * 8 * 5];
        int sub_run = 0, sub_pass = 0;
        for (size_t C = 1; C <= 8; C++) {
            fill_coeffs(coeffs, 8, C, (uint32_t)(333 + C));
            vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, 8, C);
            cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(coeffs, 8, C);
            float ro[8][1024], co[8][1024];
            size_t off = 0;
            for (size_t k = 0; off < N_SWEEP; k++) {
                size_t m = chunks[k % n_ch_arr];
                if (off + m > N_SWEEP) m = N_SWEEP - off;
                const float *ins[8]; float *rp[8], *cp[8];
                for (size_t c = 0; c < C; c++) {
                    ins[c] = real_buf[c] + off;
                    rp[c] = ro[c] + off;
                    cp[c] = co[c] + off;
                }
                vDSP_biquadm(vs, ins, 1, rp, 1, m);
                cr_vDSP_biquadm(cs, ins, 1, cp, 1, m);
                off += m;
            }
            float *r_ptrs[8], *c_ptrs[8];
            for (size_t c = 0; c < C; c++) { r_ptrs[c] = ro[c]; c_ptrs[c] = co[c]; }
            int d = compare_planar(r_ptrs, c_ptrs, C, N_SWEEP);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "rand_chunks C=%zu S=8", C);
            record_result(lbl, d);
            sub_run++; if (d == 0) sub_pass++;
            vDSP_biquadm_DestroySetup(vs);
            cr_vDSP_biquadm_DestroySetup(cs);
        }
        printf("    %d / %d PASS (0 ULP)\n", sub_pass, sub_run);
    }

    /* 4. Interleaved & arbitrary non-unit strides */
    printf("\n[4] Interleaved (C=2..8) & arbitrary non-unit strides (C=1..4)...\n");
    {
        const size_t N_STR = 512;
        const size_t bss[] = {1, 2, 3, 4, 7, 8, 512};
        double coeffs[4 * 8 * 5];
        float ilv_in[512 * 8], ilv_ro[512 * 8], ilv_co[512 * 8];
        int sub_run = 0, sub_pass = 0;

        /* 4a. Full interleaved IX=C, IY=C */
        for (size_t C = 2; C <= 8; C++) {
            fill_coeffs(coeffs, 4, C, (uint32_t)(500 + C));
            for (size_t i = 0; i < N_STR; i++)
                for (size_t c = 0; c < C; c++)
                    ilv_in[i * C + c] = real_buf[c][i];
            for (size_t bi = 0; bi < 7; bi++) {
                size_t bs = bss[bi];
                vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, 4, C);
                cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(coeffs, 4, C);
                for (size_t off = 0; off < N_STR; off += bs) {
                    size_t m = (off + bs <= N_STR) ? bs : (N_STR - off);
                    const float *ins[8]; float *rp[8], *cp[8];
                    for (size_t c = 0; c < C; c++) {
                        ins[c] = ilv_in + off * C + c;
                        rp[c] = ilv_ro + off * C + c;
                        cp[c] = ilv_co + off * C + c;
                    }
                    vDSP_biquadm(vs, ins, (vDSP_Stride)C, rp, (vDSP_Stride)C, m);
                    cr_vDSP_biquadm(cs, ins, (ptrdiff_t)C, cp, (ptrdiff_t)C, m);
                }
                int d = (memcmp(ilv_ro, ilv_co, N_STR * C * sizeof(float)) == 0) ? 0 : 1;
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "interleaved C=%zu bs=%zu", C, bs);
                record_result(lbl, d);
                sub_run++; if (d == 0) sub_pass++;
                vDSP_biquadm_DestroySetup(vs);
                cr_vDSP_biquadm_DestroySetup(cs);
            }
        }

        /* 4b. Separate non-unit strides IX, IY in {1, 2, 3, 4} for C=1..4 */
        float sep_in[4][512 * 4], sep_ro[4][512 * 4], sep_co[4][512 * 4];
        const vDSP_Stride pairs[][2] = {{1, 2}, {2, 1}, {2, 2}, {2, 4}, {3, 2}, {4, 4}};
        for (size_t C = 1; C <= 4; C++) {
            fill_coeffs(coeffs, 4, C, (uint32_t)(600 + C));
            for (size_t pi = 0; pi < 6; pi++) {
                vDSP_Stride ix = pairs[pi][0], iy = pairs[pi][1];
                for (size_t c = 0; c < C; c++)
                    for (size_t i = 0; i < N_STR; i++)
                        sep_in[c][i * (size_t)ix] = real_buf[c][i];
                for (size_t bi = 0; bi < 7; bi++) {
                    size_t bs = bss[bi];
                    vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, 4, C);
                    cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(coeffs, 4, C);
                    for (size_t off = 0; off < N_STR; off += bs) {
                        size_t m = (off + bs <= N_STR) ? bs : (N_STR - off);
                        const float *ins[4]; float *rp[4], *cp[4];
                        for (size_t c = 0; c < C; c++) {
                            ins[c] = sep_in[c] + off * (size_t)ix;
                            rp[c] = sep_ro[c] + off * (size_t)iy;
                            cp[c] = sep_co[c] + off * (size_t)iy;
                        }
                        vDSP_biquadm(vs, ins, ix, rp, iy, m);
                        cr_vDSP_biquadm(cs, ins, (ptrdiff_t)ix, cp, (ptrdiff_t)iy, m);
                    }
                    int d = 0;
                    for (size_t c = 0; c < C; c++)
                        for (size_t i = 0; i < N_STR; i++)
                            if (f2u(sep_ro[c][i * (size_t)iy]) != f2u(sep_co[c][i * (size_t)iy])) d++;
                    char lbl[80];
                    snprintf(lbl, sizeof(lbl), "sep_stride C=%zu ix=%ld iy=%ld bs=%zu", C, ix, iy, bs);
                    record_result(lbl, d);
                    sub_run++; if (d == 0) sub_pass++;
                    vDSP_biquadm_DestroySetup(vs);
                    cr_vDSP_biquadm_DestroySetup(cs);
                }
            }
        }
        printf("    %d / %d PASS (0 ULP)\n", sub_pass, sub_run);
    }

    /* 5. In-place, cross-channel alias, ResetState, CopyState */
    printf("\n[5] In-place, cross-channel aliasing, ResetState, CopyState...\n");
    {
        double coeffs[8 * 4 * 5];
        int sub_run = 0, sub_pass = 0;
        for (size_t C = 1; C <= 4; C++) {
            fill_coeffs(coeffs, 8, C, (uint32_t)(700 + C));
            float ro[4][512], co[4][512];
            for (size_t c = 0; c < C; c++) {
                memcpy(ro[c], real_buf[c], 512 * sizeof(float));
                memcpy(co[c], real_buf[c], 512 * sizeof(float));
            }
            vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, 8, C);
            cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(coeffs, 8, C);
            const float *ri[4] = {ro[0], ro[1], ro[2], ro[3]};
            float *rp[4] = {ro[0], ro[1], ro[2], ro[3]};
            const float *ci[4] = {co[0], co[1], co[2], co[3]};
            float *cp[4] = {co[0], co[1], co[2], co[3]};
            vDSP_biquadm(vs, ri, 1, rp, 1, 512);
            cr_vDSP_biquadm(cs, ci, 1, cp, 1, 512);
            int d = compare_planar(rp, cp, C, 512);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "in-place C=%zu S=8", C);
            record_result(lbl, d);
            sub_run++; if (d == 0) sub_pass++;
            vDSP_biquadm_DestroySetup(vs);
            cr_vDSP_biquadm_DestroySetup(cs);
        }

        /* Swapped alias Y[0]=X[1], Y[1]=X[0] */
        {
            fill_coeffs(coeffs, 4, 2, 777);
            float ra[2][256], ca[2][256];
            memcpy(ra[0], real_buf[0], 256 * sizeof(float));
            memcpy(ra[1], real_buf[1], 256 * sizeof(float));
            memcpy(ca[0], real_buf[0], 256 * sizeof(float));
            memcpy(ca[1], real_buf[1], 256 * sizeof(float));
            vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(coeffs, 4, 2);
            cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(coeffs, 4, 2);
            const float *ri[2] = {ra[0], ra[1]}; float *rp[2] = {ra[1], ra[0]};
            const float *ci[2] = {ca[0], ca[1]}; float *cp[2] = {ca[1], ca[0]};
            vDSP_biquadm(vs, ri, 1, rp, 1, 256);
            cr_vDSP_biquadm(cs, ci, 1, cp, 1, 256);
            int d = (memcmp(ra, ca, sizeof(ra)) == 0) ? 0 : 1;
            record_result("swapped_alias C=2", d);
            sub_run++; if (d == 0) sub_pass++;
            vDSP_biquadm_DestroySetup(vs);
            cr_vDSP_biquadm_DestroySetup(cs);
        }

        /* ResetState & CopyState */
        {
            fill_coeffs(coeffs, 4, 4, 888);
            vDSP_biquadm_Setup vs1 = vDSP_biquadm_CreateSetup(coeffs, 4, 4);
            vDSP_biquadm_Setup vs2 = vDSP_biquadm_CreateSetup(coeffs, 4, 4);
            cr_vDSP_biquadm_Setup cs1 = cr_vDSP_biquadm_CreateSetup(coeffs, 4, 4);
            cr_vDSP_biquadm_Setup cs2 = cr_vDSP_biquadm_CreateSetup(coeffs, 4, 4);
            float ro[4][256], co[4][256];
            const float *i0[4] = {real_buf[0], real_buf[1], real_buf[2], real_buf[3]};
            const float *i1[4] = {real_buf[0]+128, real_buf[1]+128, real_buf[2]+128, real_buf[3]+128};
            float *rp[4] = {ro[0], ro[1], ro[2], ro[3]};
            float *cp[4] = {co[0], co[1], co[2], co[3]};
            vDSP_biquadm(vs1, i0, 1, rp, 1, 128);
            cr_vDSP_biquadm(cs1, i0, 1, cp, 1, 128);
            vDSP_biquadm_CopyState(vs2, vs1);
            cr_vDSP_biquadm_CopyState(cs2, cs1);
            vDSP_biquadm(vs2, i1, 1, rp, 1, 128);
            cr_vDSP_biquadm(cs2, i1, 1, cp, 1, 128);
            int d1 = compare_planar(rp, cp, 4, 128);
            record_result("CopyState C=4 S=4", d1);
            sub_run++; if (d1 == 0) sub_pass++;

            vDSP_biquadm_ResetState(vs2);
            cr_vDSP_biquadm_ResetState(cs2);
            vDSP_biquadm(vs2, i0, 1, rp, 1, 128);
            cr_vDSP_biquadm(cs2, i0, 1, cp, 1, 128);
            int d2 = compare_planar(rp, cp, 4, 128);
            record_result("ResetState C=4 S=4", d2);
            sub_run++; if (d2 == 0) sub_pass++;

            vDSP_biquadm_DestroySetup(vs1); vDSP_biquadm_DestroySetup(vs2);
            cr_vDSP_biquadm_DestroySetup(cs1); cr_vDSP_biquadm_DestroySetup(cs2);
        }
        printf("    %d / %d PASS (0 ULP)\n", sub_pass, sub_run);
    }

    /* 6. Dynamic SetCoefficientsDouble/Single, SetTargetsDouble/Single, SetActiveFilters */
    printf("\n[6] SetCoefficients, SetTargets, SetActiveFilters...\n");
    {
        int sub_run = 0, sub_pass = 0;
        double cA[4 * 4 * 5], cB[4 * 4 * 5];
        float cBf[4 * 4 * 5];
        fill_coeffs(cA, 4, 4, 101);
        fill_coeffs(cB, 4, 4, 202);
        for (int i = 0; i < 4 * 4 * 5; i++) cBf[i] = (float)cB[i];

        /* 6a. Mid-stream SetCoefficientsDouble & Single across C=1..4 */
        const size_t n1s[] = {1, 3, 4, 8, 13};
        const size_t bs2s[] = {1, 3, 4, 8};
        for (size_t C = 1; C <= 4; C++) {
            for (int use_f32 = 0; use_f32 <= 1; use_f32++) {
                for (int i1 = 0; i1 < 5; i1++) {
                    for (int i2 = 0; i2 < 4; i2++) {
                        size_t n1 = n1s[i1], bs2 = bs2s[i2];
                        vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(cA, 2, C);
                        cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(cA, 2, C);
                        float ro[4][256], co[4][256];
                        const float *ins[4]; float *rp[4], *cp[4];
                        for (size_t c = 0; c < C; c++) { ins[c]=real_buf[c]; rp[c]=ro[c]; cp[c]=co[c]; }
                        vDSP_biquadm(vs, ins, 1, rp, 1, n1);
                        cr_vDSP_biquadm(cs, ins, 1, cp, 1, n1);
                        if (use_f32) {
                            vDSP_biquadm_SetCoefficientsSingle(vs, cBf, 0, 0, 2, C);
                            cr_vDSP_biquadm_SetCoefficientsSingle(cs, cBf, 0, 0, 2, C);
                        } else {
                            vDSP_biquadm_SetCoefficientsDouble(vs, cB, 0, 0, 2, C);
                            cr_vDSP_biquadm_SetCoefficientsDouble(cs, cB, 0, 0, 2, C);
                        }
                        for (size_t off = n1; off < 256; off += bs2) {
                            size_t m = (off + bs2 <= 256) ? bs2 : (256 - off);
                            for (size_t c = 0; c < C; c++) {
                                ins[c] = real_buf[c] + off;
                                rp[c] = ro[c] + off;
                                cp[c] = co[c] + off;
                            }
                            vDSP_biquadm(vs, ins, 1, rp, 1, m);
                            cr_vDSP_biquadm(cs, ins, 1, cp, 1, m);
                        }
                        for (size_t c = 0; c < C; c++) { rp[c]=ro[c]; cp[c]=co[c]; }
                        int d = compare_planar(rp, cp, C, 256);
                        char lbl[96];
                        snprintf(lbl, sizeof(lbl), "SetCoeff%s C=%zu n1=%zu bs2=%zu",
                                 use_f32 ? "Single" : "Double", C, n1, bs2);
                        record_result(lbl, d);
                        sub_run++; if (d == 0) sub_pass++;
                        vDSP_biquadm_DestroySetup(vs);
                        cr_vDSP_biquadm_DestroySetup(cs);
                    }
                }
            }
        }

        /* 6b. SetTargetsDouble & Single (full and partial sub-grid) */
        for (size_t C = 1; C <= 4; C++) {
            for (int use_f32 = 0; use_f32 <= 1; use_f32++) {
                vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(cA, 2, C);
                cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(cA, 2, C);
                if (use_f32) {
                    vDSP_biquadm_SetTargetsSingle(vs, cBf, 0.8f, 0.005f, 0, 0, 1, 1);
                    cr_vDSP_biquadm_SetTargetsSingle(cs, cBf, 0.8f, 0.005f, 0, 0, 1, 1);
                } else {
                    vDSP_biquadm_SetTargetsDouble(vs, cB, 0.8f, 0.005f, 0, 0, 2, C);
                    cr_vDSP_biquadm_SetTargetsDouble(cs, cB, 0.8f, 0.005f, 0, 0, 2, C);
                }
                float ro[4][256], co[4][256];
                const float *ins[4]; float *rp[4], *cp[4];
                for (size_t c = 0; c < C; c++) { ins[c]=real_buf[c]; rp[c]=ro[c]; cp[c]=co[c]; }
                vDSP_biquadm(vs, ins, 1, rp, 1, 256);
                cr_vDSP_biquadm(cs, ins, 1, cp, 1, 256);
                int d = compare_planar(rp, cp, C, 256);
                char lbl[80];
                snprintf(lbl, sizeof(lbl), "SetTargets%s C=%zu", use_f32 ? "Single" : "Double", C);
                record_result(lbl, d);
                sub_run++; if (d == 0) sub_pass++;
                vDSP_biquadm_DestroySetup(vs);
                cr_vDSP_biquadm_DestroySetup(cs);
            }
        }

        /* 6c. SetActiveFilters (partial, toggle off->on, all-false) */
        const bool masks[4][4] = {
            {true, false, true, false},
            {false, true, false, true},
            {true, true, true, true},
            {false, false, false, false}
        };
        for (size_t C = 1; C <= 4; C++) {
            vDSP_biquadm_Setup vs = vDSP_biquadm_CreateSetup(cA, 4, C);
            cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(cA, 4, C);
            float ro[4][256], co[4][256];
            for (int mi = 0; mi < 4; mi++) {
                vDSP_biquadm_SetActiveFilters(vs, masks[mi]);
                cr_vDSP_biquadm_SetActiveFilters(cs, masks[mi]);
                const float *ins[4]; float *rp[4], *cp[4];
                for (size_t c = 0; c < C; c++) {
                    ins[c] = real_buf[c] + mi * 64;
                    rp[c] = ro[c] + mi * 64;
                    cp[c] = co[c] + mi * 64;
                }
                vDSP_biquadm(vs, ins, 1, rp, 1, 64);
                cr_vDSP_biquadm(cs, ins, 1, cp, 1, 64);
            }
            float *rp[4], *cp[4];
            for (size_t c = 0; c < C; c++) { rp[c]=ro[c]; cp[c]=co[c]; }
            int d = compare_planar(rp, cp, C, 256);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "SetActiveFilters_seq C=%zu S=4", C);
            record_result(lbl, d);
            sub_run++; if (d == 0) sub_pass++;
            vDSP_biquadm_DestroySetup(vs);
            cr_vDSP_biquadm_DestroySetup(cs);
        }
        printf("    %d / %d PASS (0 ULP)\n", sub_pass, sub_run);
    }

    /* 7. Edge cases: subnormals, -0.0f, +0.0f, N=0 */
    printf("\n[7] Edge cases (subnormals, -0.0f, +0.0f, N=0)...\n");
    {
        float special[32] = {
            0.0f, -0.0f, 1e-40f, -1e-40f, 1e-38f, -1e-38f, 1e-44f, -1e-44f,
            0.0f, -0.0f, 1e-30f, -1e-30f, 1e-20f, -1e-20f, 0.0f, 0.0f,
            -0.0f, 1e-42f, -1e-42f, 0.0f, 1e-39f, -1e-39f, 0.0f, -0.0f,
            1e-45f, -1e-45f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        };
        double c_sub[4 * 5];
        for (int c = 0; c < 4; c++) {
            c_sub[c*5+0] = 0.5; c_sub[c*5+1] = 0.0; c_sub[c*5+2] = 0.0;
            c_sub[c*5+3] = -0.5; c_sub[c*5+4] = 0.0;
        }
        int sub_run = 0, sub_pass = 0;
        const size_t bss[] = {1, 4, 8, 32};
        for (size_t C = 1; C <= 4; C++) {
            for (int bi = 0; bi < 4; bi++) {
                float *ptrs[4] = {special, special, special, special};
                int d = run_and_compare_planar(c_sub, 1, C, ptrs, 32, bss[bi]);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "subnormal C=%zu bs=%zu", C, bss[bi]);
                record_result(lbl, d);
                sub_run++; if (d == 0) sub_pass++;
            }
        }
        /* N=0 no-op */
        cr_vDSP_biquadm_Setup cs = cr_vDSP_biquadm_CreateSetup(c_sub, 1, 2);
        const float *ins[2] = {special, special};
        float out0[2] = {1.234f, 5.678f};
        float *outs[2] = {&out0[0], &out0[1]};
        cr_vDSP_biquadm(cs, ins, 1, outs, 1, 0);
        int d0 = (f2u(out0[0]) == f2u(1.234f) && f2u(out0[1]) == f2u(5.678f)) ? 0 : 1;
        record_result("N=0 no-op", d0);
        sub_run++; if (d0 == 0) sub_pass++;
        cr_vDSP_biquadm_DestroySetup(cs);
        printf("    %d / %d PASS (0 ULP)\n", sub_pass, sub_run);
    }

    free(sys_L); free(sys_R); free(comp_L); free(comp_R);

    printf("\n========================================\n");
    printf("TOTAL: %d / %d PASS (%d FAIL)\n", g_tests_pass, g_tests_run, g_tests_fail);
    printf("========================================\n");
    return (g_tests_fail == 0) ? 0 : 1;
}
