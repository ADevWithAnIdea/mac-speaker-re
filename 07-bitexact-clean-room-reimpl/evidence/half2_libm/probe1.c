#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static double ulp_err_f(float got, double ref) {
    if (isnan(got) || isinf(got)) return 0.0;
    double dref = ref;
    float r = (float)dref;
    if (got == r && dref == (double)got) return 0.0;
    uint32_t ur = f2u(r);
    int exp_bits = (int)((ur >> 23) & 0xff);
    double ulp;
    if (exp_bits == 0) {
        ulp = ldexp(1.0, -149);
    } else {
        ulp = ldexp(1.0, exp_bits - 127 - 23);
    }
    return ((double)got - dref) / ulp;
}

static void probe_expf_basic(void) {
    printf("=== EXPF SPECTROSCOPY ===\n");
    // Check exhaustive over [-105, 90]
    // Positive: 0x00000000 to 0x42b40000 (90.0f)
    // Negative: 0x80000000 to 0xc2d20000 (-105.0f)
    uint64_t total = 0, diffs = 0, diff_gt1 = 0;
    double max_ulp = 0.0;
    float max_ulp_x = 0.0f;
    uint32_t first_underflow_zero = 0, last_nonzero_neg = 0;
    uint32_t first_overflow_inf = 0, last_finite_pos = 0;

    // Scan positive [0, 90]
    for (uint32_t u = 0x30000000u; u <= 0x42b40000u; u++) {
        float x = u2f(u);
        float y = expf(x);
        double ref = exp((double)x);
        float rf = (float)ref;
        total++;
        if (f2u(y) != f2u(rf)) {
            diffs++;
            int32_t du = (int32_t)f2u(y) - (int32_t)f2u(rf);
            if (du < -1 || du > 1) diff_gt1++;
            double e = fabs(ulp_err_f(y, ref));
            if (e > max_ulp) { max_ulp = e; max_ulp_x = x; }
        }
        if (isinf(y) && first_overflow_inf == 0) first_overflow_inf = u;
        if (isfinite(y)) last_finite_pos = u;
    }
    // Scan negative [-105, -2^-31]
    for (uint32_t u = 0xb0000000u; u <= 0xc2d20000u; u++) {
        float x = u2f(u);
        float y = expf(x);
        double ref = exp((double)x);
        float rf = (float)ref;
        total++;
        if (f2u(y) != f2u(rf)) {
            diffs++;
            int32_t du = (int32_t)f2u(y) - (int32_t)f2u(rf);
            if (du < -1 || du > 1) diff_gt1++;
            double e = fabs(ulp_err_f(y, ref));
            if (e > max_ulp) { max_ulp = e; max_ulp_x = x; }
        }
        if (y == 0.0f && first_underflow_zero == 0) first_underflow_zero = u;
        if (y != 0.0f) last_nonzero_neg = u;
    }
    printf("expf scan: total=%llu diffs=%llu (%.4f%%) diff_gt1=%llu max_ulp=%.6f at x=%.9g (0x%08x)\n",
           total, diffs, 100.0 * diffs / total, diff_gt1, max_ulp, max_ulp_x, f2u(max_ulp_x));
    printf("  last_finite_pos=0x%08x (%.9g) -> expf=%.9g (0x%08x)\n",
           last_finite_pos, u2f(last_finite_pos), expf(u2f(last_finite_pos)), f2u(expf(u2f(last_finite_pos))));
    printf("  first_overflow_inf=0x%08x (%.9g) -> expf=%.9g (0x%08x)\n",
           first_overflow_inf, u2f(first_overflow_inf), expf(u2f(first_overflow_inf)), f2u(expf(u2f(first_overflow_inf))));
    printf("  last_nonzero_neg=0x%08x (%.9g) -> expf=%.9g (0x%08x)\n",
           last_nonzero_neg, u2f(last_nonzero_neg), expf(u2f(last_nonzero_neg)), f2u(expf(u2f(last_nonzero_neg))));
    printf("  first_underflow_zero=0x%08x (%.9g) -> expf=%.9g (0x%08x)\n",
           first_underflow_zero, u2f(first_underflow_zero), expf(u2f(first_underflow_zero)), f2u(expf(u2f(first_underflow_zero))));

    // Detailed bin histogram across [0, ln(2)] with 256 bins
    const double LN2 = 0.693147180559945309417232121458176568;
    const int NBINS = 128;
    double max_pos_err[128] = {0}, max_neg_err[128] = {0};
    double sum_err[128] = {0};
    uint64_t cnt[128] = {0}, diff_bin[128] = {0};

    // Sample uniformly in x in [0, LN2] using float32 values in [0.0001, LN2]
    uint32_t u_start = f2u(1e-4f);
    uint32_t u_end = f2u((float)LN2);
    for (uint32_t u = u_start; u <= u_end; u++) {
        float x = u2f(u);
        double frac = (double)x / LN2;
        int b = (int)(frac * NBINS);
        if (b < 0) b = 0;
        if (b >= NBINS) b = NBINS - 1;
        float y = expf(x);
        double ref = exp((double)x);
        double e = ulp_err_f(y, ref);
        cnt[b]++;
        sum_err[b] += e;
        if (e > max_pos_err[b]) max_pos_err[b] = e;
        if (e < max_neg_err[b]) max_neg_err[b] = e;
        if (f2u(y) != f2u((float)ref)) diff_bin[b]++;
    }
    printf("expf [0, ln2] in 128 bins (showing diff_rate%% and max_pos/max_neg ULP):\n");
    for (int b = 0; b < NBINS; b++) {
        if (cnt[b] > 0) {
            printf("  bin %3d [%6.4f,%6.4f]: cnt=%7llu diffs=%5llu (%5.2f%%) mean=%+7.4f min=%+7.4f max=%+7.4f\n",
                   b, (double)b/NBINS, (double)(b+1)/NBINS, cnt[b], diff_bin[b],
                   100.0 * diff_bin[b] / cnt[b], sum_err[b] / cnt[b], max_neg_err[b], max_pos_err[b]);
        }
    }
}

static void probe_tanhf_basic(void) {
    printf("\n=== TANHF SPECTROSCOPY ===\n");
    // Check odd symmetry on sample
    uint64_t asym = 0;
    for (uint32_t u = 0x00000000u; u <= 0x41200000u; u += 17) {
        float x = u2f(u);
        if (f2u(tanhf(-x)) != (f2u(tanhf(x)) ^ 0x80000000u)) {
            if (asym < 5) printf("  ASYM at x=0x%08x: +y=0x%08x -y=0x%08x\n", u, f2u(tanhf(x)), f2u(tanhf(-x)));
            asym++;
        }
    }
    printf("tanhf odd symmetry violations (stride 17): %llu\n", asym);

    // Find saturation threshold where tanhf(x) == 1.0f
    uint32_t first_one = 0;
    for (uint32_t u = 0x41000000u; u <= 0x41400000u; u++) {
        if (tanhf(u2f(u)) == 1.0f) { first_one = u; break; }
    }
    printf("tanhf first == 1.0f: 0x%08x (%.9g), prev=0x%08x -> %.9g (0x%08x)\n",
           first_one, u2f(first_one), first_one - 1, tanhf(u2f(first_one - 1)), f2u(tanhf(u2f(first_one - 1))));

    // Find smallest x where tanhf(x) != x
    uint32_t first_neq_x = 0;
    for (uint32_t u = 0x38000000u; u <= 0x3c000000u; u++) {
        float x = u2f(u);
        if (f2u(tanhf(x)) != u) { first_neq_x = u; break; }
    }
    printf("tanhf first != x: 0x%08x (%.9g) -> %.9g (0x%08x)\n",
           first_neq_x, u2f(first_neq_x), tanhf(u2f(first_neq_x)), f2u(tanhf(u2f(first_neq_x))));

    // Scan [2^-12, 10.0] completely!
    uint64_t total = 0, diffs = 0, diff_gt1 = 0;
    double max_ulp = 0.0;
    float max_ulp_x = 0.0f;
    for (uint32_t u = 0x39800000u; u <= first_one + 1000; u++) {
        float x = u2f(u);
        float y = tanhf(x);
        double ref = tanh((double)x);
        float rf = (float)ref;
        total++;
        if (f2u(y) != f2u(rf)) {
            diffs++;
            int32_t du = (int32_t)f2u(y) - (int32_t)f2u(rf);
            if (du < -1 || du > 1) diff_gt1++;
            double e = fabs(ulp_err_f(y, ref));
            if (e > max_ulp) { max_ulp = e; max_ulp_x = x; }
        }
    }
    printf("tanhf [2^-12, sat] scan: total=%llu diffs=%llu (%.4f%%) diff_gt1=%llu max_ulp=%.6f at x=%.9g (0x%08x)\n",
           total, diffs, 100.0 * diffs / total, diff_gt1, max_ulp, max_ulp_x, f2u(max_ulp_x));

    // Bin by exponent / interval across [0.001, 10.0] to find breakpoints!
    printf("tanhf error profile by interval:\n");
    double edges[] = {
        0.0001, 0.001, 0.004, 0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5,
        0.5493, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.05
    };
    int nedges = (int)(sizeof(edges)/sizeof(edges[0]));
    for (int i = 0; i < nedges - 1; i++) {
        uint32_t ua = f2u((float)edges[i]);
        uint32_t ub = f2u((float)edges[i+1]);
        uint64_t c = 0, d = 0;
        double mx = 0.0, mn = 0.0, sm = 0.0;
        for (uint32_t u = ua; u < ub; u++) {
            float x = u2f(u);
            float y = tanhf(x);
            double ref = tanh((double)x);
            double e = ulp_err_f(y, ref);
            c++;
            sm += e;
            if (e > mx) mx = e;
            if (e < mn) mn = e;
            if (f2u(y) != f2u((float)ref)) d++;
        }
        printf("  [%7.4f, %7.4f]: cnt=%8llu diffs=%6llu (%6.3f%%) mean=%+7.4f min=%+7.4f max=%+7.4f\n",
               edges[i], edges[i+1], c, d, 100.0 * d / (c ? c : 1), sm / (c ? c : 1), mn, mx);
    }
}

typedef struct {
    uint32_t start;
    uint32_t end;
    uint64_t diffs;
    uint64_t diff_gt1;
    double max_ulp;
    uint32_t max_ulp_u;
    uint32_t sample_diffs[10];
    int n_samples;
} Log10Task;

static void *log10_worker(void *arg) {
    Log10Task *t = (Log10Task *)arg;
    uint64_t diffs = 0, diff_gt1 = 0;
    double max_ulp = 0.0;
    uint32_t max_u = 0;
    int ns = 0;
    for (uint32_t u = t->start; u < t->end; u++) {
        float x = u2f(u);
        float y = log10f(x);
        double ref = log10((double)x);
        float rf = (float)ref;
        if (f2u(y) != f2u(rf)) {
            diffs++;
            int32_t du = (int32_t)f2u(y) - (int32_t)f2u(rf);
            if (du < -1 || du > 1) diff_gt1++;
            double e = fabs(ulp_err_f(y, ref));
            if (e > max_ulp) { max_ulp = e; max_u = u; }
            if (ns < 10) t->sample_diffs[ns++] = u;
        }
    }
    t->diffs = diffs;
    t->diff_gt1 = diff_gt1;
    t->max_ulp = max_ulp;
    t->max_ulp_u = max_u;
    t->n_samples = ns;
    return NULL;
}

static void probe_log10f_exhaustive(void) {
    printf("\n=== LOG10F EXHAUSTIVE POSITIVE FLOAT32 ===\n");
    const int NTHREADS = 8;
    pthread_t th[NTHREADS];
    Log10Task tasks[NTHREADS];
    uint32_t u_begin = 0x00000001u;
    uint32_t u_end = 0x7f800000u;
    uint32_t span = (u_end - u_begin) / NTHREADS;
    for (int i = 0; i < NTHREADS; i++) {
        tasks[i].start = u_begin + i * span;
        tasks[i].end = (i == NTHREADS - 1) ? u_end : (u_begin + (i + 1) * span);
        pthread_create(&th[i], NULL, log10_worker, &tasks[i]);
    }
    uint64_t total_diffs = 0, total_gt1 = 0;
    double max_ulp = 0.0;
    uint32_t max_u = 0;
    for (int i = 0; i < NTHREADS; i++) {
        pthread_join(th[i], NULL);
        total_diffs += tasks[i].diffs;
        total_gt1 += tasks[i].diff_gt1;
        if (tasks[i].max_ulp > max_ulp) {
            max_ulp = tasks[i].max_ulp;
            max_u = tasks[i].max_ulp_u;
        }
    }
    printf("log10f EXHAUSTIVE [0x00000001, 0x7f7fffff] (2,139,095,039 values):\n");
    printf("  diffs vs (float)log10((double)x) = %llu (diff_gt1=%llu) max_ulp=%.6f at 0x%08x (%.9g)\n",
           total_diffs, total_gt1, max_ulp, max_u, u2f(max_u));
    int shown = 0;
    for (int i = 0; i < NTHREADS && shown < 20; i++) {
        for (int j = 0; j < tasks[i].n_samples && shown < 20; j++) {
            uint32_t u = tasks[i].sample_diffs[j];
            float x = u2f(u);
            float y = log10f(x);
            double ref = log10((double)x);
            printf("  diff x=0x%08x (%.9g): log10f=0x%08x (%.9g) ref=0x%08x (%.17g) ulp_err=%+.6f\n",
                   u, x, f2u(y), y, f2u((float)ref), ref, ulp_err_f(y, ref));
            shown++;
        }
    }
}

static void probe_others_quick(void) {
    printf("\n=== OTHER LIBM QUICK CHECK (1M samples) ===\n");
    uint64_t d_log = 0, d_sin = 0, d_cos = 0;
    double m_log = 0, m_sin = 0, m_cos = 0;
    for (uint32_t i = 0; i < 1000000; i++) {
        // logf on [0.001, 1000]
        uint32_t ul = 0x3a83126fu + i * 160;
        float xl = u2f(ul);
        float yl = logf(xl);
        double rl = log((double)xl);
        if (f2u(yl) != f2u((float)rl)) {
            d_log++;
            double e = fabs(ulp_err_f(yl, rl));
            if (e > m_log) m_log = e;
        }
        // sinf, cosf on [0, 2*pi]
        uint32_t ut = 0x38000000u + i * 140;
        float xt = u2f(ut);
        float ys = sinf(xt), yc = cosf(xt);
        double rs = sin((double)xt), rc = cos((double)xt);
        if (f2u(ys) != f2u((float)rs)) {
            d_sin++;
            double e = fabs(ulp_err_f(ys, rs));
            if (e > m_sin) m_sin = e;
        }
        if (f2u(yc) != f2u((float)rc)) {
            d_cos++;
            double e = fabs(ulp_err_f(yc, rc));
            if (e > m_cos) m_cos = e;
        }
    }
    printf("  logf: %llu/1M diffs (max_ulp=%.6f)\n", d_log, m_log);
    printf("  sinf: %llu/1M diffs (max_ulp=%.6f)\n", d_sin, m_sin);
    printf("  cosf: %llu/1M diffs (max_ulp=%.6f)\n", d_cos, m_cos);
}

int main(void) {
    probe_expf_basic();
    probe_tanhf_basic();
    probe_log10f_exhaustive();
    probe_others_quick();
    return 0;
}
