
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

typedef struct {
    const float *x;         // input vector (N_full)
    const double *xd;       // double(x)
    const double *e_tgt;    // zero-mean unit-norm target error (N_fast, and N_full)
    const double *e_full;   // zero-mean unit-norm target error (N_full)
    int N_fast;
    int N_full;
    uint32_t m_start;
    uint32_t m_end;
    double best_corr;
    uint32_t best_m;
    double top_corr[8];
    uint32_t top_m[8];
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    const float *x = j->x;
    const double *xd = j->xd;
    const double *ef = j->e_tgt;
    const double *eall = j->e_full;
    const int Nf = j->N_fast;
    const int Nall = j->N_full;

    for (int t = 0; t < 8; t++) { j->top_corr[t] = -2.0; j->top_m[t] = 0; }

    const uint32_t base = 0x3f800000u;
    for (uint32_t m = j->m_start; m < j->m_end; m++) {
        float c = u2f(base | m);
        double cd = (double)c;
        double inv_cd = 1.0 / cd;
        // Fast dot on Nf samples: e1[i] = ((float)(x[i] * c) / (xd[i] * cd) - 1.0)
        // Since ef is zero-mean and sum(ef^2)=1, corr ~ dot(e1, ef) / sqrt(sum(e1^2))
        double dot = 0.0, s2 = 0.0;
        for (int i = 0; i < Nf; i++) {
            float z = x[i] * c;
            double e = ((double)z * inv_cd * xd[i]) - 1.0;
            dot += e * ef[i];
            s2 += e * e;
        }
        double corr_f = (s2 > 0.0) ? (dot / sqrt(s2)) : 0.0;
        if (corr_f > 0.22 || corr_f < -0.22) {
            // Re-evaluate on ALL Nall samples!
            double d2 = 0.0, ss = 0.0, sm = 0.0;
            for (int i = 0; i < Nall; i++) {
                float z = x[i] * c;
                double e = ((double)z * inv_cd * xd[i]) - 1.0;
                sm += e;
                d2 += e * eall[i];
                ss += e * e;
            }
            double var = ss - (sm * sm) / (double)Nall;
            double corr_all = (var > 0.0) ? (d2 / sqrt(var)) : 0.0;
            // Insert into top 8 by |corr_all| (actually positive corr_all!)
            if (corr_all > j->top_corr[7]) {
                int pos = 7;
                while (pos > 0 && corr_all > j->top_corr[pos - 1]) {
                    j->top_corr[pos] = j->top_corr[pos - 1];
                    j->top_m[pos] = j->top_m[pos - 1];
                    pos--;
                }
                j->top_corr[pos] = corr_all;
                j->top_m[pos] = base | m;
            }
        }
    }
    j->best_corr = j->top_corr[0];
    j->best_m = j->top_m[0];
    return NULL;
}

void scan_all_mantissas(
    const float *x, const double *e_tgt_fast, const double *e_tgt_full,
    int N_fast, int N_full, int n_threads,
    uint32_t *out_m, double *out_corr
) {
    double *xd = (double *)malloc((size_t)N_full * sizeof(double));
    for (int i = 0; i < N_full; i++) xd[i] = 1.0 / (double)x[i];

    pthread_t th[32];
    Job jobs[32];
    if (n_threads > 32) n_threads = 32;
    uint32_t total = (1u << 23);
    for (int t = 0; t < n_threads; t++) {
        jobs[t].x = x;
        jobs[t].xd = xd;
        jobs[t].e_tgt = e_tgt_fast;
        jobs[t].e_full = e_tgt_full;
        jobs[t].N_fast = N_fast;
        jobs[t].N_full = N_full;
        jobs[t].m_start = (uint32_t)(((uint64_t)total * (uint64_t)t) / (uint64_t)n_threads);
        jobs[t].m_end   = (uint32_t)(((uint64_t)total * (uint64_t)(t + 1)) / (uint64_t)n_threads);
        pthread_create(&th[t], NULL, worker, &jobs[t]);
    }
    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);

    // Collect top 8 overall
    double bc[8]; uint32_t bm[8];
    for (int k = 0; k < 8; k++) { bc[k] = -2.0; bm[k] = 0; }
    for (int t = 0; t < n_threads; t++) {
        for (int k = 0; k < 8; k++) {
            double c = jobs[t].top_corr[k];
            uint32_t m = jobs[t].top_m[k];
            if (c > bc[7]) {
                int pos = 7;
                while (pos > 0 && c > bc[pos - 1]) {
                    bc[pos] = bc[pos - 1]; bm[pos] = bm[pos - 1]; pos--;
                }
                bc[pos] = c; bm[pos] = m;
            }
        }
    }
    for (int k = 0; k < 8; k++) { out_m[k] = bm[k]; out_corr[k] = bc[k]; }
    free(xd);
}
