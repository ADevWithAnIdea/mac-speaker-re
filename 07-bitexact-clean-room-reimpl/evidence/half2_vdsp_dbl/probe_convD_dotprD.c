#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t dbits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

// Helper: probe FMA DAG for a dot-product-like black box over P taps.
// Returns 1 iff tap j is FMA'd onto an accumulator that already contains tap i!
typedef double (*eval_fn)(const double *a, const double *f, int P, void *ctx);

static int probe_fma(eval_fn fn, void *ctx, int P, int i, int j) {
    double fa = 1.0 + ldexp(1.0, -27);
    double fb = 1.0 + ldexp(1.0, -26);
    double tiny = ldexp(1.0, -55);
    uint64_t ref_fma = dbits(fma(fa, fb, tiny));
    double A[128] = {0}, F[128] = {0};
    A[i] = 1.0; F[i] = tiny;
    A[j] = fa;  F[j] = fb;
    double y = fn(A, F, P, ctx);
    return dbits(y) == ref_fma;
}

// 3-term cancellation: returns 1 iff (i, j) cancel BEFORE k enters!
static int probe_cancel(eval_fn fn, void *ctx, int P, int i, int j, int k) {
    double L = ldexp(1.0, 60);
    double A[128] = {0}, F[128] = {0};
    A[i] =  L;  F[i] = 1.0;
    A[j] = -L;  F[j] = 1.0;
    A[k] = 1.0; F[k] = 1.0;
    double y = fn(A, F, P, ctx);
    return y == 1.0;
}

static void dump_dag(const char *label, eval_fn fn, void *ctx, int P) {
    printf("=== %s (P=%d) ===\n", label, P);
    // For each j, find all i such that i -> j via FMA
    // Group into chains (minimal i->j edges)
    int adj[64][64] = {{0}};
    for (int i = 0; i < P; i++)
        for (int j = 0; j < P; j++)
            if (i != j) adj[i][j] = probe_fma(fn, ctx, P, i, j);

    // Find roots (no incoming FMA edges) and print chains
    printf("  FMA edges (transitive): ");
    for (int j = 0; j < P; j++) {
        int cnt = 0;
        for (int i = 0; i < P; i++) if (adj[i][j]) cnt++;
        if (cnt > 0) {
            printf("[");
            int first = 1;
            for (int i = 0; i < P; i++) if (adj[i][j]) { printf("%s%d", first?"":",", i); first=0; }
            printf("->%d] ", j);
        }
    }
    printf("\n");

    // Find roots (elements with NO outgoing? No, roots have NO incoming FMA, i.e., lane starts!)
    int roots[64], nroots = 0;
    for (int j = 0; j < P; j++) {
        int in = 0;
        for (int i = 0; i < P; i++) if (adj[i][j]) in++;
        if (in == 0) roots[nroots++] = j;
    }
    printf("  Roots (no incoming FMA, count=%d):", nroots);
    for (int r = 0; r < nroots; r++) printf(" %d", roots[r]);
    printf("\n");

    // If nroots <= 10, probe cancellation tree among roots!
    if (nroots >= 3 && nroots <= 10) {
        printf("  Root cancellation pairs (a,b) before c:\n");
        for (int a = 0; a < nroots; a++) {
            for (int b = a + 1; b < nroots; b++) {
                int printed = 0;
                for (int c = 0; c < nroots; c++) {
                    if (c == a || c == b) continue;
                    if (probe_cancel(fn, ctx, P, roots[a], roots[b], roots[c])) {
                        if (!printed) { printf("    (%d,%d) before:", roots[a], roots[b]); printed = 1; }
                        printf(" %d", roots[c]);
                    }
                }
                if (printed) printf("\n");
            }
        }
    }
}

typedef struct { int IA, IB; } DotCtx;
static double eval_dotprD(const double *a, const double *f, int P, void *ctx) {
    DotCtx *dc = (DotCtx *)ctx;
    double Ab[512] = {0}, Fb[512] = {0};
    double *Ap = (dc->IA > 0) ? Ab : (Ab + 400);
    double *Fp = (dc->IB > 0) ? Fb : (Fb + 400);
    for (int i = 0; i < P; i++) {
        Ap[(ptrdiff_t)i * dc->IA] = a[i];
        Fp[(ptrdiff_t)i * dc->IB] = f[i];
    }
    double out = 0.0;
    vDSP_dotprD(Ap, dc->IA, Fp, dc->IB, &out, (vDSP_Length)P);
    return out;
}

typedef struct { int N, lane; } ConvCtx;
static double eval_convD(const double *a, const double *f, int P, void *ctx) {
    ConvCtx *cc = (ConvCtx *)ctx;
    double Ab[256] = {0}, C[64] = {0};
    for (int i = 0; i < P; i++) Ab[cc->lane + i] = a[i];
    vDSP_convD(Ab, 1, f, 1, C, 1, (vDSP_Length)cc->N, (vDSP_Length)P);
    return C[cc->lane];
}

int main(void) {
    // 1. Probe vDSP_dotprD (1,1) for P = 1..20, 24, 32, 33
    printf("================ vDSP_dotprD(1, 1) ================\n");
    DotCtx dc11 = {1, 1};
    int dotPs[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 18, 20, 24, 32};
    for (int i = 0; i < (int)(sizeof(dotPs)/sizeof(dotPs[0])); i++) {
        dump_dag("dotprD(1,1)", eval_dotprD, &dc11, dotPs[i]);
    }

    // Check dotprD (-1,-1), (1,-1), (-1,1), (2,1), (2,2) at P=17
    DotCtx dcm = {-1, -1}, dco1 = {1, -1}, dco2 = {-1, 1}, dc21 = {2, 1}, dc22 = {2, 2};
    dump_dag("dotprD(-1,-1)", eval_dotprD, &dcm, 17);
    dump_dag("dotprD(1,-1)", eval_dotprD, &dco1, 17);
    dump_dag("dotprD(-1,1)", eval_dotprD, &dco2, 17);
    dump_dag("dotprD(2,1)", eval_dotprD, &dc21, 10);
    dump_dag("dotprD(2,2)", eval_dotprD, &dc22, 10);

    // 2. Probe convD block1 (N=1), block2 (N=2), block8 (N=8) for P = 2..18
    printf("\n================ convD block1 (N=1) ================\n");
    ConvCtx cc1 = {1, 0};
    int convPs[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17};
    for (int i = 0; i < (int)(sizeof(convPs)/sizeof(convPs[0])); i++) {
        dump_dag("convD_blk1", eval_convD, &cc1, convPs[i]);
    }

    printf("\n================ convD block2 (N=2) ================\n");
    ConvCtx cc2 = {2, 0};
    for (int i = 0; i < (int)(sizeof(convPs)/sizeof(convPs[0])); i++) {
        dump_dag("convD_blk2", eval_convD, &cc2, convPs[i]);
    }

    printf("\n================ convD block8 (N=8) ================\n");
    ConvCtx cc8 = {8, 0};
    for (int i = 0; i < (int)(sizeof(convPs)/sizeof(convPs[0])); i++) {
        dump_dag("convD_blk8", eval_convD, &cc8, convPs[i]);
    }

    return 0;
}
