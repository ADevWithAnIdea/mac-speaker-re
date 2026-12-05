#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;
static const double F_S3 = -0x1.55554526896fcp-3;
static const double F_S5 =  0x1.11073afcc5e7dp-7;
static const double F_S7 = -0x1.9943e0dfb6049p-13;
static const double F_C2 = -0x1.ffffffcb82acap-2;
static const double F_C4 =  0x1.55553c78802f1p-5;
static const double F_C6 = -0x1.6c07f15eaa9e4p-10;
static const double F_C8 =  0x1.99169d3406e68p-16;

static inline double eval_S7(double r) { double r2=r*r; return fma(r*r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), r); }
static inline double eval_C8(double r) { double r2=r*r; return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0); }

int main(void) {
    float (*volatile p_cosf)(float) = cosf;
    float (*volatile p_sinf)(float) = sinf;
    uint32_t us[] = { 0x4266904au, 0x42687a55u, 0x42690032u, 0x42b4973bu, 0x42f97f95u, 0x418a3adau };
    for (int i = 0; i < 6; i++) {
        float x = u2f(us[i]);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r1 = fma(-qd, PIO2_HI, dx);
        double r2 = fma(-qd, PIO2_LO, r1);
        double v1 = (q & 1) ? eval_S7(r1) : eval_C8(r1);
        double v2 = (q & 1) ? eval_S7(r2) : eval_C8(r2);
        if ((q + 1) & 2) { v1 = -v1; v2 = -v2; }
        float a = p_cosf(x);
        /* Also test r = dx - qd*PIO2_HI (non-fma) and r = fma(-qd, PIO2_LO, dx - qd*PIO2_HI) */
        double r3 = dx - qd * PIO2_HI;
        double r4 = fma(-qd, PIO2_LO, r3);
        double v3 = (q & 1) ? eval_S7(r3) : eval_C8(r3);
        double v4 = (q & 1) ? eval_S7(r4) : eval_C8(r4);
        if ((q + 1) & 2) { v3 = -v3; v4 = -v4; }
        printf("u=%08x x=%.7g q=%lld(%s) r2=%+.10f:\n", us[i], x, (long long)q, (q&1)?"S":"C", r2);
        printf("  apple=%08x  fma1=%08x(%+.2e)  fma2=%08x(%+.2e)  nofma1=%08x  nofma2=%08x\n",
               f2u(a), f2u((float)v1), v1 - (double)a, f2u((float)v2), v2 - (double)a, f2u((float)v3), f2u((float)v4));
    }
    /* ALSO check sinf(2*x) for u=42e87a55 and u=42a35d44 */
    uint32_t sus[] = { 0x42a35d44u, 0x42cf5854u, 0x42d5b032u, 0x42dbe98au, 0x42e87a55u };
    printf("\n--- sinf ---\n");
    for (int i = 0; i < 5; i++) {
        float x = u2f(sus[i]);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        double r1 = fma(-qd, PIO2_HI, dx);
        double r2 = fma(-qd, PIO2_LO, r1);
        double v1 = (q & 1) ? eval_C8(r1) : eval_S7(r1);
        double v2 = (q & 1) ? eval_C8(r2) : eval_S7(r2);
        if (q & 2) { v1 = -v1; v2 = -v2; }
        float a = p_sinf(x);
        printf("u=%08x x=%.7g q=%lld(%s) r2=%+.10f: apple=%08x fma1=%08x fma2=%08x\n",
               sus[i], x, (long long)q, (q&1)?"C":"S", r2, f2u(a), f2u((float)v1), f2u((float)v2));
    }
    return 0;
}
