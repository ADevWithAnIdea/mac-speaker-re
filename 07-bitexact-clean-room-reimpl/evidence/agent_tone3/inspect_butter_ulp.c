#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static double frac_ulp(double x, float ref) {
    float n_up = nextafterf(ref, 1e30f);
    float n_dn = nextafterf(ref, -1e30f);
    double step = (x >= (double)ref) ? ((double)n_up - (double)ref) : ((double)ref - (double)n_dn);
    return (x - (double)ref) / step;
}

int main(void) {
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    double Kl = tan((double)PIf * 2495.068603515625 / 48000.0);
    double Kh = tan((double)PIf * 76.265411376953125 / 48000.0);
    double c0 = 2*sin(PId/8), c1 = 2*sin(3*PId/8);

    struct { float f0; int N, k; float a1, a2; const char *nm; } C[13] = {
        {   100.0f, 2, 0, -1.981488466f, 0.981658220f, "LP2_100" },
        {  1000.0f, 2, 0, -1.815341115f, 0.831005573f, "LP2_1k"  },
        {  2495.068603515625f, 2, 0, -1.544002771f, 0.630178154f, "LP2_2495" },
        {  4000.0f, 2, 0, -1.279632330f, 0.477592230f, "LP2_4k"  },
        {  6000.0f, 2, 0, -0.942809045f, 0.333333343f, "LP2_6k"  },
        {  8000.0f, 2, 0, -0.620204031f, 0.240408197f, "LP2_8k"  },
        { 12000.0f, 2, 0,  5.1211079e-8f, 0.171572879f, "LP2_12k" },
        { 16000.0f, 2, 0,  0.620204151f, 0.240408212f, "LP2_16k" },
        {    90.0f, 3, 0, -1.988150239f, 0.988288224f, "HP3_90"  },
        {  2495.068603515625f, 4, 0, (float)(2*(Kl*Kl-1)/(1+c0*Kl+Kl*Kl)), nextafterf((float)((1-c0*Kl+Kl*Kl)/(1+c0*Kl+Kl*Kl)), 10.0f), "LP4_s0" },
        {  2495.068603515625f, 4, 1, (float)(2*(Kl*Kl-1)/(1+c1*Kl+Kl*Kl)), (float)((1-c1*Kl+Kl*Kl)/(1+c1*Kl+Kl*Kl)), "LP4_s1" },
        {    76.265411376953125f, 4, 0, (float)(2*(Kh*Kh-1)/(1+c0*Kh+Kh*Kh)), (float)((1-c0*Kh+Kh*Kh)/(1+c0*Kh+Kh*Kh)), "HP4_s0" },
        {    76.265411376953125f, 4, 1, (float)(2*(Kh*Kh-1)/(1+c1*Kh+Kh*Kh)), (float)((1-c1*Kh+Kh*Kh)/(1+c1*Kh+Kh*Kh)), "HP4_s1" },
    };

    printf("Fractional ULP distance of EXACT(PId) vs PIf from oracle float32:\n");
    printf("%-10s |  PId: (da1, da2)      |  PIf: (da1, da2)      |  inv_w_diff (PId->ora) |  c_diff\n", "case");
    for (int i = 0; i < 13; i++) {
        double wd = PId * (double)C[i].f0 / 48000.0;
        double wf = (double)PIf * (double)C[i].f0 / 48000.0;
        double c = 2.0 * sin((2*C[i].k + 1) * PId / (2.0 * C[i].N));
        double Kd = tan(wd), dd = 1.0 + c*Kd + Kd*Kd;
        double a1d = 2.0*(Kd*Kd-1.0)/dd, a2d = (1.0-c*Kd+Kd*Kd)/dd;
        double Kf = tan(wf), df = 1.0 + c*Kf + Kf*Kf;
        double a1f = 2.0*(Kf*Kf-1.0)/df, a2f = (1.0-c*Kf+Kf*Kf)/df;
        /* Also compute implied K and c from oracle (a1, a2):
           a1 = 2*(K^2-1)/(1+cK+K^2), a2 = (1-cK+K^2)/(1+cK+K^2)
           => 1 + a2 = 2*(1+K^2)/d,  a1 = 2*(K^2-1)/d
           => K^2 = (1 + a2 + a1) / (1 + a2 - a1)
           => c*K = (1 - a2) / (1 + a2) * (1 + K^2) */
        double oa1 = C[i].a1, oa2 = C[i].a2;
        double K_ora = sqrt((1.0 + oa2 + oa1) / (1.0 + oa2 - oa1));
        double c_ora = ((1.0 - oa2) / (1.0 + oa2)) * (1.0 + K_ora*K_ora) / K_ora;
        printf("%-10s | (%+6.2f, %+6.2f) | (%+6.2f, %+6.2f) | dK/K=%+9.2e (PIf=%+9.2e) | dc/c=%+9.2e\n",
               C[i].nm,
               frac_ulp(a1d, C[i].a1), frac_ulp(a2d, C[i].a2),
               frac_ulp(a1f, C[i].a1), frac_ulp(a2f, C[i].a2),
               (K_ora - Kd)/Kd, (Kf - Kd)/Kd, (c_ora - c)/c);
    }
    return 0;
}
