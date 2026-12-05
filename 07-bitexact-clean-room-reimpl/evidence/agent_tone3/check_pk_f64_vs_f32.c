#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "pk20_data.h"

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    const double PId = 3.14159265358979323846;
    printf("Slot | PURE DOUBLE (b0,b1,b2) | |H_ora(w)|^2/|H_ana(w)|^2 - 1 at w=0, pi/3, 2pi/3, w0, pi\n");
    int tot = 0, ex0=0, ex1=0, ex2=0;
    for (int i = 0; i < N_PK; i++) {
        double f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
        double a1 = PK20[i].a1, a2 = PK20[i].a2;
        double Gd = pow(10.0, g/20.0), Ad = sqrt(Gd);
        double u1 = 8000.0/f0, u2 = 16000.0/f0;
        double d1 = 1-u1*u1, d2 = 1-u2*u2;
        double H1 = (d1*d1 + (u1*Ad/Q)*(u1*Ad/Q)) / (d1*d1 + (u1/(Q*Ad))*(u1/(Q*Ad)));
        double H2 = (d2*d2 + (u2*Ad/Q)*(u2*Ad/Q)) / (d2*d2 + (u2/(Q*Ad))*(u2/(Q*Ad)));
        double A1 = 1+a1*a1+a2*a2 + a1*(1+a2) - a2;
        double A2 = 1+a1*a1+a2*a2 - a1*(1+a2) - a2;
        double s0 = 1+a1+a2, M0 = s0*s0, M1 = A1*H1, M2 = A2*H2;
        double B1 = M0 - 2*M1 + 2*M2, B2 = 2*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
        double W = 0.5*(s0 + sqrt(B1)), b1d = 0.5*(s0 - sqrt(B1));
        double b0d = 0.5*(W + sqrt(W*W + B2)), b2d = W - b0d;
        int u0 = ulpd((float)b0d, PK20[i].b0), u1_ = ulpd((float)b1d, PK20[i].b1), u2_ = ulpd((float)b2d, PK20[i].b2);
        if (!u0) ex0++; if (!u1_) ex1++; if (!u2_) ex2++;
        tot += abs(u0) + abs(u1_) + abs(u2_);

        /* Evaluate oracle |B/A|^2 vs |H_ana|^2 at w = 0, pi/3, 2pi/3, w0, pi */
        double b0=PK20[i].b0, b1=PK20[i].b1, b2=PK20[i].b2;
        double ws[5] = {0.0, PId/3.0, 2.0*PId/3.0, 2.0*PId*f0/48000.0, PId};
        double errs[5];
        for (int wi = 0; wi < 5; wi++) {
            double w = ws[wi], c = cos(w), s = sin(w), c2 = cos(2*w), s2 = sin(2*w);
            double nr = b0 + b1*c + b2*c2, ni = -b1*s - b2*s2;
            double dr = 1 + a1*c + a2*c2,  di = -a1*s - a2*s2;
            double dig = (nr*nr + ni*ni) / (dr*dr + di*di);
            double w0 = 2.0*PId*f0/48000.0;
            double ana;
            if (wi == 0) ana = 1.0;
            else {
                double u = w / w0, d = 1 - u*u;
                ana = (d*d + (u*Ad/Q)*(u*Ad/Q)) / (d*d + (u/(Q*Ad))*(u/(Q*Ad)));
            }
            errs[wi] = dig / ana - 1.0;
        }
        printf("S%02d  | (%+4d,%+4d,%+4d) | w0=%+.1e pi/3=%+.2e 2pi/3=%+.2e f0=%+.2e pi=%+.2e\n",
               PK20[i].slot, u0, u1_, u2_, errs[0], errs[1], errs[2], errs[3], errs[4]);
    }
    printf("PURE DOUBLE total: ex=(%d,%d,%d)/20 tot=%d\n", ex0, ex1, ex2, tot);
    return 0;
}
