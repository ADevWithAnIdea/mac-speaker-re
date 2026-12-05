#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "pk20_data.h"

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    /* For every slot, print the EXACT float32 ULP error of h1 and h2 vs exact double |H_ana(w1)|, |H_ana(w2)|,
       AND what ULP shift in h1, h2 would make disc match d_ora! */
    printf("Slot | h1_f32 - h1_ex (ulp) | h2_f32 - h2_ex (ulp) | d_ora     | d(f32A+H) | rem = d_ora - d(A+H) | dd/dh1_ulp | dd/dh2_ulp\n");
    for (int i = 0; i < N_PK; i++) {
        double f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
        double a1 = PK20[i].a1, a2 = PK20[i].a2;
        double b0 = PK20[i].b0, b2 = PK20[i].b2;
        double disc_o = (b0 - b2)*(b0 - b2);

        double Gd = pow(10.0, g/20.0), Ad = sqrt(Gd);
        double u1 = 8000.0/f0, u2 = 16000.0/f0, d1 = 1-u1*u1, d2 = 1-u2*u2;
        double H1_ex = (d1*d1 + (u1*Ad/Q)*(u1*Ad/Q)) / (d1*d1 + (u1/(Q*Ad))*(u1/(Q*Ad)));
        double H2_ex = (d2*d2 + (u2*Ad/Q)*(u2*Ad/Q)) / (d2*d2 + (u2/(Q*Ad))*(u2/(Q*Ad)));
        double h1_ex = sqrt(H1_ex), h2_ex = sqrt(H2_ex);
        double A1_ex = 1+a1*a1+a2*a2 + a1*(1+a2) - a2;
        double A2_ex = 1+a1*a1+a2*a2 - a1*(1+a2) - a2;
        double s0 = 1+a1+a2, M0 = s0*s0;

        #define CD(AA1, AA2, HH1, HH2) ({ \
            double _m1=(AA1)*(HH1), _m2=(AA2)*(HH2); \
            double _b1=M0-2*_m1+2*_m2, _b2=2*_m1-(4.0/3.0)*M0-(2.0/3.0)*_m2; \
            double _w=0.5*(s0+sqrt(_b1)); _w*_w+_b2; })

        double disc_ex = CD(A1_ex, A2_ex, H1_ex, H2_ex);

        float a1f=PK20[i].a1, a2f=PK20[i].a2;
        float r1=1.0f+0.5f*a1f-0.5f*a2f, i1=s32*(a1f+a2f);
        float r2=1.0f-0.5f*a1f-0.5f*a2f, i2=s32*(a1f-a2f);
        double A1_f = (double)(r1*r1+i1*i1), A2_f = (double)(r2*r2+i2*i2);

        float Gf = powf(10.0f, 0.05f*(float)g), Af = sqrtf(Gf);
        float w0f = (float)(2.0*PId*f0/48000.0);
        float w1f = PIf/3.0f, w2f = 2.0f*PIf/3.0f;
        float d1f = w0f*w0f - w1f*w1f, d2f = w0f*w0f - w2f*w2f;
        float n1 = w0f*w1f*Af/(float)Q, k1 = w0f*w1f/((float)Q*Af);
        float n2 = w0f*w2f*Af/(float)Q, k2 = w0f*w2f/((float)Q*Af);
        float h1 = sqrtf((d1f*d1f + n1*n1)/(d1f*d1f + k1*k1));
        float h2 = sqrtf((d2f*d2f + n2*n2)/(d2f*d2f + k2*k2));

        double disc_ah = CD(A1_f, A2_f, (double)h1*h1, (double)h2*h2);
        double disc_h1p = CD(A1_f, A2_f, (double)nextafterf(h1,10.0f)*nextafterf(h1,10.0f), (double)h2*h2);
        double disc_h2p = CD(A1_f, A2_f, (double)h1*h1, (double)nextafterf(h2,10.0f)*nextafterf(h2,10.0f));

        double u_h1 = (h1 - h1_ex) / (nextafterf(h1,10.0f) - h1);
        double u_h2 = (h2 - h2_ex) / (nextafterf(h2,10.0f) - h2);
        printf("S%02d  | %+20.2f | %+20.2f | %+9.2e | %+9.2e | %+20.2e | %+10.2e | %+10.2e\n",
               PK20[i].slot, u_h1, u_h2, disc_o - disc_ex, disc_ah - disc_ex, disc_o - disc_ah,
               disc_h1p - disc_ah, disc_h2p - disc_ah);
    }
    return 0;
}
