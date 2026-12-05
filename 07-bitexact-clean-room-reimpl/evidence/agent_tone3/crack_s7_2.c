#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if ((int32_t)u < 0) u = (uint32_t)((int32_t)u - d);
    else u = (uint32_t)((int32_t)u + d);
    float r; memcpy(&r, &u, 4); return r;
}

static int run2_1st(float b0a, float b1a, float a1a, float b0b, float b1b, float a1b, const float *ref) {
    double c4[40] = {0};
    for (int ch = 0; ch < 4; ch++) {
        c4[0*20 + ch*5 + 0] = b0a; c4[0*20 + ch*5 + 1] = b1a; c4[0*20 + ch*5 + 3] = a1a;
        c4[1*20 + ch*5 + 0] = b0b; c4[1*20 + ch*5 + 1] = b1b; c4[1*20 + ch*5 + 3] = a1b;
    }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c4, 2, 4);
    float in0[512] = {0}, o0[512], o1[512], o2[512], o3[512];
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { o0, o1, o2, o3 };
    vDSP_biquadm(s, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(s);
    int d = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &o0[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

void crack_s7_all(const float *ref) {
    double g7 = 1.3668286800384521, f0 = 1539.9212646484375, f1 = 1026.6142578125;
    double G = pow(10.0, g7/20.0), A = sqrt(G);
    double K = tan(M_PI * sqrt(f0*f1) / 48000.0);
    double wp = K * A, wz = K / A;
    double a_wc = (K - 1)/(K + 1);
    double a_wp = (wp - 1)/(wp + 1);
    double a_wz = (wz - 1)/(wz + 1);
    double B0 = (A + K)/(1/A + K);

    double gPs[6] = {
        (1+K)/(1/A+K),          // DC=1 on both
        (1+K)/(1+wp),           // monic (s+wc)/(s+wp)
        1.0,                    // unity b0 on P
        B0,                     // all gain on P
        sqrt(B0),               // geometric split
        G*(1+K)/(1+wp),         // G on P
    };
    for (int gi = 0; gi < 6; gi++) {
        double gP = gPs[gi], gZ = B0 / gP;
        for (int ord = 0; ord < 2; ord++) {
            float s0[3], s1[3];
            if (ord == 0) { // P then Z
                s0[0]=(float)gP; s0[1]=(float)(gP*a_wc); s0[2]=(float)a_wp;
                s1[0]=(float)gZ; s1[1]=(float)(gZ*a_wz); s1[2]=(float)a_wc;
            } else { // Z then P
                s0[0]=(float)gZ; s0[1]=(float)(gZ*a_wz); s0[2]=(float)a_wc;
                s1[0]=(float)gP; s1[1]=(float)(gP*a_wc); s1[2]=(float)a_wp;
            }
            int best = 999;
            for (int d0=-2;d0<=2;d0++) for (int d1=-2;d1<=2;d1++) for (int d2=-2;d2<=2;d2++)
            for (int d3=-2;d3<=2;d3++) for (int d4=-2;d4<=2;d4++) for (int d5=-2;d5<=2;d5++) {
                float x0=step_ulp(s0[0],d0), y0=step_ulp(s1[0],d3);
                float h0 = x0*y0;
                uint32_t u0, ur; memcpy(&u0,&h0,4); memcpy(&ur,&ref[0],4);
                if (u0 != ur) continue;
                int d = run2_1st(x0, step_ulp(s0[1],d1), step_ulp(s0[2],d2),
                                 y0, step_ulp(s1[1],d4), step_ulp(s1[2],d5), ref);
                if (d < best) { best = d; if (d == 0) { printf("HIT 0/512! gi=%d ord=%d (%d,%d,%d | %d,%d,%d)\n", gi, ord, d0,d1,d2,d3,d4,d5); return; } }
            }
            printf("gi=%d ord=%d: best=%3d/512\n", gi, ord, best);
        }
    }
}
