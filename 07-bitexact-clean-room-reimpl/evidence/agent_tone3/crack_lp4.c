#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if ((int32_t)u < 0) u = (uint32_t)((int32_t)u - d);
    else u = (uint32_t)((int32_t)u + d);
    float r; memcpy(&r, &u, 4); return r;
}

// Compute exact LP4 oracle targets from our earlier exact extraction:
// f0 = 2495.068603515625f, fs = 48000.0f
// Earlier: f64 + offsets sec0(db0=+6, da1=0, da2=+1), sec1(db0=+6, da1=0, da2=0)!
int main(void) {
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    float f0 = 2495.068603515625f, fs = 48000.0f;
    double Kd = tan(PId * (double)f0 / 48000.0);
    double c0d = 2.0 * sin(PId / 8.0), c1d = 2.0 * sin(3.0 * PId / 8.0);
    double cs[2] = { c0d, c1d };
    float tgt[2][5];
    int db0[2] = {6, 6}, da1[2] = {0, 0}, da2[2] = {1, 0};
    for (int s = 0; s < 2; s++) {
        double c = cs[s], d = 1.0 + c*Kd + Kd*Kd;
        tgt[s][0] = step_ulp((float)(Kd*Kd/d), db0[s]);
        tgt[s][1] = 2.0f * tgt[s][0];
        tgt[s][2] = tgt[s][0];
        tgt[s][3] = step_ulp((float)(2.0*(Kd*Kd - 1.0)/d), da1[s]);
        tgt[s][4] = step_ulp((float)((1.0 - c*Kd + Kd*Kd)/d), da2[s]);
        printf("Target sec%d: b0=%.9f (0x%08x) a1=%.9f a2=%.9f | (1+a1+a2)/4=%.9f (db0=%+d)\n",
            s, tgt[s][0], *(uint32_t*)&tgt[s][0], tgt[s][3], tgt[s][4],
            (1.0f + tgt[s][3] + tgt[s][4])*0.25f,
            ulpd((1.0f + tgt[s][3] + tgt[s][4])*0.25f, tgt[s][0]));
    }
    // Check what K would produce tgt[0][0] and tgt[1][0]!
    // b0 = K^2 / (1 + c*K + K^2) -> solve for K in double!
    for (int s = 0; s < 2; s++) {
        double b0 = tgt[s][0], c = cs[s];
        // (1 - b0)*K^2 - b0*c*K - b0 = 0
        double K_imp = (b0*c + sqrt(b0*b0*c*c + 4*(1-b0)*b0)) / (2*(1-b0));
        printf("sec%d implied K=%.12f vs tan(pi*f0/fs)=%.12f (ratio=%.12f, dK=%.3e)\n",
            s, K_imp, Kd, K_imp/Kd, K_imp - Kd);
    }
    // Check: what is K_imp / Kd?!
    // Wait: check if Tone3 uses a slightly different fs or prewarp or (1-cos(w))/2 (RBJ)!
    double w0 = 2.0*PId*(double)f0/48000.0;
    for (int s = 0; s < 2; s++) {
        double c = cs[s], alpha = sin(w0)*c*0.5;
        double a0 = 1.0 + alpha;
        float b0_rbj = (float)((1.0 - cos(w0))*0.5 / a0);
        float a1_rbj = (float)(-2.0*cos(w0) / a0);
        float a2_rbj = (float)((1.0 - alpha) / a0);
        printf("RBJ sec%d: db0=%+d da1=%+d da2=%+d\n", s, ulpd(b0_rbj, tgt[s][0]), ulpd(a1_rbj, tgt[s][3]), ulpd(a2_rbj, tgt[s][4]));
    }
    // Check: what if K = tan(pi*f0/fs) is computed via sinf/cosf or f32, OR what if s-plane poles are matched/bilinear with float32!
    float Kf_tan = tanf(PIf * f0 / fs);
    float Kf_sc  = sinf(PIf * f0 / fs) / cosf(PIf * f0 / fs);
    float Kf_w   = tanf(0.5f * (2.0f * PIf * f0 / fs));
    float Kf_sc2 = (1.0f - cosf(2.0f*PIf*f0/fs)) / sinf(2.0f*PIf*f0/fs);
    printf("Kd=%.12f Kf_tan=%.12f Kf_sc=%.12f Kf_w=%.12f Kf_sc2=%.12f\n", Kd, Kf_tan, Kf_sc, Kf_w, Kf_sc2);
    // Check float32 (1 + a1 + a2)/4 vs tgt!
    // Wait: what if Tone3 uses the SAME 3-point matching or s-plane -> bilinear with float32 `1 + c*K + K^2`?
    for (int m = 0; m < 6; m++) {
        float K = (m==0)?Kf_tan : (m==1)?Kf_sc : (m==2)?Kf_sc2 : (m==3)?(float)Kd : (m==4)?(float)(2.0*48000.0*tan(PId*f0/48000.0)) : (float)(2.0f*fs*tanf(PIf*f0/fs));
        printf("m=%d:", m);
        for (int s = 0; s < 2; s++) {
            float c = (float)cs[s];
            float b0, a1, a2;
            if (m < 4) {
                float K2 = K*K, d = 1.0f + c*K + K2;
                b0 = K2 / d;
                a1 = 2.0f*(K2 - 1.0f) / d;
                a2 = (1.0f - c*K + K2) / d;
            } else {
                // Unnormalized bilinear with W = 2*fs*tan(pi*f0/fs), 2*fs = 96000!
                float T2 = 2.0f * fs;
                float W2 = K*K, T2_2 = T2*T2, cWT = c*K*T2;
                float d = T2_2 + cWT + W2;
                b0 = W2 / d;
                a1 = 2.0f*(W2 - T2_2) / d;
                a2 = (T2_2 - cWT + W2) / d;
            }
            printf(" s%d(%+d,%+d,%+d)", s, ulpd(b0, tgt[s][0]), ulpd(a1, tgt[s][3]), ulpd(a2, tgt[s][4]));
        }
        printf("\n");
    }
    return 0;
}
