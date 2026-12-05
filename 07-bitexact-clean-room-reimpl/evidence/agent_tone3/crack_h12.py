import json, math, struct, subprocess

SCRATCH = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
a20 = json.load(open(f'{SCRATCH}/all20_peaking_exact.json'))

lines = ["""#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float f0, Q, g, b0, b1, b2, a1, a2; const char *nm; } PKCase;
static const PKCase C[20] = {"""]
for sk, v in a20.items():
    c = v['boost']
    lines.append(f"  {{ (float)({v['f0']:.17g}), (float)({v['Q']:.17g}), (float)({abs(v['g']):.17g}), (float)({c[0]:.17g}), (float)({c[1]:.17g}), (float)({c[2]:.17g}), (float)({c[3]:.17g}), (float)({c[4]:.17g}), \"s{sk}\" }},")
lines.append("""};

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    // Precompute exact oracle M1, M2 and double M1_d, M2_d!
    double M1_ora[20], M2_ora[20], M1_d[20], M2_d[20];
    for (int i = 0; i < 20; i++) {
        double b0=C[i].b0, b1=C[i].b1, b2=C[i].b2, a1=C[i].a1, a2=C[i].a2;
        double br1=b0+0.5*b1-0.5*b2, bi1=sqrt(0.75)*(b1+b2);
        double br2=b0-0.5*b1-0.5*b2, bi2=sqrt(0.75)*(b1-b2);
        M1_ora[i] = br1*br1 + bi1*bi1; M2_ora[i] = br2*br2 + bi2*bi2;
        double ar1=1+0.5*a1-0.5*a2, ai1=sqrt(0.75)*(a1+a2);
        double ar2=1-0.5*a1-0.5*a2, ai2=sqrt(0.75)*(a1-a2);
        double G=pow(10.0, (double)C[i].g/20.0), w0=2*PId*C[i].f0/48000.0;
        double w1=PId/3.0, w2=2*PId/3.0;
        double d1=w0*w0-w1*w1, n1=w0*w1/C[i].Q;
        double d2=w0*w0-w2*w2, n2=w0*w2/C[i].Q;
        M1_d[i] = (ar1*ar1+ai1*ai1) * (d1*d1+G*n1*n1)/(d1*d1+n1*n1/G);
        M2_d[i] = (ar2*ar2+ai2*ai2) * (d2*d2+G*n2*n2)/(d2*d2+n2*n2/G);
    }

    // Test 12 completely distinct ways to compute |H_ana(w)|^2 or |H_ana(w)| in float32!
    for (int m = 0; m < 12; m++) {
        double sse1 = 0, sse2 = 0, dot1 = 0, nx1 = 0, ny1 = 0;
        const char *desc = "";
        for (int i = 0; i < 20; i++) {
            float f0=C[i].f0, Q=C[i].Q, g=C[i].g, a1=C[i].a1, a2=C[i].a2;
            float G = powf(10.0f, 0.05f*g), A = sqrtf(G);
            float w0 = 2.0f*PIf*f0/48000.0f, w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
            float r1 = 1.0f+0.5f*a1-0.5f*a2, i1 = s32*(a1+a2);
            float r2 = 1.0f-0.5f*a1-0.5f*a2, i2 = s32*(a1-a2);
            float A1f = r1*r1+i1*i1, A2f = r2*r2+i2*i2;
            double H1=0, H2=0;
            if (m == 0) {
                desc = "base_h2: sqrtf((d^2+n^2)/(d^2+k^2))^2";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                float h1=sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)), h2=sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 1) {
                desc = "f32 H2=(d^2+n^2)/(d^2+k^2) NO sqrt";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                H1=(d1*d1+n1*n1)/(d1*d1+k1*k1); H2=(d2*d2+n2*n2)/(d2*d2+k2*k2);
            } else if (m == 2) {
                desc = "f32 complex division |(d + j*n)/(d + j*k)| = sqrtf(re^2+im^2)";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                float den1=d1*d1+k1*k1, re1=(d1*d1+n1*k1)/den1, im1=(n1*d1-d1*k1)/den1;
                float den2=d2*d2+k2*k2, re2=(d2*d2+n2*k2)/den2, im2=(n2*d2-d2*k2)/den2;
                H1 = (double)(re1*re1+im1*im1); H2 = (double)(re2*re2+im2*im2);
            } else if (m == 3) {
                desc = "f32 complex division -> sqrtf(re^2+im^2)^2";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                float den1=d1*d1+k1*k1, re1=(d1*d1+n1*k1)/den1, im1=(n1*d1-d1*k1)/den1;
                float den2=d2*d2+k2*k2, re2=(d2*d2+n2*k2)/den2, im2=(n2*d2-d2*k2)/den2;
                float h1=sqrtf(re1*re1+im1*im1), h2=sqrtf(re2*re2+im2*im2);
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 4) {
                desc = "f32 parallel BP: H(s) = 1 + (G-1)*(s*w0/(Q*A)) / (s^2+s*w0/(Q*A)+w0^2)";
                // Wait: for AlgVer=1: (s^2 + s*w0*A/Q + w0^2)/(s^2 + s*w0/(Q*A) + w0^2) = 1 + (A - 1/A)*(s*w0/Q)/(...)
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float k1=w0*w1/(Q*A), k2=w0*w2/(Q*A);
                float b1=w0*w1*(A - 1.0f/A)/Q, b2=w0*w2*(A - 1.0f/A)/Q;
                float den1=d1*d1+k1*k1, re1=1.0f + (b1*k1)/den1, im1=(b1*d1)/den1;
                float den2=d2*d2+k2*k2, re2=1.0f + (b2*k2)/den2, im2=(b2*d2)/den2;
                H1=(double)(re1*re1+im1*im1); H2=(double)(re2*re2+im2*im2);
            } else if (m == 5) {
                desc = "f32 H2 = 1 + (G^2 - 1) * k1^2 / (d1^2 + k1^2) -> sqrtf";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float k1=w0*w1/(Q*A), k2=w0*w2/(Q*A);
                float h1=sqrtf(1.0f + (G*G - 1.0f)*(k1*k1)/(d1*d1 + k1*k1));
                float h2=sqrtf(1.0f + (G*G - 1.0f)*(k2*k2)/(d2*d2 + k2*k2));
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 6) {
                desc = "f32 H2 = 1 + (G^2 - 1) * k1^2 / (d1^2 + k1^2) NO sqrt";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float k1=w0*w1/(Q*A), k2=w0*w2/(Q*A);
                H1=(double)(1.0f + (G*G - 1.0f)*(k1*k1)/(d1*d1 + k1*k1));
                H2=(double)(1.0f + (G*G - 1.0f)*(k2*k2)/(d2*d2 + k2*k2));
            } else if (m == 7) {
                desc = "f32 Vicanek: R1 = (1-f1^2)^2 + (f1/Q)^2*G ... with normalized u=w/w0 -> NO sqrt";
                float u1=w1/w0, u2=w2/w0;
                float d1=1.0f-u1*u1, d2=1.0f-u2*u2;
                float n1=u1*A/Q, k1=u1/(Q*A), n2=u2*A/Q, k2=u2/(Q*A);
                H1=(double)((d1*d1+n1*n1)/(d1*d1+k1*k1));
                H2=(double)((d2*d2+n2*n2)/(d2*d2+k2*k2));
            } else if (m == 8) {
                desc = "f32 Vicanek normalized u=w/w0 -> WITH sqrtf";
                float u1=w1/w0, u2=w2/w0;
                float d1=1.0f-u1*u1, d2=1.0f-u2*u2;
                float n1=u1*A/Q, k1=u1/(Q*A), n2=u2*A/Q, k2=u2/(Q*A);
                float h1=sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)), h2=sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 9) {
                desc = "f32 f0_rad = 2*PIf*f0 (analog rad/s!), w1=2*PIf*8000, w2=2*PIf*16000 -> sqrtf";
                float wa0=2.0f*PIf*f0, wa1=2.0f*PIf*8000.0f, wa2=2.0f*PIf*16000.0f;
                float d1=wa0*wa0-wa1*wa1, d2=wa0*wa0-wa2*wa2;
                float n1=wa0*wa1*A/Q, k1=wa0*wa1/(Q*A), n2=wa0*wa2*A/Q, k2=wa0*wa2/(Q*A);
                float h1=sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)), h2=sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 10) {
                desc = "f32 f0_rad = 2*PIf*f0 (analog rad/s!) NO sqrt";
                float wa0=2.0f*PIf*f0, wa1=2.0f*PIf*8000.0f, wa2=2.0f*PIf*16000.0f;
                float d1=wa0*wa0-wa1*wa1, d2=wa0*wa0-wa2*wa2;
                float n1=wa0*wa1*A/Q, k1=wa0*wa1/(Q*A), n2=wa0*wa2*A/Q, k2=wa0*wa2/(Q*A);
                H1=(double)((d1*d1+n1*n1)/(d1*d1+k1*k1));
                H2=(double)((d2*d2+n2*n2)/(d2*d2+k2*k2));
            } else {
                desc = "double H2 exact";
                double Gd=pow(10.0,(double)g/20.0), wd=2*PId*f0/48000.0;
                double d1=wd*wd-(PId/3)*(PId/3), n1=wd*(PId/3)/Q;
                double d2=wd*wd-(2*PId/3)*(2*PId/3), n2=wd*(2*PId/3)/Q;
                H1=(d1*d1+Gd*n1*n1)/(d1*d1+n1*n1/Gd);
                H2=(d2*d2+Gd*n2*n2)/(d2*d2+n2*n2/Gd);
            }
            double M1c = (double)A1f * H1, M2c = (double)A2f * H2;
            double e1 = (M1c - M1_ora[i])/M1_ora[i], e2 = (M2c - M2_ora[i])/M2_ora[i];
            sse1 += e1*e1; sse2 += e2*e2;
            double x = (M1c - M1_d[i])/M1_d[i], y = (M1_ora[i] - M1_d[i])/M1_d[i];
            dot1 += x*y; nx1 += x*x; ny1 += y*y;
        }
        double r1 = (nx1>0 && ny1>0) ? dot1/sqrt(nx1*ny1) : 0;
        printf("m=%2d: rms_M1=%.2e rms_M2=%.2e cos(dM1)=%+.3f | %s\\n", m, sqrt(sse1/20), sqrt(sse2/20), r1, desc);
    }
    return 0;
}
""")
open(f'{SCRATCH}/crack_h12.c', 'w').write('\n'.join(lines))
subprocess.run(['clang', '-O2', '-ffp-contract=off', f'{SCRATCH}/crack_h12.c', '-lm', '-o', f'{SCRATCH}/crack_h12'], check=True)
subprocess.run([f'{SCRATCH}/crack_h12'], check=True)
