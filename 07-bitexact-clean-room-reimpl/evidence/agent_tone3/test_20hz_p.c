
#include <math.h>
#include <stdio.h>
typedef struct { const char *name; float f0, Q, g, a1, a2, d_tgt; } Case;
static const Case CASES[4] = {
    { "20/2/6",   20.0f,  2.0f, 6.0f, -1.999066830f, 0.999073744f, 2.921850e-06f },
    { "20/5/1",   20.0f,  5.0f, 1.0f, -1.999499917f, 0.999505341f, -1.0f },
    { "20/10/.5", 20.0f, 10.0f, 0.5f, -1.999738812f, 0.999745667f, 5.414301e-07f },
    { "20/10/6",  20.0f, 10.0f, 6.0f, -1.999807835f, 0.999814689f, 5.111646e-07f },
};
int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    for (int am = 0; am < 4; am++) {
        for (int bm = 0; bm < 3; bm++) {
            printf("am=%d bm=%d:", am, bm);
            for (int i = 0; i < 4; i++) {
                float f0=CASES[i].f0, Q=CASES[i].Q, g=CASES[i].g, a1=CASES[i].a1, a2=CASES[i].a2;
                float G = powf(10.0f, g/20.0f), s0 = 1.0f+a1+a2, M0 = s0*s0;
                float A_1, A_2;
                if (am==0) { A_1 = 1+a1*a1+a2*a2+a1-a2+a1*a2; A_2 = 1+a1*a1+a2*a2-a1-a2-a1*a2; }
                else if (am==1) { float r1=1+0.5f*a1-0.5f*a2,i1=0.86602540378f*(a1+a2),r2=1-0.5f*a1-0.5f*a2,i2=0.86602540378f*(a1-a2); A_1=r1*r1+i1*i1; A_2=r2*r2+i2*i2; }
                else if (am==2) { float c1=cosf(PIf/3),s1=sinf(PIf/3),c2=cosf(2*PIf/3),s2=sinf(2*PIf/3); float r1=1+a1*c1+a2*c2,i1=-a1*s1-a2*s2,r2=1+a1*c2+a2*c1,i2=-a1*s2+a2*s1; A_1=r1*r1+i1*i1; A_2=r2*r2+i2*i2; }
                else { float A1=(1-a1+a2)*(1-a1+a2), A2=-4*a2; A_1=0.75f*M0+0.25f*A1+0.75f*A2; A_2=0.25f*M0+0.75f*A1+0.75f*A2; }
                float w0=2*PIf*(f0/fs), w1=PIf/3, w2=2*PIf/3;
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2, q1=w0*w1/Q, q2=w0*w2/Q;
                float H1=(d1*d1+G*q1*q1)/(d1*d1+q1*q1/G), H2=(d2*d2+G*q2*q2)/(d2*d2+q2*q2/G);
                float M1=A_1*H1, M2=A_2*H2;
                float B1 = M0 - 2.0f*M1 + 2.0f*M2;
                float B2 = (bm==0) ? ((6*M1-4*M0-2*M2)/3.0f) : (bm==1) ? ((4*M1-3*M0-B1)/3.0f) : (2*M1-(4.0f/3.0f)*M0-(2.0f/3.0f)*M2);
                float W = 0.5f*(s0 + sqrtf(B1));
                printf(" %+.2e", W*W + B2);
            }
            printf("\n");
        }
    }
    return 0;
}
