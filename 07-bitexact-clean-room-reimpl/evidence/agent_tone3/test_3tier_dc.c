#include <math.h>
#include <stdio.h>
#include <stdint.h>

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} Bq3;

static void bq3_init(Bq3 *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0=b0; q->b1=b1; q->b2=b2; q->a1=a1; q->a2=a2;
    q->z1=0; q->z2=0;
    double bd0=b0, bd1=b1, bd2=b2, ad1=a1, ad2=a2;
    // Impulse response H[0..7]
    double z1=0, z2=0;
    for (int k=0; k<8; k++) {
        double x = (k==0) ? 1.0 : 0.0;
        double y = bd0*x + z1;
        z1 = bd1*x - ad1*y + z2;
        z2 = bd2*x - ad2*y;
        q->H[k] = (float)y;
    }
    // z1=1 response C1[0..7]
    z1=1; z2=0;
    for (int k=0; k<8; k++) {
        double y = z1;
        z1 = -ad1*y + z2;
        z2 = -ad2*y;
        q->C1[k] = (float)y;
    }
    // z2=1 response C2[0..7]
    z1=0; z2=1;
    for (int k=0; k<8; k++) {
        double y = z1;
        z1 = -ad1*y + z2;
        z2 = -ad2*y;
        q->C2[k] = (float)y;
    }
}

static void bq3_proc(Bq3 *q, const float *in, float *out, int n) {
    int i = 0;
    float z1 = q->z1, z2 = q->z2;
    while (i + 8 <= n) {
        const float *x = in + i;
        float *y = out + i;
        for (int k=0; k<4; k++) {
            float acc = q->H[k] * x[0];
            for (int j=1; j<=k; j++) acc = fmaf(q->H[k-j], x[j], acc);
            acc = fmaf(q->C1[k], z1, acc);
            acc = fmaf(q->C2[k], z2, acc);
            y[k] = acc;
        }
        for (int k=4; k<8; k++) {
            float A = fmaf(q->C1[k], z1, fmaf(q->H[k-3], x[3], fmaf(q->H[k-2], x[2], fmaf(q->H[k-1], x[1], q->H[k]*x[0]))));
            float B = fmaf(q->C2[k], z2, q->H[k-4] * x[4]);
            for (int j=5; j<=k; j++) B = fmaf(q->H[k-j], x[j], B);
            y[k] = A + B;
        }
        z1 = fmaf(-q->a1, y[7], fmaf(-q->a2, y[6], fmaf(q->b1, x[7], q->b2 * x[6])));
        z2 = fmaf(-q->a2, y[7], q->b2 * x[7]);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *x = in + i;
        float *y = out + i;
        for (int k=0; k<4; k++) {
            float acc = q->H[k] * x[0];
            for (int j=1; j<=k; j++) acc = fmaf(q->H[k-j], x[j], acc);
            acc = fmaf(q->C1[k], z1, acc);
            acc = fmaf(q->C2[k], z2, acc);
            y[k] = acc;
        }
        z1 = fmaf(-q->a1, y[3], fmaf(-q->a2, y[2], fmaf(q->b1, x[3], q->b2 * x[2])));
        z2 = fmaf(-q->a2, y[3], q->b2 * x[3]);
        i += 4;
    }
    while (i < n) {
        float x = in[i];
        float y = fmaf(q->b0, x, z1);
        z1 = fmaf(-q->a1, y, fmaf(q->b1, x, z2));
        z2 = fmaf(q->b2, x, -q->a2 * y);
        out[i] = y;
        i++;
    }
    q->z1 = z1; q->z2 = z2;
}

static float run_dc(double fc, int bs, int mode) {
    const double PId = 3.14159265358979323846;
    double K = tan(PId * fc / 48000.0);
    double d = 1.0 + sqrt(2.0)*K + K*K;
    float a1 = (float)(2.0*(K*K - 1.0)/d);
    float a2 = (float)((1.0 - sqrt(2.0)*K + K*K)/d);
    float b0 = (mode==0) ? (float)(K*K/d) : (((1.0f + a2) + a1) * 0.25f);
    Bq3 q; bq3_init(&q, b0, 2.0f*b0, b0, a1, a2);
    float x[512], y[512];
    for (int i=0; i<512; i++) x[i] = 1.0f;
    for (int blk=0; blk < 200000/bs; blk++) bq3_proc(&q, x, y, bs);
    return y[bs-1];
}

int main(void) {
    // Target: bs=1 -> 0.000000 dB (1.000000), bs=4 -> +0.035010 dB (1.004038), bs=8 -> +0.117807 dB (1.013654)
    printf("Target: bs=1 -> +0.000000 dB, bs=4 -> +0.035010 dB, bs=8 -> +0.117807 dB\n");
    double fcs[] = {10, 12, 15, 16, 17, 18, 18.5, 19, 20, 22, 24, 25, 30};
    for (int mode = 0; mode < 2; mode++) {
        printf("\n=== mode=%d (%s) ===\n", mode, mode==0?"K^2/d":"(1+a1+a2)/4");
        for (int i = 0; i < 13; i++) {
            float y1 = run_dc(fcs[i], 1, mode);
            float y4 = run_dc(fcs[i], 4, mode);
            float y8 = run_dc(fcs[i], 8, mode);
            printf("  fc=%5.1f Hz: bs=1:%+9.5f dB  bs=4:%+9.5f dB  bs=8:%+9.5f dB\n",
                   fcs[i], 20*log10(y1), 20*log10(y4), 20*log10(y8));
        }
    }
    return 0;
}
