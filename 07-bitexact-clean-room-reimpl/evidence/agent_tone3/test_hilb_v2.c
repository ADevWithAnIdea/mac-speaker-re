#include <string.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_lp2(Bq *q, double fc, double Q, double fs) {
    double K = tan(M_PI * fc / fs), d = 1.0 + K/Q + K*K;
    q->b0 = (K*K)/d; q->b1 = 2.0*q->b0; q->b2 = q->b0;
    q->a1 = 2.0*(K*K - 1.0)/d; q->a2 = (1.0 - K/Q + K*K)/d;
    q->z1 = q->z2 = 0.0;
}
static void bq_bp(Bq *q, double f0, double Q, double fs) {
    double K = tan(M_PI * f0 / fs), d = 1.0 + K/Q + K*K;
    q->b0 = (K/Q)/d; q->b1 = 0.0; q->b2 = -q->b0;
    q->a1 = 2.0*(K*K - 1.0)/d; q->a2 = (1.0 - K/Q + K*K)/d;
    q->z1 = q->z2 = 0.0;
}
static inline double step(Bq *q, double x) {
    double y = q->b0*x + q->z1;
    q->z1 = q->b1*x - q->a1*y + q->z2;
    q->z2 = q->b2*x - q->a2*y;
    return y;
}
static double soft_knee(double x, double W) {
    if (W <= 0.0) return x > 0.0 ? x : 0.0;
    double h = 0.5 * W;
    if (x <= -h) return 0.0;
    if (x >= h) return x;
    double t = x + h;
    return (t*t)/(2.0*W);
}

/* 1st-order allpass Hilbert (polyphase/real-pole): H(z) = (z^-1 - p)/(1 - p*z^-1) on 2x-decimated or full-rate,
 * OR 2nd-order z^-2 allpass H(z) = (z^-2 - c)/(1 - c*z^-2).
 * Note: For 2x-decimated signal y[m] = x[2m+1], a z^-2 allpass at 48k IS a z^-1 allpass at 24k!
 */
typedef struct {
    int n;
    int z2; // 1 for z^-2 (48k full rate), 0 for z^-1 (24k decimated)
    double a[6], b[6];
    double xa1[6], xa2[6], ya1[6], ya2[6];
    double xb1[6], xb2[6], yb1[6], yb2[6];
    double prev_x;
} Hilb;

static void hilb_init(Hilb *h, int mode) {
    memset(h, 0, sizeof(*h));
    if (mode == 0) { // Niemitalo 4+4 (z^-2 at 48k, ca^2)
        double ca[4] = {0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737};
        double cb[4] = {0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278};
        h->n = 4; h->z2 = 1;
        for (int i=0;i<4;i++){ h->a[i]=ca[i]*ca[i]; h->b[i]=cb[i]*cb[i]; }
    } else if (mode == 1) { // Niemitalo 4+4 on 24kHz (odd samples, z^-1 with c=ca^2 -> pole at 48k is sqrt(c)=ca)
        double ca[4] = {0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737};
        double cb[4] = {0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278};
        h->n = 4; h->z2 = 0;
        for (int i=0;i<4;i++){ h->a[i]=ca[i]*ca[i]; h->b[i]=cb[i]*cb[i]; }
    } else if (mode == 2) { // Classic 4+4 audio Hilbert (20Hz..20kHz, z^-2 at 48k, scaled poles so max p=0.9982555 -> c=0.996514)
        // Standard elliptic halfband / Hilbert 6th-order (3+3) at 48k:
        // Regalia-Mitra / Hiir 3+3 (transition ~20 Hz at 48kHz -> 0.00083*fs):
        double ca[3] = {0.7900, 0.9675, 0.996514};
        double cb[3] = {0.3900, 0.9030, 0.9890};
        h->n = 3; h->z2 = 1;
        for (int i=0;i<3;i++){ h->a[i]=ca[i]; h->b[i]=cb[i]; }
    } else if (mode == 3) { // 2x-decimated (24kHz) 4+4 Niemitalo (c = ca^2 -> pole at 24k is ca^2 -> pole at 48k is ca)
        // Wait: in mode 1, branch B has z^-1 at 24k = z^-2 at 48k! Wait: on 24k, a 2-path Hilbert splits 24k into 12k!
        // Whereas a REAL-POLE 1st-order allpass Hilbert at 24k (z^-1 sections!) uses 4+4 real poles in (0, 1) covering 20Hz..12kHz!
        // Classic 4+4 real-pole (z^-1) 90-deg phase-shifter (20 Hz..10 kHz @ 24 kHz):
        // Analog poles f_a = [20, 120, 720, 4300] Hz, f_b = [49, 294, 1760, 10500] Hz -> p = (1 - tan)/(1 + tan)
        double fa[4] = {13.26, 82.0, 490.0, 2950.0};
        double fb[4] = {33.0, 200.0, 1200.0, 7200.0};
        h->n = 4; h->z2 = 0;
        for (int i=0;i<4;i++){
            double ta = tan(M_PI*fa[i]/24000.0), tb = tan(M_PI*fb[i]/24000.0);
            h->a[i] = (1.0 - ta)/(1.0 + ta);
            h->b[i] = (1.0 - tb)/(1.0 + tb);
        }
    } else if (mode == 4) { // Same 4+4 real-pole allpass at 48 kHz (NO 2x decimation)
        double fa[4] = {13.26, 82.0, 490.0, 2950.0};
        double fb[4] = {33.0, 200.0, 1200.0, 7200.0};
        h->n = 4; h->z2 = 0;
        for (int i=0;i<4;i++){
            double ta = tan(M_PI*fa[i]/48000.0), tb = tan(M_PI*fb[i]/48000.0);
            h->a[i] = (1.0 - ta)/(1.0 + ta);
            h->b[i] = (1.0 - tb)/(1.0 + tb);
        }
    }
}

static inline double hilb_step(Hilb *h, double x) {
    double va = x, vb = (h->z2) ? h->prev_x : x;
    if (h->z2) h->prev_x = x;
    for (int i=0;i<h->n;i++) {
        double c = h->a[i], y;
        if (h->z2) {
            y = c*(h->ya2[i] - va) + h->xa2[i];
            h->xa2[i] = h->xa1[i]; h->xa1[i] = va;
            h->ya2[i] = h->ya1[i]; h->ya1[i] = y;
        } else {
            // H(z) = (z^-1 - c)/(1 - c*z^-1) -> y[n] = x[n-1] - c*x[n] + c*y[n-1]
            y = h->xa1[i] + c*(h->ya1[i] - va);
            h->xa1[i] = va; h->ya1[i] = y;
        }
        va = y;
    }
    for (int i=0;i<h->n;i++) {
        double c = h->b[i], y;
        if (h->z2) {
            y = c*(h->yb2[i] - vb) + h->xb2[i];
            h->xb2[i] = h->xb1[i]; h->xb1[i] = vb;
            h->yb2[i] = h->yb1[i]; h->yb1[i] = y;
        } else {
            y = h->xb1[i] + c*(h->yb1[i] - vb);
            h->xb1[i] = vb; h->yb1[i] = y;
        }
        vb = y;
    }
    return 0.5 * (va*va + vb*vb);
}

int main(void) {
    const char *p_in = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *p_s8 = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32";
    const char *p_s10= "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32";
    FILE *fi = fopen(p_in, "rb"), *f8 = fopen(p_s8, "rb"), *f10 = fopen(p_s10, "rb");
    fseek(fi, 0, SEEK_END); size_t bytes = ftell(fi); rewind(fi);
    size_t nf = bytes / 8;
    float *x = malloc(bytes), *y8 = malloc(bytes), *y10 = malloc(bytes);
    fread(x, 1, bytes, fi); fread(y8, 1, bytes, f8); fread(y10, 1, bytes, f10);
    fclose(fi); fclose(f8); fclose(f10);
    double fs = 48000.0;

    for (int mode = 0; mode <= 4; mode++) {
        int dec2 = (mode == 1 || mode == 3);
        // Slot 10 (real params: f0=206.5473, Q=3.0, g=-2.55896, R=2.5, T=-27.77104)
        double f0 = 206.54730, Q = 3.0, gmax = 2.55896, R = 2.5, T = -27.77104;
        Bq sc, bpL, bpR, lp_g;
        bq_bp(&sc, f0, Q, fs); bq_bp(&bpL, f0, Q, fs); bq_bp(&bpR, f0, Q, fs);
        bq_lp2(&lp_g, 20.0, 0.653, fs);
        double g_off = 0.1178, G0 = pow(10.0, g_off/20.0);
        lp_g.z1 = (1-lp_g.b0)*G0; lp_g.z2 = (lp_g.b2-lp_g.a2)*G0;
        Hilb hb; hilb_init(&hb, mode);
        double sig=0, err=0, mx=0, slope = 1.0 - 1.0/R, e2 = 0.0;
        for (size_t i=0;i<nf;i++) {
            double xL=x[i*2], xR=x[i*2+1];
            double s = step(&sc, xL + xR);
            if (!dec2 || (i & 1)) e2 = hilb_step(&hb, s);
            double lvl = 10.0*log10(e2 + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl - T, 4.0);
            double cl = gmax - soft_knee(gmax - cut, 1.5);
            double G = step(&lp_g, pow(10.0, (-cl + g_off)/20.0));
            double oL = xL + (G - 1.0)*step(&bpL, xL);
            double oR = xR + (G - 1.0)*step(&bpR, xR);
            if (i >= 4096) {
                double rL=y10[i*2], rR=y10[i*2+1];
                sig += rL*rL + rR*rR;
                double dL=oL-rL, dR=oR-rR;
                err += dL*dL + dR*dR;
                if (fabs(dL)>mx) mx=fabs(dL);
                if (fabs(dR)>mx) mx=fabs(dR);
            }
        }
        double snr10 = 10*log10(sig/err), mx10 = mx;

        // Slot 8 (f0=385.184, gmax=12.3467, R=2.5, T=-14.69517)
        double f08 = 385.184, gmax8 = 12.3467, R8 = 2.5, T8 = -14.69517;
        Bq sc8, lpg8, lpp8;
        bq_lp2(&sc8, f08, 0.7071067811865476, fs);
        bq_lp2(&lpg8, 20.0, 0.653, fs);
        bq_lp2(&lpp8, 16.0, 0.653, fs);
        double G08 = pow(10.0, (gmax8 + g_off)/20.0);
        lpg8.z1=(1-lpg8.b0)*G08; lpg8.z2=(lpg8.b2-lpg8.a2)*G08;
        double K = 2.0*M_PI*f08/fs, Kp0 = K/G08;
        lpp8.z1=(1-lpp8.b0)*Kp0; lpp8.z2=(lpp8.b2-lpp8.a2)*Kp0;
        hilb_init(&hb, mode);
        double zL=0,zR=0,cur_Kp=Kp0,slope8=1.0-1.0/R8;
        sig=0; err=0; mx=0; e2=0;
        for (size_t i=0;i<nf;i++) {
            double xL=x[i*2], xR=x[i*2+1];
            double s = step(&sc8, xL + xR);
            if (!dec2 || (i & 1)) e2 = hilb_step(&hb, s);
            double lvl = 10.0*log10(e2 + 1e-30) - 3.010299956639812;
            double boost = slope8 * soft_knee(T8 - lvl, 4.0);
            double cl = gmax8 - soft_knee(gmax8 - boost, 2.0);
            double G = step(&lpg8, pow(10.0, (cl + g_off)/20.0));
            if (G < 0.2) G = 0.2;
            if ((i & 511) == 0) cur_Kp = K / G;
            double Kp = step(&lpp8, cur_Kp);
            if (Kp < 1e-5) Kp = 1e-5;
            double pb0 = Kp/(1+Kp), a1 = (Kp-1)/(1+Kp);
            double lpL = pb0*xL+zL; zL=pb0*xL-a1*lpL;
            double lpR = pb0*xR+zR; zR=pb0*xR-a1*lpR;
            double oL = xL + (G - 1.0)*lpL, oR = xR + (G - 1.0)*lpR;
            if (i >= 4096) {
                double rL=y8[i*2], rR=y8[i*2+1];
                sig += rL*rL + rR*rR;
                double dL=oL-rL, dR=oR-rR;
                err += dL*dL + dR*dR;
                if (fabs(dL)>mx) mx=fabs(dL);
                if (fabs(dR)>mx) mx=fabs(dR);
            }
        }
        printf("mode=%d (dec2=%d) | Slot 10: SNR=%6.2f dB max=%.5f | Slot 8: SNR=%6.2f dB max=%.5f\n",
               mode, dec2, snr10, mx10, 10*log10(sig/err), mx);
    }
    return 0;
}
