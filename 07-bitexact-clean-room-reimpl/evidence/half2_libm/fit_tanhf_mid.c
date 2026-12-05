#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// Simple Gaussian elimination for small dense linear systems (n <= 12)
static void solve_linear(int n, double A[12][12], double b[12], double x[12]) {
    for (int i = 0; i < n; i++) {
        int piv = i;
        for (int j = i + 1; j < n; j++)
            if (fabs(A[j][i]) > fabs(A[piv][i])) piv = j;
        for (int k = i; k < n; k++) { double t = A[i][k]; A[i][k] = A[piv][k]; A[piv][k] = t; }
        double tb = b[i]; b[i] = b[piv]; b[piv] = tb;
        for (int j = i + 1; j < n; j++) {
            double f = A[j][i] / A[i][i];
            for (int k = i; k < n; k++) A[j][k] -= f * A[i][k];
            b[j] -= f * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < n; k++) s -= A[i][k] * x[k];
        x[i] = s / A[i][i];
    }
}

static void analyze_interval(double xa, double xb, int nbins, const char *name) {
    printf("\n=== ANALYZING %s [%.4f, %.4f] ===\n", name, xa, xb);
    double xs[256], ys[256], errs[256];
    double step = (xb - xa) / nbins;
    for (int i = 0; i < nbins; i++) {
        double x0 = xa + i * step;
        double x1 = x0 + step;
        uint32_t u0 = f2u((float)x0), u1 = f2u((float)x1);
        double sum_e = 0.0, sum_x = 0.0;
        uint64_t cnt = 0;
        for (uint32_t u = u0; u < u1; u++) {
            float x = u2f(u);
            float y = tanhf(x);
            sum_e += (double)y - tanh((double)x);
            sum_x += (double)x;
            cnt++;
        }
        xs[i] = sum_x / cnt;
        errs[i] = sum_e / cnt;
        ys[i] = tanh(xs[i]) + errs[i];
    }

    // 1. Fit odd polynomial: y = x + x^3 * sum_{k=0}^{d-1} c_k * x^(2k)
    // => (y - x) / x^3 = sum_{k=0}^{d-1} c_k * u^k where u = x^2
    printf("Model A: x + x^3 * P_{d-1}(x^2) (fixed c_1 = 1):\n");
    for (int d = 2; d <= 8; d++) {
        double A[12][12] = {{0}}, b[12] = {0}, c[12] = {0};
        for (int i = 0; i < nbins; i++) {
            double x = xs[i], u = x * x;
            double target = (ys[i] - x) / (x * u);
            double w = x * u; // weight so residual is in y-units!
            double basis[12];
            basis[0] = 1.0;
            for (int k = 1; k < d; k++) basis[k] = basis[k-1] * u;
            for (int r = 0; r < d; r++) {
                b[r] += w * w * basis[r] * target;
                for (int col = 0; col < d; col++)
                    A[r][col] += w * w * basis[r] * basis[col];
            }
        }
        solve_linear(d, A, b, c);
        double max_res_ulp = 0.0, rms_ulp = 0.0;
        for (int i = 0; i < nbins; i++) {
            double x = xs[i], u = x * x;
            double p = 0.0;
            for (int k = d - 1; k >= 0; k--) p = p * u + c[k];
            double pred = x + x * u * p;
            float rf = (float)tanh(x);
            int eb = (int)((f2u(rf) >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double r = fabs(pred - ys[i]) / ulp;
            if (r > max_res_ulp) max_res_ulp = r;
            rms_ulp += r * r;
        }
        rms_ulp = sqrt(rms_ulp / nbins);
        printf("  d=%d (odd deg %2d): rms=%.5f ULP, max=%.5f ULP | c0=%.9g c1=%.9g c2=%.9g\n",
               d, 2*d+1, rms_ulp, max_res_ulp, c[0], c[1], d>2 ? c[2] : 0.0);
    }

    // 2. Fit general odd polynomial: y = x * sum_{k=0}^{d-1} c_k * x^(2k) (free c_0!)
    printf("Model B: x * P_{d-1}(x^2) (free c_0):\n");
    for (int d = 3; d <= 8; d++) {
        double A[12][12] = {{0}}, b[12] = {0}, c[12] = {0};
        for (int i = 0; i < nbins; i++) {
            double x = xs[i], u = x * x;
            double target = ys[i] / x;
            double w = x;
            double basis[12];
            basis[0] = 1.0;
            for (int k = 1; k < d; k++) basis[k] = basis[k-1] * u;
            for (int r = 0; r < d; r++) {
                b[r] += w * w * basis[r] * target;
                for (int col = 0; col < d; col++)
                    A[r][col] += w * w * basis[r] * basis[col];
            }
        }
        solve_linear(d, A, b, c);
        double max_res_ulp = 0.0, rms_ulp = 0.0;
        for (int i = 0; i < nbins; i++) {
            double x = xs[i], u = x * x;
            double p = 0.0;
            for (int k = d - 1; k >= 0; k--) p = p * u + c[k];
            double pred = x * p;
            float rf = (float)tanh(x);
            int eb = (int)((f2u(rf) >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double r = fabs(pred - ys[i]) / ulp;
            if (r > max_res_ulp) max_res_ulp = r;
            rms_ulp += r * r;
        }
        rms_ulp = sqrt(rms_ulp / nbins);
        printf("  d=%d (odd deg %2d): rms=%.5f ULP, max=%.5f ULP | c0=%.10g c1=%.9g c2=%.9g\n",
               d, 2*d-1, rms_ulp, max_res_ulp, c[0], c[1], c[2]);
    }

    // 3. Fit general polynomial in (x - x_mid): y = sum_{k=0}^{d} c_k * (x - x_mid)^k
    printf("Model C: general poly P_d(x - x_mid):\n");
    double xm = 0.5 * (xa + xb);
    for (int d = 3; d <= 8; d++) {
        double A[12][12] = {{0}}, b[12] = {0}, c[12] = {0};
        for (int i = 0; i < nbins; i++) {
            double t = xs[i] - xm;
            double basis[12];
            basis[0] = 1.0;
            for (int k = 1; k <= d; k++) basis[k] = basis[k-1] * t;
            for (int r = 0; r <= d; r++) {
                b[r] += basis[r] * ys[i];
                for (int col = 0; col <= d; col++)
                    A[r][col] += basis[r] * basis[col];
            }
        }
        solve_linear(d + 1, A, b, c);
        double max_res_ulp = 0.0, rms_ulp = 0.0;
        for (int i = 0; i < nbins; i++) {
            double t = xs[i] - xm;
            double p = 0.0;
            for (int k = d; k >= 0; k--) p = p * t + c[k];
            float rf = (float)tanh(xs[i]);
            int eb = (int)((f2u(rf) >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double r = fabs(p - ys[i]) / ulp;
            if (r > max_res_ulp) max_res_ulp = r;
            rms_ulp += r * r;
        }
        rms_ulp = sqrt(rms_ulp / nbins);
        printf("  d=%d: rms=%.5f ULP, max=%.5f ULP\n", d, rms_ulp, max_res_ulp);
    }

    // 4. Fit rational: y = x * (p0 + p1*u + ...)/(1 + q1*u + ...) via linearized fit
    printf("Model D: odd rational x * P_m(x^2) / Q_n(x^2):\n");
    int pairs[][2] = {{1,1},{2,1},{1,2},{2,2},{3,2},{2,3},{3,3}};
    for (int pi = 0; pi < 7; pi++) {
        int m = pairs[pi][0], n = pairs[pi][1];
        int dim = (m + 1) + n;
        double A[12][12] = {{0}}, b[12] = {0}, c[12] = {0};
        for (int i = 0; i < nbins; i++) {
            double x = xs[i], u = x * x, y = ys[i];
            // x * (p0 + p1*u + ...) - y * (q1*u + ...) = y
            double basis[12];
            double pk = x;
            for (int k = 0; k <= m; k++) { basis[k] = pk; pk *= u; }
            double qk = -y * u;
            for (int k = 0; k < n; k++) { basis[m + 1 + k] = qk; qk *= u; }
            for (int r = 0; r < dim; r++) {
                b[r] += basis[r] * y;
                for (int col = 0; col < dim; col++)
                    A[r][col] += basis[r] * basis[col];
            }
        }
        solve_linear(dim, A, b, c);
        double max_res_ulp = 0.0, rms_ulp = 0.0;
        for (int i = 0; i < nbins; i++) {
            double x = xs[i], u = x * x;
            double P = 0.0; for (int k = m; k >= 0; k--) P = P * u + c[k];
            double Q = 0.0; for (int k = n - 1; k >= 0; k--) Q = Q * u + c[m + 1 + k];
            Q = 1.0 + u * Q;
            double pred = x * P / Q;
            float rf = (float)tanh(x);
            int eb = (int)((f2u(rf) >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double r = fabs(pred - ys[i]) / ulp;
            if (r > max_res_ulp) max_res_ulp = r;
            rms_ulp += r * r;
        }
        rms_ulp = sqrt(rms_ulp / nbins);
        printf("  P_%d/Q_%d: rms=%.5f ULP, max=%.5f ULP | p0=%.9g p1=%.9g q1=%.9g\n",
               m, n, rms_ulp, max_res_ulp, c[0], c[1], c[m+1]);
    }
}

int main(void) {
    analyze_interval(0.125, 0.50, 120, "INTERVAL 1");
    analyze_interval(0.50, 0.75, 100, "INTERVAL 2");
    return 0;
}
