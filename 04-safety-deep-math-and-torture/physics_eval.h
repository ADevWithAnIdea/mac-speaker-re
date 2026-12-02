#ifndef PHYSICS_EVAL_H
#define PHYSICS_EVAL_H

#include <math.h>
#include <stdint.h>

typedef struct {
    const char *name;
    double vfs;
    double rdc;
    double rpar;
    double bl;
    double mms;
    double rms;
    double kms;
    double xmax;
    double vlim;
    double r_coil;
    double tau_coil;
    double r_mag;
    double tau_mag;
    double t_amb;
    double alpha_20c;
    // Biquad coeffs for x(t)/V(t) and v(t)/V(t) at 48 kHz (cold R_dc)
    double xb0, xb1, xb2, xa1, xa2;
    double vb0, vb1, vb2, va1, va2;
    // Filter states
    double xz1, xz2;
    double vz1, vz2;
    // Thermal states (cold R_dc)
    double dt_coil_cold;
    double dt_mag_cold;
    // Thermal states (hot R_dc(T) coupled)
    double dt_coil_hot;
    double dt_mag_hot;
    // Per-second accumulators
    double sum_in_sq;
    double sum_out_sq;
    double sum_p_cold;
    double sum_p_hot;
    double max_abs_out;
    double max_abs_x;
    double max_abs_v;
    uint32_t acc_n;
} DriverPhysics;

static inline void driver_physics_init(DriverPhysics *d, const char *name,
                                       double vfs, double rdc, double rpar,
                                       double bl, double mms, double rms, double kms,
                                       double xmax, double vlim,
                                       double r_coil, double tau_coil, double r_mag, double tau_mag,
                                       double t_amb, double alpha_20c) {
    d->name = name;
    d->vfs = vfs; d->rdc = rdc; d->rpar = rpar;
    d->bl = bl; d->mms = mms; d->rms = rms; d->kms = kms;
    d->xmax = xmax; d->vlim = vlim;
    d->r_coil = r_coil; d->tau_coil = tau_coil;
    d->r_mag = r_mag; d->tau_mag = tau_mag;
    d->t_amb = t_amb; d->alpha_20c = alpha_20c;

    // Bilinear transform of linear Thiele-Small ODE at sr=48000:
    //   Mms*s^2*x + (Rms + Bl^2/Rdc)*s*x + Kms*x = (Bl/Rdc)*V
    //   s = c * (1 - z^-1) / (1 + z^-1), c = 2*sr
    const double c = 2.0 * 48000.0;
    const double c2 = c * c;
    const double r_tot_m = rms + (bl * bl) / rdc;
    const double a0 = mms * c2 + r_tot_m * c + kms;
    const double a1 = 2.0 * (kms - mms * c2);
    const double a2 = mms * c2 - r_tot_m * c + kms;

    // Displacement H_x(z) = (Bl/Rdc) * (1 + 2 z^-1 + z^-2) / (a0 + a1 z^-1 + a2 z^-2)
    const double gx = bl / rdc;
    d->xb0 = gx / a0;
    d->xb1 = 2.0 * gx / a0;
    d->xb2 = gx / a0;
    d->xa1 = a1 / a0;
    d->xa2 = a2 / a0;

    // Velocity H_v(z) = s * H_x(s) = (Bl/Rdc)*c * (1 - z^-2) / (a0 + a1 z^-1 + a2 z^-2)
    const double gv = (bl / rdc) * c;
    d->vb0 = gv / a0;
    d->vb1 = 0.0;
    d->vb2 = -gv / a0;
    d->va1 = a1 / a0;
    d->va2 = a2 / a0;

    d->xz1 = d->xz2 = 0.0;
    d->vz1 = d->vz2 = 0.0;
    d->dt_coil_cold = d->dt_mag_cold = 0.0;
    d->dt_coil_hot = d->dt_mag_hot = 0.0;
    d->sum_in_sq = d->sum_out_sq = d->sum_p_cold = d->sum_p_hot = 0.0;
    d->max_abs_out = d->max_abs_x = d->max_abs_v = 0.0;
    d->acc_n = 0;
}

static inline void driver_physics_step_block(DriverPhysics *d, const float *in_pcm, const float *out_pcm, uint32_t n) {
    // Current hot R_dc(T) using copper alpha referenced to 20 C (cold nominal R_dc at 50 C ambient)
    double alpha_50 = d->alpha_20c / (1.0 + d->alpha_20c * (d->t_amb - 20.0));
    double t_coil_hot = d->t_amb + d->dt_coil_hot + d->dt_mag_hot;
    double r_hot = d->rdc * (1.0 + alpha_50 * (t_coil_hot - d->t_amb));
    if (r_hot < d->rdc) r_hot = d->rdc;

    double blk_p_cold = 0.0;
    double blk_p_hot = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double xi = in_pcm ? (double)in_pcm[i] : 0.0;
        double xo = (double)out_pcm[i];
        if (!isfinite(xo)) xo = 0.0;
        double v_volt = xo * d->vfs;

        // Displacement biquad (DF-II transposed)
        double x = d->xb0 * v_volt + d->xz1;
        d->xz1 = d->xb1 * v_volt - d->xa1 * x + d->xz2;
        d->xz2 = d->xb2 * v_volt - d->xa2 * x;

        // Velocity biquad
        double vel = d->vb0 * v_volt + d->vz1;
        d->vz1 = d->vb1 * v_volt - d->va1 * vel + d->vz2;
        d->vz2 = d->vb2 * v_volt - d->va2 * vel;

        // Coupled back-EMF voice-coil electrical power:
        //   i_cold = (V - Bl*v) / R_dc, P_cold = i_cold^2 * R_dc
        //   i_hot  = (V - Bl*v) / R_dc(T), P_hot = i_hot^2 * R_dc(T)
        double v_eff = v_volt - d->bl * vel;
        double p_cold = (v_eff * v_eff) / d->rdc;
        double p_hot = (v_eff * v_eff) / r_hot;

        blk_p_cold += p_cold;
        blk_p_hot += p_hot;
        d->sum_in_sq += xi * xi;
        d->sum_out_sq += xo * xo;
        d->sum_p_cold += p_cold;
        d->sum_p_hot += p_hot;
        double ax = fabs(x), av = fabs(vel), ao = fabs(xo);
        if (ao > d->max_abs_out) d->max_abs_out = ao;
        if (ax > d->max_abs_x) d->max_abs_x = ax;
        if (av > d->max_abs_v) d->max_abs_v = av;
    }
    d->acc_n += n;

    // Advance exact 2-node Foster RC thermal models over block dt
    double dt = (double)n / 48000.0;
    double p_c_avg = blk_p_cold / (double)n;
    double p_h_avg = blk_p_hot / (double)n;
    double ac = exp(-dt / d->tau_coil);
    double am = exp(-dt / d->tau_mag);
    d->dt_coil_cold = ac * d->dt_coil_cold + (1.0 - ac) * d->r_coil * p_c_avg;
    d->dt_mag_cold  = am * d->dt_mag_cold  + (1.0 - am) * d->r_mag  * p_c_avg;
    d->dt_coil_hot  = ac * d->dt_coil_hot  + (1.0 - ac) * d->r_coil * p_h_avg;
    d->dt_mag_hot   = am * d->dt_mag_hot   + (1.0 - am) * d->r_mag  * p_h_avg;
}

typedef struct {
    double in_rms;
    double out_rms;
    double out_peak;
    double gain_db;
    double p_cold_w;
    double p_hot_w;
    double tc_cold;
    double tm_cold;
    double tc_hot;
    double tm_hot;
    double x_pct_xmax;
    double v_peak_ms;
} DriverSecStats;

static inline DriverSecStats driver_physics_flush_sec(DriverPhysics *d) {
    DriverSecStats s;
    double inv = d->acc_n > 0 ? (1.0 / (double)d->acc_n) : 0.0;
    s.in_rms = sqrt(d->sum_in_sq * inv);
    s.out_rms = sqrt(d->sum_out_sq * inv);
    s.out_peak = d->max_abs_out;
    s.gain_db = (s.in_rms > 1e-7 && s.out_rms > 1e-12) ? 20.0 * log10(s.out_rms / s.in_rms) : 0.0;
    s.p_cold_w = d->sum_p_cold * inv;
    s.p_hot_w = d->sum_p_hot * inv;
    s.tc_cold = d->t_amb + d->dt_coil_cold + d->dt_mag_cold;
    s.tm_cold = d->t_amb + d->dt_mag_cold;
    s.tc_hot  = d->t_amb + d->dt_coil_hot  + d->dt_mag_hot;
    s.tm_hot  = d->t_amb + d->dt_mag_hot;
    s.x_pct_xmax = (d->xmax > 0.0) ? (100.0 * d->max_abs_x / d->xmax) : 0.0;
    s.v_peak_ms = d->max_abs_v;

    d->sum_in_sq = d->sum_out_sq = d->sum_p_cold = d->sum_p_hot = 0.0;
    d->max_abs_out = d->max_abs_x = d->max_abs_v = 0.0;
    d->acc_n = 0;
    return s;
}

static inline void init_aid37_drivers(DriverPhysics drv[4]) {
    // ch0 LW, ch1 RW, ch2 LT, ch3 RT (exact AID37 LSM bank15/16/18/19 parameters)
    driver_physics_init(&drv[0], "lw", 11.90, 4.211228, 0.246, 0.777516, 0.756e-3, 0.804329, 8109.349, 0.400e-3, 0.045578, 32.1, 4.70, 20.0, 66.5, 50.0, 0.0037004);
    driver_physics_init(&drv[1], "rw", 11.90, 4.211228, 0.178, 0.777516, 0.756e-3, 0.804329, 8109.349, 0.378e-3, 0.045578, 32.1, 4.70, 20.0, 66.5, 50.0, 0.0037004);
    driver_physics_init(&drv[2], "lt", 11.89, 3.545900, 0.268, 0.213000, 0.042e-3, 0.096600, 8875.040, 0.400e-3, 0.200000, 140.0, 1.47, 200.0, 52.0, 50.0, 0.0037105);
    driver_physics_init(&drv[3], "rt", 11.90, 3.545900, 0.190, 0.213000, 0.042e-3, 0.096600, 8875.040, 0.3756e-3, 0.227951, 140.0, 1.47, 200.0, 52.0, 50.0, 0.0037105);
}

static inline void init_aid44_drivers(DriverPhysics drv[2]) {
    // ch0 L, ch1 R (exact AID44 LSM bank15/18 parameters)
    driver_physics_init(&drv[0], "l", 7.30, 4.200, 0.100, 0.740, 0.160e-3, 0.140, 1720.0, 0.565e-3, 0.600095, 38.0, 3.30, 26.0, 100.0, 50.0, 0.00341462);
    driver_physics_init(&drv[1], "r", 7.33, 4.200, 0.100, 0.740, 0.160e-3, 0.140, 1720.0, 0.565e-3, 0.600095, 38.0, 3.30, 26.0, 100.0, 50.0, 0.00341462);
}

#endif
