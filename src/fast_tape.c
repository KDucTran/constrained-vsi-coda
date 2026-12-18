#include <stddef.h>
#include <math.h>
#include <stdint.h>

void eval_tape_c(
    const float* ms,
    const float* mi,
    int n_traj,
    int t_max,
    int mode,
    double c4,
    double c2,
    double c1,
    double w,
    double limit,
    const double* ivs,
    int n_ivs,
    const double* extra,
    int gs,
    int gd,
    double* out_stats
) {
    double total_time = 0.0;
    double total_samples = 0.0;
    double cnt[4] = {0.0, 0.0, 0.0, 0.0};
    double inv_L = 1.0 / limit;

    for (int i = 0; i < n_traj; ++i) {
        const float* row_s = ms + (size_t)i * t_max;
        const float* row_i = mi + (size_t)i * t_max;
        double cur_s = 0.0;
        double cur_i = 0.0;
        double prev_h = ivs[0];
        double t_acc = 0.0;
        int steps = 0;

        for (int t = 0; t < t_max; ++t) {
            double h = ivs[0];
            int bin = 0;
            if (t == 0 && mode != 0) {
                h = 4.0;
                bin = (n_ivs >= 3 && fabs(ivs[1] - 4.0) < 1e-6) ? 1 : 0;
            } else if (mode == 0) {
                h = ivs[0]; bin = 0;
            } else if (mode == 4) {
                double sev = cur_s * inv_L;
                if (sev < c4) { h = ivs[0]; bin = 0; }
                else { h = ivs[1]; bin = 3; }
            } else if (mode == 5 && extra != NULL) {
                double sev = cur_s * inv_L;
                double denom = (prev_h > 1.0 ? prev_h : 1.0) * limit;
                double dr = cur_i / denom;
                int is_ = (int)(sev * gs);
                if (is_ < 0) is_ = 0; else if (is_ >= gs) is_ = gs - 1;
                int id_ = (int)((dr / 0.25) * gd);
                if (id_ < 0) id_ = 0; else if (id_ >= gd) id_ = gd - 1;
                h = extra[is_ * gd + id_];
                for (int k = 0; k < 4; ++k) if (fabs(h - ivs[k]) < 1e-6) bin = k;
            } else if (mode == 6 && extra != NULL) {
                double sev = cur_s * inv_L;
                double denom = (prev_h > 1.0 ? prev_h : 1.0) * limit;
                double dr = cur_i / denom;
                int best_k = 0;
                double best_lg = -1e30;
                for (int k = 0; k < 4; ++k) {
                    double lg = extra[k*3 + 0] + extra[k*3 + 1]*sev + extra[k*3 + 2]*dr;
                    if (lg > best_lg) { best_lg = lg; best_k = k; }
                }
                h = ivs[best_k]; bin = best_k;
            } else {
                double sev = cur_s * inv_L;
                double risk = sev;
                if (mode == 2) risk = sev + w * (cur_i * inv_L);
                else if (mode == 3) {
                    double denom = (prev_h > 1.0 ? prev_h : 1.0) * limit;
                    risk = sev + w * (cur_i / denom);
                }
                if (n_ivs == 4) {
                    if (risk >= c1) { h = ivs[3]; bin = 3; }
                    else if (risk >= c2) { h = ivs[2]; bin = 2; }
                    else if (risk >= c4) { h = ivs[1]; bin = 1; }
                    else { h = ivs[0]; bin = 0; }
                } else {
                    if (risk >= c2) { h = ivs[2]; bin = 2; }
                    else if (risk >= c4) { h = ivs[1]; bin = 1; }
                    else { h = ivs[0]; bin = 0; }
                }
            }
            cnt[bin] += 1.0;
            t_acc += h;
            prev_h = h;
            steps += 1;
            cur_s = (double)row_s[t];
            cur_i = (double)row_i[t];
            if (cur_s >= limit) break;
        }
        total_time += t_acc;
        total_samples += (double)steps;
    }
    double ats = total_time / (double)n_traj;
    double en = total_samples / (double)n_traj;
    double tot_c = cnt[0] + cnt[1] + cnt[2] + cnt[3];
    if (tot_c < 1.0) tot_c = 1.0;
    out_stats[0] = ats;
    out_stats[1] = en;
    out_stats[2] = en / (ats > 1e-9 ? ats : 1e-9);
    for (int k = 0; k < 4; ++k) out_stats[3 + k] = cnt[k] / tot_c;
}

// All-in-C bisection calibration: returns calibrated L in out_res[0], ATS0 in out_res[1], rho0 in out_res[2], P0[0..3] in out_res[3..6]
void calibrate_tape_c(
    const float* ms,
    const float* mi,
    int n_traj,
    int t_max,
    int mode,
    double c4,
    double c2,
    double c1,
    double w,
    double target_ats0,
    double lo,
    double hi,
    double tol,
    int max_iter,
    const double* ivs,
    int n_ivs,
    const double* extra,
    int gs,
    int gd,
    double* out_res
) {
    double st_lo[7], st_hi[7], st_mid[7];
    eval_tape_c(ms, mi, n_traj, t_max, mode, c4, c2, c1, w, lo, ivs, n_ivs, extra, gs, gd, st_lo);
    for (int g1=0; g1<25 && st_lo[0] > target_ats0 && lo > 1e-4; ++g1) {
        hi = lo; for (int k=0;k<7;++k) st_hi[k] = st_lo[k];
        lo *= 0.6;
        eval_tape_c(ms, mi, n_traj, t_max, mode, c4, c2, c1, w, lo, ivs, n_ivs, extra, gs, gd, st_lo);
    }
    eval_tape_c(ms, mi, n_traj, t_max, mode, c4, c2, c1, w, hi, ivs, n_ivs, extra, gs, gd, st_hi);
    for (int g2=0; g2<25 && st_hi[0] < target_ats0 && hi < 1e5; ++g2) {
        lo = hi; for (int k=0;k<7;++k) st_lo[k] = st_hi[k];
        hi *= 1.4;
        eval_tape_c(ms, mi, n_traj, t_max, mode, c4, c2, c1, w, hi, ivs, n_ivs, extra, gs, gd, st_hi);
    }
    double best_L = 0.5 * (lo + hi);
    double best_err = 1e30;
    for (int it = 0; it < max_iter; ++it) {
        double cand = 0.5 * (lo + hi);
        if (it >= 5 && fabs(st_hi[0] - st_lo[0]) > 1e-6) {
            double sec = lo + (target_ats0 - st_lo[0]) * (hi - lo) / (st_hi[0] - st_lo[0]);
            if (sec >= lo + 0.05*(hi-lo) && sec <= hi - 0.05*(hi-lo)) cand = sec;
        }
        eval_tape_c(ms, mi, n_traj, t_max, mode, c4, c2, c1, w, cand, ivs, n_ivs, extra, gs, gd, st_mid);
        double err = fabs(st_mid[0] - target_ats0);
        if (err < best_err) {
            best_err = err;
            best_L = cand;
            out_res[0] = cand;
            out_res[1] = st_mid[0];
            out_res[2] = st_mid[2];
            for (int k=0;k<4;++k) out_res[3+k] = st_mid[3+k];
        }
        if (err <= tol) break;
        if (st_mid[0] < target_ats0) {
            lo = cand; for (int k=0;k<7;++k) st_lo[k] = st_mid[k];
        } else {
            hi = cand; for (int k=0;k<7;++k) st_hi[k] = st_mid[k];
        }
    }
}

// Fast C gradual fault evaluation on pre-drawn GRAD_Y_TABLE (n_traj x (grad_tmax+1) x 5)
double eval_gradual_c(
    const float* grad_y,
    int n_traj,
    int grad_tmax,
    int mode,
    double c4,
    double c2,
    double c1,
    double w,
    double limit,
    const double* lams,     // length 3
    const double* inv_covs, // 3 x 5 x 5 = 75
    const double* ivs,      // length 4
    const double* extra,
    int gs,
    int gd
) {
    double total_time = 0.0;
    double inv_L = 1.0 / limit;
    int stride_traj = (grad_tmax + 1) * 5;

    for (int i = 0; i < n_traj; ++i) {
        const float* base_y = grad_y + (size_t)i * stride_traj;
        double st[3][5] = {{0}};
        double sc[3] = {0, 0, 0};
        double cur_s = 0.0;
        double cur_i = 0.0;
        double prev_h = ivs[0];
        int ct = 0;

        for (int step = 0; step < 50; ++step) {
            double h = ivs[0];
            if (step == 0 && mode != 0) h = 4.0;
            else if (mode == 0) h = ivs[0];
            else if (mode == 4) h = (cur_s * inv_L < c4) ? ivs[0] : ivs[1];
            else if (mode == 5 && extra != NULL) {
                double sev = cur_s * inv_L;
                double dr = cur_i / ((prev_h > 1.0 ? prev_h : 1.0) * limit);
                int is_ = (int)(sev * gs); if (is_ < 0) is_ = 0; else if (is_ >= gs) is_ = gs - 1;
                int id_ = (int)((dr / 0.25) * gd); if (id_ < 0) id_ = 0; else if (id_ >= gd) id_ = gd - 1;
                h = extra[is_ * gd + id_];
            } else if (mode == 6 && extra != NULL) {
                double sev = cur_s * inv_L;
                double dr = cur_i / ((prev_h > 1.0 ? prev_h : 1.0) * limit);
                int bk = 0; double bl = -1e30;
                for (int k=0;k<4;++k) {
                    double lg = extra[k*3] + extra[k*3+1]*sev + extra[k*3+2]*dr;
                    if (lg > bl) { bl = lg; bk = k; }
                }
                h = ivs[bk];
            } else {
                double sev = cur_s * inv_L;
                double risk = sev;
                if (mode == 2) risk = sev + w * (cur_i * inv_L);
                else if (mode == 3) risk = sev + w * (cur_i / ((prev_h > 1.0 ? prev_h : 1.0) * limit));
                if (risk >= c1) h = ivs[3];
                else if (risk >= c2) h = ivs[2];
                else if (risk >= c4) h = ivs[1];
                else h = ivs[0];
            }
            ct += (int)h;
            if (ct > grad_tmax) ct = grad_tmax;
            prev_h = h;
            const float* y = base_y + ct * 5;
            double max_new_sc = 0.0;
            double max_inc = 0.0;
            for (int k = 0; k < 3; ++k) {
                double lk = lams[k];
                double mlk = 1.0 - lk;
                for (int d = 0; d < 5; ++d) st[k][d] = lk * (double)y[d] + mlk * st[k][d];
                const double* ic = inv_covs + k * 25;
                double q = 0.0;
                for (int d1 = 0; d1 < 5; ++d1) {
                    double s1 = st[k][d1];
                    const double* row_ic = ic + d1 * 5;
                    q += s1 * (row_ic[0]*st[k][0] + row_ic[1]*st[k][1] + row_ic[2]*st[k][2] + row_ic[3]*st[k][3] + row_ic[4]*st[k][4]);
                }
                double inc = q - sc[k];
                if (inc > max_inc) max_inc = inc;
                sc[k] = q;
                if (q > max_new_sc) max_new_sc = q;
            }
            cur_s = max_new_sc;
            cur_i = max_inc;
            if (cur_s >= limit) break;
        }
        total_time += (double)ct;
    }
    return total_time / (double)n_traj;
}
