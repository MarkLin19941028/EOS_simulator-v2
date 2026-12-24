use rayon::prelude::*;

const VACUUM_PERMITTIVITY_F_M: f64 = 8.854_187_812_8e-12;
const DRY_EPS_M: f64 = 1.0e-12;
const MAX_TRANSPORT_SUBSTEPS: usize = 256;

#[inline(always)]
pub fn phi1_neg(x: f64) -> f64 {
    if x < 1.0e-6 {
        1.0 - 0.5 * x + (x * x) / 6.0
    } else {
        (1.0 - (-x).exp()) / x
    }
}

#[inline(always)]
fn spray_gaussian(x: f64, y: f64, nx: f64, ny: f64, cutoff_r2: f64, inv_two_sig2: f64) -> f64 {
    let dx = x - nx;
    let dy = y - ny;
    let r2 = dx * dx + dy * dy;
    if r2 <= cutoff_r2 {
        (-r2 * inv_two_sig2).exp()
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn evolve_charging(
    sigma_s: &mut [f64],
    sigma_l: &mut [f64],
    h_m: &[f64],
    tau_w_pa: &[f64],
    x_m: &[f64],
    y_m: &[f64],
    wafer_mask: &[bool],
    n: usize,
    h_crit_m: f64,
    dt_s: f64,
    eff_base: f64,
    interfacial_relax_coeff: f64,
    spray_radius_m: f64,
    conductivity_s_m: f64,
    rel_permittivity: f64,
    has_nozzle: bool,
    nozzle_x_m: f64,
    nozzle_y_m: f64,
    has_side_nozzle: bool,
    side_nozzle_x_m: f64,
    side_nozzle_y_m: f64,
) {
    if n == 0 {
        return;
    }

    let eps = rel_permittivity.max(1.0) * VACUUM_PERMITTIVITY_F_M;
    let cond = conductivity_s_m.max(1.0e-16);
    let k_bulk = cond / eps;
    let x_bulk = k_bulk * dt_s;
    let relax_bulk = (-x_bulk).exp();
    let phi1_bulk = phi1_neg(x_bulk);

    let k_int = interfacial_relax_coeff.max(0.0) * k_bulk;
    let x_int = k_int * dt_s;
    let relax_int = (-x_int).exp();
    let phi1_int = phi1_neg(x_int);

    let use_spray = (has_nozzle || has_side_nozzle) && (spray_radius_m > 0.0);
    let inv_two_sig2 = if use_spray {
        1.0 / (2.0 * spray_radius_m * spray_radius_m)
    } else {
        0.0
    };
    let cutoff_r2 = if use_spray {
        let cutoff = 4.5 * spray_radius_m;
        cutoff * cutoff
    } else {
        0.0
    };

    sigma_s
        .par_chunks_mut(n)
        .zip(sigma_l.par_chunks_mut(n))
        .enumerate()
        .for_each(|(i, (ss_row, sl_row))| {
            let row_off = i * n;
            for j in 0..n {
                let idx = row_off + j;
                if !wafer_mask[idx] {
                    ss_row[j] = 0.0;
                    sl_row[j] = 0.0;
                    continue;
                }

                let hij = h_m[idx];
                let mut qs = ss_row[j];
                let mut ql = sl_row[j];

                if hij > DRY_EPS_M {
                    let mut imp = 1.0_f64;
                    if use_spray {
                        if has_nozzle {
                            imp += spray_gaussian(
                                x_m[idx],
                                y_m[idx],
                                nozzle_x_m,
                                nozzle_y_m,
                                cutoff_r2,
                                inv_two_sig2,
                            );
                        }
                        if has_side_nozzle {
                            imp += spray_gaussian(
                                x_m[idx],
                                y_m[idx],
                                side_nozzle_x_m,
                                side_nozzle_y_m,
                                cutoff_r2,
                                inv_two_sig2,
                            );
                        }
                    }

                    let j_sep = eff_base * tau_w_pa[idx] * imp;
                    if hij >= h_crit_m {
                        qs = qs * relax_int + j_sep * dt_s * phi1_int;
                    } else {
                        qs += j_sep * dt_s;
                    }

                    ql = ql * relax_bulk - j_sep * dt_s * phi1_bulk;
                } else {
                    ql = 0.0;
                }

                ss_row[j] = qs;
                sl_row[j] = ql;
            }
        });
}

#[allow(clippy::too_many_arguments)]
pub fn advect_liquid_charge(
    sigma_l: &mut [f64],
    sigma_l_buf: &mut [f64],
    h_m: &[f64],
    ux_m_s: &[f64],
    uy_m_s: &[f64],
    wafer_mask: &[bool],
    n: usize,
    dx_m: f64,
    dt_s: f64,
    cfl_max: f64,
) {
    if n == 0 || dt_s <= 0.0 || dx_m <= 0.0 {
        return;
    }

    let (max_u, max_q) = (0..n)
        .into_par_iter()
        .map(|i| {
            let row_off = i * n;
            let mut mu = 0.0_f64;
            let mut mq = 0.0_f64;
            for j in 0..n {
                let idx = row_off + j;
                if wafer_mask[idx] && h_m[idx] > DRY_EPS_M {
                    let u_sum = ux_m_s[idx].abs() + uy_m_s[idx].abs();
                    if u_sum > mu {
                        mu = u_sum;
                    }
                    let aq = sigma_l[idx].abs();
                    if aq > mq {
                        mq = aq;
                    }
                }
            }
            (mu, mq)
        })
        .reduce(|| (0.0_f64, 0.0_f64), |(u1, q1), (u2, q2)| (u1.max(u2), q1.max(q2)));

    if max_u <= 1.0e-15 || max_q <= 1.0e-30 {
        return;
    }

    let cfl_cap = cfl_max.clamp(0.05, 0.45);
    let n_sub = ((max_u * dt_s / (cfl_cap * dx_m)).ceil() as usize).clamp(1, MAX_TRANSPORT_SUBSTEPS);
    let sub_dt = dt_s / (n_sub as f64);
    let inv_dx = 1.0 / dx_m;

    let mut src: &mut [f64] = sigma_l;
    let mut dst: &mut [f64] = sigma_l_buf;

    for _ in 0..n_sub {
        let src_ro: &[f64] = src;
        dst.par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, dst_row)| {
                let row_off = i * n;
                for (j, dst_cell) in dst_row.iter_mut().enumerate() {
                    let idx = row_off + j;
                    if !wafer_mask[idx] || h_m[idx] <= DRY_EPS_M {
                        *dst_cell = 0.0;
                        continue;
                    }

                    let q_c = src_ro[idx];
                    let u_x = ux_m_s[idx];
                    let u_y = uy_m_s[idx];

                    let fe = if j + 1 < n && wafer_mask[idx + 1] {
                        if h_m[idx + 1] > DRY_EPS_M {
                            let ue = 0.5 * (u_x + ux_m_s[idx + 1]);
                            if ue >= 0.0 {
                                ue * q_c
                            } else {
                                ue * src_ro[idx + 1]
                            }
                        } else {
                            0.0
                        }
                    } else if u_x > 0.0 {
                        u_x * q_c
                    } else {
                        0.0
                    };

                    let fw = if j > 0 && wafer_mask[idx - 1] {
                        if h_m[idx - 1] > DRY_EPS_M {
                            let uw = 0.5 * (ux_m_s[idx - 1] + u_x);
                            if uw >= 0.0 {
                                uw * src_ro[idx - 1]
                            } else {
                                uw * q_c
                            }
                        } else {
                            0.0
                        }
                    } else if u_x < 0.0 {
                        u_x * q_c
                    } else {
                        0.0
                    };

                    let fn_flux = if i + 1 < n && wafer_mask[idx + n] {
                        if h_m[idx + n] > DRY_EPS_M {
                            let un = 0.5 * (u_y + uy_m_s[idx + n]);
                            if un >= 0.0 {
                                un * q_c
                            } else {
                                un * src_ro[idx + n]
                            }
                        } else {
                            0.0
                        }
                    } else if u_y > 0.0 {
                        u_y * q_c
                    } else {
                        0.0
                    };

                    let fs = if i > 0 && wafer_mask[idx - n] {
                        if h_m[idx - n] > DRY_EPS_M {
                            let us = 0.5 * (uy_m_s[idx - n] + u_y);
                            if us >= 0.0 {
                                us * src_ro[idx - n]
                            } else {
                                us * q_c
                            }
                        } else {
                            0.0
                        }
                    } else if u_y < 0.0 {
                        u_y * q_c
                    } else {
                        0.0
                    };

                    *dst_cell = q_c - sub_dt * inv_dx * ((fe - fw) + (fn_flux - fs));
                }
            });

        std::mem::swap(&mut src, &mut dst);
    }

    if n_sub % 2 == 1 {
        dst.copy_from_slice(src);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn diffuse_surface_charge(
    sigma_s: &mut [f64],
    sigma_s_buf: &mut [f64],
    wafer_mask: &[bool],
    n: usize,
    dx_m: f64,
    dt_s: f64,
    diffusivity_m2_s: f64,
    alpha_limit: f64,
) {
    if n == 0 || diffusivity_m2_s <= 0.0 || dt_s <= 0.0 || dx_m <= 0.0 {
        return;
    }

    let alpha_cap = alpha_limit.clamp(1.0e-3, 0.24);
    let dx2 = dx_m * dx_m;
    let fo_total = diffusivity_m2_s * dt_s / dx2;
    if fo_total <= 0.0 {
        return;
    }

    let n_sub = ((fo_total / alpha_cap).ceil() as usize).clamp(1, MAX_TRANSPORT_SUBSTEPS);
    let alpha = alpha_cap.min(fo_total / (n_sub as f64));

    let mut src: &mut [f64] = sigma_s;
    let mut dst: &mut [f64] = sigma_s_buf;

    for _ in 0..n_sub {
        let src_ro: &[f64] = src;
        dst.par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, dst_row)| {
                let row_off = i * n;
                for (j, dst_cell) in dst_row.iter_mut().enumerate() {
                    let idx = row_off + j;
                    if !wafer_mask[idx] {
                        *dst_cell = 0.0;
                        continue;
                    }
                    let center = src_ro[idx];
                    let mut lap = 0.0_f64;
                    if j + 1 < n && wafer_mask[idx + 1] {
                        lap += src_ro[idx + 1] - center;
                    }
                    if j > 0 && wafer_mask[idx - 1] {
                        lap += src_ro[idx - 1] - center;
                    }
                    if i + 1 < n && wafer_mask[idx + n] {
                        lap += src_ro[idx + n] - center;
                    }
                    if i > 0 && wafer_mask[idx - n] {
                        lap += src_ro[idx - n] - center;
                    }
                    *dst_cell = center + alpha * lap;
                }
            });

        std::mem::swap(&mut src, &mut dst);
    }

    if n_sub % 2 == 1 {
        dst.copy_from_slice(src);
    }
}

pub fn compute_potential(
    sigma_s: &[f64],
    sigma_l: &[f64],
    potential_v: &mut [f64],
    wafer_mask: &[bool],
    n: usize,
    inv_cap: f64,
) -> (f64, f64, f64, f64) {
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let (total_sum, total_cnt, max_abs, total_abs_s, total_abs_l) = potential_v
        .par_chunks_mut(n)
        .enumerate()
        .map(|(i, pot_row)| {
            let row_off = i * n;
            let mut rsum = 0.0_f64;
            let mut rcnt = 0_usize;
            let mut rmax = 0.0_f64;
            let mut rabs_s = 0.0_f64;
            let mut rabs_l = 0.0_f64;
            for (j, pot_cell) in pot_row.iter_mut().enumerate() {
                let idx = row_off + j;
                if !wafer_mask[idx] {
                    *pot_cell = 0.0;
                    continue;
                }
                let qs = sigma_s[idx];
                let ql = sigma_l[idx];
                let v = (qs + ql) * inv_cap;
                *pot_cell = v;
                rsum += v;
                rcnt += 1;
                rmax = rmax.max(v.abs());
                rabs_s += qs.abs();
                rabs_l += ql.abs();
            }
            (rsum, rcnt, rmax, rabs_s, rabs_l)
        })
        .reduce(
            || (0.0, 0, 0.0, 0.0, 0.0),
            |(s1, c1, m1, as1, al1), (s2, c2, m2, as2, al2)| {
                (s1 + s2, c1 + c2, m1.max(m2), as1 + as2, al1 + al2)
            },
        );

    let mean_v = if total_cnt > 0 {
        total_sum / (total_cnt as f64)
    } else {
        0.0
    };
    let total_abs = total_abs_s + total_abs_l;
    let (surf_pct, liq_pct) = if total_abs > 1.0e-30 {
        (
            100.0 * total_abs_s / total_abs,
            100.0 * total_abs_l / total_abs,
        )
    } else {
        (0.0, 0.0)
    };
    (mean_v, max_abs, surf_pct, liq_pct)
}
