use rayon::prelude::*;

const DRY_EPS_M: f64 = 1.0e-12;
const PARTICLE_SLIP_FACTOR: f64 = 0.6;

#[inline(always)]
fn coord_to_grid_idx(coord_m: f64, wafer_radius_m: f64, inv_dx: f64, n_grid: usize) -> usize {
    let idx = ((coord_m + wafer_radius_m) * inv_dx).floor() as isize;
    if idx < 0 {
        0
    } else if idx >= n_grid as isize {
        n_grid - 1
    } else {
        idx as usize
    }
}

#[allow(clippy::too_many_arguments)]
pub fn accumulate_cleaning_dose_rs(
    dose: &mut [f64],
    instant_rate: &mut [f64],
    h_m: &[f64],
    tau_w_pa: &[f64],
    c: &[f64],
    x_m: &[f64],
    y_m: &[f64],
    wafer_mask: &[bool],
    n: usize,
    dt_s: f64,
    pre_alpha: f64,
    pre_beta: f64,
    pre_undercut_coeff: f64,
    p_jet_pa: f64,
    sigma_m: f64,
    has_nozzle: bool,
    nozzle_x_m: f64,
    nozzle_y_m: f64,
    p_jet_side_pa: f64,
    has_side_nozzle: bool,
    side_nozzle_x_m: f64,
    side_nozzle_y_m: f64,
) {
    if n == 0 {
        return;
    }
    let use_main_imp = has_nozzle && (pre_beta > 0.0) && (p_jet_pa > 0.0) && (sigma_m > 0.0);
    let use_side_imp =
        has_side_nozzle && (pre_beta > 0.0) && (p_jet_side_pa > 0.0) && (sigma_m > 0.0);
    let use_imp = use_main_imp || use_side_imp;
    let inv_two_sig2 = if use_imp {
        1.0 / (2.0 * sigma_m * sigma_m)
    } else {
        0.0
    };
    let cutoff_r2 = if use_imp {
        (4.5 * sigma_m) * (4.5 * sigma_m)
    } else {
        0.0
    };
    let use_undercut = pre_undercut_coeff > 0.0;

    (
        dose.par_chunks_mut(n),
        instant_rate.par_chunks_mut(n),
        h_m.par_chunks(n),
        tau_w_pa.par_chunks(n),
        c.par_chunks(n),
        x_m.par_chunks(n),
        y_m.par_chunks(n),
        wafer_mask.par_chunks(n),
    )
        .into_par_iter()
        .for_each(
            |(dose_row, rate_row, h_row, tau_row, c_row, x_row, y_row, mask_row)| {
                for j in 0..n {
                    if !mask_row[j] || h_row[j] <= DRY_EPS_M {
                        rate_row[j] = 0.0;
                        continue;
                    }
                    let r_shear = pre_alpha * tau_row[j];
                    let mut r_imp = 0.0;
                    if use_imp {
                        if use_main_imp {
                            let dx_n = x_row[j] - nozzle_x_m;
                            let dy_n = y_row[j] - nozzle_y_m;
                            let r2 = dx_n * dx_n + dy_n * dy_n;
                            if r2 <= cutoff_r2 {
                                r_imp += pre_beta * p_jet_pa * (-r2 * inv_two_sig2).exp();
                            }
                        }
                        if use_side_imp {
                            let dx_s = x_row[j] - side_nozzle_x_m;
                            let dy_s = y_row[j] - side_nozzle_y_m;
                            let r2_s = dx_s * dx_s + dy_s * dy_s;
                            if r2_s <= cutoff_r2 {
                                r_imp += pre_beta * p_jet_side_pa * (-r2_s * inv_two_sig2).exp();
                            }
                        }
                    }
                    let mut r_undercut = 0.0;
                    if use_undercut {
                        let cij = c_row[j];
                        if cij > 0.0 {
                            r_undercut = pre_undercut_coeff * cij;
                        }
                    }
                    let mut r_total = r_shear + r_imp + r_undercut;
                    if r_total < 0.0 {
                        r_total = 0.0;
                    }
                    rate_row[j] = r_total;
                    dose_row[j] += r_total * dt_s;
                }
            },
        );
}

#[allow(clippy::too_many_arguments)]
pub fn update_defects_rs(
    px_m: &mut [f64],
    py_m: &mut [f64],
    adhesion_resistance: &[f64],
    state: &mut [i8],
    u_rand: &[f64],
    instant_rate: &[f64],
    h_m: &[f64],
    ux_m_s: &[f64],
    uy_m_s: &[f64],
    n_grid: usize,
    wafer_radius_m: f64,
    dx_m: f64,
    h_crit_m: f64,
    dt_s: f64,
    redep_coeff: f64,
    redep_factor: f64,
) -> usize {
    if state.is_empty() || n_grid == 0 {
        return 0;
    }
    let inv_dx = 1.0 / dx_m;
    let r2_wafer = wafer_radius_m * wafer_radius_m;

    (
        px_m.par_iter_mut(),
        py_m.par_iter_mut(),
        adhesion_resistance.par_iter(),
        state.par_iter_mut(),
        u_rand.par_iter(),
    )
        .into_par_iter()
        .map(|(px, py, &adh, st_ref, &ur)| {
            let st = *st_ref;
            if st >= 2 {
                return 1usize;
            }
            let x = *px;
            let y = *py;
            let col_j = coord_to_grid_idx(x, wafer_radius_m, inv_dx, n_grid);
            let row_i = coord_to_grid_idx(y, wafer_radius_m, inv_dx, n_grid);
            let grid_idx = row_i * n_grid + col_j;
            let local_rate = instant_rate[grid_idx];

            if st == 0 {
                if local_rate > 0.0 {
                    let k_desorp = local_rate / adh;
                    let p_desorp = 1.0 - (-k_desorp * dt_s).exp();
                    if ur < p_desorp {
                        *st_ref = 1;
                    }
                }
            } else if st == 1 {
                let x_new = x + PARTICLE_SLIP_FACTOR * ux_m_s[grid_idx] * dt_s;
                let y_new = y + PARTICLE_SLIP_FACTOR * uy_m_s[grid_idx] * dt_s;
                *px = x_new;
                *py = y_new;
                if (x_new * x_new + y_new * y_new) > r2_wafer {
                    *st_ref = 2;
                    return 1usize;
                }
                let col_new = coord_to_grid_idx(x_new, wafer_radius_m, inv_dx, n_grid);
                let row_new = coord_to_grid_idx(y_new, wafer_radius_m, inv_dx, n_grid);
                let new_idx = row_new * n_grid + col_new;

                if h_m[new_idx] < h_crit_m {
                    *st_ref = 0;
                } else if redep_coeff > 0.0 {
                    let rate_new = instant_rate[new_idx];
                    let k_redep = redep_coeff * redep_factor * (-rate_new).exp();
                    let p_redep = 1.0 - (-k_redep * dt_s).exp();
                    if ur < p_redep {
                        *st_ref = 0;
                    }
                }
            }
            0usize
        })
        .sum()
}
