use rayon::prelude::*;

const DRY_EPS_M: f64 = 1.0e-12;

pub struct EtchingParams {
    pub dt_s: f64,
    pub global_scale: f64,
    pub sat_h_m: f64,
    pub shear_coeff: f64,
    pub imp_bonus: f64,
    pub sigma_m: f64,
    pub has_nozzle: bool,
    pub nozzle_x_m: f64,
    pub nozzle_y_m: f64,
    pub has_side_nozzle: bool,
    pub side_nozzle_x_m: f64,
    pub side_nozzle_y_m: f64,
    pub has_t_film: bool,
    pub arrhenius_b_k: f64,
    pub ref_temp_k: f64,
}

#[inline(always)]
fn nozzle_impingement(
    x: f64,
    y: f64,
    nozzle_x: f64,
    nozzle_y: f64,
    cutoff_r2: f64,
    inv_two_sig2: f64,
) -> f64 {
    let dx = x - nozzle_x;
    let dy = y - nozzle_y;
    let r2 = dx * dx + dy * dy;
    if r2 <= cutoff_r2 {
        (-r2 * inv_two_sig2).exp()
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn accumulate_etching(
    etch: &mut [f64],
    h_m: &[f64],
    tau_w_pa: &[f64],
    c: &[f64],
    t_film_k: &[f64],
    x_m: &[f64],
    y_m: &[f64],
    wafer_mask: &[bool],
    n: usize,
    p: &EtchingParams,
) -> f64 {
    if n == 0 {
        return 0.0;
    }

    let inv_sat_h = if p.sat_h_m > 0.0 { 1.0 / p.sat_h_m } else { 0.0 };
    let imp_excess = (p.imp_bonus - 1.0).max(0.0);
    let use_imp = (p.has_nozzle || p.has_side_nozzle) && (imp_excess > 0.0) && (p.sigma_m > 0.0);
    let inv_two_sig2 = if use_imp {
        1.0 / (2.0 * p.sigma_m * p.sigma_m)
    } else {
        0.0
    };
    let cutoff_r2 = if use_imp {
        let cutoff = 4.5 * p.sigma_m;
        cutoff * cutoff
    } else {
        0.0
    };

    let (total_sum, total_cnt) = etch
        .par_chunks_mut(n)
        .enumerate()
        .map(|(i, etch_row)| {
            let row_off = i * n;
            let mut rsum = 0.0_f64;
            let mut rcnt = 0_usize;

            for (j, etch_cell) in etch_row.iter_mut().enumerate() {
                let idx = row_off + j;
                if !wafer_mask[idx] {
                    continue;
                }
                rcnt += 1;
                let hij = h_m[idx];
                let cij = c[idx];
                if hij > DRY_EPS_M && cij > 0.0 {
                    let sat_factor = if inv_sat_h > 0.0 {
                        (hij * inv_sat_h).tanh()
                    } else {
                        1.0
                    };
                    let tau_ij = tau_w_pa[idx];
                    let shear_factor = if tau_ij > 0.0 {
                        1.0 + p.shear_coeff * tau_ij.cbrt()
                    } else {
                        1.0
                    };
                    let temp_factor = if p.has_t_film && t_film_k[idx] > 0.0 {
                        (p.arrhenius_b_k * (1.0 / p.ref_temp_k - 1.0 / t_film_k[idx])).exp()
                    } else {
                        1.0
                    };
                    let imp_factor = if use_imp {
                        let mut imp_sum = 0.0_f64;
                        if p.has_nozzle {
                            imp_sum += nozzle_impingement(
                                x_m[idx],
                                y_m[idx],
                                p.nozzle_x_m,
                                p.nozzle_y_m,
                                cutoff_r2,
                                inv_two_sig2,
                            );
                        }
                        if p.has_side_nozzle {
                            imp_sum += nozzle_impingement(
                                x_m[idx],
                                y_m[idx],
                                p.side_nozzle_x_m,
                                p.side_nozzle_y_m,
                                cutoff_r2,
                                inv_two_sig2,
                            );
                        }
                        1.0 + imp_excess * imp_sum
                    } else {
                        1.0
                    };

                    let rate =
                        p.global_scale * cij * temp_factor * sat_factor * shear_factor * imp_factor;
                    if rate > 0.0 {
                        *etch_cell += rate * p.dt_s;
                    }
                }
                rsum += *etch_cell;
            }

            (rsum, rcnt)
        })
        .reduce(|| (0.0, 0), |(s1, c1), (s2, c2)| (s1 + s2, c1 + c2));

    if total_cnt > 0 {
        total_sum / (total_cnt as f64)
    } else {
        0.0
    }
}
