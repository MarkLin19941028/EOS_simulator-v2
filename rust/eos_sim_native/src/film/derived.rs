use rayon::prelude::*;

use crate::film::flux::DRY_EPS_M;

/// Recompute depth-averaged velocity `(ux, uy)` and wall shear stress `tau_w` in parallel.
#[allow(clippy::too_many_arguments)]
pub fn compute_derived_fields(
    h: &[f64],
    ux: &mut [f64],
    uy: &mut [f64],
    tau_w: &mut [f64],
    mobility: &[f64],
    x_m: &[f64],
    y_m: &[f64],
    wafer_mask: &[bool],
    n: usize,
    dx: f64,
    rho: f64,
    omega: f64,
    g_eff: f64,
    leveling_coeff: f64,
) {
    let inv_2dx = 1.0 / (2.0 * dx);
    let inv_dx = 1.0 / dx;
    let omega2 = omega * omega;
    let lg = leveling_coeff * g_eff;

    ux.par_chunks_mut(n)
        .zip(uy.par_chunks_mut(n))
        .zip(tau_w.par_chunks_mut(n))
        .enumerate()
        .for_each(|(i, ((ux_row, uy_row), tau_row))| {
            let row_off = i * n;
            let has_n_row = i + 1 < n;
            let has_s_row = i > 0;
            for j in 0..n {
                let idx = row_off + j;
                if !wafer_mask[idx] {
                    ux_row[j] = 0.0;
                    uy_row[j] = 0.0;
                    tau_row[j] = 0.0;
                    continue;
                }
                let hij = h[idx];
                if hij <= DRY_EPS_M {
                    ux_row[j] = 0.0;
                    uy_row[j] = 0.0;
                    tau_row[j] = 0.0;
                    continue;
                }

                let has_e = j + 1 < n && wafer_mask[idx + 1];
                let has_w = j > 0 && wafer_mask[idx - 1];
                let dh_dx = if has_e && has_w {
                    (h[idx + 1] - h[idx - 1]) * inv_2dx
                } else if has_e {
                    (h[idx + 1] - hij) * inv_dx
                } else if has_w {
                    (hij - h[idx - 1]) * inv_dx
                } else {
                    0.0
                };

                let has_n = has_n_row && wafer_mask[idx + n];
                let has_s = has_s_row && wafer_mask[idx - n];
                let dh_dy = if has_n && has_s {
                    (h[idx + n] - h[idx - n]) * inv_2dx
                } else if has_n {
                    (h[idx + n] - hij) * inv_dx
                } else if has_s {
                    (hij - h[idx - n]) * inv_dx
                } else {
                    0.0
                };

                let ax = omega2 * x_m[idx] - lg * dh_dx;
                let ay = omega2 * y_m[idx] - lg * dh_dy;
                let vel_factor = mobility[idx] * (hij * hij);
                ux_row[j] = vel_factor * ax;
                uy_row[j] = vel_factor * ay;
                tau_row[j] = rho * hij * ax.hypot(ay);
            }
        });
}
