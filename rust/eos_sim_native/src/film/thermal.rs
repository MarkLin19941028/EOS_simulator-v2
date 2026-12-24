use crate::film::flux::DRY_EPS_M;

pub const REF_TEMP_K: f64 = 296.15;
pub const THERMAL_H0_W_M2K: f64 = 80.0;
pub const THERMAL_AIRFLOW_COEFF: f64 = 0.5;
pub const THERMAL_OMEGA_COEFF: f64 = 0.05;
pub const THERMAL_H_MIN_M: f64 = 1.0e-6;
pub const THERMAL_H_MEAN_FLOOR_M: f64 = 20.0e-6;
pub const THERMAL_U_CHAR_MIN_M_S: f64 = 0.05;

#[inline(always)]
pub fn local_mobility(
    rho: f64,
    mu_base: f64,
    b_mu: f64,
    auto_temp_scaling: bool,
    t_loc: f64,
) -> f64 {
    let mu_loc = if auto_temp_scaling {
        mu_base * (b_mu * (1.0 / t_loc - 1.0 / REF_TEMP_K)).exp()
    } else {
        mu_base
    };
    (rho / 3.0) / mu_loc
}

/// Update local film temperature `T_film(x, y)` and advection mobility `rho / (3 * mu(T_film))`.
#[allow(clippy::too_many_arguments)]
pub fn update_thermal_and_viscosity(
    h: &[f64],
    t_film_k: &mut [f64],
    mobility: &mut [f64],
    x_m: &[f64],
    y_m: &[f64],
    wafer_mask: &[bool],
    n: usize,
    wafer_radius_m: f64,
    dt_s: f64,
    rho: f64,
    mu_base: f64,
    b_mu: f64,
    auto_temp_scaling: bool,
    t_f: f64,
    t_amb: f64,
    cp: f64,
    v_air: f64,
    omega: f64,
    active_flow: f64,
    nozzle_x_m: f64,
    nozzle_y_m: f64,
    initialized: bool,
    active_side_flow: f64,
    side_nozzle_x_m: f64,
    side_nozzle_y_m: f64,
) {
    let h_eff =
        THERMAL_H0_W_M2K * (1.0 + THERMAL_AIRFLOW_COEFF * v_air + THERMAL_OMEGA_COEFF * omega.abs().sqrt());

    let has_main = active_flow > 0.0;
    let has_side = active_side_flow > 0.0;
    let any_flow = has_main || has_side;
    let mut inv_u_main = 0.0;
    let mut inv_u_side = 0.0;
    let delta_t_f = t_f - t_amb;

    let len = n * n;
    if any_flow {
        let mut h_sum = 0.0;
        let mut n_wet = 0usize;
        for idx in 0..len {
            if wafer_mask[idx] && h[idx] > DRY_EPS_M {
                h_sum += h[idx];
                n_wet += 1;
            }
        }
        let mut h_mean = if n_wet > 0 {
            h_sum / (n_wet as f64)
        } else {
            THERMAL_H_MEAN_FLOOR_M
        };
        if h_mean < THERMAL_H_MEAN_FLOOR_M {
            h_mean = THERMAL_H_MEAN_FLOOR_M;
        }
        let annulus_area = 2.0 * std::f64::consts::PI * wafer_radius_m * h_mean;
        if has_main {
            let u_main = (active_flow / annulus_area).max(THERMAL_U_CHAR_MIN_M_S);
            inv_u_main = 1.0 / u_main;
        }
        if has_side {
            let u_side = (active_side_flow / annulus_area).max(THERMAL_U_CHAR_MIN_M_S);
            inv_u_side = 1.0 / u_side;
        }
    }

    for idx in 0..len {
        if !wafer_mask[idx] {
            t_film_k[idx] = t_amb;
            mobility[idx] = 0.0;
            continue;
        }
        let hij = h[idx];
        let t_loc = if hij > DRY_EPS_M {
            let h_th = hij.max(THERMAL_H_MIN_M);
            let tau_th = (rho * cp * h_th) / h_eff;
            if any_flow {
                let mut decay = 0.0_f64;
                if has_main {
                    let d_main = (x_m[idx] - nozzle_x_m).hypot(y_m[idx] - nozzle_y_m);
                    decay = (-(d_main * inv_u_main) / tau_th).exp();
                }
                if has_side {
                    let d_side = (x_m[idx] - side_nozzle_x_m).hypot(y_m[idx] - side_nozzle_y_m);
                    let side_decay = (-(d_side * inv_u_side) / tau_th).exp();
                    if side_decay > decay {
                        decay = side_decay;
                    }
                }
                t_amb + delta_t_f * decay
            } else {
                let t_cur = if initialized { t_film_k[idx] } else { t_f };
                if dt_s > 0.0 {
                    t_amb + (t_cur - t_amb) * (-dt_s / tau_th).exp()
                } else {
                    t_cur
                }
            }
        } else {
            t_amb
        };
        t_film_k[idx] = t_loc;
        mobility[idx] = local_mobility(rho, mu_base, b_mu, auto_temp_scaling, t_loc);
    }
}
