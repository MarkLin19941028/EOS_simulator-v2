use crate::topology::GridTopology;

pub const DRY_EPS_M: f64 = 1.0e-12;
pub const MIN_CFL_DT_S: f64 = 1.0e-9;
pub const INITIAL_WETTING_MAX_DT_S: f64 = 0.01;
pub const AXIAL_STENCIL_WEIGHT: f64 = 2.0 / 3.0;
pub const DIAG_STENCIL_WEIGHT: f64 = 1.0 / 3.0;
pub const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
pub const DIAG_DIV_WEIGHT: f64 = DIAG_STENCIL_WEIGHT * INV_SQRT2;

#[inline(always)]
pub fn van_leer_branchless(a: f64, b: f64) -> f64 {
    let p = a * b;
    let pos = p > 0.0;
    let denom = if pos { a + b } else { 1.0 };
    if pos { (2.0 * p) / denom } else { 0.0 }
}

#[inline(always)]
pub fn interior_face_h_flux_branchless(
    h_ll: f64,
    h_left: f64,
    h_right: f64,
    h_rr: f64,
    a_face: f64,
    mob_f: f64,
    lg: f64,
    inv_dx: f64,
) -> f64 {
    let is_pos = a_face >= 0.0;
    let da = if is_pos { h_left - h_ll } else { h_right - h_rr };
    let db = if is_pos { h_right - h_left } else { h_left - h_right };
    let h_base = if is_pos { h_left } else { h_right };
    let slope = van_leer_branchless(da, db);
    let h_up = (h_base + 0.5 * slope).max(0.0);
    let q_adv = mob_f * a_face * (h_up * h_up * h_up);
    let h_face = 0.5 * (h_left + h_right);
    let q_lvl = -mob_f * lg * (h_face * h_face * h_face) * (h_right - h_left) * inv_dx;
    q_adv + q_lvl
}

#[inline(always)]
pub fn interior_face_flux_branchless(
    h_ll: f64,
    h_left: f64,
    h_right: f64,
    h_rr: f64,
    c_left: f64,
    c_right: f64,
    a_face: f64,
    mob_f: f64,
    lg: f64,
    inv_dx: f64,
) -> (f64, f64) {
    let flux = interior_face_h_flux_branchless(
        h_ll, h_left, h_right, h_rr, a_face, mob_f, lg, inv_dx,
    );
    let c_up = if flux >= 0.0 { c_left } else { c_right };
    (flux, flux * c_up)
}

#[inline(always)]
pub fn rim_outflow_rate(hij: f64, a_face: f64, outward_sign: f64, mob_ij: f64) -> f64 {
    let q_out = outward_sign * mob_ij * a_face * (hij * hij * hij);
    if q_out > 0.0 {
        q_out
    } else {
        0.0
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn face_accel(
    omega2: f64,
    coord_face: f64,
    has_jet: bool,
    jet_accel_scale: f64,
    nozzle_coord: f64,
    w_face: f64,
    has_side_jet: bool,
    side_jet_accel_scale: f64,
    side_nozzle_coord: f64,
    w_side_face: f64,
) -> f64 {
    let mut acc = omega2 * coord_face;
    if has_jet {
        acc += jet_accel_scale * (coord_face - nozzle_coord) * w_face;
    }
    if has_side_jet {
        acc += side_jet_accel_scale * (coord_face - side_nozzle_coord) * w_side_face;
    }
    acc
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn diag_face_accel(
    omega2: f64,
    x_face: f64,
    y_face: f64,
    sx: f64,
    sy: f64,
    has_jet: bool,
    jet_accel_scale: f64,
    nozzle_x_m: f64,
    nozzle_y_m: f64,
    w_face: f64,
    has_side_jet: bool,
    side_jet_accel_scale: f64,
    side_nozzle_x_m: f64,
    side_nozzle_y_m: f64,
    w_side_face: f64,
) -> f64 {
    let mut acc = omega2 * (sx * x_face + sy * y_face);
    if has_jet {
        acc += jet_accel_scale * (sx * (x_face - nozzle_x_m) + sy * (y_face - nozzle_y_m)) * w_face;
    }
    if has_side_jet {
        acc += side_jet_accel_scale
            * (sx * (x_face - side_nozzle_x_m) + sy * (y_face - side_nozzle_y_m))
            * w_side_face;
    }
    acc * INV_SQRT2
}

#[inline(always)]
pub fn dual_injection_factors(
    active_flow: f64,
    active_side_flow: f64,
    total_w_main: f64,
    total_w_side: f64,
    dt_sub: f64,
    cell_area: f64,
) -> (f64, f64, bool, bool, f64, f64) {
    let inj_vol_main = if active_flow > 0.0 {
        active_flow * dt_sub
    } else {
        0.0
    };
    let inj_vol_side = if active_side_flow > 0.0 {
        active_side_flow * dt_sub
    } else {
        0.0
    };
    let injected_delta = inj_vol_main + inj_vol_side;
    let use_main = active_flow > 0.0 && total_w_main > 1.0e-30;
    let use_side = active_side_flow > 0.0 && total_w_side > 1.0e-30;
    let mut spun_off_delta = 0.0;
    if active_flow > 0.0 && !use_main {
        spun_off_delta += inj_vol_main;
    }
    if active_side_flow > 0.0 && !use_side {
        spun_off_delta += inj_vol_side;
    }
    let dh_main_factor = if use_main {
        (inj_vol_main / cell_area) / total_w_main
    } else {
        0.0
    };
    let dh_side_factor = if use_side {
        (inj_vol_side / cell_area) / total_w_side
    } else {
        0.0
    };
    (
        injected_delta,
        spun_off_delta,
        use_main,
        use_side,
        dh_main_factor,
        dh_side_factor,
    )
}

pub fn fill_gaussian_weights(
    topo: &GridTopology,
    weights_buf: &mut [f64],
    x_m: &[f64],
    y_m: &[f64],
    nozzle_x_m: f64,
    nozzle_y_m: f64,
    sigma_m: f64,
) -> f64 {
    let n = topo.n;
    let inv_two_sig2 = 1.0 / (2.0 * sigma_m * sigma_m);
    let cutoff_r2 = (4.5 * sigma_m) * (4.5 * sigma_m);
    let mut total_w = 0.0;
    for i in 0..n {
        let (j0, j1) = topo.row_spans[i];
        let row_off = i * n;
        for j in j0..j1 {
            let idx = row_off + j;
            if topo.mask[idx] == 0 {
                weights_buf[idx] = 0.0;
                continue;
            }
            let dx_n = x_m[idx] - nozzle_x_m;
            let dy_n = y_m[idx] - nozzle_y_m;
            let r2 = dx_n * dx_n + dy_n * dy_n;
            if r2 <= cutoff_r2 {
                let w = (-r2 * inv_two_sig2).exp();
                weights_buf[idx] = w;
                total_w += w;
            } else {
                weights_buf[idx] = 0.0;
            }
        }
    }
    total_w
}

#[cfg(test)]
mod tests {
    use super::{dual_injection_factors, rim_outflow_rate, van_leer_branchless};

    #[test]
    fn van_leer_branchless_zero_and_opposite_sign_gradients_never_nan() {
        assert_eq!(van_leer_branchless(0.0, 0.0), 0.0);
        assert_eq!(van_leer_branchless(0.0, 1.5), 0.0);
        assert_eq!(van_leer_branchless(-2.0, 0.0), 0.0);
        assert_eq!(van_leer_branchless(1.0, -1.0), 0.0);
        assert_eq!(van_leer_branchless(-3.0, 2.0), 0.0);
        for &(a, b) in &[(1.0, 3.0), (-1.0, -3.0), (1e-18, 1e-18), (-1e-300, -1e-300)] {
            let v = van_leer_branchless(a, b);
            assert!(v.is_finite(), "non-finite for ({a}, {b}): {v}");
            assert_eq!(v, (2.0 * a * b) / (a + b));
        }
    }

    #[test]
    fn dual_injection_factors_routes_off_wafer_flow_to_spun_off() {
        let (inj, spun, use_m, use_s, dhm, dhs) =
            dual_injection_factors(2.0e-5, 1.0e-5, 0.0, 1.0e-31, 0.01, 1.0e-6);
        assert!(!use_m);
        assert!(!use_s);
        assert_eq!(dhm, 0.0);
        assert_eq!(dhs, 0.0);
        assert!((inj - 3.0e-7).abs() < 1e-18);
        assert!((spun - inj).abs() < 1e-18);

        let (inj2, spun2, use_m2, use_s2, dhm2, dhs2) =
            dual_injection_factors(2.0e-5, 1.0e-5, 2.0, 0.0, 0.01, 1.0e-6);
        assert!(use_m2);
        assert!(!use_s2);
        assert!((inj2 - 3.0e-7).abs() < 1e-18);
        assert!((spun2 - 1.0e-7).abs() < 1e-18);
        assert!((dhm2 - 0.1).abs() < 1e-15);
        assert_eq!(dhs2, 0.0);
    }

    #[test]
    fn rim_outflow_rate_clamps_inward_flow_to_zero() {
        let q_out = rim_outflow_rate(2.0e-3, 10.0, 1.0, 3.0);
        assert!((q_out - 3.0 * 10.0 * 8.0e-9).abs() < 1e-20);
        assert_eq!(rim_outflow_rate(2.0e-3, -10.0, 1.0, 3.0), 0.0);
        assert_eq!(rim_outflow_rate(2.0e-3, 10.0, -1.0, 3.0), 0.0);
        assert_eq!(rim_outflow_rate(0.0, 10.0, 1.0, 3.0), 0.0);
    }
}
