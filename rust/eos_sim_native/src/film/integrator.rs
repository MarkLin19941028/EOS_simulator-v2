use rayon::prelude::*;

use crate::film::flux::{
    diag_face_accel, dual_injection_factors, face_accel, fill_gaussian_weights,
    interior_face_flux_branchless, interior_face_h_flux_branchless, rim_outflow_rate,
    AXIAL_STENCIL_WEIGHT, DIAG_DIV_WEIGHT, DRY_EPS_M, INITIAL_WETTING_MAX_DT_S, MIN_CFL_DT_S,
};
use crate::film::precompute::{DerivedForcing, MacroFaceCoeffs};
pub use crate::film::precompute::StepParams;
use crate::topology::GridTopology;

pub struct ScratchBuffers {
    pub h_cur: Vec<f64>,
    pub h_nxt: Vec<f64>,
    pub c_cur: Vec<f64>,
    pub c_nxt: Vec<f64>,
    pub weights: Vec<f64>,
    pub side_weights: Vec<f64>,
    // Serial scatter accumulators
    pub net_flux: Vec<f64>,
    pub net_c_flux: Vec<f64>,
    // Parallel 2-pass face buffers (SoA for SIMD auto-vectorization)
    pub fe: Vec<f64>,
    pub fn_: Vec<f64>,
    pub fne: Vec<f64>,
    pub fnw: Vec<f64>,
    pub fce: Vec<f64>,
    pub fcn: Vec<f64>,
    pub fcne: Vec<f64>,
    pub fcnw: Vec<f64>,
}

impl ScratchBuffers {
    pub fn new(n: usize) -> Self {
        let len = n * n;
        Self {
            h_cur: vec![0.0; len],
            h_nxt: vec![0.0; len],
            c_cur: vec![0.0; len],
            c_nxt: vec![0.0; len],
            weights: vec![0.0; len],
            side_weights: vec![0.0; len],
            net_flux: vec![0.0; len],
            net_c_flux: vec![0.0; len],
            fe: vec![0.0; len],
            fn_: vec![0.0; len],
            fne: vec![0.0; len],
            fnw: vec![0.0; len],
            fce: vec![0.0; len],
            fcn: vec![0.0; len],
            fcne: vec![0.0; len],
            fcnw: vec![0.0; len],
        }
    }
}

#[inline(always)]
fn prepare_macro_step(
    topo: &GridTopology,
    x_m: &[f64],
    y_m: &[f64],
    mobility: &[f64],
    coeffs: &mut MacroFaceCoeffs,
    bufs: &mut ScratchBuffers,
    p: &StepParams,
    d: &DerivedForcing,
) -> (f64, f64, f64, f64) {
    let total_w = if p.active_flow > 0.0 {
        fill_gaussian_weights(
            topo,
            &mut bufs.weights,
            x_m,
            y_m,
            p.nozzle_x_m,
            p.nozzle_y_m,
            p.sigma_m,
        )
    } else {
        0.0
    };
    let total_w_side = if p.active_side_flow > 0.0 {
        fill_gaussian_weights(
            topo,
            &mut bufs.side_weights,
            x_m,
            y_m,
            p.side_nozzle_x_m,
            p.side_nozzle_y_m,
            p.sigma_m,
        )
    } else {
        0.0
    };

    coeffs.precompute_forcing(topo, x_m, y_m, &bufs.weights, &bufs.side_weights, p, d);
    coeffs.precompute_mobility_and_cfl(
        topo,
        mobility,
        x_m,
        y_m,
        &bufs.weights,
        &bufs.side_weights,
        p,
        d,
    );

    let (wave_max, diff_max) = compute_wave_diff_max(topo, &bufs.h_cur, coeffs);
    (total_w, total_w_side, wave_max, diff_max)
}

#[inline(always)]
fn compute_wave_diff_max(topo: &GridTopology, h: &[f64], coeffs: &MacroFaceCoeffs) -> (f64, f64) {
    let n = topo.n;
    let mut wave_max = 0.0;
    let mut diff_max = 0.0;
    for i in 0..n {
        let (j0, j1) = topo.row_spans[i];
        let row_off = i * n;
        for j in j0..j1 {
            let idx = row_off + j;
            if topo.mask[idx] == 0 {
                continue;
            }
            let hij = h[idx];
            if hij <= DRY_EPS_M {
                continue;
            }
            let h2 = hij * hij;
            let wave = coeffs.wave_coeff[idx] * h2;
            let diff = coeffs.diff_coeff[idx] * h2 * hij;
            if wave > wave_max {
                wave_max = wave;
            }
            if diff > diff_max {
                diff_max = diff;
            }
        }
    }
    (wave_max, diff_max)
}

#[inline(always)]
fn apply_injection<const TRACK_CHEM: bool>(
    topo: &GridTopology,
    bufs: &mut ScratchBuffers,
    coeffs: &MacroFaceCoeffs,
    use_main: bool,
    use_side: bool,
    dh_main_factor: f64,
    dh_side_factor: f64,
    inlet_activity: f64,
) -> (f64, f64) {
    let n = topo.n;
    let mut wave_max = 0.0;
    let mut diff_max = 0.0;
    for i in 0..n {
        let (j0, j1) = topo.row_spans[i];
        let row_off = i * n;
        for j in j0..j1 {
            let idx = row_off + j;
            if topo.mask[idx] == 0 {
                continue;
            }
            let w = if use_main { bufs.weights[idx] } else { 0.0 };
            let ws = if use_side { bufs.side_weights[idx] } else { 0.0 };
            let mut hij = bufs.h_cur[idx];
            let dh = (if w > 0.0 { dh_main_factor * w } else { 0.0 })
                + (if ws > 0.0 { dh_side_factor * ws } else { 0.0 });
            if dh > 0.0 {
                let h_next = hij + dh;
                if TRACK_CHEM {
                    let mut c_val = (hij * bufs.c_cur[idx] + dh * inlet_activity) / h_next;
                    if c_val < 0.0 {
                        c_val = 0.0;
                    }
                    bufs.c_cur[idx] = c_val;
                }
                bufs.h_cur[idx] = h_next;
                hij = h_next;
            }
            if hij > DRY_EPS_M {
                let h2 = hij * hij;
                let wave = coeffs.wave_coeff[idx] * h2;
                let diff = coeffs.diff_coeff[idx] * h2 * hij;
                if wave > wave_max {
                    wave_max = wave;
                }
                if diff > diff_max {
                    diff_max = diff;
                }
            }
        }
    }
    (wave_max, diff_max)
}

#[inline(always)]
fn h_neighbor(h: &[f64], topo: &GridTopology, i: isize, j: isize, fallback: f64) -> f64 {
    if topo.in_wafer(i, j) {
        h[(i as usize) * topo.n + (j as usize)]
    } else {
        fallback
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compute_core_face_dir<const TRACK_CHEM: bool>(
    jc0: usize,
    jc1: usize,
    h_ll: &[f64],
    h_0: &[f64],
    h_r: &[f64],
    h_rr: &[f64],
    c_0: &[f64],
    c_r: &[f64],
    a_r: &[f64],
    m_r: &[f64],
    lg: f64,
    inv_d: f64,
    f_out: &mut [f64],
    fc_out: &mut [f64],
) {
    if TRACK_CHEM {
        for j in jc0..jc1 {
            let (v, vc) = interior_face_flux_branchless(
                h_ll[j], h_0[j], h_r[j], h_rr[j], c_0[j], c_r[j], a_r[j], m_r[j], lg, inv_d,
            );
            f_out[j] = v;
            fc_out[j] = vc;
        }
    } else {
        for j in jc0..jc1 {
            f_out[j] = interior_face_h_flux_branchless(
                h_ll[j], h_0[j], h_r[j], h_rr[j], a_r[j], m_r[j], lg, inv_d,
            );
        }
    }
}

#[inline(always)]
fn advance_cfl_driver<const TRACK_CHEM: bool, F>(
    topo: &GridTopology,
    x_m: &[f64],
    y_m: &[f64],
    mobility: &[f64],
    coeffs: &mut MacroFaceCoeffs,
    bufs: &mut ScratchBuffers,
    p: &StepParams,
    mut substep_fn: F,
) -> (f64, f64, f64, i64)
where
    F: FnMut(
        &GridTopology,
        &[f64],
        &[f64],
        &[f64],
        &MacroFaceCoeffs,
        &mut ScratchBuffers,
        &StepParams,
        &DerivedForcing,
        f64,
        f64,
        f64,
    ) -> (f64, f64, f64, f64),
{
    if !(p.dt_total > 1.0e-12) {
        return (0.0, 0.0, 0.0, 0);
    }
    let d = DerivedForcing::from_params(p);
    let any_flow = p.active_flow > 0.0 || p.active_side_flow > 0.0;

    let (total_w, total_w_side, mut wave_max, mut diff_max) =
        prepare_macro_step(topo, x_m, y_m, mobility, coeffs, bufs, p, &d);

    let mut injected_total = 0.0;
    let mut spun_off_total = 0.0;
    let mut evap_total = 0.0;
    let mut substeps: i64 = 0;

    let mut remaining_dt = p.dt_total;
    while remaining_dt > 1.0e-12 {
        let rate_max = wave_max * d.inv_dx + 4.0 * diff_max * d.inv_dx * d.inv_dx;
        let mut dt_sub = if rate_max > 0.0 {
            remaining_dt.min((p.cfl_max / rate_max).max(MIN_CFL_DT_S))
        } else if any_flow {
            remaining_dt.min(INITIAL_WETTING_MAX_DT_S)
        } else {
            remaining_dt
        };

        if any_flow {
            if dt_sub > INITIAL_WETTING_MAX_DT_S {
                dt_sub = INITIAL_WETTING_MAX_DT_S;
            }
            let (inj_delta, spun_delta, use_main, use_side, dh_main_factor, dh_side_factor) =
                dual_injection_factors(
                    p.active_flow,
                    p.active_side_flow,
                    total_w,
                    total_w_side,
                    dt_sub,
                    d.cell_area,
                );
            injected_total += inj_delta;
            spun_off_total += spun_delta;
            if use_main || use_side {
                let (wmax, dmax) = apply_injection::<TRACK_CHEM>(
                    topo,
                    bufs,
                    coeffs,
                    use_main,
                    use_side,
                    dh_main_factor,
                    dh_side_factor,
                    p.inlet_activity,
                );
                wave_max = wmax;
                diff_max = dmax;
            }
        }

        let mut flux_rem = dt_sub;
        while flux_rem > 1.0e-12 {
            let rate_post = wave_max * d.inv_dx + 4.0 * diff_max * d.inv_dx * d.inv_dx;
            let dt_flux = if rate_post > 0.0 {
                flux_rem.min((p.cfl_max / rate_post).max(MIN_CFL_DT_S))
            } else {
                flux_rem
            };

            let dt_over_dx = dt_flux * d.inv_dx;
            let evap_max = p.eff_evap_m_s * dt_flux;
            let age_decay = if TRACK_CHEM && p.tau_chem_s > 0.0 {
                (-dt_flux / p.tau_chem_s).exp()
            } else {
                0.0
            };

            let (next_wave_max, next_diff_max, spun_rate_step, evap_depth_step) = substep_fn(
                topo, x_m, y_m, mobility, coeffs, bufs, p, &d, dt_over_dx, evap_max, age_decay,
            );

            std::mem::swap(&mut bufs.h_cur, &mut bufs.h_nxt);
            if TRACK_CHEM {
                std::mem::swap(&mut bufs.c_cur, &mut bufs.c_nxt);
            }
            spun_off_total += spun_rate_step * p.dx * dt_flux;
            evap_total += evap_depth_step * d.cell_area;
            wave_max = next_wave_max;
            diff_max = next_diff_max;
            substeps += 1;
            flux_rem -= dt_flux;
        }

        remaining_dt -= dt_sub;
    }

    (injected_total, spun_off_total, evap_total, substeps)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn scatter_positive_face<const TRACK_CHEM: bool>(
    h_ll: f64,
    hij: f64,
    h_r: f64,
    h_rr: f64,
    cij: f64,
    c_r: f64,
    a_f: f64,
    mob_f: f64,
    lg: f64,
    inv_d: f64,
    weight: f64,
    idx: usize,
    idx_r: usize,
    nf: &mut [f64],
    ncf: &mut [f64],
) {
    if TRACK_CHEM {
        let (f, fc) = interior_face_flux_branchless(
            h_ll, hij, h_r, h_rr, cij, c_r, a_f, mob_f, lg, inv_d,
        );
        let wf = weight * f;
        let wcf = weight * fc;
        nf[idx] += wf;
        nf[idx_r] -= wf;
        ncf[idx] += wcf;
        ncf[idx_r] -= wcf;
    } else {
        let f = interior_face_h_flux_branchless(h_ll, hij, h_r, h_rr, a_f, mob_f, lg, inv_d);
        let wf = weight * f;
        nf[idx] += wf;
        nf[idx_r] -= wf;
    }
}

/// Face-based serial in-place scatter CFL integrator.
pub fn advance_cfl_serial<const TRACK_CHEM: bool>(
    topo: &GridTopology,
    x_m: &[f64],
    y_m: &[f64],
    mobility: &[f64],
    coeffs: &mut MacroFaceCoeffs,
    bufs: &mut ScratchBuffers,
    p: &StepParams,
) -> (f64, f64, f64, i64) {
    advance_cfl_driver::<TRACK_CHEM, _>(
        topo,
        x_m,
        y_m,
        mobility,
        coeffs,
        bufs,
        p,
        |topo, x_m, y_m, mob, coeffs, bufs, p, d, dt_over_dx, evap_max, age_decay| {
            let n = topo.n;

            // Zero flux accumulators only on wafer row spans.
            for i in 0..n {
                let (j0, j1) = topo.row_spans[i];
                if j0 >= j1 {
                    continue;
                }
                let row_off = i * n;
                bufs.net_flux[row_off + j0..row_off + j1].fill(0.0);
                if TRACK_CHEM {
                    bufs.net_c_flux[row_off + j0..row_off + j1].fill(0.0);
                }
            }

            let h = &bufs.h_cur;
            let c = &bufs.c_cur;
            let nf = &mut bufs.net_flux;
            let ncf = &mut bufs.net_c_flux;
            let mut spun_rate_step = 0.0;

            // 1. Branchless Core Loop: 4 positive faces (E, N, NE, NW) per cell.
            for i in 0..n {
                let (jc0, jc1) = topo.core_spans[i];
                if jc0 >= jc1 {
                    continue;
                }
                let row_off = i * n;
                for j in jc0..jc1 {
                    let idx = row_off + j;
                    let hij = h[idx];
                    let cij = if TRACK_CHEM { c[idx] } else { 0.0 };

                    let idx_e = idx + 1;
                    scatter_positive_face::<TRACK_CHEM>(
                        h[idx - 1],
                        hij,
                        h[idx_e],
                        h[idx + 2],
                        cij,
                        if TRACK_CHEM { c[idx_e] } else { 0.0 },
                        coeffs.a_e[idx],
                        coeffs.mob_e[idx],
                        d.lg,
                        d.inv_dx,
                        AXIAL_STENCIL_WEIGHT,
                        idx,
                        idx_e,
                        nf,
                        ncf,
                    );
                    let idx_n = idx + n;
                    scatter_positive_face::<TRACK_CHEM>(
                        h[idx - n],
                        hij,
                        h[idx_n],
                        h[idx + 2 * n],
                        cij,
                        if TRACK_CHEM { c[idx_n] } else { 0.0 },
                        coeffs.a_n[idx],
                        coeffs.mob_n[idx],
                        d.lg,
                        d.inv_dx,
                        AXIAL_STENCIL_WEIGHT,
                        idx,
                        idx_n,
                        nf,
                        ncf,
                    );
                    let idx_ne = idx + n + 1;
                    scatter_positive_face::<TRACK_CHEM>(
                        h[idx - n - 1],
                        hij,
                        h[idx_ne],
                        h[idx + 2 * n + 2],
                        cij,
                        if TRACK_CHEM { c[idx_ne] } else { 0.0 },
                        coeffs.a_ne[idx],
                        coeffs.mob_ne[idx],
                        d.lg,
                        d.inv_d_diag,
                        DIAG_DIV_WEIGHT,
                        idx,
                        idx_ne,
                        nf,
                        ncf,
                    );
                    let idx_nw = idx + n - 1;
                    scatter_positive_face::<TRACK_CHEM>(
                        h[idx - n + 1],
                        hij,
                        h[idx_nw],
                        h[idx + 2 * n - 2],
                        cij,
                        if TRACK_CHEM { c[idx_nw] } else { 0.0 },
                        coeffs.a_nw[idx],
                        coeffs.mob_nw[idx],
                        d.lg,
                        d.inv_d_diag,
                        DIAG_DIV_WEIGHT,
                        idx,
                        idx_nw,
                        nf,
                        ncf,
                    );
                }
            }

            // 2. Rim Band Loop: boundary MUSCL fallbacks + rim outflows.
            for &(i, j) in &topo.rim_cells {
                let ii = i as isize;
                let jj = j as isize;
                let idx = i * n + j;
                let hij = h[idx];
                let cij = if TRACK_CHEM { c[idx] } else { 0.0 };
                let mob_ij = mob[idx];
                let x_ij = x_m[idx];
                let y_ij = y_m[idx];
                let w_ij = if d.has_jet { bufs.weights[idx] } else { 0.0 };
                let ws_ij = if d.has_side_jet {
                    bufs.side_weights[idx]
                } else {
                    0.0
                };

                // Positive East
                if topo.in_wafer(ii, jj + 1) {
                    let idx_e = idx + 1;
                    let h_r = h[idx_e];
                    scatter_positive_face::<TRACK_CHEM>(
                        h_neighbor(h, topo, ii, jj - 1, hij),
                        hij,
                        h_r,
                        h_neighbor(h, topo, ii, jj + 2, h_r),
                        cij,
                        if TRACK_CHEM { c[idx_e] } else { 0.0 },
                        coeffs.a_e[idx],
                        coeffs.mob_e[idx],
                        d.lg,
                        d.inv_dx,
                        AXIAL_STENCIL_WEIGHT,
                        idx,
                        idx_e,
                        nf,
                        ncf,
                    );
                } else {
                    let q =
                        AXIAL_STENCIL_WEIGHT * rim_outflow_rate(hij, coeffs.a_e[idx], 1.0, mob_ij);
                    nf[idx] += q;
                    if TRACK_CHEM {
                        ncf[idx] += q * cij;
                    }
                    spun_rate_step += q;
                }

                // Positive North
                if topo.in_wafer(ii + 1, jj) {
                    let idx_n = idx + n;
                    let h_r = h[idx_n];
                    scatter_positive_face::<TRACK_CHEM>(
                        h_neighbor(h, topo, ii - 1, jj, hij),
                        hij,
                        h_r,
                        h_neighbor(h, topo, ii + 2, jj, h_r),
                        cij,
                        if TRACK_CHEM { c[idx_n] } else { 0.0 },
                        coeffs.a_n[idx],
                        coeffs.mob_n[idx],
                        d.lg,
                        d.inv_dx,
                        AXIAL_STENCIL_WEIGHT,
                        idx,
                        idx_n,
                        nf,
                        ncf,
                    );
                } else {
                    let q =
                        AXIAL_STENCIL_WEIGHT * rim_outflow_rate(hij, coeffs.a_n[idx], 1.0, mob_ij);
                    nf[idx] += q;
                    if TRACK_CHEM {
                        ncf[idx] += q * cij;
                    }
                    spun_rate_step += q;
                }

                // Positive Northeast
                if topo.in_wafer(ii + 1, jj + 1) {
                    let idx_ne = idx + n + 1;
                    let h_r = h[idx_ne];
                    scatter_positive_face::<TRACK_CHEM>(
                        h_neighbor(h, topo, ii - 1, jj - 1, hij),
                        hij,
                        h_r,
                        h_neighbor(h, topo, ii + 2, jj + 2, h_r),
                        cij,
                        if TRACK_CHEM { c[idx_ne] } else { 0.0 },
                        coeffs.a_ne[idx],
                        coeffs.mob_ne[idx],
                        d.lg,
                        d.inv_d_diag,
                        DIAG_DIV_WEIGHT,
                        idx,
                        idx_ne,
                        nf,
                        ncf,
                    );
                } else {
                    let q = DIAG_DIV_WEIGHT * rim_outflow_rate(hij, coeffs.a_ne[idx], 1.0, mob_ij);
                    nf[idx] += q;
                    if TRACK_CHEM {
                        ncf[idx] += q * cij;
                    }
                    spun_rate_step += q;
                }

                // Positive Northwest
                if topo.in_wafer(ii + 1, jj - 1) {
                    let idx_nw = idx + n - 1;
                    let h_r = h[idx_nw];
                    scatter_positive_face::<TRACK_CHEM>(
                        h_neighbor(h, topo, ii - 1, jj + 1, hij),
                        hij,
                        h_r,
                        h_neighbor(h, topo, ii + 2, jj - 2, h_r),
                        cij,
                        if TRACK_CHEM { c[idx_nw] } else { 0.0 },
                        coeffs.a_nw[idx],
                        coeffs.mob_nw[idx],
                        d.lg,
                        d.inv_d_diag,
                        DIAG_DIV_WEIGHT,
                        idx,
                        idx_nw,
                        nf,
                        ncf,
                    );
                } else {
                    let q = DIAG_DIV_WEIGHT * rim_outflow_rate(hij, coeffs.a_nw[idx], 1.0, mob_ij);
                    nf[idx] += q;
                    if TRACK_CHEM {
                        ncf[idx] += q * cij;
                    }
                    spun_rate_step += q;
                }

                // Negative faces: ONLY add rim outflow when neighbor is outside wafer_mask.
                if !topo.in_wafer(ii, jj - 1) {
                    let a_w = face_accel(
                        d.omega2,
                        x_ij - d.half_dx,
                        d.has_jet,
                        d.eff_jet_scale,
                        p.nozzle_x_m,
                        w_ij,
                        d.has_side_jet,
                        d.eff_side_jet_scale,
                        p.side_nozzle_x_m,
                        ws_ij,
                    );
                    let q = AXIAL_STENCIL_WEIGHT * rim_outflow_rate(hij, a_w, -1.0, mob_ij);
                    nf[idx] += q;
                    if TRACK_CHEM {
                        ncf[idx] += q * cij;
                    }
                    spun_rate_step += q;
                }
                if !topo.in_wafer(ii - 1, jj) {
                    let a_s = face_accel(
                        d.omega2,
                        y_ij - d.half_dx,
                        d.has_jet,
                        d.eff_jet_scale,
                        p.nozzle_y_m,
                        w_ij,
                        d.has_side_jet,
                        d.eff_side_jet_scale,
                        p.side_nozzle_y_m,
                        ws_ij,
                    );
                    let q = AXIAL_STENCIL_WEIGHT * rim_outflow_rate(hij, a_s, -1.0, mob_ij);
                    nf[idx] += q;
                    if TRACK_CHEM {
                        ncf[idx] += q * cij;
                    }
                    spun_rate_step += q;
                }
                if !topo.in_wafer(ii - 1, jj - 1) {
                    let a_sw = diag_face_accel(
                        d.omega2,
                        x_ij - d.half_dx,
                        y_ij - d.half_dx,
                        1.0,
                        1.0,
                        d.has_jet,
                        d.eff_jet_scale,
                        p.nozzle_x_m,
                        p.nozzle_y_m,
                        w_ij,
                        d.has_side_jet,
                        d.eff_side_jet_scale,
                        p.side_nozzle_x_m,
                        p.side_nozzle_y_m,
                        ws_ij,
                    );
                    let q = DIAG_DIV_WEIGHT * rim_outflow_rate(hij, a_sw, -1.0, mob_ij);
                    nf[idx] += q;
                    if TRACK_CHEM {
                        ncf[idx] += q * cij;
                    }
                    spun_rate_step += q;
                }
                if !topo.in_wafer(ii - 1, jj + 1) {
                    let a_se = diag_face_accel(
                        d.omega2,
                        x_ij + d.half_dx,
                        y_ij - d.half_dx,
                        -1.0,
                        1.0,
                        d.has_jet,
                        d.eff_jet_scale,
                        p.nozzle_x_m,
                        p.nozzle_y_m,
                        w_ij,
                        d.has_side_jet,
                        d.eff_side_jet_scale,
                        p.side_nozzle_x_m,
                        p.side_nozzle_y_m,
                        ws_ij,
                    );
                    let q = DIAG_DIV_WEIGHT * rim_outflow_rate(hij, a_se, -1.0, mob_ij);
                    nf[idx] += q;
                    if TRACK_CHEM {
                        ncf[idx] += q * cij;
                    }
                    spun_rate_step += q;
                }
            }

            // 3. Fused Update + Wave/Diff Reduction pass over row_spans.
            let mut next_wave_max = 0.0;
            let mut next_diff_max = 0.0;
            let mut evap_depth_step = 0.0;
            for i in 0..n {
                let (j0, j1) = topo.row_spans[i];
                let row_off = i * n;
                for j in j0..j1 {
                    let idx = row_off + j;
                    if topo.mask[idx] == 0 {
                        bufs.h_nxt[idx] = 0.0;
                        if TRACK_CHEM {
                            bufs.c_nxt[idx] = 0.0;
                        }
                        continue;
                    }
                    let hij = bufs.h_cur[idx];
                    let mut h_post = hij - dt_over_dx * bufs.net_flux[idx];
                    if h_post < 0.0 {
                        h_post = 0.0;
                    }
                    let dh_evap = if evap_max < h_post { evap_max } else { h_post };
                    let h_final = h_post - dh_evap;
                    evap_depth_step += dh_evap;
                    bufs.h_nxt[idx] = h_final;

                    if TRACK_CHEM {
                        if h_final > DRY_EPS_M && h_post > DRY_EPS_M {
                            let m_c_post = hij * bufs.c_cur[idx] - dt_over_dx * bufs.net_c_flux[idx];
                            let mut c_aged = (m_c_post / h_post) * age_decay;
                            if c_aged < 0.0 {
                                c_aged = 0.0;
                            }
                            bufs.c_nxt[idx] = c_aged;
                        } else {
                            bufs.c_nxt[idx] = 0.0;
                        }
                    }

                    if h_final > DRY_EPS_M {
                        let h2 = h_final * h_final;
                        let wave = coeffs.wave_coeff[idx] * h2;
                        let diff = coeffs.diff_coeff[idx] * h2 * h_final;
                        if wave > next_wave_max {
                            next_wave_max = wave;
                        }
                        if diff > next_diff_max {
                            next_diff_max = diff;
                        }
                    }
                }
            }

            (next_wave_max, next_diff_max, spun_rate_step, evap_depth_step)
        },
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compute_rim_face_dir<const TRACK_CHEM: bool>(
    topo: &GridTopology,
    h: &[f64],
    c: &[f64],
    ni: isize,
    nj: isize,
    h_ll: f64,
    hij: f64,
    h_rr_i: isize,
    h_rr_j: isize,
    cij: f64,
    idx_r: usize,
    a_f: f64,
    mob_f: f64,
    mob_ij: f64,
    lg: f64,
    inv_d: f64,
) -> (f64, f64) {
    if topo.in_wafer(ni, nj) {
        let h_r = h[idx_r];
        let h_rr = h_neighbor(h, topo, h_rr_i, h_rr_j, h_r);
        if TRACK_CHEM {
            interior_face_flux_branchless(
                h_ll, hij, h_r, h_rr, cij, c[idx_r], a_f, mob_f, lg, inv_d,
            )
        } else {
            (
                interior_face_h_flux_branchless(h_ll, hij, h_r, h_rr, a_f, mob_f, lg, inv_d),
                0.0,
            )
        }
    } else {
        let q = rim_outflow_rate(hij, a_f, 1.0, mob_ij);
        (q, if TRACK_CHEM { q * cij } else { 0.0 })
    }
}

pub fn advance_cfl_parallel_soa<const TRACK_CHEM: bool>(
    topo: &GridTopology,
    x_m: &[f64],
    y_m: &[f64],
    mobility: &[f64],
    coeffs: &mut MacroFaceCoeffs,
    bufs: &mut ScratchBuffers,
    p: &StepParams,
) -> (f64, f64, f64, i64) {
    advance_cfl_driver::<TRACK_CHEM, _>(
        topo,
        x_m,
        y_m,
        mobility,
        coeffs,
        bufs,
        p,
        |topo, x_m, y_m, mob, coeffs, bufs, p, d, dt_over_dx, evap_max, age_decay| {
            let n = topo.n;

            // Pass 1: SoA directional loops (branchless core + rim fallback).
            {
                let h = &bufs.h_cur;
                let c = &bufs.c_cur;
                let coeffs_ref = &*coeffs;
                let d_ref = *d;

                bufs.fe
                    .par_chunks_mut(n)
                    .zip(bufs.fn_.par_chunks_mut(n))
                    .zip(bufs.fne.par_chunks_mut(n))
                    .zip(bufs.fnw.par_chunks_mut(n))
                    .zip(bufs.fce.par_chunks_mut(n))
                    .zip(bufs.fcn.par_chunks_mut(n))
                    .zip(bufs.fcne.par_chunks_mut(n))
                    .zip(bufs.fcnw.par_chunks_mut(n))
                    .enumerate()
                    .for_each(
                        |(i, (((((((fe_r, fn_r), fne_r), fnw_r), fce_r), fcn_r), fcne_r), fcnw_r))| {
                            let (j0, j1) = topo.row_spans[i];
                            if j0 >= j1 {
                                return;
                            }
                            let (jc0, jc1) = topo.core_spans[i];
                            let row_off = i * n;

                            let compute_rim = |j: usize,
                                               fe_r: &mut [f64],
                                               fn_r: &mut [f64],
                                               fne_r: &mut [f64],
                                               fnw_r: &mut [f64],
                                               fce_r: &mut [f64],
                                               fcn_r: &mut [f64],
                                               fcne_r: &mut [f64],
                                               fcnw_r: &mut [f64]| {
                                let idx = row_off + j;
                                if topo.mask[idx] == 0 {
                                    return;
                                }
                                let ii = i as isize;
                                let jj = j as isize;
                                let hij = h[idx];
                                let cij = if TRACK_CHEM { c[idx] } else { 0.0 };
                                let mob_ij = mob[idx];

                                let (ve, vce) = compute_rim_face_dir::<TRACK_CHEM>(
                                    topo, h, c, ii, jj + 1,
                                    h_neighbor(h, topo, ii, jj - 1, hij), hij,
                                    ii, jj + 2, cij, idx + 1,
                                    coeffs_ref.a_e[idx], coeffs_ref.mob_e[idx], mob_ij,
                                    d_ref.lg, d_ref.inv_dx,
                                );
                                fe_r[j] = ve;
                                if TRACK_CHEM {
                                    fce_r[j] = vce;
                                }

                                let (vn, vcn) = compute_rim_face_dir::<TRACK_CHEM>(
                                    topo, h, c, ii + 1, jj,
                                    h_neighbor(h, topo, ii - 1, jj, hij), hij,
                                    ii + 2, jj, cij, idx + n,
                                    coeffs_ref.a_n[idx], coeffs_ref.mob_n[idx], mob_ij,
                                    d_ref.lg, d_ref.inv_dx,
                                );
                                fn_r[j] = vn;
                                if TRACK_CHEM {
                                    fcn_r[j] = vcn;
                                }

                                let (vne, vcne) = compute_rim_face_dir::<TRACK_CHEM>(
                                    topo, h, c, ii + 1, jj + 1,
                                    h_neighbor(h, topo, ii - 1, jj - 1, hij), hij,
                                    ii + 2, jj + 2, cij, idx + n + 1,
                                    coeffs_ref.a_ne[idx], coeffs_ref.mob_ne[idx], mob_ij,
                                    d_ref.lg, d_ref.inv_d_diag,
                                );
                                fne_r[j] = vne;
                                if TRACK_CHEM {
                                    fcne_r[j] = vcne;
                                }

                                let (vnw, vcnw) = compute_rim_face_dir::<TRACK_CHEM>(
                                    topo, h, c, ii + 1, jj - 1,
                                    h_neighbor(h, topo, ii - 1, jj + 1, hij), hij,
                                    ii + 2, jj - 2, cij, idx + n - 1,
                                    coeffs_ref.a_nw[idx], coeffs_ref.mob_nw[idx], mob_ij,
                                    d_ref.lg, d_ref.inv_d_diag,
                                );
                                fnw_r[j] = vnw;
                                if TRACK_CHEM {
                                    fcnw_r[j] = vcnw;
                                }
                            };

                            if jc0 < jc1 {
                                for j in j0..jc0 {
                                    compute_rim(
                                        j, fe_r, fn_r, fne_r, fnw_r, fce_r, fcn_r, fcne_r, fcnw_r,
                                    );
                                }
                                let h_0 = &h[row_off..];
                                let c_0 = if TRACK_CHEM { &c[row_off..] } else { &[] };

                                compute_core_face_dir::<TRACK_CHEM>(
                                    jc0, jc1,
                                    &h[row_off - 1..], h_0, &h[row_off + 1..], &h[row_off + 2..],
                                    c_0, if TRACK_CHEM { &c[row_off + 1..] } else { &[] },
                                    &coeffs_ref.a_e[row_off..], &coeffs_ref.mob_e[row_off..],
                                    d_ref.lg, d_ref.inv_dx, fe_r, fce_r,
                                );
                                compute_core_face_dir::<TRACK_CHEM>(
                                    jc0, jc1,
                                    &h[row_off - n..], h_0, &h[row_off + n..], &h[row_off + 2 * n..],
                                    c_0, if TRACK_CHEM { &c[row_off + n..] } else { &[] },
                                    &coeffs_ref.a_n[row_off..], &coeffs_ref.mob_n[row_off..],
                                    d_ref.lg, d_ref.inv_dx, fn_r, fcn_r,
                                );
                                compute_core_face_dir::<TRACK_CHEM>(
                                    jc0, jc1,
                                    &h[row_off - n - 1..], h_0, &h[row_off + n + 1..], &h[row_off + 2 * n + 2..],
                                    c_0, if TRACK_CHEM { &c[row_off + n + 1..] } else { &[] },
                                    &coeffs_ref.a_ne[row_off..], &coeffs_ref.mob_ne[row_off..],
                                    d_ref.lg, d_ref.inv_d_diag, fne_r, fcne_r,
                                );
                                compute_core_face_dir::<TRACK_CHEM>(
                                    jc0, jc1,
                                    &h[row_off - n + 1..], h_0, &h[row_off + n - 1..], &h[row_off + 2 * n - 2..],
                                    c_0, if TRACK_CHEM { &c[row_off + n - 1..] } else { &[] },
                                    &coeffs_ref.a_nw[row_off..], &coeffs_ref.mob_nw[row_off..],
                                    d_ref.lg, d_ref.inv_d_diag, fnw_r, fcnw_r,
                                );

                                for j in jc1..j1 {
                                    compute_rim(
                                        j, fe_r, fn_r, fne_r, fnw_r, fce_r, fcn_r, fcne_r, fcnw_r,
                                    );
                                }
                            } else {
                                for j in j0..j1 {
                                    compute_rim(
                                        j, fe_r, fn_r, fne_r, fnw_r, fce_r, fcn_r, fcne_r, fcnw_r,
                                    );
                                }
                            }
                        },
                    );
            }

            // Pass 2: SoA gather + evap/aging + fused wave/diff reduction.
            let h = &bufs.h_cur;
            let c = &bufs.c_cur;
            let fe = &bufs.fe;
            let fn_ = &bufs.fn_;
            let fne = &bufs.fne;
            let fnw = &bufs.fnw;
            let fce = &bufs.fce;
            let fcn = &bufs.fcn;
            let fcne = &bufs.fcne;
            let fcnw = &bufs.fcnw;
            let w_buf = &bufs.weights;
            let ws_buf = &bufs.side_weights;
            let coeffs_ref = &*coeffs;
            let d_ref = *d;

            bufs.h_nxt
                .par_chunks_mut(n)
                .zip(bufs.c_nxt.par_chunks_mut(n))
                .enumerate()
                .map(|(i, (hn_row, cn_row))| {
                    let (j0, j1) = topo.row_spans[i];
                    if j0 >= j1 {
                        return (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    }
                    let (jc0, jc1) = topo.core_spans[i];
                    let row_off = i * n;
                    let mut w_row = 0.0f64;
                    let mut d_row = 0.0f64;
                    let mut spun_row = 0.0f64;
                    let mut evap_row = 0.0f64;

                    let update_rim = |j: usize,
                                      hn_row: &mut [f64],
                                      cn_row: &mut [f64],
                                      w_row: &mut f64,
                                      d_row: &mut f64,
                                      spun_row: &mut f64,
                                      evap_row: &mut f64| {
                        let idx = row_off + j;
                        if topo.mask[idx] == 0 {
                            hn_row[j] = 0.0;
                            if TRACK_CHEM {
                                cn_row[j] = 0.0;
                            }
                            return;
                        }
                        let ii = i as isize;
                        let jj = j as isize;
                        let hij = h[idx];
                        let cij = if TRACK_CHEM { c[idx] } else { 0.0 };
                        let mob_ij = mob[idx];
                        let x_ij = x_m[idx];
                        let y_ij = y_m[idx];
                        let w_ij = if d_ref.has_jet { w_buf[idx] } else { 0.0 };
                        let ws_ij = if d_ref.has_side_jet { ws_buf[idx] } else { 0.0 };

                        let mut ax_f = fe[idx] + fn_[idx];
                        let mut ax_fc = if TRACK_CHEM { fce[idx] + fcn[idx] } else { 0.0 };
                        let mut dg_f = fne[idx] + fnw[idx];
                        let mut dg_fc = if TRACK_CHEM { fcne[idx] + fcnw[idx] } else { 0.0 };

                        if !topo.in_wafer(ii, jj + 1) {
                            *spun_row += AXIAL_STENCIL_WEIGHT * fe[idx];
                        }
                        if !topo.in_wafer(ii + 1, jj) {
                            *spun_row += AXIAL_STENCIL_WEIGHT * fn_[idx];
                        }
                        if !topo.in_wafer(ii + 1, jj + 1) {
                            *spun_row += DIAG_DIV_WEIGHT * fne[idx];
                        }
                        if !topo.in_wafer(ii + 1, jj - 1) {
                            *spun_row += DIAG_DIV_WEIGHT * fnw[idx];
                        }

                        if topo.in_wafer(ii, jj - 1) {
                            ax_f -= fe[idx - 1];
                            if TRACK_CHEM {
                                ax_fc -= fce[idx - 1];
                            }
                        } else {
                            let a_w = face_accel(
                                d_ref.omega2, x_ij - d_ref.half_dx, d_ref.has_jet,
                                d_ref.eff_jet_scale, p.nozzle_x_m, w_ij, d_ref.has_side_jet,
                                d_ref.eff_side_jet_scale, p.side_nozzle_x_m, ws_ij,
                            );
                            let q = rim_outflow_rate(hij, a_w, -1.0, mob_ij);
                            ax_f += q;
                            if TRACK_CHEM {
                                ax_fc += q * cij;
                            }
                            *spun_row += AXIAL_STENCIL_WEIGHT * q;
                        }
                        if topo.in_wafer(ii - 1, jj) {
                            ax_f -= fn_[idx - n];
                            if TRACK_CHEM {
                                ax_fc -= fcn[idx - n];
                            }
                        } else {
                            let a_s = face_accel(
                                d_ref.omega2, y_ij - d_ref.half_dx, d_ref.has_jet,
                                d_ref.eff_jet_scale, p.nozzle_y_m, w_ij, d_ref.has_side_jet,
                                d_ref.eff_side_jet_scale, p.side_nozzle_y_m, ws_ij,
                            );
                            let q = rim_outflow_rate(hij, a_s, -1.0, mob_ij);
                            ax_f += q;
                            if TRACK_CHEM {
                                ax_fc += q * cij;
                            }
                            *spun_row += AXIAL_STENCIL_WEIGHT * q;
                        }
                        if topo.in_wafer(ii - 1, jj - 1) {
                            dg_f -= fne[idx - n - 1];
                            if TRACK_CHEM {
                                dg_fc -= fcne[idx - n - 1];
                            }
                        } else {
                            let a_sw = diag_face_accel(
                                d_ref.omega2, x_ij - d_ref.half_dx, y_ij - d_ref.half_dx,
                                1.0, 1.0, d_ref.has_jet, d_ref.eff_jet_scale,
                                p.nozzle_x_m, p.nozzle_y_m, w_ij, d_ref.has_side_jet,
                                d_ref.eff_side_jet_scale, p.side_nozzle_x_m,
                                p.side_nozzle_y_m, ws_ij,
                            );
                            let q = rim_outflow_rate(hij, a_sw, -1.0, mob_ij);
                            dg_f += q;
                            if TRACK_CHEM {
                                dg_fc += q * cij;
                            }
                            *spun_row += DIAG_DIV_WEIGHT * q;
                        }
                        if topo.in_wafer(ii - 1, jj + 1) {
                            dg_f -= fnw[idx - n + 1];
                            if TRACK_CHEM {
                                dg_fc -= fcnw[idx - n + 1];
                            }
                        } else {
                            let a_se = diag_face_accel(
                                d_ref.omega2, x_ij + d_ref.half_dx, y_ij - d_ref.half_dx,
                                -1.0, 1.0, d_ref.has_jet, d_ref.eff_jet_scale,
                                p.nozzle_x_m, p.nozzle_y_m, w_ij, d_ref.has_side_jet,
                                d_ref.eff_side_jet_scale, p.side_nozzle_x_m,
                                p.side_nozzle_y_m, ws_ij,
                            );
                            let q = rim_outflow_rate(hij, a_se, -1.0, mob_ij);
                            dg_f += q;
                            if TRACK_CHEM {
                                dg_fc += q * cij;
                            }
                            *spun_row += DIAG_DIV_WEIGHT * q;
                        }

                        let net_f = AXIAL_STENCIL_WEIGHT * ax_f + DIAG_DIV_WEIGHT * dg_f;
                        let mut h_post = hij - dt_over_dx * net_f;
                        if h_post < 0.0 {
                            h_post = 0.0;
                        }
                        let dh_evap = if evap_max < h_post { evap_max } else { h_post };
                        let h_final = h_post - dh_evap;
                        *evap_row += dh_evap;
                        hn_row[j] = h_final;

                        if TRACK_CHEM {
                            if h_final > DRY_EPS_M && h_post > DRY_EPS_M {
                                let net_cf =
                                    AXIAL_STENCIL_WEIGHT * ax_fc + DIAG_DIV_WEIGHT * dg_fc;
                                let mut c_aged =
                                    ((hij * cij - dt_over_dx * net_cf) / h_post) * age_decay;
                                if c_aged < 0.0 {
                                    c_aged = 0.0;
                                }
                                cn_row[j] = c_aged;
                            } else {
                                cn_row[j] = 0.0;
                            }
                        }

                        if h_final > DRY_EPS_M {
                            let h2 = h_final * h_final;
                            let wave = coeffs_ref.wave_coeff[idx] * h2;
                            let diff = coeffs_ref.diff_coeff[idx] * h2 * h_final;
                            if wave > *w_row {
                                *w_row = wave;
                            }
                            if diff > *d_row {
                                *d_row = diff;
                            }
                        }
                    };

                    if jc0 < jc1 {
                        for j in j0..jc0 {
                            update_rim(
                                j, hn_row, cn_row, &mut w_row, &mut d_row,
                                &mut spun_row, &mut evap_row,
                            );
                        }
                        let h_r = &h[row_off..];
                        let fe_r = &fe[row_off..];
                        let fw_r = &fe[row_off - 1..];
                        let fn_r = &fn_[row_off..];
                        let fs_r = &fn_[row_off - n..];
                        let fne_r = &fne[row_off..];
                        let fsw_r = &fne[row_off - n - 1..];
                        let fnw_r = &fnw[row_off..];
                        let fse_r = &fnw[row_off - n + 1..];
                        let wc_r = &coeffs_ref.wave_coeff[row_off..];
                        let dc_r = &coeffs_ref.diff_coeff[row_off..];

                        if TRACK_CHEM {
                            let c_r = &c[row_off..];
                            let fce_r = &fce[row_off..];
                            let fcw_r = &fce[row_off - 1..];
                            let fcn_r = &fcn[row_off..];
                            let fcs_r = &fcn[row_off - n..];
                            let fcne_r = &fcne[row_off..];
                            let fcsw_r = &fcne[row_off - n - 1..];
                            let fcnw_r = &fcnw[row_off..];
                            let fcse_r = &fcnw[row_off - n + 1..];
                            for j in jc0..jc1 {
                                let hij = h_r[j];
                                let ax_f = fe_r[j] + fn_r[j] - fw_r[j] - fs_r[j];
                                let dg_f = fne_r[j] + fnw_r[j] - fsw_r[j] - fse_r[j];
                                let net_f = AXIAL_STENCIL_WEIGHT * ax_f + DIAG_DIV_WEIGHT * dg_f;
                                let h_post = (hij - dt_over_dx * net_f).max(0.0);
                                let dh_evap = evap_max.min(h_post);
                                let h_final = h_post - dh_evap;
                                evap_row += dh_evap;
                                hn_row[j] = h_final;

                                let wet = h_final > DRY_EPS_M;
                                let ax_fc = fce_r[j] + fcn_r[j] - fcw_r[j] - fcs_r[j];
                                let dg_fc = fcne_r[j] + fcnw_r[j] - fcsw_r[j] - fcse_r[j];
                                let net_cf =
                                    AXIAL_STENCIL_WEIGHT * ax_fc + DIAG_DIV_WEIGHT * dg_fc;
                                let denom = if wet && h_post > DRY_EPS_M { h_post } else { 1.0 };
                                let c_aged =
                                    (((hij * c_r[j] - dt_over_dx * net_cf) / denom) * age_decay)
                                        .max(0.0);
                                cn_row[j] = if wet && h_post > DRY_EPS_M { c_aged } else { 0.0 };

                                let h2 = h_final * h_final;
                                let wave = if wet { wc_r[j] * h2 } else { 0.0 };
                                let diff = if wet { dc_r[j] * h2 * h_final } else { 0.0 };
                                w_row = w_row.max(wave);
                                d_row = d_row.max(diff);
                            }
                        } else {
                            for j in jc0..jc1 {
                                let hij = h_r[j];
                                let ax_f = fe_r[j] + fn_r[j] - fw_r[j] - fs_r[j];
                                let dg_f = fne_r[j] + fnw_r[j] - fsw_r[j] - fse_r[j];
                                let net_f = AXIAL_STENCIL_WEIGHT * ax_f + DIAG_DIV_WEIGHT * dg_f;
                                let h_post = (hij - dt_over_dx * net_f).max(0.0);
                                let dh_evap = evap_max.min(h_post);
                                let h_final = h_post - dh_evap;
                                evap_row += dh_evap;
                                hn_row[j] = h_final;

                                let wet = h_final > DRY_EPS_M;
                                let h2 = h_final * h_final;
                                let wave = if wet { wc_r[j] * h2 } else { 0.0 };
                                let diff = if wet { dc_r[j] * h2 * h_final } else { 0.0 };
                                w_row = w_row.max(wave);
                                d_row = d_row.max(diff);
                            }
                        }

                        for j in jc1..j1 {
                            update_rim(
                                j, hn_row, cn_row, &mut w_row, &mut d_row,
                                &mut spun_row, &mut evap_row,
                            );
                        }
                    } else {
                        for j in j0..j1 {
                            update_rim(
                                j, hn_row, cn_row, &mut w_row, &mut d_row,
                                &mut spun_row, &mut evap_row,
                            );
                        }
                    }

                    (w_row, d_row, spun_row, evap_row)
                })
                .reduce(
                    || (0.0, 0.0, 0.0, 0.0),
                    |a, b| (a.0.max(b.0), a.1.max(b.1), a.2 + b.2, a.3 + b.3),
                )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{advance_cfl_parallel_soa, advance_cfl_serial, ScratchBuffers, StepParams};
    use crate::film::precompute::MacroFaceCoeffs;
    use crate::topology::GridTopology;

    fn make_wafer_fixture(n: usize) -> (GridTopology, Vec<f64>, Vec<f64>, f64) {
        let r = 0.15_f64;
        let dx = (2.0 * r) / (n as f64);
        let mut mask = vec![false; n * n];
        let mut x_m = vec![0.0; n * n];
        let mut y_m = vec![0.0; n * n];
        for i in 0..n {
            let y = -r + (i as f64 + 0.5) * dx;
            for j in 0..n {
                let x = -r + (j as f64 + 0.5) * dx;
                let idx = i * n + j;
                x_m[idx] = x;
                y_m[idx] = y;
                mask[idx] = (x * x + y * y) <= r * r;
            }
        }
        (GridTopology::from_mask(n, &mask), x_m, y_m, dx)
    }

    fn base_params(dx: f64, dt_total: f64) -> StepParams {
        StepParams {
            dx,
            dt_total,
            cfl_max: 0.25,
            omega: 20.0,
            g_eff: 9.81,
            leveling_coeff: 1.0,
            eff_evap_m_s: 1.0e-6,
            tau_chem_s: 5.0,
            active_flow: 0.0,
            nozzle_x_m: 0.0,
            nozzle_y_m: 0.0,
            sigma_m: 0.005,
            jet_accel_scale: 0.0,
            inlet_activity: 1.0,
            active_side_flow: 0.0,
            side_nozzle_x_m: 0.0,
            side_nozzle_y_m: 0.0,
            side_jet_accel_scale: 0.0,
        }
    }

    #[test]
    fn dt_le_1e_12_and_nan_return_zero_without_mutating_state() {
        let n = 16;
        let (topo, x_m, y_m, dx) = make_wafer_fixture(n);
        let mut coeffs = MacroFaceCoeffs::new(n);
        let mut bufs = ScratchBuffers::new(n);
        let mut mobility = vec![0.0; n * n];
        for idx in 0..n * n {
            if topo.mask[idx] != 0 {
                bufs.h_cur[idx] = 50.0e-6;
                bufs.c_cur[idx] = 0.7;
                mobility[idx] = 3.0e5;
            }
        }
        let h_ref = bufs.h_cur.clone();
        let c_ref = bufs.c_cur.clone();

        for &dt in &[0.0, -0.01, 1.0e-12, 5.0e-13, f64::NAN] {
            let p = base_params(dx, dt);
            assert_eq!(
                advance_cfl_serial::<true>(&topo, &x_m, &y_m, &mobility, &mut coeffs, &mut bufs, &p),
                (0.0, 0.0, 0.0, 0)
            );
            assert_eq!(
                advance_cfl_parallel_soa::<true>(
                    &topo, &x_m, &y_m, &mobility, &mut coeffs, &mut bufs, &p
                ),
                (0.0, 0.0, 0.0, 0)
            );
            assert_eq!(bufs.h_cur, h_ref);
            assert_eq!(bufs.c_cur, c_ref);
        }
    }

    #[test]
    fn odd_substep_sync_matches_between_serial_and_parallel_soa() {
        let n = 24;
        let (topo, x_m, y_m, dx) = make_wafer_fixture(n);
        let mut coeffs_s = MacroFaceCoeffs::new(n);
        let mut coeffs_p = MacroFaceCoeffs::new(n);
        let mut bufs_s = ScratchBuffers::new(n);
        let mut bufs_p = ScratchBuffers::new(n);
        let mut mobility = vec![0.0; n * n];
        for idx in 0..n * n {
            if topo.mask[idx] != 0 {
                bufs_s.h_cur[idx] = 40.0e-6;
                bufs_s.c_cur[idx] = 0.5;
                mobility[idx] = 3.0e5;
            }
        }
        bufs_p.h_cur.copy_from_slice(&bufs_s.h_cur);
        bufs_p.c_cur.copy_from_slice(&bufs_s.c_cur);

        // Very small dt guarantees exactly 1 (odd) substep so buffer swap parity is tested.
        let p = base_params(dx, 1.0e-5);
        let res_s =
            advance_cfl_serial::<true>(&topo, &x_m, &y_m, &mobility, &mut coeffs_s, &mut bufs_s, &p);
        let res_p = advance_cfl_parallel_soa::<true>(
            &topo, &x_m, &y_m, &mobility, &mut coeffs_p, &mut bufs_p, &p,
        );
        assert_eq!(res_s.3, 1);
        assert_eq!(res_p.3, 1);
        assert!((res_s.1 - res_p.1).abs() < 1e-18);
        assert!((res_s.2 - res_p.2).abs() < 1e-18);
        for idx in 0..n * n {
            assert!((bufs_s.h_cur[idx] - bufs_p.h_cur[idx]).abs() < 1e-15);
            assert!((bufs_s.c_cur[idx] - bufs_p.c_cur[idx]).abs() < 1e-12);
        }
    }
}
