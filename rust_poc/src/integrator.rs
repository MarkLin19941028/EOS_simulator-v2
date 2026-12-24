use rayon::prelude::*;

use crate::flux::{
    diag_face_accel, dual_injection_factors, face_accel, fill_gaussian_weights,
    interior_face_flux, interior_face_flux_branchless, interior_face_h_flux,
    interior_face_h_flux_branchless, rim_outflow_rate, AXIAL_STENCIL_WEIGHT,
    DIAG_DIV_WEIGHT, DRY_EPS_M, INITIAL_WETTING_MAX_DT_S, MIN_CFL_DT_S,
};
use crate::precompute::MacroFaceCoeffs;
use crate::topology::GridTopology;

#[derive(Clone, Copy, Default)]
pub struct FaceQuad {
    pub e: f64,
    pub n: f64,
    pub ne: f64,
    pub nw: f64,
}

pub struct ScratchBuffers {
    pub h_cur: Vec<f64>,
    pub h_nxt: Vec<f64>,
    pub c_cur: Vec<f64>,
    pub c_nxt: Vec<f64>,
    pub weights: Vec<f64>,
    pub side_weights: Vec<f64>,
    pub mobility: Vec<f64>,
    // Serial scatter accumulators
    pub net_flux: Vec<f64>,
    pub net_c_flux: Vec<f64>,
    // Parallel 2-pass face buffers (AoS for cache locality)
    pub face_h: Vec<FaceQuad>,
    pub face_c: Vec<FaceQuad>,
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
            mobility: vec![0.0; len],
            net_flux: vec![0.0; len],
            net_c_flux: vec![0.0; len],
            face_h: vec![FaceQuad::default(); len],
            face_c: vec![FaceQuad::default(); len],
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

pub struct StepParams {
    pub dx: f64,
    pub dt_total: f64,
    pub cfl_max: f64,
    pub omega: f64,
    pub g_eff: f64,
    pub leveling_coeff: f64,
    pub eff_evap_m_s: f64,
    pub tau_chem_s: f64,
    pub active_flow: f64,
    pub nozzle_x_m: f64,
    pub nozzle_y_m: f64,
    pub sigma_m: f64,
    pub jet_accel_scale: f64,
    pub inlet_activity: f64,
    pub active_side_flow: f64,
    pub side_nozzle_x_m: f64,
    pub side_nozzle_y_m: f64,
    pub side_jet_accel_scale: f64,
}

#[derive(Clone, Copy)]
struct DerivedForcing {
    omega2: f64,
    lg: f64,
    has_jet: bool,
    eff_jet_scale: f64,
    has_side_jet: bool,
    eff_side_jet_scale: f64,
    inv_dx: f64,
    inv_d_diag: f64,
    half_dx: f64,
    cell_area: f64,
}

impl DerivedForcing {
    fn from_params(p: &StepParams) -> Self {
        let inv_dx = 1.0 / p.dx;
        let has_jet = p.active_flow > 0.0 && p.jet_accel_scale > 0.0;
        let has_side_jet = p.active_side_flow > 0.0 && p.side_jet_accel_scale > 0.0;
        Self {
            omega2: p.omega * p.omega,
            lg: p.leveling_coeff * p.g_eff,
            has_jet,
            eff_jet_scale: if has_jet { p.jet_accel_scale } else { 0.0 },
            has_side_jet,
            eff_side_jet_scale: if has_side_jet {
                p.side_jet_accel_scale
            } else {
                0.0
            },
            inv_dx,
            inv_d_diag: inv_dx * crate::flux::INV_SQRT2,
            half_dx: 0.5 * p.dx,
            cell_area: p.dx * p.dx,
        }
    }
}

#[inline(always)]
fn prepare_macro_step(
    topo: &GridTopology,
    x_m: &[f64],
    y_m: &[f64],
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

    coeffs.precompute_forcing(
        topo,
        x_m,
        y_m,
        &bufs.weights,
        &bufs.side_weights,
        p.dx,
        d.omega2,
        d.has_jet,
        d.eff_jet_scale,
        p.nozzle_x_m,
        p.nozzle_y_m,
        d.has_side_jet,
        d.eff_side_jet_scale,
        p.side_nozzle_x_m,
        p.side_nozzle_y_m,
    );
    coeffs.precompute_mobility_and_cfl(
        topo,
        &bufs.mobility,
        x_m,
        y_m,
        &bufs.weights,
        &bufs.side_weights,
        p.dx,
        d.omega2,
        d.lg,
        d.has_jet,
        d.eff_jet_scale,
        p.nozzle_x_m,
        p.nozzle_y_m,
        d.has_side_jet,
        d.eff_side_jet_scale,
        p.side_nozzle_x_m,
        p.side_nozzle_y_m,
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

/// Face-based serial in-place scatter CFL integrator.
pub fn advance_cfl_serial<const TRACK_CHEM: bool>(
    topo: &GridTopology,
    x_m: &[f64],
    y_m: &[f64],
    coeffs: &mut MacroFaceCoeffs,
    bufs: &mut ScratchBuffers,
    p: &StepParams,
) -> (f64, f64, f64, i64) {
    let n = topo.n;
    let d = DerivedForcing::from_params(p);
    let any_flow = p.active_flow > 0.0 || p.active_side_flow > 0.0;

    let (total_w, total_w_side, mut wave_max, mut diff_max) =
        prepare_macro_step(topo, x_m, y_m, coeffs, bufs, p, &d);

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

                    // East: (i, j) -> (i, j+1)
                    let idx_e = idx + 1;
                    let h_r = h[idx_e];
                    if TRACK_CHEM {
                        let (fe, fce) = interior_face_flux(
                            h[idx - 1],
                            hij,
                            h_r,
                            h[idx + 2],
                            cij,
                            c[idx_e],
                            coeffs.a_e[idx],
                            coeffs.mob_e[idx],
                            d.lg,
                            d.inv_dx,
                        );
                        let wf = AXIAL_STENCIL_WEIGHT * fe;
                        let wcf = AXIAL_STENCIL_WEIGHT * fce;
                        nf[idx] += wf;
                        nf[idx_e] -= wf;
                        ncf[idx] += wcf;
                        ncf[idx_e] -= wcf;
                    } else {
                        let fe = interior_face_h_flux(
                            h[idx - 1],
                            hij,
                            h_r,
                            h[idx + 2],
                            coeffs.a_e[idx],
                            coeffs.mob_e[idx],
                            d.lg,
                            d.inv_dx,
                        );
                        let wf = AXIAL_STENCIL_WEIGHT * fe;
                        nf[idx] += wf;
                        nf[idx_e] -= wf;
                    }

                    // North: (i, j) -> (i+1, j)
                    let idx_n = idx + n;
                    let h_rn = h[idx_n];
                    if TRACK_CHEM {
                        let (fn_, fcn) = interior_face_flux(
                            h[idx - n],
                            hij,
                            h_rn,
                            h[idx + 2 * n],
                            cij,
                            c[idx_n],
                            coeffs.a_n[idx],
                            coeffs.mob_n[idx],
                            d.lg,
                            d.inv_dx,
                        );
                        let wf = AXIAL_STENCIL_WEIGHT * fn_;
                        let wcf = AXIAL_STENCIL_WEIGHT * fcn;
                        nf[idx] += wf;
                        nf[idx_n] -= wf;
                        ncf[idx] += wcf;
                        ncf[idx_n] -= wcf;
                    } else {
                        let fn_ = interior_face_h_flux(
                            h[idx - n],
                            hij,
                            h_rn,
                            h[idx + 2 * n],
                            coeffs.a_n[idx],
                            coeffs.mob_n[idx],
                            d.lg,
                            d.inv_dx,
                        );
                        let wf = AXIAL_STENCIL_WEIGHT * fn_;
                        nf[idx] += wf;
                        nf[idx_n] -= wf;
                    }

                    // Northeast: (i, j) -> (i+1, j+1)
                    let idx_ne = idx + n + 1;
                    let h_rne = h[idx_ne];
                    if TRACK_CHEM {
                        let (fne, fcne) = interior_face_flux(
                            h[idx - n - 1],
                            hij,
                            h_rne,
                            h[idx + 2 * n + 2],
                            cij,
                            c[idx_ne],
                            coeffs.a_ne[idx],
                            coeffs.mob_ne[idx],
                            d.lg,
                            d.inv_d_diag,
                        );
                        let wf = DIAG_DIV_WEIGHT * fne;
                        let wcf = DIAG_DIV_WEIGHT * fcne;
                        nf[idx] += wf;
                        nf[idx_ne] -= wf;
                        ncf[idx] += wcf;
                        ncf[idx_ne] -= wcf;
                    } else {
                        let fne = interior_face_h_flux(
                            h[idx - n - 1],
                            hij,
                            h_rne,
                            h[idx + 2 * n + 2],
                            coeffs.a_ne[idx],
                            coeffs.mob_ne[idx],
                            d.lg,
                            d.inv_d_diag,
                        );
                        let wf = DIAG_DIV_WEIGHT * fne;
                        nf[idx] += wf;
                        nf[idx_ne] -= wf;
                    }

                    // Northwest: (i, j) -> (i+1, j-1)
                    let idx_nw = idx + n - 1;
                    let h_rnw = h[idx_nw];
                    if TRACK_CHEM {
                        let (fnw, fcnw) = interior_face_flux(
                            h[idx - n + 1],
                            hij,
                            h_rnw,
                            h[idx + 2 * n - 2],
                            cij,
                            c[idx_nw],
                            coeffs.a_nw[idx],
                            coeffs.mob_nw[idx],
                            d.lg,
                            d.inv_d_diag,
                        );
                        let wf = DIAG_DIV_WEIGHT * fnw;
                        let wcf = DIAG_DIV_WEIGHT * fcnw;
                        nf[idx] += wf;
                        nf[idx_nw] -= wf;
                        ncf[idx] += wcf;
                        ncf[idx_nw] -= wcf;
                    } else {
                        let fnw = interior_face_h_flux(
                            h[idx - n + 1],
                            hij,
                            h_rnw,
                            h[idx + 2 * n - 2],
                            coeffs.a_nw[idx],
                            coeffs.mob_nw[idx],
                            d.lg,
                            d.inv_d_diag,
                        );
                        let wf = DIAG_DIV_WEIGHT * fnw;
                        nf[idx] += wf;
                        nf[idx_nw] -= wf;
                    }
                }
            }

            // 2. Rim Band Loop: boundary MUSCL fallbacks + rim outflows.
            for &(i, j) in &topo.rim_cells {
                let ii = i as isize;
                let jj = j as isize;
                let idx = i * n + j;
                let hij = h[idx];
                let cij = if TRACK_CHEM { c[idx] } else { 0.0 };
                let mob_ij = bufs.mobility[idx];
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
                    let h_ll = h_neighbor(h, topo, ii, jj - 1, hij);
                    let h_rr = h_neighbor(h, topo, ii, jj + 2, h_r);
                    if TRACK_CHEM {
                        let (fe, fce) = interior_face_flux(
                            h_ll, hij, h_r, h_rr, cij, c[idx_e], coeffs.a_e[idx],
                            coeffs.mob_e[idx], d.lg, d.inv_dx,
                        );
                        let wf = AXIAL_STENCIL_WEIGHT * fe;
                        let wcf = AXIAL_STENCIL_WEIGHT * fce;
                        nf[idx] += wf;
                        nf[idx_e] -= wf;
                        ncf[idx] += wcf;
                        ncf[idx_e] -= wcf;
                    } else {
                        let fe = interior_face_h_flux(
                            h_ll, hij, h_r, h_rr, coeffs.a_e[idx], coeffs.mob_e[idx], d.lg, d.inv_dx,
                        );
                        let wf = AXIAL_STENCIL_WEIGHT * fe;
                        nf[idx] += wf;
                        nf[idx_e] -= wf;
                    }
                } else {
                    let q = AXIAL_STENCIL_WEIGHT * rim_outflow_rate(hij, coeffs.a_e[idx], 1.0, mob_ij);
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
                    let h_ll = h_neighbor(h, topo, ii - 1, jj, hij);
                    let h_rr = h_neighbor(h, topo, ii + 2, jj, h_r);
                    if TRACK_CHEM {
                        let (fn_, fcn) = interior_face_flux(
                            h_ll, hij, h_r, h_rr, cij, c[idx_n], coeffs.a_n[idx],
                            coeffs.mob_n[idx], d.lg, d.inv_dx,
                        );
                        let wf = AXIAL_STENCIL_WEIGHT * fn_;
                        let wcf = AXIAL_STENCIL_WEIGHT * fcn;
                        nf[idx] += wf;
                        nf[idx_n] -= wf;
                        ncf[idx] += wcf;
                        ncf[idx_n] -= wcf;
                    } else {
                        let fn_ = interior_face_h_flux(
                            h_ll, hij, h_r, h_rr, coeffs.a_n[idx], coeffs.mob_n[idx], d.lg, d.inv_dx,
                        );
                        let wf = AXIAL_STENCIL_WEIGHT * fn_;
                        nf[idx] += wf;
                        nf[idx_n] -= wf;
                    }
                } else {
                    let q = AXIAL_STENCIL_WEIGHT * rim_outflow_rate(hij, coeffs.a_n[idx], 1.0, mob_ij);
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
                    let h_ll = h_neighbor(h, topo, ii - 1, jj - 1, hij);
                    let h_rr = h_neighbor(h, topo, ii + 2, jj + 2, h_r);
                    if TRACK_CHEM {
                        let (fne, fcne) = interior_face_flux(
                            h_ll, hij, h_r, h_rr, cij, c[idx_ne], coeffs.a_ne[idx],
                            coeffs.mob_ne[idx], d.lg, d.inv_d_diag,
                        );
                        let wf = DIAG_DIV_WEIGHT * fne;
                        let wcf = DIAG_DIV_WEIGHT * fcne;
                        nf[idx] += wf;
                        nf[idx_ne] -= wf;
                        ncf[idx] += wcf;
                        ncf[idx_ne] -= wcf;
                    } else {
                        let fne = interior_face_h_flux(
                            h_ll, hij, h_r, h_rr, coeffs.a_ne[idx], coeffs.mob_ne[idx], d.lg, d.inv_d_diag,
                        );
                        let wf = DIAG_DIV_WEIGHT * fne;
                        nf[idx] += wf;
                        nf[idx_ne] -= wf;
                    }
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
                    let h_ll = h_neighbor(h, topo, ii - 1, jj + 1, hij);
                    let h_rr = h_neighbor(h, topo, ii + 2, jj - 2, h_r);
                    if TRACK_CHEM {
                        let (fnw, fcnw) = interior_face_flux(
                            h_ll, hij, h_r, h_rr, cij, c[idx_nw], coeffs.a_nw[idx],
                            coeffs.mob_nw[idx], d.lg, d.inv_d_diag,
                        );
                        let wf = DIAG_DIV_WEIGHT * fnw;
                        let wcf = DIAG_DIV_WEIGHT * fcnw;
                        nf[idx] += wf;
                        nf[idx_nw] -= wf;
                        ncf[idx] += wcf;
                        ncf[idx_nw] -= wcf;
                    } else {
                        let fnw = interior_face_h_flux(
                            h_ll, hij, h_r, h_rr, coeffs.a_nw[idx], coeffs.mob_nw[idx], d.lg, d.inv_d_diag,
                        );
                        let wf = DIAG_DIV_WEIGHT * fnw;
                        nf[idx] += wf;
                        nf[idx_nw] -= wf;
                    }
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
                        d.omega2, x_ij - d.half_dx, d.has_jet, d.eff_jet_scale,
                        p.nozzle_x_m, w_ij, d.has_side_jet, d.eff_side_jet_scale,
                        p.side_nozzle_x_m, ws_ij,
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
                        d.omega2, y_ij - d.half_dx, d.has_jet, d.eff_jet_scale,
                        p.nozzle_y_m, w_ij, d.has_side_jet, d.eff_side_jet_scale,
                        p.side_nozzle_y_m, ws_ij,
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
                        d.omega2, x_ij - d.half_dx, y_ij - d.half_dx, 1.0, 1.0,
                        d.has_jet, d.eff_jet_scale, p.nozzle_x_m, p.nozzle_y_m, w_ij,
                        d.has_side_jet, d.eff_side_jet_scale, p.side_nozzle_x_m, p.side_nozzle_y_m, ws_ij,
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
                        d.omega2, x_ij + d.half_dx, y_ij - d.half_dx, -1.0, 1.0,
                        d.has_jet, d.eff_jet_scale, p.nozzle_x_m, p.nozzle_y_m, w_ij,
                        d.has_side_jet, d.eff_side_jet_scale, p.side_nozzle_x_m, p.side_nozzle_y_m, ws_ij,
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

/// Lock-free Rayon 2-pass face-buffer CFL integrator.
pub fn advance_cfl_parallel<const TRACK_CHEM: bool>(
    topo: &GridTopology,
    x_m: &[f64],
    y_m: &[f64],
    coeffs: &mut MacroFaceCoeffs,
    bufs: &mut ScratchBuffers,
    p: &StepParams,
) -> (f64, f64, f64, i64) {
    let n = topo.n;
    let d = DerivedForcing::from_params(p);
    let any_flow = p.active_flow > 0.0 || p.active_side_flow > 0.0;

    let (total_w, total_w_side, mut wave_max, mut diff_max) =
        prepare_macro_step(topo, x_m, y_m, coeffs, bufs, p, &d);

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

            // Pass 1: compute 4 positive face fluxes per cell into AoS face buffers.
            {
                let h = &bufs.h_cur;
                let c = &bufs.c_cur;
                let mob = &bufs.mobility;
                let coeffs_ref = &*coeffs;
                let d_ref = d;

                bufs.face_h
                    .par_chunks_mut(n)
                    .zip(bufs.face_c.par_chunks_mut(n))
                    .enumerate()
                    .for_each(|(i, (fh_row, fc_row))| {
                        let (j0, j1) = topo.row_spans[i];
                        if j0 >= j1 {
                            return;
                        }
                        let (jc0, jc1) = topo.core_spans[i];
                        let row_off = i * n;

                        // Helper closure for rim cell positive faces.
                        let compute_rim_j = |j: usize, fh_row: &mut [FaceQuad], fc_row: &mut [FaceQuad]| {
                            let idx = row_off + j;
                            if topo.mask[idx] == 0 {
                                return;
                            }
                            let ii = i as isize;
                            let jj = j as isize;
                            let hij = h[idx];
                            let cij = if TRACK_CHEM { c[idx] } else { 0.0 };
                            let mob_ij = mob[idx];

                            // East
                            let (fe, fce) = if topo.in_wafer(ii, jj + 1) {
                                let h_r = h[idx + 1];
                                let h_ll = h_neighbor(h, topo, ii, jj - 1, hij);
                                let h_rr = h_neighbor(h, topo, ii, jj + 2, h_r);
                                if TRACK_CHEM {
                                    interior_face_flux(
                                        h_ll, hij, h_r, h_rr, cij, c[idx + 1],
                                        coeffs_ref.a_e[idx], coeffs_ref.mob_e[idx],
                                        d_ref.lg, d_ref.inv_dx,
                                    )
                                } else {
                                    (interior_face_h_flux(
                                        h_ll, hij, h_r, h_rr,
                                        coeffs_ref.a_e[idx], coeffs_ref.mob_e[idx],
                                        d_ref.lg, d_ref.inv_dx,
                                    ), 0.0)
                                }
                            } else {
                                let q = rim_outflow_rate(hij, coeffs_ref.a_e[idx], 1.0, mob_ij);
                                (q, if TRACK_CHEM { q * cij } else { 0.0 })
                            };

                            // North
                            let (fn_, fcn) = if topo.in_wafer(ii + 1, jj) {
                                let h_r = h[idx + n];
                                let h_ll = h_neighbor(h, topo, ii - 1, jj, hij);
                                let h_rr = h_neighbor(h, topo, ii + 2, jj, h_r);
                                if TRACK_CHEM {
                                    interior_face_flux(
                                        h_ll, hij, h_r, h_rr, cij, c[idx + n],
                                        coeffs_ref.a_n[idx], coeffs_ref.mob_n[idx],
                                        d_ref.lg, d_ref.inv_dx,
                                    )
                                } else {
                                    (interior_face_h_flux(
                                        h_ll, hij, h_r, h_rr,
                                        coeffs_ref.a_n[idx], coeffs_ref.mob_n[idx],
                                        d_ref.lg, d_ref.inv_dx,
                                    ), 0.0)
                                }
                            } else {
                                let q = rim_outflow_rate(hij, coeffs_ref.a_n[idx], 1.0, mob_ij);
                                (q, if TRACK_CHEM { q * cij } else { 0.0 })
                            };

                            // NE
                            let (fne, fcne) = if topo.in_wafer(ii + 1, jj + 1) {
                                let h_r = h[idx + n + 1];
                                let h_ll = h_neighbor(h, topo, ii - 1, jj - 1, hij);
                                let h_rr = h_neighbor(h, topo, ii + 2, jj + 2, h_r);
                                if TRACK_CHEM {
                                    interior_face_flux(
                                        h_ll, hij, h_r, h_rr, cij, c[idx + n + 1],
                                        coeffs_ref.a_ne[idx], coeffs_ref.mob_ne[idx],
                                        d_ref.lg, d_ref.inv_d_diag,
                                    )
                                } else {
                                    (interior_face_h_flux(
                                        h_ll, hij, h_r, h_rr,
                                        coeffs_ref.a_ne[idx], coeffs_ref.mob_ne[idx],
                                        d_ref.lg, d_ref.inv_d_diag,
                                    ), 0.0)
                                }
                            } else {
                                let q = rim_outflow_rate(hij, coeffs_ref.a_ne[idx], 1.0, mob_ij);
                                (q, if TRACK_CHEM { q * cij } else { 0.0 })
                            };

                            // NW
                            let (fnw, fcnw) = if topo.in_wafer(ii + 1, jj - 1) {
                                let h_r = h[idx + n - 1];
                                let h_ll = h_neighbor(h, topo, ii - 1, jj + 1, hij);
                                let h_rr = h_neighbor(h, topo, ii + 2, jj - 2, h_r);
                                if TRACK_CHEM {
                                    interior_face_flux(
                                        h_ll, hij, h_r, h_rr, cij, c[idx + n - 1],
                                        coeffs_ref.a_nw[idx], coeffs_ref.mob_nw[idx],
                                        d_ref.lg, d_ref.inv_d_diag,
                                    )
                                } else {
                                    (interior_face_h_flux(
                                        h_ll, hij, h_r, h_rr,
                                        coeffs_ref.a_nw[idx], coeffs_ref.mob_nw[idx],
                                        d_ref.lg, d_ref.inv_d_diag,
                                    ), 0.0)
                                }
                            } else {
                                let q = rim_outflow_rate(hij, coeffs_ref.a_nw[idx], 1.0, mob_ij);
                                (q, if TRACK_CHEM { q * cij } else { 0.0 })
                            };

                            fh_row[j] = FaceQuad { e: fe, n: fn_, ne: fne, nw: fnw };
                            if TRACK_CHEM {
                                fc_row[j] = FaceQuad { e: fce, n: fcn, ne: fcne, nw: fcnw };
                            }
                        };

                        if jc0 < jc1 {
                            for j in j0..jc0 {
                                compute_rim_j(j, fh_row, fc_row);
                            }
                            // Branchless core segment
                            for j in jc0..jc1 {
                                let idx = row_off + j;
                                let hij = h[idx];
                                if TRACK_CHEM {
                                    let cij = c[idx];
                                    let (fe, fce) = interior_face_flux(
                                        h[idx - 1], hij, h[idx + 1], h[idx + 2],
                                        cij, c[idx + 1],
                                        coeffs_ref.a_e[idx], coeffs_ref.mob_e[idx],
                                        d_ref.lg, d_ref.inv_dx,
                                    );
                                    let (fn_, fcn) = interior_face_flux(
                                        h[idx - n], hij, h[idx + n], h[idx + 2 * n],
                                        cij, c[idx + n],
                                        coeffs_ref.a_n[idx], coeffs_ref.mob_n[idx],
                                        d_ref.lg, d_ref.inv_dx,
                                    );
                                    let (fne, fcne) = interior_face_flux(
                                        h[idx - n - 1], hij, h[idx + n + 1], h[idx + 2 * n + 2],
                                        cij, c[idx + n + 1],
                                        coeffs_ref.a_ne[idx], coeffs_ref.mob_ne[idx],
                                        d_ref.lg, d_ref.inv_d_diag,
                                    );
                                    let (fnw, fcnw) = interior_face_flux(
                                        h[idx - n + 1], hij, h[idx + n - 1], h[idx + 2 * n - 2],
                                        cij, c[idx + n - 1],
                                        coeffs_ref.a_nw[idx], coeffs_ref.mob_nw[idx],
                                        d_ref.lg, d_ref.inv_d_diag,
                                    );
                                    fh_row[j] = FaceQuad { e: fe, n: fn_, ne: fne, nw: fnw };
                                    fc_row[j] = FaceQuad { e: fce, n: fcn, ne: fcne, nw: fcnw };
                                } else {
                                    let fe = interior_face_h_flux(
                                        h[idx - 1], hij, h[idx + 1], h[idx + 2],
                                        coeffs_ref.a_e[idx], coeffs_ref.mob_e[idx],
                                        d_ref.lg, d_ref.inv_dx,
                                    );
                                    let fn_ = interior_face_h_flux(
                                        h[idx - n], hij, h[idx + n], h[idx + 2 * n],
                                        coeffs_ref.a_n[idx], coeffs_ref.mob_n[idx],
                                        d_ref.lg, d_ref.inv_dx,
                                    );
                                    let fne = interior_face_h_flux(
                                        h[idx - n - 1], hij, h[idx + n + 1], h[idx + 2 * n + 2],
                                        coeffs_ref.a_ne[idx], coeffs_ref.mob_ne[idx],
                                        d_ref.lg, d_ref.inv_d_diag,
                                    );
                                    let fnw = interior_face_h_flux(
                                        h[idx - n + 1], hij, h[idx + n - 1], h[idx + 2 * n - 2],
                                        coeffs_ref.a_nw[idx], coeffs_ref.mob_nw[idx],
                                        d_ref.lg, d_ref.inv_d_diag,
                                    );
                                    fh_row[j] = FaceQuad { e: fe, n: fn_, ne: fne, nw: fnw };
                                }
                            }
                            for j in jc1..j1 {
                                compute_rim_j(j, fh_row, fc_row);
                            }
                        } else {
                            for j in j0..j1 {
                                compute_rim_j(j, fh_row, fc_row);
                            }
                        }
                    });
            }

            // Pass 2: Gather fluxes, apply evap/aging, fuse wave_max/diff_max reduction.
            let (next_wave_max, next_diff_max, spun_rate_step, evap_depth_step) = {
                let h = &bufs.h_cur;
                let c = &bufs.c_cur;
                let fh = &bufs.face_h;
                let fc = &bufs.face_c;
                let mob = &bufs.mobility;
                let w_buf = &bufs.weights;
                let ws_buf = &bufs.side_weights;
                let coeffs_ref = &*coeffs;
                let d_ref = d;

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

                        let update_rim_j = |j: usize,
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

                            let f_ij = fh[idx];
                            let fc_ij = if TRACK_CHEM { fc[idx] } else { FaceQuad::default() };

                            let mut ax_f = f_ij.e + f_ij.n;
                            let mut ax_fc = fc_ij.e + fc_ij.n;
                            let mut dg_f = f_ij.ne + f_ij.nw;
                            let mut dg_fc = fc_ij.ne + fc_ij.nw;

                            if !topo.in_wafer(ii, jj + 1) {
                                *spun_row += AXIAL_STENCIL_WEIGHT * f_ij.e;
                            }
                            if !topo.in_wafer(ii + 1, jj) {
                                *spun_row += AXIAL_STENCIL_WEIGHT * f_ij.n;
                            }
                            if !topo.in_wafer(ii + 1, jj + 1) {
                                *spun_row += DIAG_DIV_WEIGHT * f_ij.ne;
                            }
                            if !topo.in_wafer(ii + 1, jj - 1) {
                                *spun_row += DIAG_DIV_WEIGHT * f_ij.nw;
                            }

                            // West
                            if topo.in_wafer(ii, jj - 1) {
                                ax_f -= fh[idx - 1].e;
                                if TRACK_CHEM {
                                    ax_fc -= fc[idx - 1].e;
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
                            // South
                            if topo.in_wafer(ii - 1, jj) {
                                ax_f -= fh[idx - n].n;
                                if TRACK_CHEM {
                                    ax_fc -= fc[idx - n].n;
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
                            // SW
                            if topo.in_wafer(ii - 1, jj - 1) {
                                dg_f -= fh[idx - n - 1].ne;
                                if TRACK_CHEM {
                                    dg_fc -= fc[idx - n - 1].ne;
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
                            // SE
                            if topo.in_wafer(ii - 1, jj + 1) {
                                dg_f -= fh[idx - n + 1].nw;
                                if TRACK_CHEM {
                                    dg_fc -= fc[idx - n + 1].nw;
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
                                update_rim_j(
                                    j, hn_row, cn_row, &mut w_row, &mut d_row,
                                    &mut spun_row, &mut evap_row,
                                );
                            }
                            // Branchless core gather + update + CFL reduction
                            for j in jc0..jc1 {
                                let idx = row_off + j;
                                let hij = h[idx];
                                let f_ij = fh[idx];
                                let ax_f = f_ij.e + f_ij.n - fh[idx - 1].e - fh[idx - n].n;
                                let dg_f =
                                    f_ij.ne + f_ij.nw - fh[idx - n - 1].ne - fh[idx - n + 1].nw;
                                let net_f = AXIAL_STENCIL_WEIGHT * ax_f + DIAG_DIV_WEIGHT * dg_f;
                                let mut h_post = hij - dt_over_dx * net_f;
                                if h_post < 0.0 {
                                    h_post = 0.0;
                                }
                                let dh_evap = if evap_max < h_post { evap_max } else { h_post };
                                let h_final = h_post - dh_evap;
                                evap_row += dh_evap;
                                hn_row[j] = h_final;

                                if TRACK_CHEM {
                                    if h_final > DRY_EPS_M && h_post > DRY_EPS_M {
                                        let fc_ij = fc[idx];
                                        let ax_fc =
                                            fc_ij.e + fc_ij.n - fc[idx - 1].e - fc[idx - n].n;
                                        let dg_fc = fc_ij.ne + fc_ij.nw
                                            - fc[idx - n - 1].ne
                                            - fc[idx - n + 1].nw;
                                        let net_cf = AXIAL_STENCIL_WEIGHT * ax_fc
                                            + DIAG_DIV_WEIGHT * dg_fc;
                                        let mut c_aged = ((hij * c[idx] - dt_over_dx * net_cf)
                                            / h_post)
                                            * age_decay;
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
                                    if wave > w_row {
                                        w_row = wave;
                                    }
                                    if diff > d_row {
                                        d_row = diff;
                                    }
                                }
                            }
                            for j in jc1..j1 {
                                update_rim_j(
                                    j, hn_row, cn_row, &mut w_row, &mut d_row,
                                    &mut spun_row, &mut evap_row,
                                );
                            }
                        } else {
                            for j in j0..j1 {
                                update_rim_j(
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
            };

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

/// Lock-free Rayon 2-pass SoA face-buffer CFL integrator with branchless SIMD-friendly core loops.
pub fn advance_cfl_parallel_soa<const TRACK_CHEM: bool>(
    topo: &GridTopology,
    x_m: &[f64],
    y_m: &[f64],
    coeffs: &mut MacroFaceCoeffs,
    bufs: &mut ScratchBuffers,
    p: &StepParams,
) -> (f64, f64, f64, i64) {
    let n = topo.n;
    let d = DerivedForcing::from_params(p);
    let any_flow = p.active_flow > 0.0 || p.active_side_flow > 0.0;

    let (total_w, total_w_side, mut wave_max, mut diff_max) =
        prepare_macro_step(topo, x_m, y_m, coeffs, bufs, p, &d);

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

            // Pass 1: SoA directional loops (branchless core + rim fallback).
            {
                let h = &bufs.h_cur;
                let c = &bufs.c_cur;
                let mob = &bufs.mobility;
                let coeffs_ref = &*coeffs;
                let d_ref = d;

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

                                // East
                                let (ve, vce) = if topo.in_wafer(ii, jj + 1) {
                                    let h_r = h[idx + 1];
                                    let h_ll = h_neighbor(h, topo, ii, jj - 1, hij);
                                    let h_rr = h_neighbor(h, topo, ii, jj + 2, h_r);
                                    if TRACK_CHEM {
                                        interior_face_flux(
                                            h_ll, hij, h_r, h_rr, cij, c[idx + 1],
                                            coeffs_ref.a_e[idx], coeffs_ref.mob_e[idx],
                                            d_ref.lg, d_ref.inv_dx,
                                        )
                                    } else {
                                        (interior_face_h_flux(
                                            h_ll, hij, h_r, h_rr,
                                            coeffs_ref.a_e[idx], coeffs_ref.mob_e[idx],
                                            d_ref.lg, d_ref.inv_dx,
                                        ), 0.0)
                                    }
                                } else {
                                    let q = rim_outflow_rate(hij, coeffs_ref.a_e[idx], 1.0, mob_ij);
                                    (q, if TRACK_CHEM { q * cij } else { 0.0 })
                                };
                                fe_r[j] = ve;
                                if TRACK_CHEM {
                                    fce_r[j] = vce;
                                }

                                // North
                                let (vn, vcn) = if topo.in_wafer(ii + 1, jj) {
                                    let h_r = h[idx + n];
                                    let h_ll = h_neighbor(h, topo, ii - 1, jj, hij);
                                    let h_rr = h_neighbor(h, topo, ii + 2, jj, h_r);
                                    if TRACK_CHEM {
                                        interior_face_flux(
                                            h_ll, hij, h_r, h_rr, cij, c[idx + n],
                                            coeffs_ref.a_n[idx], coeffs_ref.mob_n[idx],
                                            d_ref.lg, d_ref.inv_dx,
                                        )
                                    } else {
                                        (interior_face_h_flux(
                                            h_ll, hij, h_r, h_rr,
                                            coeffs_ref.a_n[idx], coeffs_ref.mob_n[idx],
                                            d_ref.lg, d_ref.inv_dx,
                                        ), 0.0)
                                    }
                                } else {
                                    let q = rim_outflow_rate(hij, coeffs_ref.a_n[idx], 1.0, mob_ij);
                                    (q, if TRACK_CHEM { q * cij } else { 0.0 })
                                };
                                fn_r[j] = vn;
                                if TRACK_CHEM {
                                    fcn_r[j] = vcn;
                                }

                                // NE
                                let (vne, vcne) = if topo.in_wafer(ii + 1, jj + 1) {
                                    let h_r = h[idx + n + 1];
                                    let h_ll = h_neighbor(h, topo, ii - 1, jj - 1, hij);
                                    let h_rr = h_neighbor(h, topo, ii + 2, jj + 2, h_r);
                                    if TRACK_CHEM {
                                        interior_face_flux(
                                            h_ll, hij, h_r, h_rr, cij, c[idx + n + 1],
                                            coeffs_ref.a_ne[idx], coeffs_ref.mob_ne[idx],
                                            d_ref.lg, d_ref.inv_d_diag,
                                        )
                                    } else {
                                        (interior_face_h_flux(
                                            h_ll, hij, h_r, h_rr,
                                            coeffs_ref.a_ne[idx], coeffs_ref.mob_ne[idx],
                                            d_ref.lg, d_ref.inv_d_diag,
                                        ), 0.0)
                                    }
                                } else {
                                    let q = rim_outflow_rate(hij, coeffs_ref.a_ne[idx], 1.0, mob_ij);
                                    (q, if TRACK_CHEM { q * cij } else { 0.0 })
                                };
                                fne_r[j] = vne;
                                if TRACK_CHEM {
                                    fcne_r[j] = vcne;
                                }

                                // NW
                                let (vnw, vcnw) = if topo.in_wafer(ii + 1, jj - 1) {
                                    let h_r = h[idx + n - 1];
                                    let h_ll = h_neighbor(h, topo, ii - 1, jj + 1, hij);
                                    let h_rr = h_neighbor(h, topo, ii + 2, jj - 2, h_r);
                                    if TRACK_CHEM {
                                        interior_face_flux(
                                            h_ll, hij, h_r, h_rr, cij, c[idx + n - 1],
                                            coeffs_ref.a_nw[idx], coeffs_ref.mob_nw[idx],
                                            d_ref.lg, d_ref.inv_d_diag,
                                        )
                                    } else {
                                        (interior_face_h_flux(
                                            h_ll, hij, h_r, h_rr,
                                            coeffs_ref.a_nw[idx], coeffs_ref.mob_nw[idx],
                                            d_ref.lg, d_ref.inv_d_diag,
                                        ), 0.0)
                                    }
                                } else {
                                    let q = rim_outflow_rate(hij, coeffs_ref.a_nw[idx], 1.0, mob_ij);
                                    (q, if TRACK_CHEM { q * cij } else { 0.0 })
                                };
                                fnw_r[j] = vnw;
                                if TRACK_CHEM {
                                    fcnw_r[j] = vcnw;
                                }
                            };

                            if jc0 < jc1 {
                                for j in j0..jc0 {
                                    compute_rim(j, fe_r, fn_r, fne_r, fnw_r, fce_r, fcn_r, fcne_r, fcnw_r);
                                }
                                // 4 separate contiguous branchless SIMD loops over core span
                                let h_m1 = &h[row_off - 1..];
                                let h_0 = &h[row_off..];
                                let h_p1 = &h[row_off + 1..];
                                let h_p2 = &h[row_off + 2..];
                                let ae_r = &coeffs_ref.a_e[row_off..];
                                let me_r = &coeffs_ref.mob_e[row_off..];
                                if TRACK_CHEM {
                                    let c_0 = &c[row_off..];
                                    let c_p1 = &c[row_off + 1..];
                                    for j in jc0..jc1 {
                                        let (v, vc) = interior_face_flux_branchless(
                                            h_m1[j], h_0[j], h_p1[j], h_p2[j],
                                            c_0[j], c_p1[j],
                                            ae_r[j], me_r[j], d_ref.lg, d_ref.inv_dx,
                                        );
                                        fe_r[j] = v;
                                        fce_r[j] = vc;
                                    }
                                } else {
                                    for j in jc0..jc1 {
                                        fe_r[j] = interior_face_h_flux_branchless(
                                            h_m1[j], h_0[j], h_p1[j], h_p2[j],
                                            ae_r[j], me_r[j], d_ref.lg, d_ref.inv_dx,
                                        );
                                    }
                                }

                                let h_sm = &h[row_off - n..];
                                let h_np1 = &h[row_off + n..];
                                let h_np2 = &h[row_off + 2 * n..];
                                let an_r = &coeffs_ref.a_n[row_off..];
                                let mn_r = &coeffs_ref.mob_n[row_off..];
                                if TRACK_CHEM {
                                    let c_0 = &c[row_off..];
                                    let c_np1 = &c[row_off + n..];
                                    for j in jc0..jc1 {
                                        let (v, vc) = interior_face_flux_branchless(
                                            h_sm[j], h_0[j], h_np1[j], h_np2[j],
                                            c_0[j], c_np1[j],
                                            an_r[j], mn_r[j], d_ref.lg, d_ref.inv_dx,
                                        );
                                        fn_r[j] = v;
                                        fcn_r[j] = vc;
                                    }
                                } else {
                                    for j in jc0..jc1 {
                                        fn_r[j] = interior_face_h_flux_branchless(
                                            h_sm[j], h_0[j], h_np1[j], h_np2[j],
                                            an_r[j], mn_r[j], d_ref.lg, d_ref.inv_dx,
                                        );
                                    }
                                }

                                let h_sw = &h[row_off - n - 1..];
                                let h_ne = &h[row_off + n + 1..];
                                let h_ne2 = &h[row_off + 2 * n + 2..];
                                let ane_r = &coeffs_ref.a_ne[row_off..];
                                let mne_r = &coeffs_ref.mob_ne[row_off..];
                                if TRACK_CHEM {
                                    let c_0 = &c[row_off..];
                                    let c_ne = &c[row_off + n + 1..];
                                    for j in jc0..jc1 {
                                        let (v, vc) = interior_face_flux_branchless(
                                            h_sw[j], h_0[j], h_ne[j], h_ne2[j],
                                            c_0[j], c_ne[j],
                                            ane_r[j], mne_r[j], d_ref.lg, d_ref.inv_d_diag,
                                        );
                                        fne_r[j] = v;
                                        fcne_r[j] = vc;
                                    }
                                } else {
                                    for j in jc0..jc1 {
                                        fne_r[j] = interior_face_h_flux_branchless(
                                            h_sw[j], h_0[j], h_ne[j], h_ne2[j],
                                            ane_r[j], mne_r[j], d_ref.lg, d_ref.inv_d_diag,
                                        );
                                    }
                                }

                                let h_se = &h[row_off - n + 1..];
                                let h_nw = &h[row_off + n - 1..];
                                let h_nw2 = &h[row_off + 2 * n - 2..];
                                let anw_r = &coeffs_ref.a_nw[row_off..];
                                let mnw_r = &coeffs_ref.mob_nw[row_off..];
                                if TRACK_CHEM {
                                    let c_0 = &c[row_off..];
                                    let c_nw = &c[row_off + n - 1..];
                                    for j in jc0..jc1 {
                                        let (v, vc) = interior_face_flux_branchless(
                                            h_se[j], h_0[j], h_nw[j], h_nw2[j],
                                            c_0[j], c_nw[j],
                                            anw_r[j], mnw_r[j], d_ref.lg, d_ref.inv_d_diag,
                                        );
                                        fnw_r[j] = v;
                                        fcnw_r[j] = vc;
                                    }
                                } else {
                                    for j in jc0..jc1 {
                                        fnw_r[j] = interior_face_h_flux_branchless(
                                            h_se[j], h_0[j], h_nw[j], h_nw2[j],
                                            anw_r[j], mnw_r[j], d_ref.lg, d_ref.inv_d_diag,
                                        );
                                    }
                                }

                                for j in jc1..j1 {
                                    compute_rim(j, fe_r, fn_r, fne_r, fnw_r, fce_r, fcn_r, fcne_r, fcnw_r);
                                }
                            } else {
                                for j in j0..j1 {
                                    compute_rim(j, fe_r, fn_r, fne_r, fnw_r, fce_r, fcn_r, fcne_r, fcnw_r);
                                }
                            }
                        },
                    );
            }

            // Pass 2: SoA gather + evap/aging + fused wave/diff reduction.
            let (next_wave_max, next_diff_max, spun_rate_step, evap_depth_step) = {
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
                let mob = &bufs.mobility;
                let w_buf = &bufs.weights;
                let ws_buf = &bufs.side_weights;
                let coeffs_ref = &*coeffs;
                let d_ref = d;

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
                                    let net_cf = AXIAL_STENCIL_WEIGHT * ax_fc + DIAG_DIV_WEIGHT * dg_fc;
                                    let denom = if wet && h_post > DRY_EPS_M { h_post } else { 1.0 };
                                    let c_aged = (((hij * c_r[j] - dt_over_dx * net_cf) / denom) * age_decay).max(0.0);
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
            };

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
