use crate::film::flux::{diag_face_accel, face_accel, INV_SQRT2};
use crate::topology::GridTopology;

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
pub struct DerivedForcing {
    pub omega2: f64,
    pub lg: f64,
    pub has_jet: bool,
    pub eff_jet_scale: f64,
    pub has_side_jet: bool,
    pub eff_side_jet_scale: f64,
    pub inv_dx: f64,
    pub inv_d_diag: f64,
    pub half_dx: f64,
    pub cell_area: f64,
}

impl DerivedForcing {
    pub fn from_params(p: &StepParams) -> Self {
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
            inv_d_diag: inv_dx * INV_SQRT2,
            half_dx: 0.5 * p.dx,
            cell_area: p.dx * p.dx,
        }
    }
}

/// Reusable macro-step invariant buffers (sized `n * n`).
/// Geometric/forcing accelerations are separated from fluid mobility so future multi-rate
/// `mobility(T, phi_IPA)` updates can refresh `mob_*` independently.
pub struct MacroFaceCoeffs {
    pub a_e: Vec<f64>,
    pub a_n: Vec<f64>,
    pub a_ne: Vec<f64>,
    pub a_nw: Vec<f64>,

    pub mob_e: Vec<f64>,
    pub mob_n: Vec<f64>,
    pub mob_ne: Vec<f64>,
    pub mob_nw: Vec<f64>,

    pub wave_coeff: Vec<f64>,
    pub diff_coeff: Vec<f64>,
}

impl MacroFaceCoeffs {
    pub fn new(n: usize) -> Self {
        let len = n * n;
        Self {
            a_e: vec![0.0; len],
            a_n: vec![0.0; len],
            a_ne: vec![0.0; len],
            a_nw: vec![0.0; len],
            mob_e: vec![0.0; len],
            mob_n: vec![0.0; len],
            mob_ne: vec![0.0; len],
            mob_nw: vec![0.0; len],
            wave_coeff: vec![0.0; len],
            diff_coeff: vec![0.0; len],
        }
    }

    pub fn precompute_forcing(
        &mut self,
        topo: &GridTopology,
        x_m: &[f64],
        y_m: &[f64],
        weights: &[f64],
        side_weights: &[f64],
        p: &StepParams,
        d: &DerivedForcing,
    ) {
        let n = topo.n;

        for i in 0..n {
            let (j0, j1) = topo.row_spans[i];
            if j0 >= j1 {
                continue;
            }
            let row_off = i * n;
            for j in j0..j1 {
                let idx = row_off + j;
                if topo.mask[idx] == 0 {
                    continue;
                }
                let x_ij = x_m[idx];
                let y_ij = y_m[idx];
                let w_ij = if d.has_jet { weights[idx] } else { 0.0 };
                let ws_ij = if d.has_side_jet { side_weights[idx] } else { 0.0 };

                // East face (i, j+1)
                let (we, wse) = if j + 1 < n && topo.mask[idx + 1] != 0 {
                    (
                        if d.has_jet { 0.5 * (w_ij + weights[idx + 1]) } else { 0.0 },
                        if d.has_side_jet { 0.5 * (ws_ij + side_weights[idx + 1]) } else { 0.0 },
                    )
                } else {
                    (w_ij, ws_ij)
                };
                self.a_e[idx] = face_accel(
                    d.omega2,
                    x_ij + d.half_dx,
                    d.has_jet,
                    d.eff_jet_scale,
                    p.nozzle_x_m,
                    we,
                    d.has_side_jet,
                    d.eff_side_jet_scale,
                    p.side_nozzle_x_m,
                    wse,
                );

                // North face (i+1, j)
                let (wn, wsn) = if i + 1 < n && topo.mask[idx + n] != 0 {
                    (
                        if d.has_jet { 0.5 * (w_ij + weights[idx + n]) } else { 0.0 },
                        if d.has_side_jet { 0.5 * (ws_ij + side_weights[idx + n]) } else { 0.0 },
                    )
                } else {
                    (w_ij, ws_ij)
                };
                self.a_n[idx] = face_accel(
                    d.omega2,
                    y_ij + d.half_dx,
                    d.has_jet,
                    d.eff_jet_scale,
                    p.nozzle_y_m,
                    wn,
                    d.has_side_jet,
                    d.eff_side_jet_scale,
                    p.side_nozzle_y_m,
                    wsn,
                );

                // Northeast face (i+1, j+1)
                let (wne, wsne) = if i + 1 < n && j + 1 < n && topo.mask[idx + n + 1] != 0 {
                    (
                        if d.has_jet { 0.5 * (w_ij + weights[idx + n + 1]) } else { 0.0 },
                        if d.has_side_jet {
                            0.5 * (ws_ij + side_weights[idx + n + 1])
                        } else {
                            0.0
                        },
                    )
                } else {
                    (w_ij, ws_ij)
                };
                self.a_ne[idx] = diag_face_accel(
                    d.omega2,
                    x_ij + d.half_dx,
                    y_ij + d.half_dx,
                    1.0,
                    1.0,
                    d.has_jet,
                    d.eff_jet_scale,
                    p.nozzle_x_m,
                    p.nozzle_y_m,
                    wne,
                    d.has_side_jet,
                    d.eff_side_jet_scale,
                    p.side_nozzle_x_m,
                    p.side_nozzle_y_m,
                    wsne,
                );

                // Northwest face (i+1, j-1)
                let (wnw, wsnw) = if i + 1 < n && j > 0 && topo.mask[idx + n - 1] != 0 {
                    (
                        if d.has_jet { 0.5 * (w_ij + weights[idx + n - 1]) } else { 0.0 },
                        if d.has_side_jet {
                            0.5 * (ws_ij + side_weights[idx + n - 1])
                        } else {
                            0.0
                        },
                    )
                } else {
                    (w_ij, ws_ij)
                };
                self.a_nw[idx] = diag_face_accel(
                    d.omega2,
                    x_ij - d.half_dx,
                    y_ij + d.half_dx,
                    -1.0,
                    1.0,
                    d.has_jet,
                    d.eff_jet_scale,
                    p.nozzle_x_m,
                    p.nozzle_y_m,
                    wnw,
                    d.has_side_jet,
                    d.eff_side_jet_scale,
                    p.side_nozzle_x_m,
                    p.side_nozzle_y_m,
                    wsnw,
                );
            }
        }
    }

    pub fn precompute_mobility_and_cfl(
        &mut self,
        topo: &GridTopology,
        mobility: &[f64],
        x_m: &[f64],
        y_m: &[f64],
        weights: &[f64],
        side_weights: &[f64],
        p: &StepParams,
        d: &DerivedForcing,
    ) {
        let n = topo.n;

        for i in 0..n {
            let (j0, j1) = topo.row_spans[i];
            if j0 >= j1 {
                continue;
            }
            let row_off = i * n;
            for j in j0..j1 {
                let idx = row_off + j;
                if topo.mask[idx] == 0 {
                    self.wave_coeff[idx] = 0.0;
                    self.diff_coeff[idx] = 0.0;
                    continue;
                }
                let m_ij = mobility[idx];

                self.mob_e[idx] = if j + 1 < n && topo.mask[idx + 1] != 0 {
                    0.5 * (m_ij + mobility[idx + 1])
                } else {
                    m_ij
                };
                self.mob_n[idx] = if i + 1 < n && topo.mask[idx + n] != 0 {
                    0.5 * (m_ij + mobility[idx + n])
                } else {
                    m_ij
                };
                self.mob_ne[idx] = if i + 1 < n && j + 1 < n && topo.mask[idx + n + 1] != 0 {
                    0.5 * (m_ij + mobility[idx + n + 1])
                } else {
                    m_ij
                };
                self.mob_nw[idx] = if i + 1 < n && j > 0 && topo.mask[idx + n - 1] != 0 {
                    0.5 * (m_ij + mobility[idx + n - 1])
                } else {
                    m_ij
                };

                let x_ij = x_m[idx];
                let y_ij = y_m[idx];
                let mut ax_mag = (d.omega2 * x_ij).abs();
                let mut ay_mag = (d.omega2 * y_ij).abs();
                if d.has_jet {
                    let w_ij = weights[idx];
                    let dx_eff = (x_ij - p.nozzle_x_m).abs().max(d.half_dx);
                    let dy_eff = (y_ij - p.nozzle_y_m).abs().max(d.half_dx);
                    ax_mag += d.eff_jet_scale * dx_eff * w_ij;
                    ay_mag += d.eff_jet_scale * dy_eff * w_ij;
                }
                if d.has_side_jet {
                    let ws_ij = side_weights[idx];
                    let sdx_eff = (x_ij - p.side_nozzle_x_m).abs().max(d.half_dx);
                    let sdy_eff = (y_ij - p.side_nozzle_y_m).abs().max(d.half_dx);
                    ax_mag += d.eff_side_jet_scale * sdx_eff * ws_ij;
                    ay_mag += d.eff_side_jet_scale * sdy_eff * ws_ij;
                }
                self.wave_coeff[idx] = 3.0 * m_ij * (ax_mag + ay_mag);
                self.diff_coeff[idx] = m_ij * d.lg;
            }
        }
    }
}
