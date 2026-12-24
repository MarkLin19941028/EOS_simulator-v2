use crate::flux::{diag_face_accel, face_accel};
use crate::topology::GridTopology;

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

    #[allow(clippy::too_many_arguments)]
    pub fn precompute_forcing(
        &mut self,
        topo: &GridTopology,
        x_m: &[f64],
        y_m: &[f64],
        weights: &[f64],
        side_weights: &[f64],
        dx: f64,
        omega2: f64,
        has_jet: bool,
        eff_jet_scale: f64,
        nozzle_x_m: f64,
        nozzle_y_m: f64,
        has_side_jet: bool,
        eff_side_jet_scale: f64,
        side_nozzle_x_m: f64,
        side_nozzle_y_m: f64,
    ) {
        let n = topo.n;
        let half_dx = 0.5 * dx;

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
                let w_ij = if has_jet { weights[idx] } else { 0.0 };
                let ws_ij = if has_side_jet { side_weights[idx] } else { 0.0 };

                // East face (i, j+1)
                let (we, wse) = if j + 1 < n && topo.mask[idx + 1] != 0 {
                    (
                        if has_jet { 0.5 * (w_ij + weights[idx + 1]) } else { 0.0 },
                        if has_side_jet { 0.5 * (ws_ij + side_weights[idx + 1]) } else { 0.0 },
                    )
                } else {
                    (w_ij, ws_ij)
                };
                self.a_e[idx] = face_accel(
                    omega2,
                    x_ij + half_dx,
                    has_jet,
                    eff_jet_scale,
                    nozzle_x_m,
                    we,
                    has_side_jet,
                    eff_side_jet_scale,
                    side_nozzle_x_m,
                    wse,
                );

                // North face (i+1, j)
                let (wn, wsn) = if i + 1 < n && topo.mask[idx + n] != 0 {
                    (
                        if has_jet { 0.5 * (w_ij + weights[idx + n]) } else { 0.0 },
                        if has_side_jet { 0.5 * (ws_ij + side_weights[idx + n]) } else { 0.0 },
                    )
                } else {
                    (w_ij, ws_ij)
                };
                self.a_n[idx] = face_accel(
                    omega2,
                    y_ij + half_dx,
                    has_jet,
                    eff_jet_scale,
                    nozzle_y_m,
                    wn,
                    has_side_jet,
                    eff_side_jet_scale,
                    side_nozzle_y_m,
                    wsn,
                );

                // Northeast face (i+1, j+1)
                let (wne, wsne) = if i + 1 < n && j + 1 < n && topo.mask[idx + n + 1] != 0 {
                    (
                        if has_jet { 0.5 * (w_ij + weights[idx + n + 1]) } else { 0.0 },
                        if has_side_jet { 0.5 * (ws_ij + side_weights[idx + n + 1]) } else { 0.0 },
                    )
                } else {
                    (w_ij, ws_ij)
                };
                self.a_ne[idx] = diag_face_accel(
                    omega2,
                    x_ij + half_dx,
                    y_ij + half_dx,
                    1.0,
                    1.0,
                    has_jet,
                    eff_jet_scale,
                    nozzle_x_m,
                    nozzle_y_m,
                    wne,
                    has_side_jet,
                    eff_side_jet_scale,
                    side_nozzle_x_m,
                    side_nozzle_y_m,
                    wsne,
                );

                // Northwest face (i+1, j-1)
                let (wnw, wsnw) = if i + 1 < n && j > 0 && topo.mask[idx + n - 1] != 0 {
                    (
                        if has_jet { 0.5 * (w_ij + weights[idx + n - 1]) } else { 0.0 },
                        if has_side_jet { 0.5 * (ws_ij + side_weights[idx + n - 1]) } else { 0.0 },
                    )
                } else {
                    (w_ij, ws_ij)
                };
                self.a_nw[idx] = diag_face_accel(
                    omega2,
                    x_ij - half_dx,
                    y_ij + half_dx,
                    -1.0,
                    1.0,
                    has_jet,
                    eff_jet_scale,
                    nozzle_x_m,
                    nozzle_y_m,
                    wnw,
                    has_side_jet,
                    eff_side_jet_scale,
                    side_nozzle_x_m,
                    side_nozzle_y_m,
                    wsnw,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn precompute_mobility_and_cfl(
        &mut self,
        topo: &GridTopology,
        mobility: &[f64],
        x_m: &[f64],
        y_m: &[f64],
        weights: &[f64],
        side_weights: &[f64],
        dx: f64,
        omega2: f64,
        lg: f64,
        has_jet: bool,
        eff_jet_scale: f64,
        nozzle_x_m: f64,
        nozzle_y_m: f64,
        has_side_jet: bool,
        eff_side_jet_scale: f64,
        side_nozzle_x_m: f64,
        side_nozzle_y_m: f64,
    ) {
        let n = topo.n;
        let half_dx = 0.5 * dx;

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
                let mut ax_mag = (omega2 * x_ij).abs();
                let mut ay_mag = (omega2 * y_ij).abs();
                if has_jet {
                    let w_ij = weights[idx];
                    let dx_eff = (x_ij - nozzle_x_m).abs().max(half_dx);
                    let dy_eff = (y_ij - nozzle_y_m).abs().max(half_dx);
                    ax_mag += eff_jet_scale * dx_eff * w_ij;
                    ay_mag += eff_jet_scale * dy_eff * w_ij;
                }
                if has_side_jet {
                    let ws_ij = side_weights[idx];
                    let sdx_eff = (x_ij - side_nozzle_x_m).abs().max(half_dx);
                    let sdy_eff = (y_ij - side_nozzle_y_m).abs().max(half_dx);
                    ax_mag += eff_side_jet_scale * sdx_eff * ws_ij;
                    ay_mag += eff_side_jet_scale * sdy_eff * ws_ij;
                }
                self.wave_coeff[idx] = 3.0 * m_ij * (ax_mag + ay_mag);
                self.diff_coeff[idx] = m_ij * lg;
            }
        }
    }
}
