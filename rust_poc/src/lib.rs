mod flux;
mod integrator;
mod precompute;
mod topology;

use numpy::{PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::integrator::{
    advance_cfl_parallel, advance_cfl_parallel_soa, advance_cfl_serial, ScratchBuffers, StepParams,
};
use crate::precompute::MacroFaceCoeffs;
use crate::topology::GridTopology;

#[pyclass]
pub struct RustFilmKernel {
    topo: GridTopology,
    x_m: Vec<f64>,
    y_m: Vec<f64>,
    dx: f64,
    coeffs: MacroFaceCoeffs,
    bufs: ScratchBuffers,
}

#[pymethods]
impl RustFilmKernel {
    #[new]
    fn new(
        x_m: PyReadonlyArray2<'_, f64>,
        y_m: PyReadonlyArray2<'_, f64>,
        wafer_mask: PyReadonlyArray2<'_, bool>,
        dx: f64,
    ) -> PyResult<Self> {
        let shape = wafer_mask.shape();
        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(PyValueError::new_err("wafer_mask must be a square 2D array"));
        }
        let n = shape[0];
        if x_m.shape() != shape || y_m.shape() != shape {
            return Err(PyValueError::new_err("x_m and y_m must match wafer_mask shape"));
        }

        let x_vec = x_m.as_slice()?.to_vec();
        let y_vec = y_m.as_slice()?.to_vec();
        let mask_slice = wafer_mask.as_slice()?;

        let topo = GridTopology::from_mask(n, mask_slice);
        let coeffs = MacroFaceCoeffs::new(n);
        let bufs = ScratchBuffers::new(n);

        Ok(Self {
            topo,
            x_m: x_vec,
            y_m: y_vec,
            dx,
            coeffs,
            bufs,
        })
    }

    #[getter]
    fn n(&self) -> usize {
        self.topo.n
    }

    #[getter]
    fn rim_cell_count(&self) -> usize {
        self.topo.rim_cells.len()
    }

    #[getter]
    fn core_cell_count(&self) -> usize {
        let mut count = 0usize;
        for &(j0, j1) in &self.topo.core_spans {
            if j1 > j0 {
                count += j1 - j0;
            }
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        h, c, mobility, dt_total, cfl_max, omega, g_eff, leveling_coeff,
        eff_evap_m_s, tau_chem_s, active_flow, nozzle_x_m, nozzle_y_m,
        sigma_m, jet_accel_scale, inlet_activity = 1.0, active_side_flow = 0.0,
        side_nozzle_x_m = 0.0, side_nozzle_y_m = 0.0, side_jet_accel_scale = 0.0,
        track_chemistry = true
    ))]
    fn advance_cfl_serial(
        &mut self,
        py: Python<'_>,
        mut h: PyReadwriteArray2<'_, f64>,
        mut c: PyReadwriteArray2<'_, f64>,
        mobility: PyReadonlyArray2<'_, f64>,
        dt_total: f64,
        cfl_max: f64,
        omega: f64,
        g_eff: f64,
        leveling_coeff: f64,
        eff_evap_m_s: f64,
        tau_chem_s: f64,
        active_flow: f64,
        nozzle_x_m: f64,
        nozzle_y_m: f64,
        sigma_m: f64,
        jet_accel_scale: f64,
        inlet_activity: f64,
        active_side_flow: f64,
        side_nozzle_x_m: f64,
        side_nozzle_y_m: f64,
        side_jet_accel_scale: f64,
        track_chemistry: bool,
    ) -> PyResult<(f64, f64, f64, i64)> {
        let params = StepParams {
            dx: self.dx,
            dt_total,
            cfl_max,
            omega,
            g_eff,
            leveling_coeff,
            eff_evap_m_s,
            tau_chem_s,
            active_flow,
            nozzle_x_m,
            nozzle_y_m,
            sigma_m,
            jet_accel_scale,
            inlet_activity,
            active_side_flow,
            side_nozzle_x_m,
            side_nozzle_y_m,
            side_jet_accel_scale,
        };

        self.bufs.h_cur.copy_from_slice(h.as_slice()?);
        if track_chemistry {
            self.bufs.c_cur.copy_from_slice(c.as_slice()?);
        }
        self.bufs.mobility.copy_from_slice(mobility.as_slice()?);

        let topo = &self.topo;
        let x_m = &self.x_m;
        let y_m = &self.y_m;
        let coeffs = &mut self.coeffs;
        let bufs = &mut self.bufs;

        let res = py.allow_threads(|| {
            if track_chemistry {
                advance_cfl_serial::<true>(topo, x_m, y_m, coeffs, bufs, &params)
            } else {
                advance_cfl_serial::<false>(topo, x_m, y_m, coeffs, bufs, &params)
            }
        });

        h.as_slice_mut()?.copy_from_slice(&self.bufs.h_cur);
        if track_chemistry {
            c.as_slice_mut()?.copy_from_slice(&self.bufs.c_cur);
        }
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        h, c, mobility, dt_total, cfl_max, omega, g_eff, leveling_coeff,
        eff_evap_m_s, tau_chem_s, active_flow, nozzle_x_m, nozzle_y_m,
        sigma_m, jet_accel_scale, inlet_activity = 1.0, active_side_flow = 0.0,
        side_nozzle_x_m = 0.0, side_nozzle_y_m = 0.0, side_jet_accel_scale = 0.0,
        track_chemistry = true
    ))]
    fn advance_cfl_parallel(
        &mut self,
        py: Python<'_>,
        mut h: PyReadwriteArray2<'_, f64>,
        mut c: PyReadwriteArray2<'_, f64>,
        mobility: PyReadonlyArray2<'_, f64>,
        dt_total: f64,
        cfl_max: f64,
        omega: f64,
        g_eff: f64,
        leveling_coeff: f64,
        eff_evap_m_s: f64,
        tau_chem_s: f64,
        active_flow: f64,
        nozzle_x_m: f64,
        nozzle_y_m: f64,
        sigma_m: f64,
        jet_accel_scale: f64,
        inlet_activity: f64,
        active_side_flow: f64,
        side_nozzle_x_m: f64,
        side_nozzle_y_m: f64,
        side_jet_accel_scale: f64,
        track_chemistry: bool,
    ) -> PyResult<(f64, f64, f64, i64)> {
        let params = StepParams {
            dx: self.dx,
            dt_total,
            cfl_max,
            omega,
            g_eff,
            leveling_coeff,
            eff_evap_m_s,
            tau_chem_s,
            active_flow,
            nozzle_x_m,
            nozzle_y_m,
            sigma_m,
            jet_accel_scale,
            inlet_activity,
            active_side_flow,
            side_nozzle_x_m,
            side_nozzle_y_m,
            side_jet_accel_scale,
        };

        self.bufs.h_cur.copy_from_slice(h.as_slice()?);
        if track_chemistry {
            self.bufs.c_cur.copy_from_slice(c.as_slice()?);
        }
        self.bufs.mobility.copy_from_slice(mobility.as_slice()?);

        let topo = &self.topo;
        let x_m = &self.x_m;
        let y_m = &self.y_m;
        let coeffs = &mut self.coeffs;
        let bufs = &mut self.bufs;

        let res = py.allow_threads(|| {
            if track_chemistry {
                advance_cfl_parallel::<true>(topo, x_m, y_m, coeffs, bufs, &params)
            } else {
                advance_cfl_parallel::<false>(topo, x_m, y_m, coeffs, bufs, &params)
            }
        });

        h.as_slice_mut()?.copy_from_slice(&self.bufs.h_cur);
        if track_chemistry {
            c.as_slice_mut()?.copy_from_slice(&self.bufs.c_cur);
        }
        Ok(res)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        h, c, mobility, dt_total, cfl_max, omega, g_eff, leveling_coeff,
        eff_evap_m_s, tau_chem_s, active_flow, nozzle_x_m, nozzle_y_m,
        sigma_m, jet_accel_scale, inlet_activity = 1.0, active_side_flow = 0.0,
        side_nozzle_x_m = 0.0, side_nozzle_y_m = 0.0, side_jet_accel_scale = 0.0,
        track_chemistry = true
    ))]
    fn advance_cfl_parallel_soa(
        &mut self,
        py: Python<'_>,
        mut h: PyReadwriteArray2<'_, f64>,
        mut c: PyReadwriteArray2<'_, f64>,
        mobility: PyReadonlyArray2<'_, f64>,
        dt_total: f64,
        cfl_max: f64,
        omega: f64,
        g_eff: f64,
        leveling_coeff: f64,
        eff_evap_m_s: f64,
        tau_chem_s: f64,
        active_flow: f64,
        nozzle_x_m: f64,
        nozzle_y_m: f64,
        sigma_m: f64,
        jet_accel_scale: f64,
        inlet_activity: f64,
        active_side_flow: f64,
        side_nozzle_x_m: f64,
        side_nozzle_y_m: f64,
        side_jet_accel_scale: f64,
        track_chemistry: bool,
    ) -> PyResult<(f64, f64, f64, i64)> {
        let params = StepParams {
            dx: self.dx,
            dt_total,
            cfl_max,
            omega,
            g_eff,
            leveling_coeff,
            eff_evap_m_s,
            tau_chem_s,
            active_flow,
            nozzle_x_m,
            nozzle_y_m,
            sigma_m,
            jet_accel_scale,
            inlet_activity,
            active_side_flow,
            side_nozzle_x_m,
            side_nozzle_y_m,
            side_jet_accel_scale,
        };

        self.bufs.h_cur.copy_from_slice(h.as_slice()?);
        if track_chemistry {
            self.bufs.c_cur.copy_from_slice(c.as_slice()?);
        }
        self.bufs.mobility.copy_from_slice(mobility.as_slice()?);

        let topo = &self.topo;
        let x_m = &self.x_m;
        let y_m = &self.y_m;
        let coeffs = &mut self.coeffs;
        let bufs = &mut self.bufs;

        let res = py.allow_threads(|| {
            if track_chemistry {
                advance_cfl_parallel_soa::<true>(topo, x_m, y_m, coeffs, bufs, &params)
            } else {
                advance_cfl_parallel_soa::<false>(topo, x_m, y_m, coeffs, bufs, &params)
            }
        });

        h.as_slice_mut()?.copy_from_slice(&self.bufs.h_cur);
        if track_chemistry {
            c.as_slice_mut()?.copy_from_slice(&self.bufs.c_cur);
        }
        Ok(res)
    }
}

#[pymodule]
fn eos_film_poc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustFilmKernel>()?;
    Ok(())
}
