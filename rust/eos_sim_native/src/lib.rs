pub mod charging;
pub mod etching;
pub mod film;
pub mod pre;
pub mod topology;

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1,
    PyReadwriteArray2, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::charging::{
    advect_liquid_charge as advect_liquid_charge_rs,
    compute_potential as compute_potential_rs,
    diffuse_surface_charge as diffuse_surface_charge_rs,
    evolve_charging as evolve_charging_rs,
};
use crate::etching::{accumulate_etching as accumulate_etching_rs, EtchingParams};
use crate::film::derived::compute_derived_fields as compute_derived_fields_rs;
use crate::film::integrator::{advance_cfl_parallel_soa, advance_cfl_serial, ScratchBuffers};
use crate::film::precompute::{MacroFaceCoeffs, StepParams};
use crate::film::thermal::update_thermal_and_viscosity as update_thermal_and_viscosity_rs;
use crate::pre::{accumulate_cleaning_dose_rs, update_defects_rs};
use crate::topology::GridTopology;

pub const ABI_VERSION: u32 = 1;
pub const DEFAULT_MAX_THREADS: usize = 6;

/// Resolve the effective Rayon thread count from an optional explicit value or
/// `EOS_SIM_THREADS`, falling back to a P-core-friendly default.
pub fn resolve_thread_count(explicit: Option<usize>) -> usize {
    if let Some(count) = explicit.filter(|&c| c > 0) {
        return count;
    }
    if let Ok(raw) = std::env::var("EOS_SIM_THREADS") {
        match raw.trim().parse::<usize>() {
            Ok(val) if val > 0 => return val,
            _ => {
                eprintln!(
                    "eos_sim._native warning: invalid EOS_SIM_THREADS={raw:?}; falling back to default"
                );
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, DEFAULT_MAX_THREADS))
        .unwrap_or(1)
}

/// Build a dedicated Rayon thread pool when an explicit thread cap is requested.
pub fn build_thread_pool(num_threads: Option<usize>) -> Result<rayon::ThreadPool, String> {
    let threads = resolve_thread_count(num_threads);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|err| format!("failed to initialize rayon thread pool ({threads}): {err}"))
}

fn require_f64_2d<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_shape: Option<[usize; 2]>,
) -> PyResult<PyReadonlyArray2<'py, f64>> {
    let arr: Bound<'py, PyArray2<f64>> = obj.downcast::<PyArray2<f64>>().map_err(|_| {
        if let Ok(u) = obj.downcast::<PyUntypedArray>() {
            PyValueError::new_err(format!("{name} must be a 2D float64 array, got {:?}", u.dtype()))
        } else {
            PyValueError::new_err(format!("{name} must be a 2D float64 numpy array"))
        }
    })?.clone();
    let ro = arr
        .try_readonly()
        .map_err(|e| PyValueError::new_err(format!("{name} cannot be borrowed read-only: {e}")))?;
    let shape = ro.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err(format!(
            "{name} must be a square 2D array, got shape {shape:?}"
        )));
    }
    if let Some(exp) = expected_shape {
        if shape != exp {
            return Err(PyValueError::new_err(format!(
                "{name} shape {shape:?} does not match expected shape {exp:?}"
            )));
        }
    }
    if !ro.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    Ok(ro)
}

fn require_f64_1d<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_len: Option<usize>,
) -> PyResult<PyReadonlyArray1<'py, f64>> {
    let arr: Bound<'py, PyArray1<f64>> = obj
        .downcast::<PyArray1<f64>>()
        .map_err(|_| {
            if let Ok(u) = obj.downcast::<PyUntypedArray>() {
                PyValueError::new_err(format!("{name} must be a 1D float64 array, got {:?}", u.dtype()))
            } else {
                PyValueError::new_err(format!("{name} must be a 1D float64 numpy array"))
            }
        })?
        .clone();
    let ro = arr
        .try_readonly()
        .map_err(|e| PyValueError::new_err(format!("{name} cannot be borrowed read-only: {e}")))?;
    let len = ro.shape()[0];
    if let Some(exp) = expected_len {
        if len != exp {
            return Err(PyValueError::new_err(format!(
                "{name} length {len} does not match expected length {exp}"
            )));
        }
    }
    if !ro.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    Ok(ro)
}

fn require_f64_1d_mut<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_len: Option<usize>,
) -> PyResult<PyReadwriteArray1<'py, f64>> {
    let arr: Bound<'py, PyArray1<f64>> = obj
        .downcast::<PyArray1<f64>>()
        .map_err(|_| {
            if let Ok(u) = obj.downcast::<PyUntypedArray>() {
                PyValueError::new_err(format!("{name} must be a 1D float64 array, got {:?}", u.dtype()))
            } else {
                PyValueError::new_err(format!("{name} must be a 1D float64 numpy array"))
            }
        })?
        .clone();
    let rw = arr.try_readwrite().map_err(|e| {
        PyValueError::new_err(format!("{name} is not exclusively writeable: {e}"))
    })?;
    let len = rw.shape()[0];
    if let Some(exp) = expected_len {
        if len != exp {
            return Err(PyValueError::new_err(format!(
                "{name} length {len} does not match expected length {exp}"
            )));
        }
    }
    if !rw.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    Ok(rw)
}

fn require_i8_1d_mut<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_len: Option<usize>,
) -> PyResult<PyReadwriteArray1<'py, i8>> {
    let arr: Bound<'py, PyArray1<i8>> = obj
        .downcast::<PyArray1<i8>>()
        .map_err(|_| {
            if let Ok(u) = obj.downcast::<PyUntypedArray>() {
                PyValueError::new_err(format!("{name} must be a 1D int8 array, got {:?}", u.dtype()))
            } else {
                PyValueError::new_err(format!("{name} must be a 1D int8 numpy array"))
            }
        })?
        .clone();
    let rw = arr.try_readwrite().map_err(|e| {
        PyValueError::new_err(format!("{name} is not exclusively writeable: {e}"))
    })?;
    let len = rw.shape()[0];
    if let Some(exp) = expected_len {
        if len != exp {
            return Err(PyValueError::new_err(format!(
                "{name} length {len} does not match expected length {exp}"
            )));
        }
    }
    if !rw.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    Ok(rw)
}

fn require_f64_2d_mut<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_shape: [usize; 2],
) -> PyResult<PyReadwriteArray2<'py, f64>> {
    let arr: Bound<'py, PyArray2<f64>> = obj.downcast::<PyArray2<f64>>().map_err(|_| {
        if let Ok(u) = obj.downcast::<PyUntypedArray>() {
            PyValueError::new_err(format!("{name} must be a 2D float64 array, got {:?}", u.dtype()))
        } else {
            PyValueError::new_err(format!("{name} must be a 2D float64 numpy array"))
        }
    })?.clone();
    let rw = arr.try_readwrite().map_err(|e| {
        PyValueError::new_err(format!("{name} is not exclusively writeable: {e}"))
    })?;
    let shape = rw.shape();
    if shape != expected_shape {
        return Err(PyValueError::new_err(format!(
            "{name} shape {shape:?} does not match expected shape {expected_shape:?}"
        )));
    }
    if !rw.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    Ok(rw)
}

fn require_bool_2d<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    expected_shape: Option<[usize; 2]>,
) -> PyResult<PyReadonlyArray2<'py, bool>> {
    let arr: Bound<'py, PyArray2<bool>> = obj.downcast::<PyArray2<bool>>().map_err(|_| {
        if let Ok(u) = obj.downcast::<PyUntypedArray>() {
            PyValueError::new_err(format!("{name} must be a 2D bool array, got {:?}", u.dtype()))
        } else {
            PyValueError::new_err(format!("{name} must be a 2D bool numpy array"))
        }
    })?.clone();
    let ro = arr
        .try_readonly()
        .map_err(|e| PyValueError::new_err(format!("{name} cannot be borrowed read-only: {e}")))?;
    let shape = ro.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(PyValueError::new_err(format!(
            "{name} must be a square 2D array, got shape {shape:?}"
        )));
    }
    if let Some(exp) = expected_shape {
        if shape != exp {
            return Err(PyValueError::new_err(format!(
                "{name} shape {shape:?} does not match expected shape {exp:?}"
            )));
        }
    }
    if !ro.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    Ok(ro)
}

#[pyclass]
pub struct FilmKernel {
    topo: GridTopology,
    x_m: Vec<f64>,
    y_m: Vec<f64>,
    dx: f64,
    coeffs: MacroFaceCoeffs,
    bufs: ScratchBuffers,
    pool: rayon::ThreadPool,
}

#[pymethods]
impl FilmKernel {
    #[new]
    #[pyo3(signature = (x_m, y_m, wafer_mask, dx, num_threads = None))]
    fn new(
        x_m: &Bound<'_, PyAny>,
        y_m: &Bound<'_, PyAny>,
        wafer_mask: &Bound<'_, PyAny>,
        dx: f64,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
        let n = mask_ro.shape()[0];
        let expected = [n, n];
        let x_ro = require_f64_2d(x_m, "x_m", Some(expected))?;
        let y_ro = require_f64_2d(y_m, "y_m", Some(expected))?;
        if !dx.is_finite() || dx <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "dx must be finite and > 0, got {dx}"
            )));
        }

        let mask_slice = mask_ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;
        let x_vec = x_ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("x_m must be C-contiguous"))?
            .to_vec();
        let y_vec = y_ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("y_m must be C-contiguous"))?
            .to_vec();

        let topo = GridTopology::try_from_mask(n, mask_slice).map_err(PyValueError::new_err)?;
        let coeffs = MacroFaceCoeffs::new(n);
        let bufs = ScratchBuffers::new(n);
        let pool = build_thread_pool(num_threads).map_err(PyValueError::new_err)?;

        Ok(Self {
            topo,
            x_m: x_vec,
            y_m: y_vec,
            dx,
            coeffs,
            bufs,
            pool,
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
        self.topo
            .core_spans
            .iter()
            .map(|&(j0, j1)| j1.saturating_sub(j0))
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        h, c, mobility, dt_total, cfl_max, omega, g_eff, leveling_coeff,
        eff_evap_m_s, tau_chem_s, active_flow, nozzle_x_m, nozzle_y_m,
        sigma_m, jet_accel_scale, inlet_activity = 1.0, active_side_flow = 0.0,
        side_nozzle_x_m = 0.0, side_nozzle_y_m = 0.0, side_jet_accel_scale = 0.0,
        track_chemistry = true, mode = "auto"
    ))]
    fn advance_cfl(
        &mut self,
        py: Python<'_>,
        h: &Bound<'_, PyAny>,
        c: &Bound<'_, PyAny>,
        mobility: &Bound<'_, PyAny>,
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
        mode: &str,
    ) -> PyResult<(f64, f64, f64, i64)> {
        let n = self.topo.n;
        let expected = [n, n];
        let mut h_rw = require_f64_2d_mut(h, "h", expected)?;
        let mut c_rw = require_f64_2d_mut(c, "c", expected)?;
        let mob_ro = require_f64_2d(mobility, "mobility", Some(expected))?;

        let use_parallel = match mode {
            "serial" => false,
            "parallel_soa" => true,
            "auto" => n >= 48,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown mode {other:?}; expected 'auto', 'serial', or 'parallel_soa'"
                )))
            }
        };

        if !(dt_total > 1.0e-12) {
            return Ok((0.0, 0.0, 0.0, 0));
        }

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

        self.bufs.h_cur.copy_from_slice(
            h_rw.as_slice()
                .map_err(|_| PyValueError::new_err("h must be C-contiguous"))?,
        );
        if track_chemistry {
            self.bufs.c_cur.copy_from_slice(
                c_rw.as_slice()
                    .map_err(|_| PyValueError::new_err("c must be C-contiguous"))?,
            );
        }
        let mob_s = mob_ro
            .as_slice()
            .map_err(|_| PyValueError::new_err("mobility must be C-contiguous"))?;

        let topo = &self.topo;
        let x_m = &self.x_m;
        let y_m = &self.y_m;
        let coeffs = &mut self.coeffs;
        let bufs = &mut self.bufs;
        let pool = &self.pool;

        let res = py.allow_threads(|| {
            if use_parallel {
                pool.install(|| {
                    if track_chemistry {
                        advance_cfl_parallel_soa::<true>(
                            topo, x_m, y_m, mob_s, coeffs, bufs, &params,
                        )
                    } else {
                        advance_cfl_parallel_soa::<false>(
                            topo, x_m, y_m, mob_s, coeffs, bufs, &params,
                        )
                    }
                })
            } else if track_chemistry {
                advance_cfl_serial::<true>(topo, x_m, y_m, mob_s, coeffs, bufs, &params)
            } else {
                advance_cfl_serial::<false>(topo, x_m, y_m, mob_s, coeffs, bufs, &params)
            }
        });

        h_rw.as_slice_mut()
            .map_err(|_| PyValueError::new_err("h must be C-contiguous"))?
            .copy_from_slice(&self.bufs.h_cur);
        if track_chemistry {
            c_rw.as_slice_mut()
                .map_err(|_| PyValueError::new_err("c must be C-contiguous"))?
                .copy_from_slice(&self.bufs.c_cur);
        }
        Ok(res)
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn compute_derived_fields(
    py: Python<'_>,
    h: &Bound<'_, PyAny>,
    ux: &Bound<'_, PyAny>,
    uy: &Bound<'_, PyAny>,
    tau_w: &Bound<'_, PyAny>,
    mobility: &Bound<'_, PyAny>,
    x_m: &Bound<'_, PyAny>,
    y_m: &Bound<'_, PyAny>,
    wafer_mask: &Bound<'_, PyAny>,
    dx: f64,
    rho: f64,
    omega: f64,
    g_eff: f64,
    leveling_coeff: f64,
) -> PyResult<()> {
    let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
    let n = mask_ro.shape()[0];
    let expected = [n, n];
    if !dx.is_finite() || dx <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "dx must be finite and > 0, got {dx}"
        )));
    }
    let h_ro = require_f64_2d(h, "h", Some(expected))?;
    let mut ux_rw = require_f64_2d_mut(ux, "ux", expected)?;
    let mut uy_rw = require_f64_2d_mut(uy, "uy", expected)?;
    let mut tau_rw = require_f64_2d_mut(tau_w, "tau_w", expected)?;
    let mob_ro = require_f64_2d(mobility, "mobility", Some(expected))?;
    let x_ro = require_f64_2d(x_m, "x_m", Some(expected))?;
    let y_ro = require_f64_2d(y_m, "y_m", Some(expected))?;

    let h_s = h_ro.as_slice().map_err(|_| PyValueError::new_err("h must be C-contiguous"))?;
    let mob_s = mob_ro.as_slice().map_err(|_| PyValueError::new_err("mobility must be C-contiguous"))?;
    let x_s = x_ro.as_slice().map_err(|_| PyValueError::new_err("x_m must be C-contiguous"))?;
    let y_s = y_ro.as_slice().map_err(|_| PyValueError::new_err("y_m must be C-contiguous"))?;
    let mask_s = mask_ro.as_slice().map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;
    let ux_s = ux_rw.as_slice_mut().map_err(|_| PyValueError::new_err("ux must be C-contiguous"))?;
    let uy_s = uy_rw.as_slice_mut().map_err(|_| PyValueError::new_err("uy must be C-contiguous"))?;
    let tau_s = tau_rw.as_slice_mut().map_err(|_| PyValueError::new_err("tau_w must be C-contiguous"))?;

    py.allow_threads(|| {
        compute_derived_fields_rs(
            h_s,
            ux_s,
            uy_s,
            tau_s,
            mob_s,
            x_s,
            y_s,
            mask_s,
            n,
            dx,
            rho,
            omega,
            g_eff,
            leveling_coeff,
        );
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    h, t_film_k, mobility, x_m, y_m, wafer_mask, wafer_radius_m, dt_s, rho,
    mu_base, b_mu, auto_temp_scaling, t_f, t_amb, cp, v_air, omega,
    active_flow, nozzle_x_m, nozzle_y_m, initialized,
    active_side_flow = 0.0, side_nozzle_x_m = 0.0, side_nozzle_y_m = 0.0
))]
fn update_thermal_and_viscosity(
    py: Python<'_>,
    h: &Bound<'_, PyAny>,
    t_film_k: &Bound<'_, PyAny>,
    mobility: &Bound<'_, PyAny>,
    x_m: &Bound<'_, PyAny>,
    y_m: &Bound<'_, PyAny>,
    wafer_mask: &Bound<'_, PyAny>,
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
) -> PyResult<()> {
    let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
    let n = mask_ro.shape()[0];
    let expected = [n, n];
    if !wafer_radius_m.is_finite() || wafer_radius_m <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "wafer_radius_m must be finite and > 0, got {wafer_radius_m}"
        )));
    }
    let h_ro = require_f64_2d(h, "h", Some(expected))?;
    let mut t_rw = require_f64_2d_mut(t_film_k, "t_film_k", expected)?;
    let mut mob_rw = require_f64_2d_mut(mobility, "mobility", expected)?;
    let x_ro = require_f64_2d(x_m, "x_m", Some(expected))?;
    let y_ro = require_f64_2d(y_m, "y_m", Some(expected))?;

    let h_s = h_ro.as_slice().map_err(|_| PyValueError::new_err("h must be C-contiguous"))?;
    let x_s = x_ro.as_slice().map_err(|_| PyValueError::new_err("x_m must be C-contiguous"))?;
    let y_s = y_ro.as_slice().map_err(|_| PyValueError::new_err("y_m must be C-contiguous"))?;
    let mask_s = mask_ro.as_slice().map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;
    let t_s = t_rw.as_slice_mut().map_err(|_| PyValueError::new_err("t_film_k must be C-contiguous"))?;
    let mob_s = mob_rw.as_slice_mut().map_err(|_| PyValueError::new_err("mobility must be C-contiguous"))?;

    py.allow_threads(|| {
        update_thermal_and_viscosity_rs(
            h_s,
            t_s,
            mob_s,
            x_s,
            y_s,
            mask_s,
            n,
            wafer_radius_m,
            dt_s,
            rho,
            mu_base,
            b_mu,
            auto_temp_scaling,
            t_f,
            t_amb,
            cp,
            v_air,
            omega,
            active_flow,
            nozzle_x_m,
            nozzle_y_m,
            initialized,
            active_side_flow,
            side_nozzle_x_m,
            side_nozzle_y_m,
        );
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn accumulate_etching(
    py: Python<'_>,
    etch: &Bound<'_, PyAny>,
    h_m: &Bound<'_, PyAny>,
    tau_w_pa: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    t_film_k: &Bound<'_, PyAny>,
    x_m: &Bound<'_, PyAny>,
    y_m: &Bound<'_, PyAny>,
    wafer_mask: &Bound<'_, PyAny>,
    dt_s: f64,
    global_scale: f64,
    sat_h_m: f64,
    shear_coeff: f64,
    imp_bonus: f64,
    sigma_m: f64,
    has_nozzle: bool,
    nozzle_x_m: f64,
    nozzle_y_m: f64,
    has_side_nozzle: bool,
    side_nozzle_x_m: f64,
    side_nozzle_y_m: f64,
    has_t_film: bool,
    arrhenius_b_k: f64,
    ref_temp_k: f64,
) -> PyResult<f64> {
    let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
    let n = mask_ro.shape()[0];
    let expected = [n, n];

    let mut etch_rw = require_f64_2d_mut(etch, "etch", expected)?;
    let h_ro = require_f64_2d(h_m, "h_m", Some(expected))?;
    let tau_ro = require_f64_2d(tau_w_pa, "tau_w_pa", Some(expected))?;
    let c_ro = require_f64_2d(c, "c", Some(expected))?;
    let t_ro = require_f64_2d(t_film_k, "t_film_k", Some(expected))?;
    let x_ro = require_f64_2d(x_m, "x_m", Some(expected))?;
    let y_ro = require_f64_2d(y_m, "y_m", Some(expected))?;

    let etch_s = etch_rw
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("etch must be C-contiguous"))?;
    let h_s = h_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("h_m must be C-contiguous"))?;
    let tau_s = tau_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("tau_w_pa must be C-contiguous"))?;
    let c_s = c_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("c must be C-contiguous"))?;
    let t_s = t_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("t_film_k must be C-contiguous"))?;
    let x_s = x_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("x_m must be C-contiguous"))?;
    let y_s = y_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("y_m must be C-contiguous"))?;
    let mask_s = mask_ro
        .as_slice()
        .map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;

    let params = EtchingParams {
        dt_s,
        global_scale,
        sat_h_m,
        shear_coeff,
        imp_bonus,
        sigma_m,
        has_nozzle,
        nozzle_x_m,
        nozzle_y_m,
        has_side_nozzle,
        side_nozzle_x_m,
        side_nozzle_y_m,
        has_t_film,
        arrhenius_b_k,
        ref_temp_k,
    };

    let mean_etch = py.allow_threads(|| {
        accumulate_etching_rs(
            etch_s, h_s, tau_s, c_s, t_s, x_s, y_s, mask_s, n, &params,
        )
    });
    Ok(mean_etch)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn accumulate_cleaning_dose(
    py: Python<'_>,
    dose: &Bound<'_, PyAny>,
    instant_rate: &Bound<'_, PyAny>,
    h_m: &Bound<'_, PyAny>,
    tau_w_pa: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    x_m: &Bound<'_, PyAny>,
    y_m: &Bound<'_, PyAny>,
    wafer_mask: &Bound<'_, PyAny>,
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
) -> PyResult<()> {
    let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
    let n = mask_ro.shape()[0];
    let expected = [n, n];
    let mut dose_rw = require_f64_2d_mut(dose, "dose", expected)?;
    let mut rate_rw = require_f64_2d_mut(instant_rate, "instant_rate", expected)?;
    let h_ro = require_f64_2d(h_m, "h_m", Some(expected))?;
    let tau_ro = require_f64_2d(tau_w_pa, "tau_w_pa", Some(expected))?;
    let c_ro = require_f64_2d(c, "c", Some(expected))?;
    let x_ro = require_f64_2d(x_m, "x_m", Some(expected))?;
    let y_ro = require_f64_2d(y_m, "y_m", Some(expected))?;

    let dose_s = dose_rw.as_slice_mut().map_err(|_| PyValueError::new_err("dose must be C-contiguous"))?;
    let rate_s = rate_rw.as_slice_mut().map_err(|_| PyValueError::new_err("instant_rate must be C-contiguous"))?;
    let h_s = h_ro.as_slice().map_err(|_| PyValueError::new_err("h_m must be C-contiguous"))?;
    let tau_s = tau_ro.as_slice().map_err(|_| PyValueError::new_err("tau_w_pa must be C-contiguous"))?;
    let c_s = c_ro.as_slice().map_err(|_| PyValueError::new_err("c must be C-contiguous"))?;
    let x_s = x_ro.as_slice().map_err(|_| PyValueError::new_err("x_m must be C-contiguous"))?;
    let y_s = y_ro.as_slice().map_err(|_| PyValueError::new_err("y_m must be C-contiguous"))?;
    let mask_s = mask_ro.as_slice().map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;

    py.allow_threads(|| {
        accumulate_cleaning_dose_rs(
            dose_s,
            rate_s,
            h_s,
            tau_s,
            c_s,
            x_s,
            y_s,
            mask_s,
            n,
            dt_s,
            pre_alpha,
            pre_beta,
            pre_undercut_coeff,
            p_jet_pa,
            sigma_m,
            has_nozzle,
            nozzle_x_m,
            nozzle_y_m,
            p_jet_side_pa,
            has_side_nozzle,
            side_nozzle_x_m,
            side_nozzle_y_m,
        );
    });
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn update_defects(
    py: Python<'_>,
    px_m: &Bound<'_, PyAny>,
    py_m: &Bound<'_, PyAny>,
    adhesion_resistance: &Bound<'_, PyAny>,
    state: &Bound<'_, PyAny>,
    u_rand: &Bound<'_, PyAny>,
    instant_rate: &Bound<'_, PyAny>,
    h_m: &Bound<'_, PyAny>,
    ux_m_s: &Bound<'_, PyAny>,
    uy_m_s: &Bound<'_, PyAny>,
    wafer_radius_m: f64,
    dx_m: f64,
    h_crit_m: f64,
    dt_s: f64,
    redep_coeff: f64,
    redep_factor: f64,
) -> PyResult<usize> {
    let mut px_rw = require_f64_1d_mut(px_m, "px_m", None)?;
    let n_particles = px_rw.shape()[0];
    let mut py_rw = require_f64_1d_mut(py_m, "py_m", Some(n_particles))?;
    let adh_ro = require_f64_1d(adhesion_resistance, "adhesion_resistance", Some(n_particles))?;
    let mut state_rw = require_i8_1d_mut(state, "state", Some(n_particles))?;
    let ur_ro = require_f64_1d(u_rand, "u_rand", Some(n_particles))?;

    let rate_ro = require_f64_2d(instant_rate, "instant_rate", None)?;
    let n_grid = rate_ro.shape()[0];
    if n_grid == 0 {
        return Err(PyValueError::new_err("instant_rate grid cannot be empty"));
    }
    let expected_grid = [n_grid, n_grid];
    let h_ro = require_f64_2d(h_m, "h_m", Some(expected_grid))?;
    let ux_ro = require_f64_2d(ux_m_s, "ux_m_s", Some(expected_grid))?;
    let uy_ro = require_f64_2d(uy_m_s, "uy_m_s", Some(expected_grid))?;

    if !wafer_radius_m.is_finite() || wafer_radius_m <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "wafer_radius_m must be finite and > 0, got {wafer_radius_m}"
        )));
    }
    if !dx_m.is_finite() || dx_m <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "dx_m must be finite and > 0, got {dx_m}"
        )));
    }

    let px_s = px_rw.as_slice_mut().map_err(|_| PyValueError::new_err("px_m must be C-contiguous"))?;
    let py_s = py_rw.as_slice_mut().map_err(|_| PyValueError::new_err("py_m must be C-contiguous"))?;
    let adh_s = adh_ro.as_slice().map_err(|_| PyValueError::new_err("adhesion_resistance must be C-contiguous"))?;
    let state_s = state_rw.as_slice_mut().map_err(|_| PyValueError::new_err("state must be C-contiguous"))?;
    let ur_s = ur_ro.as_slice().map_err(|_| PyValueError::new_err("u_rand must be C-contiguous"))?;

    let rate_s = rate_ro.as_slice().map_err(|_| PyValueError::new_err("instant_rate must be C-contiguous"))?;
    let h_s = h_ro.as_slice().map_err(|_| PyValueError::new_err("h_m must be C-contiguous"))?;
    let ux_s = ux_ro.as_slice().map_err(|_| PyValueError::new_err("ux_m_s must be C-contiguous"))?;
    let uy_s = uy_ro.as_slice().map_err(|_| PyValueError::new_err("uy_m_s must be C-contiguous"))?;

    let removed = py.allow_threads(|| {
        update_defects_rs(
            px_s,
            py_s,
            adh_s,
            state_s,
            ur_s,
            rate_s,
            h_s,
            ux_s,
            uy_s,
            n_grid,
            wafer_radius_m,
            dx_m,
            h_crit_m,
            dt_s,
            redep_coeff,
            redep_factor,
        )
    });
    Ok(removed)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn evolve_charging(
    py: Python<'_>,
    sigma_s: &Bound<'_, PyAny>,
    sigma_l: &Bound<'_, PyAny>,
    h_m: &Bound<'_, PyAny>,
    tau_w_pa: &Bound<'_, PyAny>,
    x_m: &Bound<'_, PyAny>,
    y_m: &Bound<'_, PyAny>,
    wafer_mask: &Bound<'_, PyAny>,
    h_crit_m: f64,
    dt_s: f64,
    eff_base: f64,
    interfacial_relax_coeff: f64,
    spray_radius_m: f64,
    conductivity_s_m: f64,
    rel_permittivity: f64,
    has_nozzle: bool,
    nozzle_x_m: f64,
    nozzle_y_m: f64,
    has_side_nozzle: bool,
    side_nozzle_x_m: f64,
    side_nozzle_y_m: f64,
) -> PyResult<()> {
    let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
    let n = mask_ro.shape()[0];
    let expected = [n, n];
    let mut ss_rw = require_f64_2d_mut(sigma_s, "sigma_s", expected)?;
    let mut sl_rw = require_f64_2d_mut(sigma_l, "sigma_l", expected)?;
    let h_ro = require_f64_2d(h_m, "h_m", Some(expected))?;
    let tau_ro = require_f64_2d(tau_w_pa, "tau_w_pa", Some(expected))?;
    let x_ro = require_f64_2d(x_m, "x_m", Some(expected))?;
    let y_ro = require_f64_2d(y_m, "y_m", Some(expected))?;

    let ss_s = ss_rw.as_slice_mut().map_err(|_| PyValueError::new_err("sigma_s must be C-contiguous"))?;
    let sl_s = sl_rw.as_slice_mut().map_err(|_| PyValueError::new_err("sigma_l must be C-contiguous"))?;
    let h_s = h_ro.as_slice().map_err(|_| PyValueError::new_err("h_m must be C-contiguous"))?;
    let tau_s = tau_ro.as_slice().map_err(|_| PyValueError::new_err("tau_w_pa must be C-contiguous"))?;
    let x_s = x_ro.as_slice().map_err(|_| PyValueError::new_err("x_m must be C-contiguous"))?;
    let y_s = y_ro.as_slice().map_err(|_| PyValueError::new_err("y_m must be C-contiguous"))?;
    let mask_s = mask_ro.as_slice().map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;

    py.allow_threads(|| {
        evolve_charging_rs(
            ss_s,
            sl_s,
            h_s,
            tau_s,
            x_s,
            y_s,
            mask_s,
            n,
            h_crit_m,
            dt_s,
            eff_base,
            interfacial_relax_coeff,
            spray_radius_m,
            conductivity_s_m,
            rel_permittivity,
            has_nozzle,
            nozzle_x_m,
            nozzle_y_m,
            has_side_nozzle,
            side_nozzle_x_m,
            side_nozzle_y_m,
        );
    });
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn advect_liquid_charge(
    py: Python<'_>,
    sigma_l: &Bound<'_, PyAny>,
    sigma_l_buf: &Bound<'_, PyAny>,
    h_m: &Bound<'_, PyAny>,
    ux_m_s: &Bound<'_, PyAny>,
    uy_m_s: &Bound<'_, PyAny>,
    wafer_mask: &Bound<'_, PyAny>,
    dx_m: f64,
    dt_s: f64,
    cfl_max: f64,
) -> PyResult<()> {
    let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
    let n = mask_ro.shape()[0];
    let expected = [n, n];
    let mut sl_rw = require_f64_2d_mut(sigma_l, "sigma_l", expected)?;
    let mut buf_rw = require_f64_2d_mut(sigma_l_buf, "sigma_l_buf", expected)?;
    let h_ro = require_f64_2d(h_m, "h_m", Some(expected))?;
    let ux_ro = require_f64_2d(ux_m_s, "ux_m_s", Some(expected))?;
    let uy_ro = require_f64_2d(uy_m_s, "uy_m_s", Some(expected))?;

    let sl_s = sl_rw.as_slice_mut().map_err(|_| PyValueError::new_err("sigma_l must be C-contiguous"))?;
    let buf_s = buf_rw.as_slice_mut().map_err(|_| PyValueError::new_err("sigma_l_buf must be C-contiguous"))?;
    let h_s = h_ro.as_slice().map_err(|_| PyValueError::new_err("h_m must be C-contiguous"))?;
    let ux_s = ux_ro.as_slice().map_err(|_| PyValueError::new_err("ux_m_s must be C-contiguous"))?;
    let uy_s = uy_ro.as_slice().map_err(|_| PyValueError::new_err("uy_m_s must be C-contiguous"))?;
    let mask_s = mask_ro.as_slice().map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;

    py.allow_threads(|| {
        advect_liquid_charge_rs(sl_s, buf_s, h_s, ux_s, uy_s, mask_s, n, dx_m, dt_s, cfl_max);
    });
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn diffuse_surface_charge(
    py: Python<'_>,
    sigma_s: &Bound<'_, PyAny>,
    sigma_s_buf: &Bound<'_, PyAny>,
    wafer_mask: &Bound<'_, PyAny>,
    dx_m: f64,
    dt_s: f64,
    diffusivity_m2_s: f64,
    alpha_limit: f64,
) -> PyResult<()> {
    let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
    let n = mask_ro.shape()[0];
    let expected = [n, n];
    let mut ss_rw = require_f64_2d_mut(sigma_s, "sigma_s", expected)?;
    let mut buf_rw = require_f64_2d_mut(sigma_s_buf, "sigma_s_buf", expected)?;

    let ss_s = ss_rw.as_slice_mut().map_err(|_| PyValueError::new_err("sigma_s must be C-contiguous"))?;
    let buf_s = buf_rw.as_slice_mut().map_err(|_| PyValueError::new_err("sigma_s_buf must be C-contiguous"))?;
    let mask_s = mask_ro.as_slice().map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;

    py.allow_threads(|| {
        diffuse_surface_charge_rs(
            ss_s,
            buf_s,
            mask_s,
            n,
            dx_m,
            dt_s,
            diffusivity_m2_s,
            alpha_limit,
        );
    });
    Ok(())
}

#[pyfunction]
fn compute_potential(
    py: Python<'_>,
    sigma_s: &Bound<'_, PyAny>,
    sigma_l: &Bound<'_, PyAny>,
    potential_v: &Bound<'_, PyAny>,
    wafer_mask: &Bound<'_, PyAny>,
    inv_cap: f64,
) -> PyResult<(f64, f64, f64, f64)> {
    let mask_ro = require_bool_2d(wafer_mask, "wafer_mask", None)?;
    let n = mask_ro.shape()[0];
    let expected = [n, n];
    let ss_ro = require_f64_2d(sigma_s, "sigma_s", Some(expected))?;
    let sl_ro = require_f64_2d(sigma_l, "sigma_l", Some(expected))?;
    let mut pot_rw = require_f64_2d_mut(potential_v, "potential_v", expected)?;

    let ss_s = ss_ro.as_slice().map_err(|_| PyValueError::new_err("sigma_s must be C-contiguous"))?;
    let sl_s = sl_ro.as_slice().map_err(|_| PyValueError::new_err("sigma_l must be C-contiguous"))?;
    let pot_s = pot_rw.as_slice_mut().map_err(|_| PyValueError::new_err("potential_v must be C-contiguous"))?;
    let mask_s = mask_ro.as_slice().map_err(|_| PyValueError::new_err("wafer_mask must be C-contiguous"))?;

    let res = py.allow_threads(|| {
        compute_potential_rs(ss_s, sl_s, pot_s, mask_s, n, inv_cap)
    });
    Ok(res)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("ABI_VERSION", ABI_VERSION)?;
    m.add_class::<FilmKernel>()?;
    m.add_function(wrap_pyfunction!(accumulate_etching, m)?)?;
    m.add_function(wrap_pyfunction!(accumulate_cleaning_dose, m)?)?;
    m.add_function(wrap_pyfunction!(update_defects, m)?)?;
    m.add_function(wrap_pyfunction!(compute_derived_fields, m)?)?;
    m.add_function(wrap_pyfunction!(update_thermal_and_viscosity, m)?)?;
    m.add_function(wrap_pyfunction!(evolve_charging, m)?)?;
    m.add_function(wrap_pyfunction!(advect_liquid_charge, m)?)?;
    m.add_function(wrap_pyfunction!(diffuse_surface_charge, m)?)?;
    m.add_function(wrap_pyfunction!(compute_potential, m)?)?;
    Ok(())
}
