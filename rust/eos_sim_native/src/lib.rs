pub mod topology;

use pyo3::prelude::*;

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

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("ABI_VERSION", ABI_VERSION)?;
    Ok(())
}
