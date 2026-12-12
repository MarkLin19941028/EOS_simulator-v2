"""Streamlit-free view-model for the Physics Setup page."""

from __future__ import annotations

from eos_sim.core.models import FluidProperties, MachineConfig, WaferGeometry
from eos_sim.core.presets import PresetCategory, PresetItem
from eos_sim.physics.film_solver import derive_critical_dewetting_thickness_m


def derive_readouts(category: PresetCategory, item: PresetItem) -> dict[str, float]:
    """Return live derived physical values for the given preset item."""
    if category == "wafer":
        assert isinstance(item, WaferGeometry)
        return {
            "h_crit_m": derive_critical_dewetting_thickness_m(item.to_si()),
            "c_kpfm_f_m2": item.kpfm_capacitance_f_m2,
        }
    if category == "fluid":
        assert isinstance(item, FluidProperties)
        return {
            "mu_mpa_s": item.effective_viscosity_mpa_s(),
            "e0_um_s": item.effective_evaporation_rate_um_s(),
            "a_eff": item.effective_etch_activity(),
        }
    if category == "tool":
        assert isinstance(item, MachineConfig)
        return {"r_imp_mm": item.impingement_radius_mm()}
    return {}
