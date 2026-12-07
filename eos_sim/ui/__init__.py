"""Streamlit multi-page UI and interactive Plotly visualizations."""

from eos_sim.ui.plots import (
    build_film_heatmap_figure,
    build_radial_profile_figure,
    build_spin_dry_timeseries_figure,
    build_sweep_steps_figure,
)

__all__ = [
    "build_film_heatmap_figure",
    "build_radial_profile_figure",
    "build_spin_dry_timeseries_figure",
    "build_sweep_steps_figure",
]
