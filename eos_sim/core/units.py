"""Explicit engineering <-> SI unit conversions for eos_sim.

UI, recipes, and CSV reports use engineering units:
  - Length: mm
  - Film thickness: um
  - Flow rate: mL/min
  - Spin speed: RPM
  - Dynamic viscosity: mPa*s (cP)
  - Surface tension: mN/m
  - Speed: mm/s
  - Time: s

Physics solvers use SI units (m, s, kg, Pa*s, N/m, m^3/s, rad/s, m/s).
"""

from __future__ import annotations

import math
from typing import Literal

SpinDirection = Literal["ccw", "cw"]

_MM_PER_M = 1_000.0
_UM_PER_M = 1_000_000.0
_NM_PER_M = 1_000_000_000.0
_ML_PER_M3 = 1_000_000.0
_SEC_PER_MIN = 60.0
_MPA_PER_PA = 1_000.0
_MN_PER_N = 1_000.0
_KELVIN_OFFSET = 273.15


def mm_to_m(value_mm: float) -> float:
    """Convert millimeters to meters."""
    return float(value_mm) / _MM_PER_M


def m_to_mm(value_m: float) -> float:
    """Convert meters to millimeters."""
    return float(value_m) * _MM_PER_M


def um_to_m(value_um: float) -> float:
    """Convert micrometers to meters."""
    return float(value_um) / _UM_PER_M


def m_to_um(value_m: float) -> float:
    """Convert meters to micrometers."""
    return float(value_m) * _UM_PER_M


def mms_to_ms(value_mms: float) -> float:
    """Convert mm/s to m/s."""
    return float(value_mms) / _MM_PER_M


def ms_to_mms(value_ms: float) -> float:
    """Convert m/s to mm/s."""
    return float(value_ms) * _MM_PER_M


def ml_per_min_to_m3_per_s(value_ml_min: float) -> float:
    """Convert volumetric flow rate from mL/min to m^3/s."""
    return float(value_ml_min) / (_ML_PER_M3 * _SEC_PER_MIN)


def m3_per_s_to_ml_per_min(value_m3_s: float) -> float:
    """Convert volumetric flow rate from m^3/s to mL/min."""
    return float(value_m3_s) * (_ML_PER_M3 * _SEC_PER_MIN)


def rpm_to_rad_per_s(rpm: float, spin_dir: SpinDirection = "ccw") -> float:
    """Convert RPM and spin direction ('ccw' or 'cw') to signed angular velocity (rad/s)."""
    normalized = spin_dir.strip().lower()
    if normalized == "ccw":
        sign = 1.0
    elif normalized == "cw":
        sign = -1.0
    else:
        raise ValueError(f"Invalid spin_dir {spin_dir!r}; expected 'ccw' or 'cw'.")
    return sign * (float(rpm) / _SEC_PER_MIN) * (2.0 * math.pi)


def rad_per_s_to_rpm(omega_rad_s: float) -> float:
    """Convert signed angular velocity (rad/s) to unsigned RPM magnitude."""
    return abs(float(omega_rad_s)) * _SEC_PER_MIN / (2.0 * math.pi)


def mpa_s_to_pa_s(viscosity_mpa_s: float) -> float:
    """Convert dynamic viscosity from mPa*s (cP) to Pa*s."""
    return float(viscosity_mpa_s) / _MPA_PER_PA


def pa_s_to_mpa_s(viscosity_pa_s: float) -> float:
    """Convert dynamic viscosity from Pa*s to mPa*s (cP)."""
    return float(viscosity_pa_s) * _MPA_PER_PA


def mn_per_m_to_n_per_m(surface_tension_mn_m: float) -> float:
    """Convert surface tension from mN/m to N/m."""
    return float(surface_tension_mn_m) / _MN_PER_N


def n_per_m_to_mn_per_m(surface_tension_n_m: float) -> float:
    """Convert surface tension from N/m to mN/m."""
    return float(surface_tension_n_m) * _MN_PER_N


def per_mm_to_per_m(value_per_mm: float) -> float:
    """Convert inverse-length parameter from 1/mm to 1/m."""
    return float(value_per_mm) * _MM_PER_M


def per_m_to_per_mm(value_per_m: float) -> float:
    """Convert inverse-length parameter from 1/m to 1/mm."""
    return float(value_per_m) / _MM_PER_M


def m3_to_ml(volume_m3: float) -> float:
    """Convert volume from cubic meters to milliliters."""
    return float(volume_m3) * _ML_PER_M3


def ml_to_m3(volume_ml: float) -> float:
    """Convert volume from milliliters to cubic meters."""
    return float(volume_ml) / _ML_PER_M3


def nm_to_m(value_nm: float) -> float:
    """Convert nanometers to meters."""
    return float(value_nm) / _NM_PER_M


def m_to_nm(value_m: float) -> float:
    """Convert meters to nanometers."""
    return float(value_m) * _NM_PER_M


def deg_to_rad(angle_deg: float) -> float:
    """Convert degrees to radians."""
    return math.radians(float(angle_deg))


def rad_to_deg(angle_rad: float) -> float:
    """Convert radians to degrees."""
    return math.degrees(float(angle_rad))


def c_to_k(temp_c: float) -> float:
    """Convert Celsius temperature to Kelvin."""
    return float(temp_c) + _KELVIN_OFFSET


def k_to_c(temp_k: float) -> float:
    """Convert Kelvin temperature to Celsius."""
    return float(temp_k) - _KELVIN_OFFSET
