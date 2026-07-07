"""体積保存則のテスト。

離散スキームでの体積変化率 dV/dt = -2π ∫ E r dr が
厳密に成立することを確認する（Laplace 項と solutocapillary 項は
発散の積分がゼロになるため体積を変化させない）。
"""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from modules import DrivingForce
from modules.lubrication.config import InitialCondition
from modules.lubrication.initial import make_initial_concentration, make_initial_thickness
from modules.material_properties.public import (
    PhysicalConstants,
    compute_diffusivity,
    compute_evaporation,
    compute_surface_tension,
    compute_viscosity,
    get_default_constants,
)
from modules.numerics.public import GridResult, make_grid
from modules.thickness.public import ThicknessConfig, compute_thickness_rhs


@dataclass
class _MaterialProps:
    """PhysicalConstants を thickness.MaterialPropsProtocol に適合させるアダプタ。"""

    _props: PhysicalConstants

    @property
    def sigma_c(self) -> float:
        return self._props.sigma_c

    def compute_surface_tension(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        return compute_surface_tension(c, self._props)

    def compute_viscosity(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        return compute_viscosity(c, self._props)

    def compute_evaporation(
        self, c: NDArray[np.float64], r: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return compute_evaporation(c, r, self._props)

    def compute_diffusivity(self, c: NDArray[np.float64]) -> NDArray[np.float64]:
        return compute_diffusivity(c, self._props)


@pytest.fixture
def grid() -> GridResult:
    return make_grid(100, 75e-3)


@pytest.fixture
def props() -> _MaterialProps:
    return _MaterialProps(_props=get_default_constants())


class TestFluxVolumeConservation:
    def test_laplace_term_conserves_volume(
        self, grid: GridResult, props: _MaterialProps
    ) -> None:
        """Laplace 圧項の発散は 2π ∫ div_cyl(Q_lap) r dr = 0（境界条件が零フラックス）。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        config = ThicknessConfig(driving_force=DrivingForce.LAPLACE)
        result = compute_thickness_rhs(h, c, grid, props, config)

        # result.dh_dt = -div(Q_lap) - E  →  -div(Q_lap) = dh_dt + E
        div_Q_lap = -(result.dh_dt + result.evaporation)
        volume_integral = 2.0 * np.pi * np.sum(div_Q_lap * grid.r * grid.dr)
        np.testing.assert_allclose(volume_integral, 0.0, atol=1e-20)

    def test_solutocapillary_term_conserves_volume(
        self, grid: GridResult, props: _MaterialProps
    ) -> None:
        """Solutocapillary 項の発散も体積積分がゼロ（Q_sol の境界フラックスが消滅）。"""
        ic = InitialCondition()
        h = make_initial_thickness(grid, ic)
        c = make_initial_concentration(grid, ic)
        config = ThicknessConfig(driving_force=DrivingForce.SOLUTOCAPILLARY)
        result = compute_thickness_rhs(h, c, grid, props, config)

        div_Q_sol = -(result.dh_dt + result.evaporation)
        volume_integral = 2.0 * np.pi * np.sum(div_Q_sol * grid.r * grid.dr)
        np.testing.assert_allclose(volume_integral, 0.0, atol=1e-20)

    def test_volume_change_rate_equals_negative_evaporation_integral(
        self, grid: GridResult, props: _MaterialProps
    ) -> None:
        """dV/dt = -2π ∫ E r dr（蒸発のみが体積を変化させる）。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        config = ThicknessConfig(
            driving_force=DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY
        )
        result = compute_thickness_rhs(h, c, grid, props, config)

        dV_dt = 2.0 * np.pi * np.sum(result.dh_dt * grid.r * grid.dr)
        evap_rate = -2.0 * np.pi * np.sum(result.evaporation * grid.r * grid.dr)
        np.testing.assert_allclose(dV_dt, evap_rate, rtol=1e-10)

    def test_evaporation_reduces_volume(
        self, grid: GridResult, props: _MaterialProps
    ) -> None:
        """蒸発によって体積が減少する（dV/dt < 0）。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        config = ThicknessConfig(
            driving_force=DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY
        )
        result = compute_thickness_rhs(h, c, grid, props, config)

        dV_dt = 2.0 * np.pi * np.sum(result.dh_dt * grid.r * grid.dr)
        assert dV_dt < 0.0
