"""初期条件・時間発展の回帰テスト。

短時間の小規模シミュレーションで:
  - 初期形状が式(18) に従うこと
  - 時間発展後に c ∈ [0,1], h ≥ -ε（数値誤差内で非負）であること
  - スナップショットが正しい時刻に保存されること
"""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from modules.lubrication.config import GridConfig, InitialCondition, LubricationConfig, TimeConfig
from modules.lubrication.initial import make_initial_concentration, make_initial_thickness
from modules.lubrication.public import run_simulation
from modules.material_properties.public import (
    PhysicalConstants,
    compute_diffusivity,
    compute_evaporation,
    compute_surface_tension,
    compute_viscosity,
    get_default_constants,
)
from modules.numerics.public import make_grid


@dataclass
class _MaterialProps:
    """PhysicalConstants を LubricationMaterialPropsProtocol に適合させるアダプタ。"""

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
def props() -> _MaterialProps:
    return _MaterialProps(_props=get_default_constants())


# ---------------------------------------------------------------------------
# 初期条件テスト
# ---------------------------------------------------------------------------


class TestInitialCondition:
    def test_initial_thickness_shape(self) -> None:
        """初期膜厚の形状が (N_r,) であることを確認。"""
        grid = make_grid(100, 75e-3)
        ic = InitialCondition()
        h = make_initial_thickness(grid, ic)
        assert h.shape == (grid.N_r,)

    def test_initial_thickness_positive_everywhere(self) -> None:
        """初期膜厚が全点で正であることを確認（§15.1 の定性挙動の前提）。"""
        grid = make_grid(200, 75e-3)
        ic = InitialCondition()
        h = make_initial_thickness(grid, ic)
        assert np.all(h > 0.0)

    def test_initial_thickness_at_center_near_h0(self) -> None:
        """r=0 近傍で h ≈ h0（ψ・taper の寄与が小さい）。

        ξ = (R - L_out - r) / L_in ≫ 1 のとき ψ→0, tanh→0 なので h→h0。
        """
        grid = make_grid(500, 75e-3)
        ic = InitialCondition()
        h = make_initial_thickness(grid, ic)
        np.testing.assert_allclose(h[0], ic.h0, rtol=0.05)

    def test_initial_concentration_uniform(self) -> None:
        """初期濃度が一様 c0 であることを確認（Table II）。"""
        grid = make_grid(100, 75e-3)
        ic = InitialCondition()
        c = make_initial_concentration(grid, ic)
        np.testing.assert_allclose(c, ic.c0)

    def test_bead_peak_near_contact_line(self) -> None:
        """初期ビードのピークが接触線近傍 (r ~ R - L_out) に存在する。"""
        grid = make_grid(500, 75e-3)
        ic = InitialCondition()
        h = make_initial_thickness(grid, ic)
        peak_r = grid.r[np.argmax(h)]
        expected_r = ic.R - ic.L_out if hasattr(ic, "R") else 75e-3 - ic.L_out
        np.testing.assert_allclose(peak_r, expected_r, rtol=0.3)


# ---------------------------------------------------------------------------
# 時間発展テスト
# ---------------------------------------------------------------------------


class TestTimeAdvancement:
    def test_short_simulation_runs_without_error(
        self, props: _MaterialProps
    ) -> None:
        """短時間シミュレーションがエラーなく終了し、スナップショットが得られる。"""
        config = LubricationConfig(
            grid=GridConfig(N_r=50, R=75e-3),
            time=TimeConfig(dt=0.1, t_end=0.5, save_interval=0.5),
            ic=InitialCondition(),
        )
        result = run_simulation(config, props)
        assert len(result.snapshots) >= 1

    def test_first_snapshot_at_t0(self, props: _MaterialProps) -> None:
        """最初のスナップショットが t=0 で保存される。"""
        config = LubricationConfig(
            grid=GridConfig(N_r=50, R=75e-3),
            time=TimeConfig(dt=0.1, t_end=0.5, save_interval=0.25),
            ic=InitialCondition(),
        )
        result = run_simulation(config, props)
        np.testing.assert_allclose(result.snapshots[0].t, 0.0, atol=1e-12)

    def test_concentration_stays_bounded(self, props: _MaterialProps) -> None:
        """濃度が [0, 1] に収まることを確認（クリッピングの効果）。"""
        config = LubricationConfig(
            grid=GridConfig(N_r=50, R=75e-3),
            time=TimeConfig(dt=0.05, t_end=1.0, save_interval=1.0),
            ic=InitialCondition(),
        )
        result = run_simulation(config, props)
        for snap in result.snapshots:
            assert np.all(snap.c >= 0.0), f"c < 0 at t={snap.t}"
            assert np.all(snap.c <= 1.0), f"c > 1 at t={snap.t}"

    def test_thickness_not_significantly_negative(
        self, props: _MaterialProps
    ) -> None:
        """膜厚が有意に負にならない（positivity-preserving の効果）。"""
        config = LubricationConfig(
            grid=GridConfig(N_r=50, R=75e-3),
            time=TimeConfig(dt=0.05, t_end=1.0, save_interval=1.0),
            ic=InitialCondition(),
        )
        result = run_simulation(config, props)
        for snap in result.snapshots:
            assert np.all(snap.h >= -1e-9), f"h significantly negative at t={snap.t}"

    def test_grid_in_result_matches_config(self, props: _MaterialProps) -> None:
        """結果の GridResult が config の N_r と R に一致する。"""
        config = LubricationConfig(
            grid=GridConfig(N_r=50, R=75e-3),
            time=TimeConfig(dt=0.1, t_end=0.2, save_interval=0.2),
            ic=InitialCondition(),
        )
        result = run_simulation(config, props)
        assert result.grid.N_r == 50
        np.testing.assert_allclose(result.grid.R, 75e-3)

    def test_snapshot_arrays_have_correct_shape(
        self, props: _MaterialProps
    ) -> None:
        """スナップショットの各配列が (N_r,) の形状を持つ。"""
        config = LubricationConfig(
            grid=GridConfig(N_r=50, R=75e-3),
            time=TimeConfig(dt=0.1, t_end=0.2, save_interval=0.2),
            ic=InitialCondition(),
        )
        result = run_simulation(config, props)
        for snap in result.snapshots:
            assert snap.h.shape == (50,)
            assert snap.c.shape == (50,)
            assert snap.Q.shape == (50,)
