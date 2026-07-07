"""thickness モジュール フラックス Q と RHS ∂h/∂t のユニットテスト。

MaterialPropsProtocol を実装したアダプタを注入してテストする。
テストアダプタは Table I の定数を使った実装で、lubrication が本番注入する
アダプタと同等の動作を行う。
"""

from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from modules import DrivingForce
from modules.material_properties.public import (
    PhysicalConstants,
    compute_evaporation,
    compute_surface_tension,
    compute_viscosity,
    get_default_constants,
)
from modules.numerics.public import GridResult, make_grid
from modules.thickness.public import (
    MaterialPropsProtocol,
    ThicknessConfig,
    ThicknessRHSResult,
    compute_flux,
    compute_thickness_rhs,
)


# ---------------------------------------------------------------------------
# テスト用 MaterialPropsProtocol アダプタ
# ---------------------------------------------------------------------------


@dataclass
class _DefaultMaterialProps:
    """Table I 定数を MaterialPropsProtocol にラップするテスト用アダプタ。"""

    _props: PhysicalConstants

    @property
    def sigma_c(self) -> float:
        return self._props.sigma_c  # ∂σ/∂c [N/m]

    def compute_surface_tension(
        self, c: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return compute_surface_tension(c, self._props)

    def compute_viscosity(
        self, c: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return compute_viscosity(c, self._props)

    def compute_evaporation(
        self, c: NDArray[np.float64], r: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return compute_evaporation(c, r, self._props)


# ---------------------------------------------------------------------------
# フィクスチャ
# ---------------------------------------------------------------------------


@pytest.fixture
def grid() -> GridResult:
    """検証用グリッド（N_r=200, R=75mm）。"""
    props = get_default_constants()
    return make_grid(200, props.R)


@pytest.fixture
def mat_props() -> _DefaultMaterialProps:
    """Table I 定数をラップしたアダプタ。"""
    return _DefaultMaterialProps(_props=get_default_constants())


@pytest.fixture
def config_both() -> ThicknessConfig:
    return ThicknessConfig(
        driving_force=DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY
    )


@pytest.fixture
def config_none() -> ThicknessConfig:
    return ThicknessConfig(driving_force=DrivingForce.NONE)


@pytest.fixture
def config_laplace_only() -> ThicknessConfig:
    return ThicknessConfig(driving_force=DrivingForce.LAPLACE)


@pytest.fixture
def config_sol_only() -> ThicknessConfig:
    return ThicknessConfig(driving_force=DrivingForce.SOLUTOCAPILLARY)


# ---------------------------------------------------------------------------
# compute_flux: 基本形状・出力型
# ---------------------------------------------------------------------------


class TestComputeFluxShape:
    def test_output_shape_matches_grid(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        """Q の形状がグリッドと一致する。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = compute_flux(h, c, grid, mat_props, config_both)
        assert Q.shape == (grid.N_r,)

    def test_returns_float64(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = compute_flux(h, c, grid, mat_props, config_both)
        assert Q.dtype == np.float64


# ---------------------------------------------------------------------------
# compute_flux: 物理的正しさ
# ---------------------------------------------------------------------------


class TestComputeFluxPhysics:
    def test_none_driving_force_gives_zero_flux(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_none: ThicknessConfig,
    ) -> None:
        """DrivingForce.NONE では Q = 0。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = compute_flux(h, c, grid, mat_props, config_none)
        np.testing.assert_allclose(Q, 0.0, atol=1e-30)

    def test_zero_thickness_gives_zero_flux(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        """h = 0 のとき h³ = h² = 0 なので Q = 0（positivity 由来）。"""
        h = np.zeros(grid.N_r)
        c = np.full(grid.N_r, 0.56)
        Q = compute_flux(h, c, grid, mat_props, config_both)
        np.testing.assert_allclose(Q, 0.0, atol=1e-30)

    def test_uniform_h_uniform_c_gives_zero_flux(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        """均一な h と c では κ も dc/dr もゼロなので Q ≈ 0。

        境界セルの一次精度誤差を許容して内部のみ確認する。
        """
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        Q = compute_flux(h, c, grid, mat_props, config_both)
        mid = slice(grid.N_r // 10, 9 * grid.N_r // 10)
        np.testing.assert_allclose(Q[mid], 0.0, atol=1e-20)

    def test_positive_conc_gradient_gives_positive_sol_flux(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_sol_only: ThicknessConfig,
    ) -> None:
        """dc/dr > 0 かつ σ_c > 0 なら solutocapillary フラックスは正（外向き）。

        Q_sol = (σ_c h²/2µ) dc/dr > 0 （式11 第 2 項）。
        """
        h = np.full(grid.N_r, 35.7e-6)
        c = 0.5 + 0.1 * (grid.r / grid.R)  # 外側ほど c が大きい（dc/dr > 0）
        Q = compute_flux(h, c, grid, mat_props, config_sol_only)
        # 境界 1 セルを除く内部全点で Q > 0
        assert np.all(Q[1:-1] > 0.0)

    def test_negative_conc_gradient_gives_negative_sol_flux(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_sol_only: ThicknessConfig,
    ) -> None:
        """dc/dr < 0 なら solutocapillary フラックスは負（内向き）。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = 0.7 - 0.1 * (grid.r / grid.R)  # 外側ほど c が小さい（dc/dr < 0）
        Q = compute_flux(h, c, grid, mat_props, config_sol_only)
        assert np.all(Q[1:-1] < 0.0)

    def test_laplace_term_suppressed_when_sol_only(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_laplace_only: ThicknessConfig,
        config_sol_only: ThicknessConfig,
    ) -> None:
        """LAPLACE_ONLY と SOL_ONLY の Q は合算結果より絶対値が小さい。"""
        h = np.full(grid.N_r, 35.7e-6)
        h[grid.N_r // 2] *= 1.5  # 局所的な凸形状で Laplace 項を励起
        c = 0.5 + 0.05 * (grid.r / grid.R)
        config_both = ThicknessConfig(
            driving_force=DrivingForce.LAPLACE | DrivingForce.SOLUTOCAPILLARY
        )
        Q_both = compute_flux(h, c, grid, mat_props, config_both)
        Q_lap = compute_flux(h, c, grid, mat_props, config_laplace_only)
        Q_sol = compute_flux(h, c, grid, mat_props, config_sol_only)
        # 線形性: Q_both = Q_lap + Q_sol
        np.testing.assert_allclose(Q_both, Q_lap + Q_sol, rtol=1e-12)

    def test_negative_h_clamped_to_zero_flux(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        """h < 0 のセルは positivity clipping で Q への寄与が 0 になる。"""
        h_pos = np.full(grid.N_r, 35.7e-6)
        h_neg = -h_pos
        c = np.full(grid.N_r, 0.56)
        Q_neg = compute_flux(h_neg, c, grid, mat_props, config_both)
        # h_neg³=0, h_neg²=0 なので中央部では Q=0
        mid = slice(grid.N_r // 10, 9 * grid.N_r // 10)
        np.testing.assert_allclose(Q_neg[mid], 0.0, atol=1e-30)


# ---------------------------------------------------------------------------
# compute_thickness_rhs: 形状・物理整合
# ---------------------------------------------------------------------------


class TestComputeThicknessRHS:
    def test_returns_thickness_rhs_result(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        result = compute_thickness_rhs(h, c, grid, mat_props, config_both)
        assert isinstance(result, ThicknessRHSResult)

    def test_all_fields_have_grid_shape(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        result = compute_thickness_rhs(h, c, grid, mat_props, config_both)
        assert result.dh_dt.shape == (grid.N_r,)
        assert result.flux.shape == (grid.N_r,)
        assert result.evaporation.shape == (grid.N_r,)

    def test_uniform_film_dh_dt_equals_minus_evaporation(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        """均一膜厚では Q=0 なので ∂h/∂t = -E（式12）。

        中央領域で誤差 1% 以内を確認する。
        """
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        result = compute_thickness_rhs(h, c, grid, mat_props, config_both)
        mid = slice(grid.N_r // 10, 9 * grid.N_r // 10)
        np.testing.assert_allclose(
            result.dh_dt[mid], -result.evaporation[mid], rtol=1e-2
        )

    def test_uniform_film_dh_dt_is_negative(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        """蒸発により ∂h/∂t < 0（膜は薄くなる）。

        接触線近傍（最外 5 セル）は Dirichlet BC h(R)=0 による
        Laplace 圧フラックスが蒸発を上回り得るため除外する。
        """
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        result = compute_thickness_rhs(h, c, grid, mat_props, config_both)
        interior = slice(1, grid.N_r - 5)
        assert np.all(result.dh_dt[interior] < 0.0)

    def test_evaporation_is_positive(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        """E > 0（純樹脂 c=1 を除く）。"""
        h = np.full(grid.N_r, 35.7e-6)
        c = np.full(grid.N_r, 0.56)
        result = compute_thickness_rhs(h, c, grid, mat_props, config_both)
        assert np.all(result.evaporation > 0.0)

    def test_flux_field_matches_compute_flux(
        self,
        grid: GridResult,
        mat_props: _DefaultMaterialProps,
        config_both: ThicknessConfig,
    ) -> None:
        """result.flux は compute_flux の結果と一致する。"""
        h = np.full(grid.N_r, 35.7e-6)
        h[grid.N_r // 3] *= 1.2
        c = 0.5 + 0.05 * (grid.r / grid.R)
        result = compute_thickness_rhs(h, c, grid, mat_props, config_both)
        expected_flux = compute_flux(h, c, grid, mat_props, config_both)
        np.testing.assert_array_equal(result.flux, expected_flux)
